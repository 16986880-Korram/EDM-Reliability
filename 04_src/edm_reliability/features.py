from __future__ import annotations
import bisect
import heapq
import numpy as np
import pandas as pd
from .utils import project_root, save_table, require_columns


def add_temporal_features(df:pd.DataFrame) -> pd.DataFrame:
    out=df.copy(); t=pd.to_datetime(out.event_start,utc=True)
    doy=t.dt.day_of_year.astype(float); hour=t.dt.hour+t.dt.minute/60
    out["month"]=t.dt.month
    out["month_sin"]=np.sin(2*np.pi*t.dt.month/12); out["month_cos"]=np.cos(2*np.pi*t.dt.month/12)
    out["doy_sin"]=np.sin(2*np.pi*doy/365.25); out["doy_cos"]=np.cos(2*np.pi*doy/365.25)
    out["hour_sin"]=np.sin(2*np.pi*hour/24); out["hour_cos"]=np.cos(2*np.pi*hour/24)
    out["is_weekend"]=t.dt.day_of_week.ge(5).astype(int)
    return out


def _median_from_sorted(values:list[float]) -> float:
    n=len(values)
    if n==0: return np.nan
    m=n//2
    return float(values[m]) if n%2 else float((values[m-1]+values[m])/2)


def _completed_history_one_site(g:pd.DataFrame) -> pd.DataFrame:
    """Create event-history features using only events that had *finished* before each event starts.

    This prevents target leakage when records overlap: an earlier-started event's final duration is
    unavailable until its stop time and therefore cannot be used while it is still in progress.
    """
    x=g.sort_values(["event_start","event_stop"],kind="stable").copy()
    pending=[]  # heap: (event_stop_ns, event_start_ns, sequence, duration)
    completed_sorted=[]
    completed_sum=0.0
    completed_count=0
    latest_completed=None  # (event_start_ns, event_stop_timestamp, duration)
    seq=0
    rows=[]

    for idx,row in x.iterrows():
        t=pd.Timestamp(row.event_start) if pd.notna(row.event_start) else pd.NaT
        t_ns=t.value if pd.notna(t) else np.iinfo(np.int64).min
        # Make only events whose stop time is known at/before current event start available.
        while pending and pending[0][0] <= t_ns:
            stop_ns,start_ns,_,duration,stop_ts=heapq.heappop(pending)
            if np.isfinite(duration):
                bisect.insort(completed_sorted,float(duration))
                completed_sum += float(duration); completed_count += 1
                if latest_completed is None or start_ns > latest_completed[0]:
                    latest_completed=(start_ns,stop_ts,float(duration))

        if latest_completed is None:
            lag1=np.nan; gap=np.nan
        else:
            lag1=latest_completed[2]
            gap=(t-latest_completed[1]).total_seconds()/86400.0 if pd.notna(t) else np.nan

        rows.append({
            "_idx":idx,
            "lag1_duration_minutes":lag1,
            "days_since_prev_event":gap,
            "site_event_count_before":completed_count,
            "site_prior_median_duration":_median_from_sorted(completed_sorted),
            "site_prior_mean_duration":float(completed_sum/completed_count) if completed_count else np.nan,
        })

        # Current event becomes eligible for future rows only after its observed stop time.
        stop=pd.Timestamp(row.event_stop) if pd.notna(row.event_stop) else pd.NaT
        duration=float(row.duration_minutes) if pd.notna(row.duration_minutes) else np.nan
        if pd.notna(stop) and pd.notna(t):
            heapq.heappush(pending,(stop.value,t.value,seq,duration,stop));seq+=1

    f=pd.DataFrame(rows).set_index("_idx")
    for c in f.columns: x.loc[f.index,c]=f[c]
    return x


def add_strictly_lagged_event_history(df:pd.DataFrame) -> pd.DataFrame:
    """Use only completed prior events at the same site; current/overlapping targets are inaccessible."""
    if len(df)==0: return df.copy()
    frames=[_completed_history_one_site(g) for _,g in df.groupby("site_key",sort=False,dropna=False)]
    return pd.concat(frames).sort_values(["site_key","event_start","event_stop"],kind="stable")


def add_prior_year_annual_features(events:pd.DataFrame, annual:pd.DataFrame) -> pd.DataFrame:
    """Join annual outcomes from year t-1 only; same/future-year summaries can never enter an event at year t."""
    require_columns(events,["site_key","event_year"],"events"); require_columns(annual,["site_key","annual_year"],"annual EDM")
    a=annual.copy(); a["annual_year"]=pd.to_numeric(a.annual_year,errors="coerce")
    keep=[c for c in ["site_key","annual_year","spill_count","total_duration_hours","operability_percent"] if c in a]
    a=a[keep].copy(); a["event_year"]=a.annual_year+1
    a=a.rename(columns={"spill_count":"prior_year_spill_count","total_duration_hours":"prior_year_total_duration_hours","operability_percent":"prior_year_operability_percent"})
    vals=[c for c in a.columns if c not in {"site_key","annual_year","event_year"}]
    agg={c:"first" for c in vals}; a=a.groupby(["site_key","event_year"],as_index=False).agg(agg)
    return events.merge(a,on=["site_key","event_year"],how="left",validate="m:1")


def build_features(events:pd.DataFrame, annual:pd.DataFrame) -> pd.DataFrame:
    require_columns(events,["event_uid","site_key","operator","event_start","event_stop","duration_minutes"],"rainfall-feature events")
    if events.event_uid.isna().any() or events.event_uid.duplicated().any(): raise ValueError("event_uid must be non-null and unique before feature engineering")
    out=events.copy(); out["event_start"]=pd.to_datetime(out.event_start,errors="coerce",utc=True); out["event_stop"]=pd.to_datetime(out.event_stop,errors="coerce",utc=True)
    if out.event_start.isna().all(): raise ValueError("No valid event_start timestamps remain")
    out["event_year"]=out.event_start.dt.year
    out=add_temporal_features(out); out=add_strictly_lagged_event_history(out); out=add_prior_year_annual_features(out,annual)
    # Explicit safeguard: operator identity and target-derived current-event fields are never in FULL_FEATURES.
    forbidden={"operator","duration_minutes","event_stop","event_uid"}; overlap=forbidden.intersection(FULL_FEATURES)
    if overlap: raise RuntimeError(f"Forbidden leakage features configured: {sorted(overlap)}")
    save_table(out,project_root()/"03_processed"/"model_dataset_all_years.csv")
    return out

RAIN_FEATURES=["rain_mm_1h","rain_mm_3h","rain_mm_6h","rain_mm_12h","rain_mm_24h","rain_mm_48h","rain_peak_15m_mm","antecedent_dry_hours","rain_recent_trend","station_distance_km","rain_coverage_48h"]
TEMPORAL_FEATURES=["month_sin","month_cos","doy_sin","doy_cos","hour_sin","hour_cos","is_weekend"]
HISTORY_FEATURES=["lag1_duration_minutes","days_since_prev_event","site_event_count_before","site_prior_median_duration","site_prior_mean_duration","prior_year_spill_count","prior_year_total_duration_hours","prior_year_operability_percent"]
FULL_FEATURES=RAIN_FEATURES+TEMPORAL_FEATURES+HISTORY_FEATURES


def available_features(df:pd.DataFrame, group="full") -> list[str]:
    mapping={"rainfall":RAIN_FEATURES,"temporal":TEMPORAL_FEATURES,"history":HISTORY_FEATURES,"rainfall_temporal":RAIN_FEATURES+TEMPORAL_FEATURES,"full":FULL_FEATURES}
    return [c for c in mapping[group] if c in df.columns]
