from __future__ import annotations
import re
import numpy as np
import pandas as pd
from .utils import project_root, project_config, save_table, norm_id, norm_text, require_columns


def audit_events(events: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    require_columns(events,["operator","native_site_id","site_key","event_start","event_stop","duration_minutes"],"canonical detailed EDM")
    cfg=project_config(); q=cfg["quality"]; df=events.copy()
    df["event_start"]=pd.to_datetime(df.event_start,errors="coerce",utc=True)
    df["event_stop"]=pd.to_datetime(df.event_stop,errors="coerce",utc=True)
    df["duration_minutes"]=pd.to_numeric(df.duration_minutes,errors="coerce")
    df["qa_missing_site_id"]=df["native_site_id"].isna() | df["native_site_id"].astype("string").str.strip().eq("")
    # Site name fallback is acceptable, so missing native ID alone is not a hard exclusion.
    df["qa_missing_site_identity"]=df["site_key"].isna() | df["site_key"].astype("string").str.strip().eq("")
    df["qa_missing_start"]=df.event_start.isna(); df["qa_missing_stop"]=df.event_stop.isna()
    df["qa_nonpositive_duration"]=df.duration_minutes.le(0) | df.duration_minutes.isna()
    df["qa_too_short"]=df.duration_minutes.lt(float(q["min_duration_minutes"])) & df.duration_minutes.gt(0)
    df["qa_long_duration"]=df.duration_minutes.gt(float(q["flag_long_duration_hours"])*60)
    if "source_year" in df and "event_year" in df:
        df["qa_year_mismatch"]=pd.to_numeric(df.source_year,errors="coerce").notna() & pd.to_numeric(df.event_year,errors="coerce").notna() & pd.to_numeric(df.source_year,errors="coerce").ne(pd.to_numeric(df.event_year,errors="coerce"))
    else: df["qa_year_mismatch"]=False
    keys=["operator","native_site_id","event_start","event_stop"]
    dup_all=df.duplicated(keys,keep=False)
    dup_excess=df.duplicated(keys,keep="first")
    df["qa_exact_duplicate"]=dup_all
    df["qa_exact_duplicate_excess"]=dup_excess
    df=df.sort_values(["site_key","event_start","event_stop"],kind="stable",na_position="last").reset_index(drop=True)
    prev_stop=df.groupby("site_key",dropna=False)["event_stop"].shift(1)
    df["qa_overlap_previous"]=prev_stop.notna() & df.event_start.notna() & (df.event_start < prev_stop)
    # Duplicate starts can be legitimate event fragmentation. Flag only; do not hard-exclude solely for this.
    df["qa_duplicate_start_same_site"]=df.duplicated(["site_key","event_start"],keep=False) & df.event_start.notna()
    hard=(df.qa_missing_site_identity|df.qa_missing_start|df.qa_missing_stop|df.qa_nonpositive_duration|df.qa_exact_duplicate_excess)
    df["qa_primary_include"]=~hard
    summary=[]
    for col in [c for c in df.columns if c.startswith("qa_") and c!="qa_primary_include"]:
        flag=df[col].fillna(False).astype(bool); summary.append({"check":col,"n_flagged":int(flag.sum()),"percent":float(flag.mean()*100)})
    summary += [
        {"check":"rows_total","n_flagged":len(df),"percent":100.0},
        {"check":"rows_primary_included","n_flagged":int(df.qa_primary_include.sum()),"percent":float(df.qa_primary_include.mean()*100 if len(df) else 0)},
        {"check":"sites_unique","n_flagged":int(df.site_key.nunique(dropna=True)),"percent":np.nan},
        {"check":"operators_unique","n_flagged":int(df.operator.nunique(dropna=True)),"percent":np.nan},
    ]
    root=project_root(); save_table(df,root/"02_interim"/"edm_events_qa.csv"); save_table(pd.DataFrame(summary),root/"06_results"/"eda"/"data_quality_summary.csv")
    return df,pd.DataFrame(summary)


def audit_annual(annual: pd.DataFrame) -> pd.DataFrame:
    require_columns(annual,["operator","site_key","annual_year"],"canonical annual EDM")
    out=[
        {"check":"annual_rows","value":len(annual)},
        {"check":"annual_unique_site_keys","value":annual.site_key.nunique(dropna=True)},
        {"check":"annual_years","value":",".join(map(str,sorted(pd.to_numeric(annual.annual_year,errors="coerce").dropna().astype(int).unique())))},
        {"check":"annual_operators","value":annual.operator.nunique(dropna=True)},
        {"check":"annual_missing_coordinates_pct","value":float(annual[["lat","lon"]].isna().any(axis=1).mean()*100) if len(annual) and all(c in annual for c in ["lat","lon"]) else 100.0},
    ]
    r=pd.DataFrame(out); save_table(r,project_root()/"06_results"/"eda"/"annual_quality_summary.csv"); return r


def _norm_name(s: pd.Series) -> pd.Series:
    return s.astype("string").map(norm_text)


def enrich_event_coordinates(events:pd.DataFrame, annual:pd.DataFrame) -> pd.DataFrame:
    """Preserve detailed coordinates, then fill from annual static metadata using conservative fallbacks."""
    e=events.copy(); a=annual.copy()
    for c in ["lat","lon"]:
        if c not in e: e[c]=np.nan
        if c not in a: a[c]=np.nan
        e[c]=pd.to_numeric(e[c],errors="coerce"); a[c]=pd.to_numeric(a[c],errors="coerce")
    e["coordinate_match_method"]=np.where(e.lat.notna()&e.lon.notna(),"detailed_direct",pd.NA)
    a=a[a.lat.notna()&a.lon.notna()].copy()
    if len(a):
        a["_id_norm"]=a.get("native_site_id",pd.Series(pd.NA,index=a.index)).map(norm_id)
        a["_name_norm"]=_norm_name(a.get("site_name",pd.Series(pd.NA,index=a.index)))
        # latest metadata wins; exact duplicates already removed in parsing.
        a=a.sort_values("annual_year",kind="stable")
        def apply_map(keycols, label):
            nonlocal e
            miss=e.lat.isna()|e.lon.isna()
            if not miss.any(): return
            left=e.loc[miss].copy()
            if "_id_norm" in keycols: left["_id_norm"]=left.get("native_site_id",pd.Series(pd.NA,index=left.index)).map(norm_id)
            if "_name_norm" in keycols: left["_name_norm"]=_norm_name(left.get("site_name",pd.Series(pd.NA,index=left.index)))
            right=a.dropna(subset=["lat","lon"]).drop_duplicates(keycols,keep="last")[keycols+["lat","lon"]]
            # Exclude empty fallback keys.
            for k in keycols:
                right=right[right[k].astype("string").str.len().gt(0)]
            m=left.reset_index().merge(right,on=keycols,how="left",suffixes=("","_annual"),validate="m:1").set_index("index")
            ok=m["lat_annual"].notna()&m["lon_annual"].notna()
            idx=m.index[ok]
            e.loc[idx,"lat"]=m.loc[idx,"lat_annual"]; e.loc[idx,"lon"]=m.loc[idx,"lon_annual"]; e.loc[idx,"coordinate_match_method"]=label
        # Most exact to most permissive.
        apply_map(["site_key"],"annual_site_key")
        apply_map(["operator","_id_norm"],"annual_operator_native_id")
        apply_map(["operator","_name_norm"],"annual_operator_site_name")
    valid=e.lat.between(49,61)&e.lon.between(-9,3)
    e["coordinate_valid_uk_bbox"]=valid.fillna(False)
    e.loc[~e.coordinate_valid_uk_bbox,["lat","lon"]]=np.nan
    e.loc[~e.coordinate_valid_uk_bbox & e.coordinate_match_method.notna(),"coordinate_match_method"]="invalid_coordinate_rejected"
    summary=(e.assign(has_coordinate=e.lat.notna()&e.lon.notna()).groupby(["source_year","operator"],dropna=False).agg(events=("site_key","size"),events_geocoded=("has_coordinate","sum"),sites=("site_key","nunique")).reset_index())
    summary["event_coordinate_coverage_pct"]=100*summary.events_geocoded/summary.events.clip(lower=1)
    root=project_root(); save_table(e,root/"02_interim"/"edm_events_geocoded.csv"); save_table(summary,root/"09_logs"/"coordinate_linkage_summary.csv")
    if not (e.lat.notna()&e.lon.notna()).any():
        raise RuntimeError("No EDM events could be geocoded from detailed or annual official metadata; inspect 09_logs/coordinate_linkage_summary.csv")
    return e
