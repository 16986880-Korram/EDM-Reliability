from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from .utils import project_root, project_config, save_table, norm_text, require_columns


def _as_list(x):
    if x is None: return []
    return x if isinstance(x,list) else [x]

def _text(v):
    if isinstance(v,dict): return " ".join(str(x) for x in v.values())
    return "" if v is None else str(v)

def _is_rainfall_measure(m:dict) -> bool:
    text=" ".join(_text(m.get(k)) for k in ["parameter","parameterName","observedProperty","observedPropertyName","label","@id"]).lower()
    return "rain" in text

def _period_seconds(m:dict) -> float:
    for k in ["period","periodSeconds","samplingPeriod"]:
        try: return float(m.get(k))
        except (TypeError,ValueError): pass
    return np.nan

def _qualified(m:dict) -> bool:
    text=" ".join(_text(m.get(k)) for k in ["observationType","observationTypeName","quality","label","@id"]).lower()
    return "qualified" in text


def parse_station_metadata(path: Path | None=None) -> pd.DataFrame:
    root=project_root(); path=path or root/"01_raw"/"hydrology"/"rainfall_stations.json"
    if not Path(path).exists(): raise FileNotFoundError(f"Rainfall station metadata not found: {path}")
    with open(path,"r",encoding="utf-8") as f: obj=json.load(f)
    items=obj.get("items",[]) if isinstance(obj,dict) else obj if isinstance(obj,list) else []
    rows=[]; rejected=[]
    for x in items:
        if not isinstance(x,dict): continue
        ms=_as_list(x.get("measures"))
        rain=[m for m in ms if isinstance(m,dict) and _is_rainfall_measure(m)]
        candidates=[m for m in rain if _period_seconds(m)==900]
        measure=next((m for m in candidates if _qualified(m)), candidates[0] if candidates else None)
        if not measure:
            rejected.append({"station":x.get("stationReference") or x.get("notation"),"reason":"no_15min_rainfall_measure"}); continue
        lat=x.get("lat",x.get("latitude")); lon=x.get("long",x.get("lon",x.get("longitude")))
        rows.append({
            "station_reference":x.get("stationReference") or x.get("notation") or str(x.get("@id","")).rstrip("/").split("/")[-1],
            "station_uri":x.get("@id"),"lat":lat,"lon":lon,"easting":x.get("easting"),"northing":x.get("northing"),"grid_reference":x.get("gridReference"),
            "measure_uri":measure.get("@id") or measure.get("id"),"period_seconds":_period_seconds(measure),
            "observation_type":measure.get("observationType") or measure.get("observationTypeName"),"unit_name":measure.get("unitName") or measure.get("unit")
        })
    df=pd.DataFrame(rows)
    if df.empty:
        save_table(pd.DataFrame(rejected),root/"09_logs"/"rainfall_station_metadata_rejected.csv")
        raise RuntimeError("Hydrology metadata contained no usable 15-minute rainfall measures. Inspect station metadata/API response.")
    df["lat"]=pd.to_numeric(df.lat,errors="coerce"); df["lon"]=pd.to_numeric(df.lon,errors="coerce")
    df=df[df.lat.between(49,61)&df.lon.between(-9,3)].dropna(subset=["station_reference","measure_uri"]).copy()
    # One preferred qualified 15-min measure per station.
    df=df.drop_duplicates("station_reference",keep="first").reset_index(drop=True)
    if df.empty: raise RuntimeError("No usable rainfall stations with valid coordinates and 15-minute measures were found.")
    save_table(df,root/"02_interim"/"rainfall_stations.csv"); save_table(pd.DataFrame(rejected),root/"09_logs"/"rainfall_station_metadata_rejected.csv")
    return df


def link_nearest_stations(events:pd.DataFrame, stations:pd.DataFrame, k:int|None=None) -> tuple[pd.DataFrame,pd.DataFrame]:
    require_columns(events,["site_key","operator","native_site_id","site_name","lat","lon"],"geocoded events")
    require_columns(stations,["station_reference","measure_uri","lat","lon"],"rainfall stations")
    cfg=project_config(); k=max(1,int(k or cfg["features"]["nearest_station_candidates"]))
    sites=events[["site_key","operator","native_site_id","site_name","lat","lon"]].drop_duplicates("site_key").dropna(subset=["lat","lon"]).copy()
    st=stations.dropna(subset=["lat","lon","measure_uri"]).reset_index(drop=True)
    if sites.empty: raise RuntimeError("No geocoded EDM sites are available for rainfall station linkage.")
    if st.empty: raise RuntimeError("No usable 15-minute rainfall stations are available for linkage.")
    links=[]; slat=np.radians(st.lat.to_numpy(float)); slon=np.radians(st.lon.to_numpy(float)); R=6371.0088
    for row in sites.itertuples(index=False):
        lat=np.radians(float(row.lat)); lon=np.radians(float(row.lon)); dlat=slat-lat; dlon=slon-lon
        a=np.sin(dlat/2)**2+np.cos(lat)*np.cos(slat)*np.sin(dlon/2)**2; dist=2*R*np.arcsin(np.sqrt(np.clip(a,0,1)))
        for rank,j in enumerate(np.argsort(dist)[:min(k,len(st))],1):
            s=st.iloc[j]; links.append({"site_key":row.site_key,"station_rank":rank,"station_reference":s.station_reference,"measure_uri":s.measure_uri,"station_lat":s.lat,"station_lon":s.lon,"station_distance_km":float(dist[j])})
    linkdf=pd.DataFrame(links)
    if linkdf.empty: raise RuntimeError("Rainfall station linkage produced zero site-station candidates.")
    primary=linkdf[linkdf.station_rank.eq(1)].copy(); out=events.merge(primary[["site_key","station_reference","measure_uri","station_lat","station_lon","station_distance_km"]],on="site_key",how="left",validate="m:1")
    root=project_root(); save_table(linkdf,root/"02_interim"/"site_rainfall_station_candidates.csv"); save_table(out,root/"02_interim"/"events_with_rainfall_station.csv")
    coverage=pd.DataFrame([{"sites_total":events.site_key.nunique(),"sites_geocoded":sites.site_key.nunique(),"sites_linked":primary.site_key.nunique(),"median_station_distance_km":primary.station_distance_km.median(),"p95_station_distance_km":primary.station_distance_km.quantile(.95)}])
    save_table(coverage,root/"09_logs"/"rainfall_station_linkage_summary.csv")
    return out,linkdf


def _norm_col(c): return re.sub(r"[^a-z0-9]","",str(c).lower())

def _find_col(cols, candidates):
    m={_norm_col(c):c for c in cols}
    for cand in candidates:
        if _norm_col(cand) in m: return m[_norm_col(cand)]
    for c in cols:
        nc=_norm_col(c)
        if any(_norm_col(x) in nc for x in candidates): return c
    return None


def load_hydrology_chunks(folder:Path|None=None) -> pd.DataFrame:
    root=project_root(); folder=folder or root/"01_raw"/"hydrology"/"readings"; frames=[]; rejected=[]
    station_map_path=root/"02_interim"/"rainfall_stations.csv"
    sm=pd.read_csv(station_map_path,usecols=["measure_uri","station_reference"]).drop_duplicates("measure_uri") if station_map_path.exists() else None
    for p in sorted(Path(folder).glob("*.csv")):
        try:
            d=pd.read_csv(p,low_memory=False)
            dt=_find_col(d.columns,["dateTime","datetime","date_time"]); val=_find_col(d.columns,["value"]); meas=_find_col(d.columns,["measure"])
            if not dt or not val:
                rejected.append({"file":p.name,"reason":"missing_datetime_or_value"}); continue
            if not meas:
                # Per-measure endpoint may omit measure column; infer from downloader filename only when unambiguous.
                measure_id=p.name.split("__",1)[0]
                meas_uri=f"https://environment.data.gov.uk/hydrology/id/measures/{measure_id}"
                measure_series=pd.Series(meas_uri,index=d.index,dtype="string")
            else: measure_series=d[meas].astype("string")
            q=_find_col(d.columns,["quality"]); comp=_find_col(d.columns,["completeness"])
            tmp=pd.DataFrame({"measure_uri":measure_series,"date_time":pd.to_datetime(d[dt],errors="coerce",utc=True),"rain_mm":pd.to_numeric(d[val],errors="coerce"),"quality":d[q].astype("string") if q else pd.Series(pd.NA,index=d.index,dtype="string"),"completeness":d[comp].astype("string") if comp else pd.Series(pd.NA,index=d.index,dtype="string"),"source_file":p.name})
            tmp.loc[tmp.rain_mm.lt(0),"rain_mm"]=np.nan
            bad=tmp.quality.str.lower().str.strip().isin(["missing","suspect","unchecked","bad","invalid"])
            tmp.loc[bad.fillna(False),"rain_mm"]=np.nan
            if sm is not None: tmp=tmp.merge(sm,on="measure_uri",how="left")
            else: tmp["station_reference"]=pd.NA
            tmp=tmp.dropna(subset=["measure_uri","date_time"])
            if tmp.empty: rejected.append({"file":p.name,"reason":"zero_valid_rows"}); continue
            frames.append(tmp)
        except Exception as e: rejected.append({"file":p.name,"reason":f"{type(e).__name__}: {e}"})
    save_table(pd.DataFrame(rejected),root/"09_logs"/"rainfall_chunk_rejections.csv")
    if not frames: raise FileNotFoundError("No usable EA Hydrology rainfall reading chunks found; inspect 09_logs/rainfall_chunk_rejections.csv")
    out=pd.concat(frames,ignore_index=True).sort_values(["measure_uri","date_time"]).drop_duplicates(["measure_uri","date_time"],keep="last")
    save_table(out,root/"02_interim"/"rainfall_readings.csv"); return out


def load_daily_archives(folder:Path|None=None) -> pd.DataFrame:
    root=project_root(); folder=folder or root/"01_raw"/"hydrology"/"daily_archives"; frames=[]; rejected=[]
    for p in sorted(Path(folder).glob("readings-full-*.csv")):
        try:
            d=pd.read_csv(p,low_memory=False); dt=_find_col(d.columns,["dateTime","datetime"]); val=_find_col(d.columns,["value"]); sr=_find_col(d.columns,["stationReference","station_reference"]); measure=_find_col(d.columns,["measure"]); parameter=_find_col(d.columns,["parameter"])
            if not dt or not val: rejected.append({"file":p.name,"reason":"missing_datetime_or_value"}); continue
            mask=pd.Series(True,index=d.index)
            if parameter: mask=d[parameter].astype("string").str.contains("rain",case=False,na=False)
            elif measure: mask=d[measure].astype("string").str.contains("rain",case=False,na=False)
            f=d.loc[mask].copy(); tmp=pd.DataFrame({"date_time":pd.to_datetime(f[dt],errors="coerce",utc=True),"rain_mm":pd.to_numeric(f[val],errors="coerce")})
            tmp.loc[tmp.rain_mm.lt(0),"rain_mm"]=np.nan
            if sr: tmp["station_reference"]=f[sr].astype("string")
            elif measure: tmp["station_reference"]=f[measure].astype("string").str.extract(r"/stations/([^/?]+)",expand=False)
            else: rejected.append({"file":p.name,"reason":"missing_station_identity"}); continue
            tmp["source_file"]=p.name; frames.append(tmp.dropna(subset=["station_reference","date_time"]))
        except Exception as e: rejected.append({"file":p.name,"reason":f"{type(e).__name__}: {e}"})
    save_table(pd.DataFrame(rejected),root/"09_logs"/"daily_rainfall_archive_rejections.csv")
    if not frames: raise FileNotFoundError("No usable historical rainfall daily archives found.")
    out=pd.concat(frames,ignore_index=True).sort_values(["station_reference","date_time"]).drop_duplicates(["station_reference","date_time"],keep="last")
    save_table(out,root/"02_interim"/"rainfall_readings.csv"); return out


def _range_max_query(values: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Vectorised static range-maximum query for half-open [left, right) intervals."""
    values=np.asarray(values,dtype=float)
    n=len(values); out=np.full(len(left),np.nan,dtype=float)
    if n==0 or len(left)==0: return out
    base=np.where(np.isfinite(values),values,-np.inf)
    table=[base]
    step=1
    while step*2 <= n:
        prev=table[-1]; span=step
        nxt=np.maximum(prev[:-span],prev[span:])
        table.append(nxt); step*=2
    length=(right-left).astype(np.int64)
    valid=length>0
    if not valid.any(): return out
    k=np.floor(np.log2(length[valid])).astype(int)
    li=left[valid]; ri=right[valid]
    vals=np.empty(len(li),dtype=float)
    for level in np.unique(k):
        m=k==level; size=1<<int(level); arr=table[int(level)]
        vals[m]=np.maximum(arr[li[m]],arr[ri[m]-size])
    vals[~np.isfinite(vals)]=np.nan
    out[valid]=vals
    return out


def engineer_rainfall_features(events:pd.DataFrame, readings:pd.DataFrame, save:bool=True) -> pd.DataFrame:
    """Engineer leakage-safe antecedent rainfall features efficiently for millions of events.

    All window boundaries match the original research contract: readings satisfy
    ``event_start-window < reading_time <= event_start``.  The implementation uses
    per-station cumulative sums/searchsorted plus a static range-max structure rather
    than slicing a pandas frame once per event.
    """
    cfg=project_config(); windows=list(map(int,cfg["features"]["rainfall_windows_hours"])); maxdry=int(cfg["features"]["max_dry_lookback_hours"]); thresh=float(cfg["features"]["dry_threshold_mm"])
    require_columns(events,["event_start","site_key"],"rainfall-linked events")
    ev=events.copy(); ev["event_start"]=pd.to_datetime(ev.event_start,errors="coerce",utc=True); ev=ev.sort_values("event_start",kind="stable").reset_index(drop=True)
    rd=readings.copy(); require_columns(rd,["date_time","rain_mm"],"rainfall readings"); rd["date_time"]=pd.to_datetime(rd.date_time,errors="coerce",utc=True); rd["rain_mm"]=pd.to_numeric(rd.rain_mm,errors="coerce"); rd.loc[rd.rain_mm.lt(0),"rain_mm"]=np.nan
    key_col="measure_uri" if "measure_uri" in rd and "measure_uri" in ev and rd.measure_uri.notna().any() else "station_reference"
    require_columns(rd,[key_col],"rainfall readings"); require_columns(ev,[key_col],"rainfall-linked events")
    rd=rd.dropna(subset=[key_col,"date_time"]).sort_values([key_col,"date_time"],kind="stable").drop_duplicates([key_col,"date_time"],keep="last")

    n=len(ev)
    feat={}
    for h in windows:
        feat[f"rain_mm_{h}h"]=np.full(n,np.nan,dtype=float)
        feat[f"rain_coverage_{h}h"]=np.zeros(n,dtype=float)
    feat["rain_peak_15m_mm"]=np.full(n,np.nan,dtype=float)
    feat["antecedent_dry_hours"]=np.full(n,np.nan,dtype=float)
    feat["rain_recent_trend"]=np.full(n,np.nan,dtype=float)

    # Index reading groups once.  Keys are normalised to strings to match event-side values.
    reading_groups={str(k):g for k,g in rd.groupby(key_col,sort=False)}
    hour_ns=np.int64(pd.Timedelta(hours=1).value)
    event_groups=ev.dropna(subset=[key_col,"event_start"]).groupby(key_col,sort=False).groups
    total_groups=len(event_groups)
    print(f"RAINFALL FEATURES: {len(ev):,} events across {total_groups:,} linked rainfall measures",flush=True)

    for group_no,(key, idx) in enumerate(event_groups.items(),1):
        g=reading_groups.get(str(key))
        if g is None or g.empty: continue
        pos=np.asarray(list(idx),dtype=np.int64)
        # Pandas 3 may preserve datetime64[us] resolution. Convert explicitly to
        # nanoseconds before combining with Timedelta.value (which is nanoseconds),
        # otherwise antecedent windows become thousands of times too wide.
        et_arr=pd.to_datetime(ev.loc[pos,"event_start"],errors="coerce",utc=True).array
        rt_arr=pd.to_datetime(g["date_time"],errors="coerce",utc=True).array
        if hasattr(et_arr,"as_unit"):
            et_arr=et_arr.as_unit("ns")
        if hasattr(rt_arr,"as_unit"):
            rt_arr=rt_arr.as_unit("ns")
        et=np.asarray(et_arr.asi8,dtype=np.int64)
        rt=np.asarray(rt_arr.asi8,dtype=np.int64)
        rv=g["rain_mm"].to_numpy(dtype=float)
        finite=np.isfinite(rv)
        sums=np.where(finite,rv,0.0)
        csum=np.concatenate(([0.0],np.cumsum(sums,dtype=float)))
        ccount=np.concatenate(([0],np.cumsum(finite.astype(np.int64))))
        right=np.searchsorted(rt,et,side="right")

        def window_stats(hours:int):
            left=np.searchsorted(rt,et-np.int64(hours)*hour_ns,side="right")
            cnt=ccount[right]-ccount[left]
            total=csum[right]-csum[left]
            total=total.astype(float); total[cnt==0]=np.nan
            cov=np.minimum(1.0,cnt.astype(float)/max(1,hours*4))
            return left,right,total,cov,cnt

        cached={}
        for h in windows:
            l,r,total,cov,cnt=window_stats(h); cached[h]=(l,r,total,cov,cnt)
            feat[f"rain_mm_{h}h"][pos]=total
            feat[f"rain_coverage_{h}h"][pos]=cov

        maxh=max(windows); l48,r48,_,_,_=cached[maxh]
        feat["rain_peak_15m_mm"][pos]=_range_max_query(rv,l48,r48)

        # Recent 0-3 h minus the preceding 3-6 h, preserving NaN when either window has no valid readings.
        l3=np.searchsorted(rt,et-3*hour_ns,side="right")
        r3=right
        c3=ccount[r3]-ccount[l3]; s3=csum[r3]-csum[l3]
        l6=np.searchsorted(rt,et-6*hour_ns,side="right")
        r6=np.searchsorted(rt,et-3*hour_ns,side="right")
        c6=ccount[r6]-ccount[l6]; s6=csum[r6]-csum[l6]
        trend=s3-s6; trend[(c3==0)|(c6==0)]=np.nan
        feat["rain_recent_trend"][pos]=trend

        wet_times=rt[finite & (rv>=thresh)]
        dry=np.full(len(pos),float(maxdry),dtype=float)
        if len(wet_times):
            wi=np.searchsorted(wet_times,et,side="right")-1
            ok=wi>=0
            if ok.any():
                diff=(et[ok]-wet_times[wi[ok]])/float(hour_ns)
                dry[ok]=np.minimum(float(maxdry),diff)
        feat["antecedent_dry_hours"][pos]=dry
        if group_no==1 or group_no%50==0 or group_no==total_groups:
            print(f"RAINFALL FEATURES [{group_no}/{total_groups}] processed",flush=True)

    out=ev.copy()
    for c,a in feat.items(): out[c]=a
    distance=pd.to_numeric(out["station_distance_km"],errors="coerce") if "station_distance_km" in out else pd.Series(np.nan,index=out.index)
    coverage=pd.to_numeric(out.get("rain_coverage_48h",pd.Series(0,index=out.index)),errors="coerce").fillna(0)
    out["rainfall_primary_usable"]=distance.le(float(cfg["features"]["primary_max_station_distance_km"])) & coverage.ge(float(cfg["features"]["rainfall_min_completeness"]))
    if save:
        root=project_root(); save_table(out,root/"02_interim"/"events_with_rainfall_features.csv")
        summary=out.groupby(["source_year","operator"],dropna=False).agg(events=("site_key","size"),usable=("rainfall_primary_usable","sum"),median_distance_km=("station_distance_km","median"),median_coverage_48h=("rain_coverage_48h","median")).reset_index(); summary["usable_pct"]=100*summary.usable/summary.events.clip(lower=1); save_table(summary,root/"09_logs"/"rainfall_feature_coverage_summary.csv")
    return out


def _read_measure_chunk(path:Path, measure_uri:str) -> pd.DataFrame:
    """Read one per-measure Hydrology CSV chunk without materialising the full archive."""
    d=pd.read_csv(path,low_memory=False)
    dt=_find_col(d.columns,["dateTime","datetime","date_time"]); val=_find_col(d.columns,["value"])
    if not dt or not val:
        raise ValueError("missing_datetime_or_value")
    q=_find_col(d.columns,["quality"]); comp=_find_col(d.columns,["completeness"])
    tmp=pd.DataFrame({
        "measure_uri":pd.Series(str(measure_uri),index=d.index,dtype="string"),
        "date_time":pd.to_datetime(d[dt],errors="coerce",utc=True),
        "rain_mm":pd.to_numeric(d[val],errors="coerce"),
        "quality":d[q].astype("string") if q else pd.Series(pd.NA,index=d.index,dtype="string"),
        "completeness":d[comp].astype("string") if comp else pd.Series(pd.NA,index=d.index,dtype="string"),
        "source_file":path.name,
    })
    tmp.loc[tmp.rain_mm.lt(0),"rain_mm"]=np.nan
    bad=tmp.quality.str.lower().str.strip().isin(["missing","suspect","unchecked","bad","invalid"])
    tmp.loc[bad.fillna(False),"rain_mm"]=np.nan
    return tmp.dropna(subset=["date_time"])


def _blank_rainfall_features(events:pd.DataFrame) -> pd.DataFrame:
    cfg=project_config(); windows=list(map(int,cfg["features"]["rainfall_windows_hours"]))
    out=events.copy(); out["event_start"]=pd.to_datetime(out.event_start,errors="coerce",utc=True)
    for h in windows:
        out[f"rain_mm_{h}h"]=np.nan
        out[f"rain_coverage_{h}h"]=0.0
    out["rain_peak_15m_mm"]=np.nan
    out["antecedent_dry_hours"]=np.nan
    out["rain_recent_trend"]=np.nan
    out["rainfall_primary_usable"]=False
    return out


def engineer_rainfall_features_from_chunks(events:pd.DataFrame, folder:Path|None=None, save:bool=True) -> pd.DataFrame:
    """Engineer rainfall features one Hydrology measure at a time.

    This streaming path is designed for the real national EDM run, where thousands of
    official API chunks would otherwise be concatenated into a very large in-memory
    dataframe. Missing publisher windows remain missing; they are never converted to
    zero rainfall. Events are retained and later excluded from the primary modelling
    cohort only when the pre-specified completeness/distance rule is not met.
    """
    root=project_root(); folder=Path(folder or root/"01_raw"/"hydrology"/"readings")
    require_columns(events,["event_start","site_key","measure_uri"],"rainfall-linked events")
    ev=events.copy(); ev["event_start"]=pd.to_datetime(ev.event_start,errors="coerce",utc=True)
    processed=[]; summaries=[]; rejected=[]
    groups=list(ev.dropna(subset=["measure_uri","event_start"]).groupby("measure_uri",sort=False))
    print(f"RAINFALL STREAM: {len(ev):,} events across {len(groups):,} linked measures",flush=True)
    for i,(measure_uri,g) in enumerate(groups,1):
        measure_id=str(measure_uri).rstrip("/").split("/")[-1]
        safe=re.sub(r"[^A-Za-z0-9_.-]+","_",measure_id)
        files=sorted(folder.glob(f"{safe}__*.csv"))
        frames=[]
        for fp in files:
            try:
                t=_read_measure_chunk(fp,str(measure_uri))
                if len(t): frames.append(t)
            except Exception as e:
                rejected.append({"measure_uri":measure_uri,"file":fp.name,"reason":f"{type(e).__name__}: {e}"})
        if frames:
            rd=pd.concat(frames,ignore_index=True).sort_values("date_time",kind="stable").drop_duplicates("date_time",keep="last")
            feat=engineer_rainfall_features(g,rd,save=False)
            summaries.append({"measure_uri":measure_uri,"events":len(g),"chunk_files":len(files),"reading_rows":len(rd),"reading_start":rd.date_time.min(),"reading_end":rd.date_time.max(),"status":"processed"})
        else:
            feat=_blank_rainfall_features(g)
            summaries.append({"measure_uri":measure_uri,"events":len(g),"chunk_files":len(files),"reading_rows":0,"reading_start":pd.NaT,"reading_end":pd.NaT,"status":"no_usable_readings"})
        processed.append(feat)
        if i==1 or i%25==0 or i==len(groups):
            print(f"RAINFALL STREAM [{i}/{len(groups)}] processed",flush=True)
    missing_key=ev[ev["measure_uri"].isna() | ev["event_start"].isna()].copy()
    if len(missing_key): processed.append(_blank_rainfall_features(missing_key))
    if not processed:
        raise RuntimeError("No rainfall-linked events were available for feature engineering.")
    out=pd.concat(processed,ignore_index=True).sort_values("event_start",kind="stable").reset_index(drop=True)
    if save:
        save_table(out,root/"02_interim"/"events_with_rainfall_features.csv")
        summary=out.groupby(["source_year","operator"],dropna=False).agg(events=("site_key","size"),usable=("rainfall_primary_usable","sum"),median_distance_km=("station_distance_km","median"),median_coverage_48h=("rain_coverage_48h","median")).reset_index()
        summary["usable_pct"]=100*summary.usable/summary.events.clip(lower=1)
        save_table(summary,root/"09_logs"/"rainfall_feature_coverage_summary.csv")
        save_table(pd.DataFrame(summaries),root/"02_interim"/"rainfall_readings_summary.csv")
        save_table(pd.DataFrame(rejected),root/"09_logs"/"rainfall_stream_chunk_rejections.csv")
    return out

def load_historical_rainfall() -> pd.DataFrame:
    root=project_root(); chunks=root/"01_raw"/"hydrology"/"readings"
    if chunks.exists() and any(chunks.glob("*.csv")): return load_hydrology_chunks(chunks)
    p=root/"01_raw"/"hydrology"/"rainfall_readings_historical.csv"
    if p.exists():
        d=pd.read_csv(p,low_memory=False); require_columns(d,["date_time","rain_mm"],p.name)
        if "station_reference" not in d and "measure_uri" not in d: raise ValueError(f"{p.name} must contain station_reference or measure_uri")
        d["date_time"]=pd.to_datetime(d.date_time,errors="coerce",utc=True); d["rain_mm"]=pd.to_numeric(d.rain_mm,errors="coerce"); d.loc[d.rain_mm.lt(0),"rain_mm"]=np.nan
        key="measure_uri" if "measure_uri" in d else "station_reference"; d=d.dropna(subset=[key,"date_time"]).sort_values([key,"date_time"]).drop_duplicates([key,"date_time"],keep="last"); save_table(d,root/"02_interim"/"rainfall_readings.csv"); return d
    return load_daily_archives()
