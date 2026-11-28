from __future__ import annotations
import numpy as np
import pandas as pd
from .utils import project_root, read_json
from .modeling import load_model, predict_bundle


def run_failure_analysis(test:pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    root=project_root(); fr=read_json(root/"05_config"/"FROZEN_model_config.json"); model=load_model(fr["selected_model"])
    ip=root/"06_results"/"uncertainty"/"cqr_2025_intervals.csv"
    if not ip.exists(): raise FileNotFoundError("CQR 2025 intervals missing; run uncertainty phase before anomaly analysis")
    intervals=pd.read_csv(ip,parse_dates=["event_start"])
    d=test.copy().reset_index(drop=True); d["point_prediction_minutes"]=predict_bundle(model,d); d["residual_minutes"]=d.duration_minutes-d.point_prediction_minutes;d["absolute_error_minutes"]=d.residual_minutes.abs()
    # Join intervals by deterministic source-record identifier when available; never rely on row position.
    if "event_uid" in d.columns and "event_uid" in intervals.columns:
        ints=intervals[["event_uid","lower","upper","inside_interval","interval_width"]].copy()
        d=d.merge(ints,on="event_uid",how="left",validate="1:1")
    else:
        ints=intervals[["site_key","event_start","lower","upper","inside_interval","interval_width"]].copy();ints.event_start=pd.to_datetime(ints.event_start,utc=True)
        d.event_start=pd.to_datetime(d.event_start,utc=True);d=d.merge(ints,on=["site_key","event_start"],how="left",validate="1:1")
    has_interval=d["inside_interval"].notna() & d["lower"].notna() & d["upper"].notna()
    d["atypical_rainfall_duration_relationship"]=has_interval & (~d["inside_interval"].astype("boolean").fillna(False))
    d["failure_type"]="within_interval"
    d.loc[~has_interval,"failure_type"]="interval_unavailable"
    d.loc[has_interval & (d.duration_minutes<d.lower),"failure_type"]="shorter_than_calibrated_interval"
    d.loc[has_interval & (d.duration_minutes>d.upper),"failure_type"]="longer_than_calibrated_interval"
    # Context categories are descriptive only.
    if "rain_mm_24h" in d:
        q90=d.rain_mm_24h.quantile(.9);d["heavy_rain_24h"]=d.rain_mm_24h.ge(q90)
    q90d=d.duration_minutes.quantile(.9);d["long_duration_event"]=d.duration_minutes.ge(q90d)
    keep=[c for c in ["site_key","operator","event_start","duration_minutes","point_prediction_minutes","lower","upper","interval_width","residual_minutes","absolute_error_minutes","rain_mm_24h","rain_peak_15m_mm","station_distance_km","heavy_rain_24h","long_duration_event","failure_type","atypical_rainfall_duration_relationship"] if c in d]
    failures=d[d.atypical_rainfall_duration_relationship].sort_values("absolute_error_minutes",ascending=False)[keep]
    failures.to_csv(root/"06_results"/"anomaly"/"statistically_atypical_rainfall_duration_relationships.csv",index=False)
    summary=d.groupby(["operator","failure_type"],dropna=False).agg(events=("site_key","size"),median_abs_error_min=("absolute_error_minutes","median"),median_interval_width=("interval_width","median")).reset_index();summary.to_csv(root/"06_results"/"anomaly"/"failure_taxonomy_summary.csv",index=False)
    return failures,summary
