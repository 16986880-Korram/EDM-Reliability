from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from edm_reliability.metrics import regression_metrics
from edm_reliability.qa import audit_events
from edm_reliability.rainfall import parse_station_metadata
from edm_reliability.utils import ensure_project_layout


def test_regression_metrics_empty_is_safe():
    m=regression_metrics([np.nan],[np.nan]); assert m["n"]==0 and np.isnan(m["mae"])


def test_qa_keeps_first_exact_duplicate(tmp_path,monkeypatch):
    root=tmp_path/"p"; ensure_project_layout(root); monkeypatch.setenv("EDM_RELIABILITY_ROOT",str(root))
    (root/"05_config").mkdir(exist_ok=True)
    (root/"05_config/project.yml").write_text('quality:\n  min_duration_minutes: 0.25\n  flag_long_duration_hours: 168\n')
    t=pd.Timestamp("2024-01-01T00:00:00Z")
    d=pd.DataFrame({"operator":["A","A"],"native_site_id":["1","1"],"site_key":["A|ID|1","A|ID|1"],"event_start":[t,t],"event_stop":[t+pd.Timedelta(minutes=10)]*2,"duration_minutes":[10,10],"source_year":[2024,2024],"event_year":[2024,2024]})
    out,_=audit_events(d); assert out.qa_primary_include.sum()==1; assert out.qa_exact_duplicate.sum()==2; assert out.qa_exact_duplicate_excess.sum()==1


def test_station_metadata_prefers_qualified_15min(tmp_path,monkeypatch):
    root=tmp_path/"p"; ensure_project_layout(root); monkeypatch.setenv("EDM_RELIABILITY_ROOT",str(root))
    p=root/"01_raw/hydrology/rainfall_stations.json"
    p.write_text(json.dumps({"items":[{"stationReference":"S1","lat":52.0,"long":-1.0,"measures":[
      {"@id":"m-hour","parameter":"rainfall","period":3600,"observationType":"Qualified"},
      {"@id":"m-raw","parameter":"rainfall","period":900,"observationType":"Measured"},
      {"@id":"m-qualified","parameter":"rainfall","period":900,"observationType":"Qualified"}]}]}))
    d=parse_station_metadata(p); assert d.iloc[0].measure_uri=="m-qualified"
