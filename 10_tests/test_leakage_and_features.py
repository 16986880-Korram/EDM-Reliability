import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"04_src"))
from edm_reliability.features import add_strictly_lagged_event_history
from edm_reliability.rainfall import engineer_rainfall_features
from edm_reliability.gridref import os_grid_ref_to_en
from edm_reliability.parsing import infer_operator
from edm_reliability.acquire import _merge_required_intervals


def test_lagged_history_excludes_current_target():
    d=pd.DataFrame({
        "site_key":["A","A","A"],
        "event_start":pd.to_datetime(["2024-01-01","2024-01-02","2024-01-03"],utc=True),
        "event_stop":pd.to_datetime(["2024-01-01 00:10","2024-01-02 00:20","2024-01-03 01:40"],utc=True),
        "duration_minutes":[10.0,20.0,100.0]
    })
    o=add_strictly_lagged_event_history(d).reset_index(drop=True)
    assert np.isnan(o.iloc[0].lag1_duration_minutes)
    assert o.iloc[1].lag1_duration_minutes==10
    assert o.iloc[2].lag1_duration_minutes==20
    assert o.iloc[2].site_prior_median_duration==15
    d2=d.copy();d2.loc[2,"duration_minutes"]=9999
    o2=add_strictly_lagged_event_history(d2).reset_index(drop=True)
    assert o2.iloc[2].site_prior_median_duration==o.iloc[2].site_prior_median_duration


def test_overlapping_event_duration_is_not_available_before_it_stops():
    d=pd.DataFrame({
        "site_key":["A","A","A"],
        "event_start":pd.to_datetime(["2024-01-01 00:00","2024-01-01 01:00","2024-01-01 03:00"],utc=True),
        "event_stop":pd.to_datetime(["2024-01-01 02:00","2024-01-01 01:30","2024-01-01 03:10"],utc=True),
        "duration_minutes":[120.0,30.0,10.0]
    })
    o=add_strictly_lagged_event_history(d).reset_index(drop=True)
    # At 01:00, the 00:00 event is still running; its final 120-minute target must be inaccessible.
    assert np.isnan(o.iloc[1].lag1_duration_minutes)
    assert o.iloc[1].site_event_count_before==0
    # By 03:00 both earlier events are complete; the latest-started completed event is the 30-min event.
    assert o.iloc[2].lag1_duration_minutes==30
    assert o.iloc[2].site_event_count_before==2
    assert o.iloc[2].site_prior_median_duration==75


def test_rainfall_features_do_not_use_post_start_readings():
    event_time=pd.Timestamp("2024-01-01 12:00:00",tz="UTC")
    e=pd.DataFrame({"site_key":["S"],"operator":["O"],"event_start":[event_time],"event_stop":[event_time+pd.Timedelta(minutes=10)],"duration_minutes":[10.0],"station_reference":["R1"],"station_distance_km":[1.0]})
    r=pd.DataFrame({
      "station_reference":["R1"]*5,
      "date_time":pd.to_datetime(["2024-01-01 11:00","2024-01-01 11:15","2024-01-01 11:45","2024-01-01 12:00","2024-01-01 12:15"],utc=True),
      "rain_mm":[1,1,1,1,1000]})
    out=engineer_rainfall_features(e,r,save=False)
    assert out.loc[0,"rain_mm_1h"]==3
    assert out.loc[0,"rain_peak_15m_mm"]==1
    assert not (ROOT/"02_interim"/"events_with_rainfall_features.csv").exists()


def test_required_hydrology_interval_does_not_extend_past_event_date():
    intervals=_merge_required_intervals([pd.Timestamp("2025-02-10 12:34",tz="UTC")],7)
    assert intervals[0][1].date().isoformat()=="2025-02-10"


def test_os_grid_reference_conversion():
    e,n=os_grid_ref_to_en("SK679153")
    assert 467000 < e < 469000
    assert 314000 < n < 317000


def test_operator_inference():
    assert infer_operator("United Utilities 2025 Detailed EDM Data.csv")=="United Utilities"
    assert infer_operator("Thames Water EDM.xlsx")=="Thames Water"


def test_operator_inference_from_parent_path_context():
    from edm_reliability.parsing import infer_operator, infer_year
    context = "02_interim/edm_detailed_extracted/2025 Detailed EDM Start-Stop Data/United Utilities/data.csv"
    assert infer_operator(context) == "United Utilities"
    assert infer_year(context) == 2025


def test_utc_parse_handles_iso_and_uk_dates_without_swapping():
    from edm_reliability.utils import utc_parse
    s = pd.Series(["2025-03-04T12:30:00+00:00", "04/03/2025 12:30:00"])
    out = utc_parse(s)
    assert out.iloc[0].month == 3 and out.iloc[0].day == 4
    assert out.iloc[1].month == 3 and out.iloc[1].day == 4
