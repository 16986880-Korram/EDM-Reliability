import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'04_src'))
from edm_reliability.rainfall import engineer_rainfall_features
from edm_reliability.utils import utc_parse


def test_rainfall_windows_are_correct_with_microsecond_datetime_resolution():
    t=pd.Timestamp('2024-01-01 12:00:00',tz='UTC')
    ev_times=pd.to_datetime([t],utc=True).array
    rd_times=pd.to_datetime([
        '2024-01-01 11:00','2024-01-01 11:15','2024-01-01 11:45',
        '2024-01-01 12:00','2024-01-01 12:15'
    ],utc=True).array
    if hasattr(ev_times,'as_unit'):
        ev_times=ev_times.as_unit('us')
        rd_times=rd_times.as_unit('us')
    e=pd.DataFrame({
        'site_key':['S'],'operator':['O'],'event_start':pd.Series(ev_times),
        'event_stop':[t+pd.Timedelta(minutes=10)],'duration_minutes':[10.0],
        'station_reference':['R1'],'station_distance_km':[1.0],
    })
    r=pd.DataFrame({
        'station_reference':['R1']*5,'date_time':pd.Series(rd_times),
        'rain_mm':[1,1,1,1,1000],
    })
    out=engineer_rainfall_features(e,r,save=False)
    assert out.loc[0,'rain_mm_1h']==3
    assert out.loc[0,'rain_peak_15m_mm']==1


def test_utc_parse_rejects_short_asset_identifiers():
    x=utc_parse(pd.Series(['M1','M1','M2','A123','01/02/2025 10:00']))
    assert x.iloc[:4].isna().all()
    assert x.iloc[4].year==2025
