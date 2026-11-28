import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'04_src'))

from edm_reliability.rainfall import engineer_rainfall_features, engineer_rainfall_features_from_chunks
import edm_reliability.acquire as acquire


def _events(uri):
    et=pd.to_datetime(['2024-01-02 12:00','2024-01-02 13:00'],utc=True)
    return pd.DataFrame({
        'event_uid':['E1','E2'],'site_key':['S','S'],'operator':['O','O'],'source_year':[2024,2024],
        'event_start':et,'event_stop':et+pd.Timedelta(minutes=10),'duration_minutes':[10.,20.],
        'station_reference':['R1','R1'],'measure_uri':[uri,uri],'station_distance_km':[1.,1.]
    })


def test_streaming_hydrology_chunks_match_in_memory_features(tmp_path):
    mid='abc-rainfall-t-900-mm-qualified'
    uri=f'https://environment.data.gov.uk/hydrology/id/measures/{mid}'
    times=pd.date_range('2024-01-01 00:00',periods=160,freq='15min',tz='UTC')
    vals=np.where(np.arange(len(times))%13==0,0.4,0.0)
    full=pd.DataFrame({'measure_uri':uri,'date_time':times,'rain_mm':vals})
    d=pd.DataFrame({'dateTime':times.astype(str),'value':vals,'quality':['Good']*len(times)})
    d.iloc[:80].to_csv(tmp_path/f'{mid}__2024-01-01__2024-01-02.csv',index=False)
    d.iloc[80:].to_csv(tmp_path/f'{mid}__2024-01-03__2024-01-04.csv',index=False)
    ev=_events(uri)
    got=engineer_rainfall_features_from_chunks(ev,tmp_path,save=False).sort_values('event_uid').reset_index(drop=True)
    exp=engineer_rainfall_features(ev,full,save=False).sort_values('event_uid').reset_index(drop=True)
    cols=['rain_mm_1h','rain_mm_3h','rain_mm_6h','rain_mm_12h','rain_mm_24h','rain_mm_48h',
          'rain_peak_15m_mm','antecedent_dry_hours','rain_recent_trend','rain_coverage_48h']
    for c in cols:
        np.testing.assert_allclose(got[c].to_numpy(float),exp[c].to_numpy(float),equal_nan=True)


def test_streaming_missing_measure_is_retained_as_missing_not_zero(tmp_path):
    uri='https://environment.data.gov.uk/hydrology/id/measures/no-data-rainfall-t-900-mm-qualified'
    ev=_events(uri)
    out=engineer_rainfall_features_from_chunks(ev,tmp_path,save=False)
    assert len(out)==len(ev)
    assert out['rain_mm_24h'].isna().all()
    assert (out['rain_coverage_48h']==0).all()
    assert not out['rainfall_primary_usable'].any()


def test_resume_does_not_re_request_prior_unavailable_window(tmp_path,monkeypatch):
    (tmp_path/'09_logs').mkdir(parents=True)
    (tmp_path/'01_raw'/'hydrology'/'readings').mkdir(parents=True)
    mid='m-rainfall-t-900-mm-qualified'
    uri=f'https://environment.data.gov.uk/hydrology/id/measures/{mid}'
    ev=pd.DataFrame({'measure_uri':[uri],'event_start':[pd.Timestamp('2024-01-08 12:00',tz='UTC')]})
    pd.DataFrame([{'measure_id':mid,'range_start':'2024-01-01','range_end':'2024-01-08','status':'unavailable'}]).to_csv(tmp_path/'09_logs'/'hydrology_readings_acquisition.csv',index=False)
    monkeypatch.setattr(acquire,'project_root',lambda:tmp_path)
    monkeypatch.setattr(acquire,'raw_manifest',lambda:pd.DataFrame())
    def should_not_download(*a,**k):
        raise AssertionError('known unavailable window was re-requested')
    monkeypatch.setattr(acquire,'_download',should_not_download)
    log=acquire.acquire_hydrology_readings(ev,lookback_days=7)
    assert len(log)==1
    assert log.loc[0,'status']=='unavailable'
    assert log.loc[0,'transfer_status']=='prior_unavailable_cached'
