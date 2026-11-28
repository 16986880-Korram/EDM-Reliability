import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'04_src'))
from edm_reliability.rainfall import engineer_rainfall_features


def _naive(events, readings, windows=(1,3,6,12,24,48), maxdry=168, thresh=0.1):
    out=[]
    r=readings.copy(); r['date_time']=pd.to_datetime(r['date_time'],utc=True)
    for e in events.itertuples(index=False):
        g=r[r.station_reference.eq(e.station_reference)].sort_values('date_time')
        t=pd.Timestamp(e.event_start)
        d={}
        for h in windows:
            x=g.loc[(g.date_time>t-pd.Timedelta(hours=h))&(g.date_time<=t),'rain_mm']
            d[f'rain_mm_{h}h']=float(x.sum(min_count=1)) if len(x) else np.nan
            d[f'rain_coverage_{h}h']=min(1.0,float(x.notna().sum()/max(1,h*4)))
        x=g.loc[(g.date_time>t-pd.Timedelta(hours=max(windows)))&(g.date_time<=t),'rain_mm']
        d['rain_peak_15m_mm']=float(x.max()) if x.notna().any() else np.nan
        a=g.loc[(g.date_time>t-pd.Timedelta(hours=3))&(g.date_time<=t),'rain_mm'].sum(min_count=1)
        b=g.loc[(g.date_time>t-pd.Timedelta(hours=6))&(g.date_time<=t-pd.Timedelta(hours=3)),'rain_mm'].sum(min_count=1)
        d['rain_recent_trend']=float(a-b) if pd.notna(a) and pd.notna(b) else np.nan
        dry=g.loc[(g.date_time>t-pd.Timedelta(hours=maxdry))&(g.date_time<=t),'rain_mm']
        wet=dry[dry>=thresh]
        d['antecedent_dry_hours']=float((t-g.loc[wet.index,'date_time'].max()).total_seconds()/3600) if len(wet) else float(maxdry)
        out.append(d)
    return pd.DataFrame(out)


def test_vectorized_rainfall_matches_naive_contract():
    times=pd.date_range('2024-01-01 00:00', periods=40, freq='15min', tz='UTC')
    r=pd.DataFrame({
        'station_reference':['R1']*len(times),
        'date_time':times,
        'rain_mm':[0,0,.2,0,1,0,np.nan,.5,0,0,0,2,0,0,0,0,1,0,0,0,0,0,.3,0,0,0,0,0,0,0,0,.4,0,0,0,0,0,0,0,0]
    })
    et=pd.to_datetime(['2024-01-01 03:07','2024-01-01 06:00','2024-01-01 09:45'],utc=True)
    e=pd.DataFrame({
        'site_key':['S']*3,'operator':['O']*3,'event_start':et,
        'event_stop':et+pd.Timedelta(minutes=10),'duration_minutes':[10.,10.,10.],
        'station_reference':['R1']*3,'station_distance_km':[1.]*3
    })
    got=engineer_rainfall_features(e,r,save=False).reset_index(drop=True)
    exp=_naive(e,r)
    cols=[c for c in exp.columns]
    for c in cols:
        np.testing.assert_allclose(got[c].to_numpy(float),exp[c].to_numpy(float),equal_nan=True,rtol=0,atol=1e-12)
