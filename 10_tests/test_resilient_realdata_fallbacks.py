import sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'04_src'))
from edm_reliability.parsing import (
    _resolve_event_timestamps,
    _fallback_site_columns,
    _detect_detailed_header_by_values,
    _read_detailed_candidate,
)


def test_split_start_end_date_time_columns_are_combined():
    df=pd.DataFrame({
        'Asset Ref':['A1','A1','A2'],
        'Spill Start Date':['01/01/2025','02/01/2025','03/01/2025'],
        'Spill Start Time':['00:15','01:30','02:45'],
        'Spill End Date':['01/01/2025','02/01/2025','03/01/2025'],
        'Spill End Time':['00:45','02:00','03:15'],
    })
    st,en,sl,el,mode=_resolve_event_timestamps(df,2025)
    assert mode=='named'
    assert st.notna().all() and en.notna().all()
    assert ((en-st).dt.total_seconds()/60).tolist()==[30,30,30]


def test_value_inference_handles_nonstandard_timestamp_headers():
    df=pd.DataFrame({
        'Asset':['S1','S1','S2','S2'],
        'Alpha':['01/02/2025 10:00','02/02/2025 11:00','03/02/2025 12:00','04/02/2025 13:00'],
        'Omega':['01/02/2025 10:20','02/02/2025 11:45','03/02/2025 12:15','04/02/2025 13:30'],
    })
    st,en,sl,el,mode=_resolve_event_timestamps(df,2025)
    assert mode=='value_inferred'
    assert sl=='Alpha' and el=='Omega'
    assert (en>=st).all()


def test_fallback_site_identifier_uses_repeated_asset_like_column():
    df=pd.DataFrame({
        'Monitor Reference':['M1','M1','M2','M2'],
        'Alpha':['01/02/2025 10:00','02/02/2025 11:00','03/02/2025 12:00','04/02/2025 13:00'],
        'Omega':['01/02/2025 10:20','02/02/2025 11:45','03/02/2025 12:15','04/02/2025 13:30'],
    })
    st,en,*_=_resolve_event_timestamps(df,2025)
    idc,namec,note=_fallback_site_columns(df,st,en)
    assert idc=='Monitor Reference'


def test_value_based_header_detection_recovers_unusual_excel_layout(tmp_path):
    p=tmp_path/'Welsh Water 2025 Detailed EDM Data.xlsx'
    rows=[]
    for _ in range(12):
        rows.append(['metadata',None,None])
    rows.append(['Asset Code','Alpha','Omega'])
    rows += [
        ['W1','01/01/2025 00:00','01/01/2025 00:20'],
        ['W1','02/01/2025 01:00','02/01/2025 01:25'],
        ['W2','03/01/2025 02:00','03/01/2025 02:30'],
        ['W2','04/01/2025 03:00','04/01/2025 03:40'],
    ]
    raw=pd.DataFrame(rows)
    with pd.ExcelWriter(p,engine='openpyxl') as w:
        raw.to_excel(w,index=False,header=False,sheet_name='EA')
    sh,df,h=_read_detailed_candidate(p)
    assert sh=='EA'
    assert h==12
    st,en,sl,el,mode=_resolve_event_timestamps(df,2025)
    assert mode=='value_inferred'
    assert st.notna().all() and en.notna().all()
