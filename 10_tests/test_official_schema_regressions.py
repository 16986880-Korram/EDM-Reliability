import sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'04_src'))
from edm_reliability.parsing import _find_col, _read_detailed_candidate


def test_anglian_official_misspelled_unique_id_is_recognised():
    cols=['New UnqiueID','SiteName','Start','Stop']
    got=_find_col(cols,[r'^unique_id$',r'unique.*id',r'unqiue.*id',r'^site_id$',r'site.*id'],required=True)
    assert got=='New UnqiueID'


def test_wessex_discharge_end_column_is_recognised():
    cols=['Unique ID','Site Name','Discharge Start (GMT)','Discharge End (GMT)']
    got=_find_col(cols,[r'discharge.*stop',r'discharge.*end',r'event.*end',r'^end'],required=True)
    assert got=='Discharge End (GMT)'


def test_csv_python_engine_path_handles_ragged_rows(tmp_path):
    p=tmp_path/'Northumbrian 2025 Detailed EDM Data.csv'
    p.write_text(
        'Unique ID,Site Name,Event Start,Event End\n'
        'A1,Site A,01/01/2025 00:00,01/01/2025 00:30\n'
        'ragged,line,with,too,many,fields\n'
        'A2,Site B,01/01/2025 01:00,01/01/2025 01:15\n',
        encoding='utf-8'
    )
    sh,df,h=_read_detailed_candidate(p)
    assert h==0
    assert 'Event Start' in df.columns and 'Event End' in df.columns
    assert len(df)>=2


def test_excel_header_can_be_detected_after_long_preamble(tmp_path):
    p=tmp_path/'Welsh Water 2025 Detailed EDM Data.xlsx'
    preamble=pd.DataFrame([['metadata',None,None,None] for _ in range(75)])
    data=pd.DataFrame([
        ['Unique ID','Site Name','Event Start Date Time','Event End Date Time'],
        ['W1','Welsh Site','01/01/2025 00:00','01/01/2025 00:20'],
    ])
    combined=pd.concat([preamble,data],ignore_index=True)
    with pd.ExcelWriter(p,engine='openpyxl') as w:
        combined.to_excel(w,index=False,header=False,sheet_name='EDM Data')
    sh,df,h=_read_detailed_candidate(p)
    assert h==75
    assert sh=='EDM Data'
    assert 'Event Start Date Time' in df.columns
    assert 'Event End Date Time' in df.columns


def test_thames_2024_xlsx_content_with_csv_extension_is_detected(tmp_path):
    # Real EA quirk: Thames 2024 is named .csv but is an OOXML workbook.
    p=tmp_path/'Thames 2024 Detailed EDM Data.csv'
    xlsx=tmp_path/'source.xlsx'
    df=pd.DataFrame({
        'Unique ID':['T1','T2'],
        'Site Name':['A','B'],
        'Discharge Strat (GMT)':['2024-01-01T00:00:00Z','2024-01-02T01:00:00Z'],
        'Discharge Stop (GMT)':['2024-01-01T00:30:00Z','2024-01-02T01:45:00Z'],
    })
    with pd.ExcelWriter(xlsx,engine='openpyxl') as w:
        df.to_excel(w,index=False,sheet_name='Reg 61 (EDM 2024)')
    p.write_bytes(xlsx.read_bytes())
    sh,got,h=_read_detailed_candidate(p)
    assert sh=='Reg 61 (EDM 2024)'
    assert h==0
    assert 'Discharge Strat (GMT)' in got.columns
    assert len(got)==2


def test_yorkshire_multiline_quoted_header_does_not_drop_first_event(tmp_path):
    p=tmp_path/'Yorkshire 2024 Detailed EDM Data.csv'
    p.write_text(
        'Unique ID,"Site Name\n(WaSC operational)\n[optional]",Discharge Start (GMT),Discharge Stop (GMT)\n'
        'YWS00225,PATELEY BRIDGE STW,2024-03-05T21:30:00.000Z,2024-03-05T21:45:00.000Z\n'
        'YWS00147,DOWLEY GAP (BINGLEY) WWTW,2024-12-07T02:28:00.000Z,2024-12-07T02:40:00.000Z\n',
        encoding='utf-8'
    )
    sh,got,h=_read_detailed_candidate(p)
    assert h==0
    assert len(got)==2
    assert got.iloc[0]['Unique ID']=='YWS00225'
    assert 'Site Name\n(WaSC operational)\n[optional]' in got.columns
