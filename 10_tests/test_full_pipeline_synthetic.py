from __future__ import annotations
import io, os, shutil, zipfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest, yaml
from openpyxl import Workbook

pytestmark=pytest.mark.integration
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"04_src"))

OPERATORS=[
"Anglian Water","Northumbrian Water","Severn Trent Water","South West Water","Southern Water",
"Thames Water","United Utilities","Dwr Cymru Welsh Water","Wessex Water","Yorkshire Water"]

def slug(op):
    return ''.join(c for c in op if c.isalnum())[:8].upper()

def xlsx_bytes(rows, header, preamble=0, multi=False):
    wb=Workbook(); ws=wb.active; ws.title="Data"
    for i in range(preamble): ws.append([f"metadata line {i}"])
    if multi:
        ws.append(["","","Discharge","Discharge"])
        ws.append([header[0],header[1],"Start","End"])
    else: ws.append(header)
    for r in rows: ws.append(r)
    b=io.BytesIO(); wb.save(b); return b.getvalue()

def make_project(tmp:Path, source_root:Path, monkeypatch):
    for rel in ["05_config","08_manifests"]: shutil.copytree(source_root/rel,tmp/rel)
    for rel in ["00_project_definition","11_artifact"]:
        if (source_root/rel).exists(): shutil.copytree(source_root/rel,tmp/rel)
    monkeypatch.setenv("EDM_RELIABILITY_ROOT",str(tmp))
    from edm_reliability.utils import ensure_project_layout
    ensure_project_layout(tmp)
    # Fast but still representative integration settings.
    pc=yaml.safe_load((tmp/"05_config/project.yml").read_text())
    pc["modelling"].update({"bootstrap_replicates":20,"group_cv_splits":2,"max_tuning_candidates_per_model":1,"max_cross_operator_candidates_per_model":1,"cqr_max_iter":30,"n_jobs":1})
    (tmp/"05_config/project.yml").write_text(yaml.safe_dump(pc,sort_keys=False))
    mc={"models":{
        "ridge":{"alpha":[1.0]},
        "random_forest":{"n_estimators":[25],"max_depth":[8],"min_samples_leaf":[2],"max_features":[0.8]},
        "hist_gradient_boosting":{"learning_rate":[0.07],"max_iter":[30],"max_leaf_nodes":[15],"l2_regularization":[1.0]},
        "xgboost":{"enabled":False},"lightgbm":{"enabled":False}}}
    (tmp/"05_config/models.yml").write_text(yaml.safe_dump(mc,sort_keys=False))

    expected=pd.read_csv(tmp/"08_manifests/expected_detailed_operator_files.csv")
    bases={op:(51.2+i*.35,-2.5+i*.28) for i,op in enumerate(OPERATORS)}
    # Two official-like detailed archives, 10 operator files each.
    for year in [2024,2025]:
        zp=tmp/"01_raw/edm_detailed"/f"{year} Detailed EDM Start-Stop Data.zip"
        with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED) as z:
            for op in OPERATORS:
                fname=expected[(expected.year==year)&(expected.operator==op)].iloc[0].expected_filename
                # Match the actual publisher archive quirks observed in the real 2024/2025 ZIPs.
                if op=="South West Water" and year==2024:
                    fname="South West 2024 Detailed EDM Data (1).xlsx"
                if op=="Yorkshire Water" and year==2025:
                    fname="Yorkshire 2025 Detailed EDM Data (1).xlsx"
                rows=[]
                for j in range(20):
                    sid=f"{slug(op)}-{j%2+1}"; start=pd.Timestamp(year=year,month=1,day=3+j,hour=(j%4)*3,tz="UTC"); dur=20+(j*7)%140+(OPERATORS.index(op)*3)
                    stop=start+pd.Timedelta(minutes=dur); rows.append([sid,f"{op} Site {j%2+1}",start.strftime("%d/%m/%Y %H:%M"),stop.strftime("%d/%m/%Y %H:%M")])
                if op=="Anglian Water" and year==2024:
                    data=xlsx_bytes(rows,["New UnqiueID","SiteName","Start","Stop"]); z.writestr(fname,data)
                elif op=="Dwr Cymru Welsh Water" and year==2024:
                    wrows=[]
                    for sid,name,st,sp in rows:
                        sdt=pd.to_datetime(st,dayfirst=True); edt=pd.to_datetime(sp,dayfirst=True)
                        wrows.append([sid,name,sdt.strftime("%d/%m/%Y"),sdt.strftime("%H:%M"),edt.strftime("%d/%m/%Y"),edt.strftime("%H:%M")])
                    data=xlsx_bytes(wrows,["Asset Ref","Site Label","Spill Start Date","Spill Start Time","Spill End Date","Spill End Time"],preamble=75,multi=False); z.writestr(fname,data)
                elif op=="Dwr Cymru Welsh Water" and year==2025:
                    wrows=[[sid,st,sp] for sid,name,st,sp in rows]
                    data=xlsx_bytes(wrows,["Asset Code","Alpha","Omega"],preamble=12,multi=False); z.writestr(fname,data)
                elif op=="Wessex Water" and year==2025:
                    data=xlsx_bytes(rows,["Unique ID","Site Name","Discharge Start (GMT)","Discharge End (GMT)"]); z.writestr(fname,data)
                elif op=="Thames Water" and year==2024:
                    buf=io.StringIO(); buf.write("Report title\nmetadata,a,b\nother metadata\n"); pd.DataFrame(rows,columns=["Unique ID","Site Name","Start","Stop"]).to_csv(buf,index=False); z.writestr(fname,buf.getvalue())
                elif Path(fname).suffix.lower()==".xlsx":
                    z.writestr(fname,xlsx_bytes(rows,["Unique ID","Site Name","Start","Stop"]))
                else:
                    z.writestr(fname,pd.DataFrame(rows,columns=["Unique ID","Site Name","Start","Stop"]).to_csv(index=False))
    # Six annual archives; each has all operators with static coordinates and laggable outcomes.
    for year in range(2020,2026):
        zp=tmp/"01_raw/edm_annual"/f"EDM_{year}_Storm_Overflow_Annual_Return.zip"
        with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED) as z:
            for op in OPERATORS:
                lat,lon=bases[op]; rows=[]
                for k in [1,2]: rows.append({"Unique ID":f"{slug(op)}-{k}","Site Name":f"{op} Site {k}","Latitude":lat+k*.002,"Longitude":lon+k*.002,"Spill Count":10+k+year%4,"Total Duration Hours":30+k*2+year%5,"Operability Percent":98.5})
                z.writestr(f"{op} {year} Annual.csv",pd.DataFrame(rows).to_csv(index=False))
    # Hydrology station metadata with qualified 15-minute rainfall measures.
    items=[]
    for i,op in enumerate(OPERATORS):
        lat,lon=bases[op]; ref=f"STN{i:02d}"; uri=f"https://environment.data.gov.uk/hydrology/id/measures/{ref}-rainfall-15min-qualified"
        items.append({"@id":f"https://environment.data.gov.uk/hydrology/id/stations/{ref}","stationReference":ref,"lat":lat+.002,"long":lon+.002,"measures":[{"@id":uri,"parameter":"rainfall","period":900,"observationType":"Qualified","unitName":"mm"}]})
    import json
    (tmp/"01_raw/hydrology/rainfall_stations.json").write_text(json.dumps({"items":items}))
    # Historical readings, continuous enough for complete 48h antecedent windows.
    rr=[]
    for year in [2024,2025]:
        times=pd.date_range(f"{year}-01-01",f"{year}-01-24 23:45",freq="15min",tz="UTC")
        for i,op in enumerate(OPERATORS):
            ref=f"STN{i:02d}"; uri=f"https://environment.data.gov.uk/hydrology/id/measures/{ref}-rainfall-15min-qualified"
            vals=np.maximum(0,0.05+0.04*np.sin(np.arange(len(times))/17+i)+0.02*((np.arange(len(times))+i)%29==0))
            rr.extend({"measure_uri":uri,"station_reference":ref,"date_time":t.isoformat(),"rain_mm":float(v)} for t,v in zip(times,vals))
    pd.DataFrame(rr).to_csv(tmp/"01_raw/hydrology/rainfall_readings_historical.csv",index=False)
    return tmp


def test_complete_synthetic_pipeline(tmp_path,monkeypatch):
    source_root=Path(__file__).resolve().parents[1]
    root=make_project(tmp_path/"proj",source_root,monkeypatch)
    from edm_reliability import pipeline
    from edm_reliability.acquisition_status import write_status
    ev,annual=pipeline.phase_canonicalise()
    assert len(ev)==400 and ev.operator.nunique()==10
    assert set(ev.source_year.astype(int))=={2024,2025}
    assert set(annual.annual_year.astype(int))==set(range(2020,2026))
    rain=pipeline.phase_rainfall(False); assert rain.rainfall_primary_usable.mean()>=.95
    d=pipeline.phase_features_and_freeze(False); assert len(d)==400
    pipeline.phase_eda(); pipeline.phase_models(); pipeline.phase_temporal(); pipeline.phase_cross_operator(); pipeline.phase_uncertainty(); pipeline.phase_explain(); pipeline.phase_ablation(); pipeline.phase_anomaly(); pipeline.phase_robustness(); pipeline.phase_report()
    st=write_status(); assert st["scientific_results_complete"] is True
    assert (root/"06_results/temporal/temporal_2025_metrics.csv").exists()
    assert (root/"06_results/cross_operator/leave_one_operator_out_metrics.csv").exists()
    assert (root/"06_results/uncertainty/cqr_2025_metrics.csv").exists()
