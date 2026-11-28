from __future__ import annotations
import json, sys, zipfile
from pathlib import Path
import pandas as pd
from .utils import project_root, ensure_project_layout, sha256_file, read_json, write_json
from .manifest import registry


def _zip_check(path:Path):
    if not path.exists(): return False,"missing",0
    try:
        with zipfile.ZipFile(path) as z:
            bad=z.testzip(); names=[n for n in z.namelist() if not n.endswith('/')]
            if bad: return False,f"corrupt member: {bad}",len(names)
            if not names: return False,"empty zip",0
            return True,"ok",len(names)
    except Exception as e: return False,f"{type(e).__name__}: {e}",0


def run_doctor(require_data:bool=False) -> pd.DataFrame:
    root=ensure_project_layout(); rows=[]
    def add(check,status,detail="",path=""):
        rows.append({"check":check,"status":status,"detail":str(detail),"path":str(path)})
    add("python_version","ok" if sys.version_info >= (3,10) else "fail",sys.version.split()[0])
    for rel in ["05_config/project.yml","05_config/models.yml","08_manifests/source_registry.csv","08_manifests/expected_detailed_operator_files.csv"]:
        p=root/rel; add(f"project_file:{rel}","ok" if p.exists() else "fail",p.stat().st_size if p.exists() else "missing",rel)
    reg=registry(); required=reg[(reg.acquisition_mode=="direct") & (reg.required_for_core.astype(str).str.lower().eq("true"))]
    for _,r in required.iterrows():
        folder="edm_detailed" if r.source_family=="edm_detailed" else "edm_annual"; p=root/"01_raw"/folder/r.resource_name
        ok,msg,n=_zip_check(p); add(f"raw:{r.source_id}","ok" if ok else ("fail" if require_data else "missing"),f"{msg}; members={n}",p.relative_to(root) if p.exists() else p)
    # When detailed archives exist, verify expected 10 physical members per year and identity inventory.
    expected=pd.read_csv(root/"08_manifests"/"expected_detailed_operator_files.csv")
    for yr in [2024,2025]:
        p=root/"01_raw"/"edm_detailed"/f"{yr} Detailed EDM Start-Stop Data.zip"
        if p.exists():
            ok,msg,n=_zip_check(p); add(f"detailed_member_count_{yr}","ok" if ok and n>=10 else "fail",f"members={n}; expected at least 10")
    # Locks, when present, must still match their files.
    for lockname in ["experimental_splits.lock.json","frozen_model_artifacts.lock.json"]:
        lp=root/"08_manifests"/lockname
        if not lp.exists(): add(f"lock:{lockname}","not_created_yet","normal before that phase"); continue
        try:
            lock=read_json(lp); bad=[]
            for e in lock.get("entries",[]):
                p=root/e["relative_path"]
                if not p.exists() or sha256_file(p)!=e.get("sha256"): bad.append(e.get("relative_path"))
            add(f"lock:{lockname}","ok" if not bad else "fail","hashes valid" if not bad else f"mismatch: {bad}")
        except Exception as e: add(f"lock:{lockname}","fail",f"{type(e).__name__}: {e}")
    out=pd.DataFrame(rows); out.to_csv(root/"09_logs"/"preflight_doctor.csv",index=False)
    write_json({"root":str(root),"checks":rows},root/"09_logs"/"preflight_doctor.json")
    return out


def assert_preflight_for_run():
    out=run_doctor(require_data=True); bad=out[out.status.eq("fail")]
    if len(bad): raise RuntimeError("Preflight failed before scientific execution:\n"+bad[["check","detail"]].to_string(index=False)+"\nSee 09_logs/preflight_doctor.csv")
    return out
