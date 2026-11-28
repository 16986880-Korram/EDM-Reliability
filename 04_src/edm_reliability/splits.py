from __future__ import annotations
import pandas as pd
from .utils import project_root, project_config, save_table, sha256_file, read_json
from .manifest import freeze_file, write_lock


def _eligible(df:pd.DataFrame) -> pd.DataFrame:
    data=df.copy()
    if "qa_primary_include" in data: data=data[data.qa_primary_include.fillna(False).astype(bool)].copy()
    if "rainfall_primary_usable" in data: data=data[data.rainfall_primary_usable.fillna(False).astype(bool)].copy()
    if "event_uid" not in data: raise ValueError("event_uid is required before split freezing")
    if data.event_uid.isna().any() or data.event_uid.duplicated().any(): raise ValueError("event_uid must be non-null and unique before split freezing")
    return data


def freeze_experimental_splits(df:pd.DataFrame, force:bool=False) -> dict:
    root=project_root(); cfg=project_config(); devyr=int(cfg["project"]["development_year"]); testyr=int(cfg["project"]["locked_test_year"])
    data=_eligible(df); years=pd.to_numeric(data.event_year,errors="coerce")
    dev=data[years.eq(devyr)].sort_values(["event_start","event_uid"],kind="stable").copy(); test=data[years.eq(testyr)].sort_values(["event_start","event_uid"],kind="stable").copy()
    if len(dev)<10 or len(test)<5: raise ValueError(f"Insufficient eligible modelling data for {devyr}/{testyr}: {len(dev)}/{len(test)}")
    vf=float(cfg["splitting"]["validation_fraction"]); cf=float(cfg["splitting"]["calibration_fraction"])
    if not (0<vf<1 and 0<cf<1 and vf+cf<0.8): raise ValueError("validation/calibration fractions are invalid")
    n=len(dev); i1=max(1,int(n*(1-vf-cf))); i2=max(i1+1,int(n*(1-cf))); i2=min(i2,n-1)
    train=dev.iloc[:i1].copy(); valid=dev.iloc[i1:i2].copy(); calib=dev.iloc[i2:].copy()
    if min(map(len,[train,valid,calib]))<1: raise ValueError("Chronological 2024 split produced an empty partition")
    parts={"train":train,"validation":valid,"calibration":calib,"locked_temporal_test":test}
    ids={k:set(v.event_uid.astype(str)) for k,v in parts.items()}
    names=list(ids)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            if ids[a]&ids[b]: raise RuntimeError(f"event_uid leakage between {a} and {b}")
    paths={"train":root/"03_processed"/"splits"/f"train_{devyr}.csv","validation":root/"03_processed"/"splits"/f"validation_{devyr}.csv","calibration":root/"03_processed"/"splits"/f"calibration_{devyr}.csv","locked_temporal_test":root/"03_processed"/"splits"/f"LOCKED_test_{testyr}.csv"}
    lockpath=root/"08_manifests"/"experimental_splits.lock.json"
    if lockpath.exists() and not force:
        existing=read_json(lockpath)
        for e in existing["entries"]:
            p=root/e["relative_path"]
            if not p.exists() or sha256_file(p)!=e["sha256"]: raise RuntimeError("Existing split lock mismatch. Refusing overwrite; --force-lock requires documented justification.")
        return existing
    entries=[]
    for role,d in parts.items():
        p=paths[role]; save_table(d,p); entries.append(freeze_file(p,role,{"rows":len(d),"year":devyr if role!="locked_temporal_test" else testyr,"min_event_start":d.event_start.min(),"max_event_start":d.event_start.max(),"unique_events":d.event_uid.nunique()}))
    write_lock("experimental_splits",entries,{"method":f"chronological {devyr} train/validation/calibration; untouched {testyr} final temporal test","validation_fraction":vf,"calibration_fraction":cf})
    return read_json(lockpath)


def verify_locked_test() -> bool:
    root=project_root(); lp=root/"08_manifests"/"experimental_splits.lock.json"
    if not lp.exists(): raise FileNotFoundError("Experimental split lock missing; run features-freeze first")
    lock=read_json(lp); entries=lock.get("entries",[]); matches=[x for x in entries if x.get("role")=="locked_temporal_test"]
    if len(matches)!=1: raise RuntimeError("Experimental split lock must contain exactly one locked_temporal_test entry")
    e=matches[0]; p=root/e["relative_path"]
    if not p.exists() or sha256_file(p)!=e["sha256"]: raise RuntimeError("LOCKED 2025 test file hash mismatch")
    return True
