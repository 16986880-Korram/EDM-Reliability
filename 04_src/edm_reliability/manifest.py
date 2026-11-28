from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from .utils import project_root, sha256_file, write_json


def registry() -> pd.DataFrame:
    return pd.read_csv(project_root()/"08_manifests"/"source_registry.csv", dtype=str).fillna("")


def raw_manifest() -> pd.DataFrame:
    root = project_root()
    rows=[]
    for family_dir in [root/"01_raw"/"edm_detailed", root/"01_raw"/"edm_annual", root/"01_raw"/"hydrology", root/"01_raw"/"midas_fallback"]:
        for p in sorted(family_dir.rglob("*")):
            if p.is_file() and p.name != "README.md":
                rows.append({
                    "relative_path": str(p.relative_to(root)),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                    "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
                })
    out=pd.DataFrame(rows, columns=["relative_path","bytes","sha256","mtime_utc"])
    out.to_csv(root/"08_manifests"/"raw_file_manifest.csv", index=False)
    return out


def freeze_file(path: Path, role: str, extra: dict | None = None) -> dict:
    obj={
        "role": role,
        "relative_path": str(path.relative_to(project_root())),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra: obj.update(extra)
    return obj


def write_lock(name: str, entries: list[dict], metadata: dict | None=None) -> Path:
    obj={"lock_name":name,"entries":entries,"metadata":metadata or {}}
    path=project_root()/"08_manifests"/f"{name}.lock.json"
    write_json(obj,path)
    return path


def provenance_manifest() -> pd.DataFrame:
    """Combine registry metadata with local byte-level hashes into one auditable provenance table."""
    root=project_root(); reg=registry(); rows=[]
    acq_path=root/"09_logs"/"acquisition_log.csv"; acq=pd.read_csv(acq_path,dtype=str).fillna("") if acq_path.exists() else pd.DataFrame()
    for _,r in reg.iterrows():
        if r.source_family=="edm_detailed": local=root/"01_raw"/"edm_detailed"/r.resource_name
        elif r.source_family=="edm_annual": local=root/"01_raw"/"edm_annual"/r.resource_name
        elif r.source_id=="D03": local=root/"01_raw"/"hydrology"/"rainfall_stations.json"
        else: local=None
        rec={"source_id":r.source_id,"publisher":r.publisher,"dataset_title":r.dataset_title,"version":r.get("api_or_dataset_version",""),
             "resource_name":r.resource_name,"source_url":r.official_url,"metadata_revision":r.metadata_revision,"license":r.license,
             "local_path":"","bytes":"","sha256":"","status":"not_downloaded"}
        if local is not None and local.exists():
            rec.update(local_path=str(local.relative_to(root)),bytes=local.stat().st_size,sha256=sha256_file(local),status="downloaded_and_hashed")
        rows.append(rec)
    # Each Hydrology reading chunk has its own exact query URL and local hash.
    hlog=root/"09_logs"/"hydrology_readings_acquisition.csv"
    if hlog.exists():
        h=pd.read_csv(hlog,dtype=str).fillna("")
        for _,x in h.iterrows():
            lp=Path(x.get("path","")) if x.get("path","") else None
            if lp and lp.exists():
                try: rel=str(lp.relative_to(root))
                except Exception: rel=str(lp)
                sha=sha256_file(lp); size=lp.stat().st_size
            else: rel="";sha="";size=""
            rows.append({"source_id":"D03_READINGS","publisher":"Environment Agency","dataset_title":"Hydrology API qualified 15-minute rainfall",
                         "version":"Hydrology API v2.1.1","resource_name":lp.name if lp else "","source_url":x.get("url",""),"metadata_revision":"","license":"OGL 3",
                         "local_path":rel,"bytes":size,"sha256":sha,"status":x.get("status","unknown")})
    # Any authorised MIDAS files supplied by the researcher are hashed, but credentials are never recorded.
    mid=root/"01_raw"/"midas_fallback"
    for f in mid.glob("*"):
        if f.is_file() and f.name!="README.md":
            rows.append({"source_id":"D06_LOCAL","publisher":"Met Office","dataset_title":"MIDAS Open: UK hourly rainfall data v202607","version":"v202607",
                         "resource_name":f.name,"source_url":"https://catalogue.ceda.ac.uk/uuid/40577fca24d1483eb1fc9d6d6648e465","metadata_revision":"2026-07-23","license":"OGL",
                         "local_path":str(f.relative_to(root)),"bytes":f.stat().st_size,"sha256":sha256_file(f),"status":"authorised_local_copy_hashed"})
    out=pd.DataFrame(rows);out.to_csv(root/"08_manifests"/"provenance_manifest.csv",index=False);return out
