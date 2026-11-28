from __future__ import annotations
import csv, io, json, time, zipfile, re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
import pandas as pd
import requests
from .utils import project_root, sha256_file, write_json, ensure_project_layout
from .manifest import registry, raw_manifest, provenance_manifest

UA="EDM-Reliability/1.0 academic research; Coventry University"


def _session() -> requests.Session:
    s=requests.Session(); s.headers.update({"User-Agent":UA,"Accept":"*/*"}); return s


def _download(url: str, dest: Path, timeout=120, retries=4) -> dict:
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size>0:
        try:
            _validate_zip(dest)
            meta={"status":"exists_validated","path":str(dest),"bytes":dest.stat().st_size}
            # ZIP sources are small in number and are hashed immediately. Thousands of
            # resumed Hydrology CSV chunks are hashed later by the final provenance pass,
            # avoiding a duplicate multi-GB read during resume.
            if dest.suffix.lower()==".zip": meta["sha256"]=sha256_file(dest)
            return meta
        except Exception:
            # Never trust a stale/corrupt partial file merely because it has bytes.
            dest.unlink(missing_ok=True)
    part=dest.with_suffix(dest.suffix+".part")
    s=_session(); last=None
    for i in range(retries):
        try:
            with s.get(url,stream=True,timeout=timeout,allow_redirects=True) as r:
                r.raise_for_status()
                ctype=(r.headers.get("content-type") or "").lower()
                with open(part,"wb") as f:
                    for chunk in r.iter_content(1024*1024):
                        if chunk: f.write(chunk)
                if part.stat().st_size==0: raise IOError("zero-byte response")
                # A common failure mode is an HTML error page returned with 200.
                if "text/html" in ctype and dest.suffix.lower() in {".zip",".csv",".xlsx"}:
                    head=part.read_bytes()[:200].lower()
                    if b"<html" in head or b"<!doctype" in head:
                        raise IOError("publisher returned HTML instead of data")
                part.replace(dest)
                return {"status":"downloaded","path":str(dest),"bytes":dest.stat().st_size,"sha256":sha256_file(dest),
                        "final_url":r.url,"etag":r.headers.get("etag"),"last_modified":r.headers.get("last-modified")}
        except Exception as e:
            last=e
            if part.exists(): part.unlink()
            time.sleep(2**i)
    raise RuntimeError(f"Failed downloading {url}: {last}")


def _validate_zip(path: Path) -> None:
    if path.suffix.lower() != ".zip": return
    with zipfile.ZipFile(path) as z:
        bad=z.testzip()
        if bad: raise IOError(f"Corrupt ZIP member: {bad}")
        if not z.namelist(): raise IOError("Empty ZIP archive")


def _fallback_url(row: pd.Series) -> str | None:
    # Defra's open file-management endpoint is an alternate route to the same official bytes.
    url=row.official_url
    if "fileDataSetId=" not in url or "fileName=" not in url: return None
    from urllib.parse import urlparse,parse_qs
    q=parse_qs(urlparse(url).query)
    ds=q.get("fileDataSetId",[None])[0]; fn=q.get("fileName",[None])[0]
    if not ds or not fn: return None
    return f"https://environment.data.gov.uk/file-management-open/data-sets/{ds}/files/{quote(fn)}"



def _import_existing_official_file(filename: str, dest: Path) -> dict | None:
    """Reuse a previously downloaded official archive after ZIP validation.

    This is especially useful in Colab when a fresh project ZIP is uploaded into a runtime
    that already contains the verified EA archives from an earlier attempt.
    """
    root=project_root(); search_roots=[root.parent]
    if str(root).startswith("/content/") or str(root)=="/content": search_roots.append(Path("/content"))
    seen=set()
    for base in search_roots:
        if not base.exists(): continue
        try: candidates=base.rglob(filename)
        except Exception: continue
        for c in candidates:
            try:
                c=c.resolve();
                if c==dest.resolve() or c in seen: continue
                seen.add(c); _validate_zip(c)
                dest.parent.mkdir(parents=True,exist_ok=True); import shutil; shutil.copy2(c,dest); _validate_zip(dest)
                return {"status":"imported_existing_validated","path":str(dest),"bytes":dest.stat().st_size,"sha256":sha256_file(dest),"imported_from":str(c)}
            except Exception: continue
    # Also recognise the one-file bundle created by tools/official_data_downloader.
    for base in search_roots:
        bundle=base/"EA_EDM_Official_2020_2025_Bundle.zip"
        if not bundle.exists(): continue
        try:
            with zipfile.ZipFile(bundle) as z:
                if filename in z.namelist():
                    data=z.read(filename); dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(data); _validate_zip(dest)
                    return {"status":"imported_bundle_validated","path":str(dest),"bytes":dest.stat().st_size,"sha256":sha256_file(dest),"imported_from":str(bundle)}
        except Exception: continue
    return None

def acquire_core_sources() -> pd.DataFrame:
    root=ensure_project_layout(); reg=registry(); logs=[]
    for _,row in reg.iterrows():
        if row.acquisition_mode != "direct": continue
        family=row.source_family
        folder=root/"01_raw"/("edm_detailed" if family=="edm_detailed" else "edm_annual")
        dest=folder/row.resource_name
        started=datetime.now(timezone.utc).isoformat()
        attempts=[]
        try:
            imported=_import_existing_official_file(row.resource_name,dest) if not dest.exists() else None
            if imported is not None:
                meta=imported
            else:
                try:
                    attempts.append(row.official_url); meta=_download(row.official_url,dest)
                except Exception as first:
                    alt=_fallback_url(row)
                    if not alt: raise RuntimeError(f"primary download failed: {type(first).__name__}: {first}") from first
                    attempts.append(alt)
                    try:
                        meta=_download(alt,dest); meta["used_fallback_url"]=alt
                    except Exception as second:
                        raise RuntimeError(f"primary failed: {type(first).__name__}: {first}; fallback failed: {type(second).__name__}: {second}") from second
            _validate_zip(dest)
            status="ok"; error=""
        except Exception as e:
            meta={}; status="failed"; error=f"{type(e).__name__}: {e}"
        # Preserve the phase-level success contract in ``status``.  The low-level downloader
        # also returns a field named ``status`` (e.g. downloaded/exists_validated/imported...),
        # which must not overwrite the semantic success/failure status consumed by pipeline.py.
        meta=dict(meta)
        transfer_status=meta.pop("status", "")
        logs.append({"source_id":row.source_id,"resource_name":row.resource_name,"official_url":row.official_url,
                     "attempted_urls":" | ".join(attempts),"started_utc":started,
                     **meta,"transfer_status":transfer_status,"status":status,"error":error})
    out=pd.DataFrame(logs)
    out.to_csv(root/"09_logs"/"acquisition_log.csv",index=False)
    raw_manifest()
    return out


def _validate_station_metadata_json(path: Path) -> dict:
    """Validate that a downloaded Hydrology station payload is usable JSON."""
    with open(path,"r",encoding="utf-8") as f:
        obj=json.load(f)
    if not isinstance(obj,dict):
        raise ValueError("Hydrology station metadata response is not a JSON object")
    items=obj.get("items")
    if not isinstance(items,list) or not items:
        raise ValueError("Hydrology station metadata response contains no station items")
    return obj


def acquire_rainfall_station_metadata() -> Path:
    """Acquire EA Hydrology rainfall-station metadata using supported station-list views.

    The current Hydrology API station-list endpoint supports ``_view=default|minimal``;
    ``_view=full`` is not valid for this endpoint and returns HTTP 400.  We prefer the
    default view because it contains coordinates plus measure metadata (period and
    observation type) needed to select qualified 15-minute rainfall series.
    """
    root=project_root(); dest=root/"01_raw"/"hydrology"/"rainfall_stations.json"
    meta_path=root/"01_raw"/"_source_metadata"/"rainfall_stations_acquisition.json"

    # Reuse an existing payload only after validating the JSON contract.
    if dest.exists() and dest.stat().st_size>0:
        try:
            _validate_station_metadata_json(dest)
            write_json({"source_url":"existing_validated","api":"Environment Agency Hydrology API v2.x",
                        "status":"exists_validated","path":str(dest),"bytes":dest.stat().st_size,
                        "sha256":sha256_file(dest)},meta_path)
            return dest
        except Exception:
            dest.unlink(missing_ok=True)

    base="https://environment.data.gov.uk/hydrology/id/stations.json"
    urls=[
        f"{base}?observedProperty=rainfall&_view=default&_limit=10000",
        f"{base}?observedProperty=rainfall&_limit=10000",
        f"{base}?observedProperty=rainfall&_view=minimal&_limit=10000",
    ]
    attempts=[]
    last=None
    for url in urls:
        try:
            dest.unlink(missing_ok=True)
            result=_download(url,dest,timeout=120,retries=3)
            obj=_validate_station_metadata_json(dest)
            attempts.append({"url":url,"status":"ok","items":len(obj.get("items",[]))})
            write_json({"source_url":url,"attempts":attempts,"api":"Environment Agency Hydrology API v2.x",**result},meta_path)
            return dest
        except Exception as e:
            last=e
            attempts.append({"url":url,"status":"failed","error":f"{type(e).__name__}: {e}"})
            dest.unlink(missing_ok=True)

    write_json({"status":"failed","attempts":attempts,"api":"Environment Agency Hydrology API v2.x"},meta_path)
    raise RuntimeError(f"Failed acquiring Hydrology rainfall-station metadata from all supported endpoints: {last}")

def _merge_required_intervals(times, lookback_days=7):
    """Merge event-centred date intervals [event-lookback, event] to minimise API calls."""
    ints=[]
    for t in sorted(pd.to_datetime(pd.Series(times),errors="coerce",utc=True).dropna()):
        a=(t-pd.Timedelta(days=lookback_days)).floor("D"); b=t.floor("D")
        if not ints or a > ints[-1][1] + pd.Timedelta(days=1): ints.append([a,b])
        else: ints[-1][1]=max(ints[-1][1],b)
    return ints

def acquire_hydrology_readings(events: pd.DataFrame, lookback_days: int=7) -> pd.DataFrame:
    """Acquire only the historic qualified 15-minute rainfall windows needed by linked events.

    The Hydrology API has a 2M-row hard cap. Requests are made one measure/range at a time.
    Existing valid chunks are reused, so the stage is safe to rerun after a network interruption.
    """
    root=project_root(); folder=root/"01_raw"/"hydrology"/"readings"; folder.mkdir(parents=True,exist_ok=True)
    if "measure_uri" not in events: raise ValueError("events must be linked to Hydrology API measure_uri before rainfall acquisition")
    jobs=[]
    for measure_uri,g in events.dropna(subset=["measure_uri","event_start"]).groupby("measure_uri"):
        measure_id=str(measure_uri).rstrip("/").split("/")[-1]
        for a,b in _merge_required_intervals(g.event_start,lookback_days):
            jobs.append((measure_id,a.date().isoformat(),b.date().isoformat()))
    print(f"HYDROLOGY DOWNLOAD: {len(jobs)} measure/date-range requests required",flush=True)
    # On a resumed Mac run, do not repeatedly hammer publisher windows that the previous
    # complete acquisition pass already established as unavailable. Successful chunks are
    # still validated/reused by _download. The prior status is itself preserved as audit evidence.
    prior_path=root/"09_logs"/"hydrology_readings_acquisition.csv"
    known_unavailable=set()
    if prior_path.exists():
        try:
            prior=pd.read_csv(prior_path,dtype={"measure_id":"string","range_start":"string","range_end":"string","status":"string"})
            q=prior[prior.status.ne("ok")][["measure_id","range_start","range_end"]].dropna()
            known_unavailable={tuple(map(str,x)) for x in q.itertuples(index=False,name=None)}
        except Exception:
            known_unavailable=set()
    logs=[]
    for jobno,(measure_id,a_s,b_s) in enumerate(jobs,1):
        url=(f"https://environment.data.gov.uk/hydrology/id/measures/{quote(measure_id)}/readings.csv"
             f"?mineq-date={a_s}&maxeq-date={b_s}&_limit=2000000")
        safe=re.sub(r"[^A-Za-z0-9_.-]+","_",measure_id)
        dest=folder/f"{safe}__{a_s}__{b_s}.csv"
        if (measure_id,a_s,b_s) in known_unavailable and not dest.exists():
            meta={};status="unavailable";err="publisher window previously unavailable; not re-requested on resume";transfer_status="prior_unavailable_cached"
        else:
            try:
                meta=_download(url,dest,timeout=180,retries=3); status="ok";err=""
            except Exception as e:
                meta={};status="unavailable";err=repr(e)
            meta=dict(meta); transfer_status=meta.pop("status", "")
        logs.append({"measure_id":measure_id,"range_start":a_s,"range_end":b_s,"url":url,
                     **meta,"transfer_status":transfer_status,"status":status,"error":err})
        if jobno==1 or jobno%100==0 or jobno==len(jobs) or (status!="ok" and transfer_status!="prior_unavailable_cached"):
            print(f"HYDROLOGY DOWNLOAD [{jobno}/{len(jobs)}] {status}: {measure_id} {a_s}..{b_s} ({transfer_status})",flush=True)
    out=pd.DataFrame(logs);out.to_csv(prior_path,index=False);return out


def acquire_daily_rainfall_archives(start: date, end: date, required_dates: set[date] | None=None) -> pd.DataFrame:
    """Download official full daily archive CSVs.

    The public rainfall documentation states that historical daily dumps use this URL pattern. Older
    dates may not remain available online; failures are logged and must trigger the Hydrological Open
    Data/offline-supply route rather than being silently treated as zero rainfall.
    """
    root=project_root(); folder=root/"01_raw"/"hydrology"/"daily_archives"; folder.mkdir(parents=True,exist_ok=True)
    dates=[]; d=start
    while d<=end:
        if required_dates is None or d in required_dates: dates.append(d)
        d+=timedelta(days=1)
    logs=[]
    for d in dates:
        ds=d.isoformat(); url=f"https://environment.data.gov.uk/flood-monitoring/archive/readings-full-{ds}.csv"
        dest=folder/f"readings-full-{ds}.csv"
        try:
            meta=_download(url,dest,timeout=90,retries=2); status="ok"; err=""
        except Exception as e:
            meta={}; status="unavailable"; err=repr(e)
        meta=dict(meta)
        transfer_status=meta.pop("status", "")
        logs.append({"date":ds,"url":url,**meta,"transfer_status":transfer_status,"status":status,"error":err})
    out=pd.DataFrame(logs); out.to_csv(root/"09_logs"/"rainfall_archive_acquisition.csv",index=False)
    raw_manifest(); return out


def raw_hashes() -> pd.DataFrame:
    m=raw_manifest(); provenance_manifest(); return m
