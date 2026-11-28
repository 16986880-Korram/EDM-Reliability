from __future__ import annotations
import csv, hashlib, os, sys, time, zipfile
from pathlib import Path
from urllib.parse import quote
import requests

FILES = [
    ("D01_2024", "c95ecc47-fa70-4a24-b8cc-098232987526", "2024 Detailed EDM Start-Stop Data.zip"),
    ("D01_2025", "c95ecc47-fa70-4a24-b8cc-098232987526", "2025 Detailed EDM Start-Stop Data.zip"),
    ("D02_2020", "c55e170e-3c75-49a5-8026-a961ff94c8e0", "EDM_2020_Storm_Overflow_Annual_Return.zip"),
    ("D02_2021", "c55e170e-3c75-49a5-8026-a961ff94c8e0", "EDM_2021_Storm_Overflow_Annual_Return.zip"),
    ("D02_2022", "c55e170e-3c75-49a5-8026-a961ff94c8e0", "EDM_2022_Storm_Overflow_Annual_Return.zip"),
    ("D02_2023", "c55e170e-3c75-49a5-8026-a961ff94c8e0", "EDM_2023_Storm_Overflow_Annual_Return.zip"),
    ("D02_2024", "c55e170e-3c75-49a5-8026-a961ff94c8e0", "EDM_2024_Storm_Overflow_Annual_Return.zip"),
    ("D02_2025", "c55e170e-3c75-49a5-8026-a961ff94c8e0", "EDM_2025_Storm_Overflow_Annual_Return.zip"),
]

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/157 Safari/537.36 EDM-Reliability academic research"
DEST = Path.cwd() / "EA_EDM_Official_Data"
DEST.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "r") as z:
        if not z.namelist():
            raise RuntimeError("ZIP is empty")
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"Corrupt ZIP member: {bad}")


def urls(dataset_id: str, filename: str):
    q = quote(filename)
    return [
        f"https://environment.data.gov.uk/file-management-open/data-sets/{dataset_id}/files/{q}",
        f"https://environment.data.gov.uk/api/file/download?fileDataSetId={dataset_id}&fileName={q}",
    ]


def download_one(source_id: str, dataset_id: str, filename: str):
    path = DEST / filename
    if path.exists() and path.stat().st_size > 0:
        try:
            validate_zip(path)
            print(f"[OK existing] {filename}")
            return path, "existing", ""
        except Exception:
            path.unlink()

    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Accept": "application/zip,application/octet-stream,*/*"})
    errors = []
    for url in urls(dataset_id, filename):
        for attempt in range(1, 4):
            part = path.with_suffix(path.suffix + ".part")
            try:
                print(f"[DOWNLOAD] {filename} (attempt {attempt})")
                with session.get(url, stream=True, timeout=(30, 300), allow_redirects=True) as r:
                    r.raise_for_status()
                    ctype = (r.headers.get("content-type") or "").lower()
                    with part.open("wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            if chunk:
                                f.write(chunk)
                    if not part.exists() or part.stat().st_size == 0:
                        raise RuntimeError("zero-byte response")
                    head = part.read_bytes()[:200].lower()
                    if b"<html" in head or b"<!doctype" in head:
                        raise RuntimeError(f"HTML returned instead of ZIP ({ctype})")
                    part.replace(path)
                    validate_zip(path)
                    print(f"[OK] {filename} — {path.stat().st_size:,} bytes")
                    return path, "downloaded", url
            except Exception as e:
                errors.append(f"{url} attempt {attempt}: {e!r}")
                if part.exists():
                    part.unlink()
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("\n".join(errors))


rows = []
failures = []
for source_id, dataset_id, filename in FILES:
    try:
        path, status, used_url = download_one(source_id, dataset_id, filename)
        rows.append({
            "source_id": source_id,
            "filename": filename,
            "status": status,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "used_url": used_url,
        })
    except Exception as e:
        print(f"[FAILED] {filename}\n{e}", file=sys.stderr)
        failures.append((filename, str(e)))
        rows.append({"source_id": source_id, "filename": filename, "status": "failed", "bytes": "", "sha256": "", "used_url": ""})

manifest = DEST / "checksums_and_manifest.csv"
with manifest.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["source_id", "filename", "status", "bytes", "sha256", "used_url"])
    w.writeheader(); w.writerows(rows)

if failures:
    print("\nOne or more files failed. The manifest was written, but the combined ZIP was NOT created.")
    print("Try running this script on your Mac/local network rather than Google Colab if the EA server blocks Colab IPs.")
    sys.exit(2)

bundle = Path.cwd() / "EA_EDM_Official_2020_2025_Bundle.zip"
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_STORED) as z:
    for _, _, filename in FILES:
        z.write(DEST / filename, arcname=filename)
    z.write(manifest, arcname="checksums_and_manifest.csv")

print("\nSUCCESS")
print(f"Created: {bundle}")
print(f"Files: {len(FILES)} official Environment Agency ZIPs + checksum manifest")
print(f"Bundle size: {bundle.stat().st_size:,} bytes")
