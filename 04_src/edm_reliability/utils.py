from __future__ import annotations
import hashlib, json, os, re
from pathlib import Path
from typing import Any
import pandas as pd
import yaml


def project_root() -> Path:
    """Return the project root.

    EDM_RELIABILITY_ROOT is supported for isolated integration tests and advanced
    deployments; normal users do not need to set it.
    """
    override=os.environ.get("EDM_RELIABILITY_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def ensure_project_layout(root: Path | None=None) -> Path:
    root=(root or project_root()).resolve()
    dirs=[
        "01_raw/edm_detailed","01_raw/edm_annual","01_raw/hydrology/readings",
        "01_raw/hydrology/daily_archives","01_raw/midas_fallback","01_raw/_source_metadata",
        "02_interim","02_interim/rainfall","03_processed/splits","06_results/ablation",
        "06_results/anomaly","06_results/baseline","06_results/cross_operator","06_results/eda",
        "06_results/figures","06_results/models","06_results/robustness","06_results/shap",
        "06_results/temporal","06_results/uncertainty","07_reports","08_manifests","09_logs",
        "11_artifact/model_cards","12_notebooks"
    ]
    for rel in dirs:
        (root/rel).mkdir(parents=True,exist_ok=True)
    return root


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_config() -> dict[str, Any]:
    return load_yaml(project_root() / "05_config" / "project.yml")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, sort_keys=True)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_table(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        try:
            df.to_parquet(path, index=index)
            return path
        except Exception:
            path = path.with_suffix(".csv")
    df.to_csv(path, index=index)
    return path


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def snake(text: Any) -> str:
    s = "" if text is None else str(text).strip()
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return re.sub(r"_+", "_", s)


def norm_id(x: Any) -> str:
    if pd.isna(x):
        return ""
    s=str(x).strip()
    if re.fullmatch(r"[-+]?\d+\.0+",s): s=s.split(".")[0]
    return norm_text(s)


def norm_text(x: Any) -> str:
    if pd.isna(x):
        return ""
    s = str(x).upper().strip()
    return re.sub(r"[^A-Z0-9]+", "", s)


def utc_parse(series: pd.Series) -> pd.Series:
    """Parse mixed ISO-8601 and UK-style EA timestamps safely as UTC.

    Pandas 3 is more permissive for short alphanumeric tokens (for example
    ``M1``), sometimes interpreting them as year-1 datetimes at microsecond
    resolution.  EDM identifiers must never become timestamps, so parsing is
    restricted to strings that actually look date-like and successful parses
    are normalised explicitly to nanosecond UTC resolution.
    """
    s = series.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")

    # Accept numeric/ISO dates and common textual-month dates; reject asset IDs
    # such as M1, A123, monitor references, etc.
    numeric_date = s.str.contains(
        r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})",
        regex=True, na=False,
    )
    textual_date = s.str.contains(
        r"(?:\d{1,2}[- ](?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*[- ]\d{2,4}|"
        r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*[- ]\d{1,2}[- ,]\d{2,4})",
        regex=True, na=False, flags=re.IGNORECASE,
    )
    dateish = s.notna() & s.ne("") & (numeric_date | textual_date)
    iso = dateish & s.str.match(r"^\d{4}-\d{1,2}-\d{1,2}(?:[T ]|$)", na=False)

    def _assign(mask, *, dayfirst):
        if not mask.any():
            return
        parsed = pd.to_datetime(
            s.loc[mask], errors="coerce", utc=True, format="mixed", dayfirst=dayfirst
        )
        arr = parsed.array
        if hasattr(arr, "as_unit"):
            # All legitimate EDM dates are modern; values outside ns range are
            # treated as invalid instead of allowing dtype-upcast surprises.
            try:
                arr = arr.as_unit("ns")
            except Exception:
                vals=[]
                for v in parsed:
                    try:
                        vals.append(pd.Timestamp(v).as_unit("ns") if pd.notna(v) else pd.NaT)
                    except Exception:
                        vals.append(pd.NaT)
                parsed = pd.Series(vals, index=parsed.index, dtype="datetime64[ns, UTC]")
                out.loc[mask] = parsed
                return
        parsed_ns = pd.Series(arr, index=parsed.index, dtype="datetime64[ns, UTC]")
        out.loc[mask] = parsed_ns

    _assign(iso, dayfirst=False)
    _assign(dateish & ~iso, dayfirst=True)
    return out


def require_columns(df: pd.DataFrame, columns: list[str], context: str="dataframe") -> None:
    missing=[c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{context} missing required columns: {missing}")
