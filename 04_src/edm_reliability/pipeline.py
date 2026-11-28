from __future__ import annotations
from pathlib import Path
import pandas as pd
from .utils import project_root, ensure_project_layout, project_config
from .acquire import acquire_core_sources, acquire_rainfall_station_metadata, acquire_hydrology_readings, raw_hashes
from .parsing import canonicalise_detailed, canonicalise_annual
from .qa import audit_events,audit_annual,enrich_event_coordinates
from .rainfall import parse_station_metadata,link_nearest_stations,load_historical_rainfall,engineer_rainfall_features,engineer_rainfall_features_from_chunks
from .features import build_features
from .splits import freeze_experimental_splits, verify_locked_test
from .eda import run_eda
from .modeling import tune_models,refit_frozen_models,evaluate_temporal,cross_operator_transfer,verify_frozen_model_artifacts
from .uncertainty import fit_cqr,evaluate_cqr
from .explain import run_explanation_stability
from .ablation import run_ablations
from .anomaly import run_failure_analysis
from .robustness import run_robustness
from .reporting import generate_model_card,generate_evidence_index
from .preflight import run_doctor, assert_preflight_for_run


def _load_csv(path):
    d=pd.read_csv(path,low_memory=False)
    for c in ["event_start","event_stop"]:
        if c in d: d[c]=pd.to_datetime(d[c],errors="coerce",utc=True)
    return d


def load_development_splits():
    """Load 2024 only. This function deliberately has no path to the 2025 test file."""
    root=project_root()
    tr=_load_csv(root/"03_processed"/"splits"/"train_2024.csv")
    va=_load_csv(root/"03_processed"/"splits"/"validation_2024.csv")
    ca=_load_csv(root/"03_processed"/"splits"/"calibration_2024.csv")
    return tr,va,ca


def load_locked_test(require_frozen_model:bool=True):
    """Verify all pre-test locks before opening the 2025 data."""
    verify_locked_test()
    if require_frozen_model: verify_frozen_model_artifacts()
    return _load_csv(project_root()/"03_processed"/"splits"/"LOCKED_test_2025.csv")


def phase_acquire():
    ensure_project_layout()
    log=acquire_core_sources()
    if len(log) and (log.status!="ok").any():
        failed=log[log.status!="ok"][["source_id","resource_name","error"]]
        raise RuntimeError("One or more required official EDM files could not be acquired. See 09_logs/acquisition_log.csv.\n"+failed.to_string(index=False))
    # Hydrology station metadata is deliberately deferred to ``phase_rainfall``.  Core EDM
    # acquisition must not wait on or fail because a separate rainfall API is slow/unavailable.
    from .utils import write_json
    write_json({"status":"deferred_to_rainfall_phase",
                "reason":"Hydrology station metadata is acquired on demand by phase_rainfall."},
               project_root()/"09_logs"/"rainfall_station_metadata_deferred.json")
    return log


def phase_canonicalise():
    ensure_project_layout(); assert_preflight_for_run()
    ev=canonicalise_detailed(); annual=canonicalise_annual(); ev,qa=audit_events(ev);audit_annual(annual);ev=enrich_event_coordinates(ev,annual);return ev,annual


def phase_rainfall(download_hydrology:bool=False):
    root=project_root();ev=_load_csv(root/"02_interim"/"edm_events_geocoded.csv")
    sp=root/"01_raw"/"hydrology"/"rainfall_stations.json"
    if not sp.exists(): acquire_rainfall_station_metadata()
    stations=parse_station_metadata(sp);ev,links=link_nearest_stations(ev,stations)
    hist=root/"01_raw"/"hydrology"/"rainfall_readings_historical.csv"
    chunks=root/"01_raw"/"hydrology"/"readings"
    if download_hydrology and not hist.exists():
        log=acquire_hydrology_readings(ev,lookback_days=7)
        if len(log):
            bad=int((log.status!="ok").sum()); total=len(log); frac=bad/max(1,total)
            from .utils import write_json
            write_json({"requests_total":total,"requests_unavailable":bad,"unavailable_fraction":frac,
                        "policy":"Unavailable official publisher windows are retained as missing rainfall; primary modelling later requires the pre-specified event-level rainfall completeness threshold."},
                       root/"09_logs"/"hydrology_acquisition_summary.json")
            if bad:
                print(f"HYDROLOGY NOTICE: {bad}/{total} ({100*frac:.2f}%) requested windows remain unavailable; continuing with explicit missingness audit.",flush=True)
    if chunks.exists() and any(chunks.glob("*.csv")):
        out=engineer_rainfall_features_from_chunks(ev,chunks,save=True)
    else:
        readings=load_historical_rainfall();out=engineer_rainfall_features(ev,readings,save=True)
    usable=out[out.get("rainfall_primary_usable",False)==True]
    if usable.empty:
        raise RuntimeError("Rainfall acquisition produced zero events meeting the pre-specified primary completeness/distance criteria.")
    years=set(pd.to_numeric(usable.get("source_year"),errors="coerce").dropna().astype(int))
    required={int(project_config()["project"]["development_year"]),int(project_config()["project"]["locked_test_year"])}
    if not required.issubset(years):
        raise RuntimeError(f"Rainfall-complete modelling events are missing a required study year: required={sorted(required)}, observed={sorted(years)}")
    return out


def phase_features_and_freeze(force_lock:bool=False):
    root=project_root(); ev=_load_csv(root/"02_interim"/"events_with_rainfall_features.csv")
    annual=pd.read_csv(root/"02_interim"/"edm_annual_canonical.csv",low_memory=False);df=build_features(ev,annual);freeze_experimental_splits(df,force=force_lock);return df


def phase_eda():
    return run_eda(_load_csv(project_root()/"03_processed"/"model_dataset_all_years.csv"))


def phase_models():
    # Critically, this phase cannot access the 2025 path.
    tr,va,ca=load_development_splits()
    tuning=tune_models(tr,va);refit_frozen_models(tr,va);return tuning


def phase_temporal():
    tr,va,ca=load_development_splits()
    test=load_locked_test(require_frozen_model=True)
    return evaluate_temporal(pd.concat([tr,va],ignore_index=True),test)


def phase_cross_operator():
    tr,va,ca=load_development_splits()
    # All 2024 partitions may be used inside nested cross-operator analysis; 2025 is opened only after model freeze.
    d24=pd.concat([tr,va,ca],ignore_index=True)
    test=load_locked_test(require_frozen_model=True)
    return cross_operator_transfer(d24,test)


def phase_uncertainty():
    # CQR fit and conformal correction are completed on 2024 before the locked test is opened.
    tr,va,ca=load_development_splits();fit_cqr(tr,va,ca)
    test=load_locked_test(require_frozen_model=True)
    return evaluate_cqr(test)


def phase_explain():
    tr,va,ca=load_development_splits();test=load_locked_test(require_frozen_model=True)
    return run_explanation_stability(va,test)


def phase_ablation():
    tr,va,ca=load_development_splits();test=load_locked_test(require_frozen_model=True)
    return run_ablations(tr,va,test)


def phase_anomaly():
    test=load_locked_test(require_frozen_model=True);return run_failure_analysis(test)


def phase_robustness():
    tr,va,ca=load_development_splits();test=load_locked_test(require_frozen_model=True)
    return run_robustness(tr,va,test)


def phase_report():
    p=generate_model_card();generate_evidence_index();raw_hashes();return p
