from __future__ import annotations
from datetime import datetime,timezone
import pandas as pd
from .utils import project_root,write_json

CHECKS=[
("raw_detailed_2024","01_raw/edm_detailed/2024 Detailed EDM Start-Stop Data.zip","input"),
("raw_detailed_2025","01_raw/edm_detailed/2025 Detailed EDM Start-Stop Data.zip","input"),
*[ (f"raw_annual_{y}",f"01_raw/edm_annual/EDM_{y}_Storm_Overflow_Annual_Return.zip","input") for y in range(2020,2026)],
("rainfall_stations","01_raw/hydrology/rainfall_stations.json","input"),
("canonical_events","02_interim/edm_events_canonical.csv","intermediate"),
("canonical_annual","02_interim/edm_annual_canonical.csv","intermediate"),
("geocoded_events","02_interim/edm_events_geocoded.csv","intermediate"),
("historical_rainfall","02_interim/rainfall_readings_summary.csv","intermediate"),
("rainfall_features","02_interim/events_with_rainfall_features.csv","intermediate"),
("model_dataset","03_processed/model_dataset_all_years.csv","intermediate"),
("split_lock","08_manifests/experimental_splits.lock.json","control"),
("frozen_models","05_config/FROZEN_model_config.json","control"),
("frozen_model_lock","08_manifests/frozen_model_artifacts.lock.json","control"),
("temporal_results","06_results/temporal/temporal_2025_metrics.csv","scientific_result"),
("cross_operator_results","06_results/cross_operator/leave_one_operator_out_metrics.csv","scientific_result"),
("uncertainty_results","06_results/uncertainty/cqr_2025_metrics.csv","scientific_result"),
("shap_results","06_results/shap/explanation_stability.json","scientific_result"),
("ablation_results","06_results/ablation/feature_group_ablation_2025.csv","scientific_result"),
("anomaly_results","06_results/anomaly/statistically_atypical_rainfall_duration_relationships.csv","scientific_result"),
("robustness_results","06_results/robustness/sensitivity_robustness_results.csv","scientific_result")]

def write_status():
    root=project_root();items=[]
    for name,rel,kind in CHECKS:
        p=root/rel;items.append({"item":name,"kind":kind,"relative_path":rel,"complete":p.exists() and p.stat().st_size>0,"bytes":p.stat().st_size if p.exists() else 0})
    sci=[x for x in items if x["kind"]=="scientific_result"]
    obj={"generated_utc":datetime.now(timezone.utc).isoformat(),"items":items,"scientific_results_complete":bool(sci) and all(x["complete"] for x in sci)}
    write_json(obj,root/"07_reports"/"execution_status.json");pd.DataFrame(items).to_csv(root/"07_reports"/"execution_status.csv",index=False);return obj

def print_status():
    obj=write_status();print(pd.DataFrame(obj["items"]).to_string(index=False));print("scientific_results_complete=",obj["scientific_results_complete"])
