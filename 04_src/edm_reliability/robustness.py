from __future__ import annotations
import pandas as pd
from .utils import project_root, project_config, read_json
from .modeling import _base_estimator,_transform_y,_inverse_y
from .features import available_features
from .metrics import regression_metrics
from .splits import verify_locked_test


def run_robustness(train:pd.DataFrame,valid:pd.DataFrame,test:pd.DataFrame) -> pd.DataFrame:
    verify_locked_test(); root=project_root(); cfg=project_config(); fr=read_json(root/"05_config"/"FROZEN_model_config.json")
    name=fr["selected_model"];pars=fr["models"][name]["params"];mode=fr["target_transform"];base_seed=int(fr["random_seed"]);features=fr["features"];fit=pd.concat([train,valid],ignore_index=True)
    rows=[]; failures=[]
    # 1) Rain-gauge distance sensitivity: model is refit using rows satisfying each distance threshold; 2025 evaluated under same rule.
    for dist in cfg["features"]["sensitivity_station_distances_km"]:
        tr=fit[fit.station_distance_km<=float(dist)] if "station_distance_km" in fit else fit;te=test[test.station_distance_km<=float(dist)] if "station_distance_km" in test else test
        if len(tr)<100 or len(te)<30: continue
        est=_base_estimator(name,base_seed,int(cfg["modelling"]["n_jobs"])).set_params(**pars);est.fit(tr[features],_transform_y(tr.duration_minutes,mode));p=_inverse_y(est.predict(te[features]),mode);rows.append({"analysis":"station_distance_threshold","setting":dist,"train_n":len(tr),**regression_metrics(te.duration_minutes,p)})
    # 2) Seed sensitivity for stochastic models.
    for seed in [17,101,2024,2026,314159]:
        try:
            est=_base_estimator(name,seed,int(cfg["modelling"]["n_jobs"])).set_params(**pars);est.fit(fit[features],_transform_y(fit.duration_minutes,mode));p=_inverse_y(est.predict(test[features]),mode);rows.append({"analysis":"random_seed","setting":seed,"train_n":len(fit),**regression_metrics(test.duration_minutes,p)})
        except Exception as e: failures.append({"analysis":"random_seed","setting":seed,"error":f"{type(e).__name__}: {e}"})
    # 3) Long-duration subset performance; thresholds are test-distribution descriptors, not tuning choices.
    for q in [.90,.95,.99]:
        th=test.duration_minutes.quantile(q);te=test[test.duration_minutes>=th]
        if len(te):
            est=_base_estimator(name,base_seed,int(cfg["modelling"]["n_jobs"])).set_params(**pars);est.fit(fit[features],_transform_y(fit.duration_minutes,mode));p=_inverse_y(est.predict(te[features]),mode);rows.append({"analysis":"long_duration_subset","setting":q,"threshold_minutes":th,"train_n":len(fit),**regression_metrics(te.duration_minutes,p)})
    out=pd.DataFrame(rows); out.to_csv(root/"06_results"/"robustness"/"sensitivity_robustness_results.csv",index=False)
    pd.DataFrame(failures).to_csv(root/"09_logs"/"robustness_failures.csv",index=False)
    if out.empty: raise RuntimeError("Robustness analysis produced no evaluable settings; inspect data sizes and 09_logs/robustness_failures.csv")
    return out
