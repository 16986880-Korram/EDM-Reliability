from __future__ import annotations
import pandas as pd
from .utils import project_root, project_config, read_json
from .features import available_features
from .modeling import _base_estimator, _transform_y, _inverse_y
from .metrics import regression_metrics
from .splits import verify_locked_test


def run_ablations(train:pd.DataFrame,valid:pd.DataFrame,test:pd.DataFrame) -> pd.DataFrame:
    verify_locked_test(); root=project_root(); cfg=project_config(); fr=read_json(root/"05_config"/"FROZEN_model_config.json")
    name=fr["selected_model"]; pars=fr["models"][name]["params"]; mode=fr["target_transform"]; seed=int(fr["random_seed"]); n_jobs=int(cfg["modelling"]["n_jobs"])
    fit=pd.concat([train,valid],ignore_index=True); rows=[]
    for group in ["rainfall","history","rainfall_temporal","full"]:
        feats=available_features(fit,group)
        if not feats: continue
        est=_base_estimator(name,seed,n_jobs).set_params(**pars); est.fit(fit[feats],_transform_y(fit.duration_minutes,mode)); p=_inverse_y(est.predict(test[feats]),mode)
        rows.append({"feature_group":group,"n_features":len(feats),"features":" | ".join(feats),**regression_metrics(test.duration_minutes,p)})
    out=pd.DataFrame(rows)
    if out.empty: raise RuntimeError("No ablation feature group could be evaluated")
    out.to_csv(root/"06_results"/"ablation"/"feature_group_ablation_2025.csv",index=False);return out
