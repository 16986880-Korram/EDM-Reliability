from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from .utils import project_root, read_json, write_json
from .modeling import load_model, predict_bundle


def _rank_stability(a:pd.DataFrame,b:pd.DataFrame):
    x=a.set_index("feature").mean_abs.reindex(sorted(set(a.feature)&set(b.feature))); y=b.set_index("feature").mean_abs.reindex(x.index)
    if len(x)<2: return np.nan
    return float(spearmanr(x.rank(ascending=False),y.rank(ascending=False)).statistic)

def explain_dataset(df:pd.DataFrame,label:str,max_rows=500) -> pd.DataFrame:
    root=project_root(); fr=read_json(root/"05_config"/"FROZEN_model_config.json"); name=fr["selected_model"]; bundle=load_model(name); features=bundle["features"]
    if len(df)==0: raise ValueError(f"Cannot explain empty dataset: {label}")
    missing=[c for c in features if c not in df.columns]
    if missing: raise ValueError(f"Explanation data missing frozen features: {missing}")
    sample=df.sample(min(max_rows,len(df)),random_state=int(fr["random_seed"])) if len(df)>max_rows else df.copy()
    method="shap"; values=None; names=features
    try:
        import shap
        est=bundle["estimator"]; imp=est.named_steps["imputer"].transform(sample[features]); model=est.named_steps["model"]
        explainer=shap.TreeExplainer(model); sv=explainer.shap_values(imp)
        sv=np.asarray(sv)
        if sv.ndim>2: sv=np.squeeze(sv)
        if sv.ndim!=2: raise ValueError(f"Unexpected SHAP value shape {sv.shape}")
        values=np.abs(sv).mean(axis=0)
        # imputer indicators can expand dimensions; retain generated names.
        try: names=list(est.named_steps["imputer"].get_feature_names_out(features))
        except Exception: names=[f"feature_{i}" for i in range(len(values))]
        if len(names)!=len(values): names=[f"transformed_feature_{i}" for i in range(len(values))]
    except Exception as e:
        method="permutation_fallback"
        y=sample.duration_minutes.to_numpy(float)
        # score on original target via wrapper is cumbersome; use negative MAE scorer via manual permutations.
        base=np.mean(np.abs(y-predict_bundle(bundle,sample))); vals=[]; rng=np.random.default_rng(int(fr["random_seed"]))
        for c in features:
            p=sample.copy();p[c]=rng.permutation(p[c].to_numpy());err=np.mean(np.abs(y-predict_bundle(bundle,p)));vals.append(max(0,err-base))
        values=np.asarray(vals); names=features
        write_json({"label":label,"shap_error":repr(e),"fallback":"permutation MAE increase"},root/"09_logs"/f"explain_{label}_fallback.json")
    out=pd.DataFrame({"feature":names,"mean_abs":values}).sort_values("mean_abs",ascending=False);out["rank"]=range(1,len(out)+1);out["method"]=method;out.to_csv(root/"06_results"/"shap"/f"feature_importance_{label}.csv",index=False);return out

def run_explanation_stability(validation:pd.DataFrame,test:pd.DataFrame) -> dict:
    root=project_root(); a=explain_dataset(validation,"2024_validation");b=explain_dataset(test,"2025_test");rho=_rank_stability(a,b);obj={"feature_rank_spearman_2024_validation_vs_2025":rho,"methods":sorted(set(a.method)|set(b.method))};write_json(obj,root/"06_results"/"shap"/"explanation_stability.json");return obj
