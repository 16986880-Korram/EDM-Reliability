from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score


def regression_metrics(y,p) -> dict:
    y=np.asarray(y,float); p=np.asarray(p,float); ok=np.isfinite(y)&np.isfinite(p); y=y[ok];p=p[ok]
    if len(y)==0:
        return {"n":0,"mae":np.nan,"rmse":np.nan,"median_ae":np.nan,"r2":np.nan}
    return {"n":len(y),"mae":float(mean_absolute_error(y,p)),"rmse":float(mean_squared_error(y,p)**0.5),"median_ae":float(median_absolute_error(y,p)),"r2":float(r2_score(y,p)) if len(y)>1 else np.nan}


def site_cluster_bootstrap(pred:pd.DataFrame, B=1000, seed=2026) -> pd.DataFrame:
    required={"site_key","y_true","y_pred"}
    if not required.issubset(pred.columns): raise ValueError(f"bootstrap predictions missing columns: {sorted(required-set(pred.columns))}")
    pred=pred[np.isfinite(pd.to_numeric(pred.y_true,errors="coerce")) & np.isfinite(pd.to_numeric(pred.y_pred,errors="coerce"))].copy()
    rng=np.random.default_rng(seed); sites=pred.site_key.dropna().unique(); rows=[]
    if len(sites)<2 or len(pred)==0: return pd.DataFrame(columns=["metric","estimate","ci_low","ci_high","bootstrap_replicates"])
    for b in range(B):
        samp=rng.choice(sites,size=len(sites),replace=True)
        chunks=[pred[pred.site_key==s] for s in samp]
        d=pd.concat(chunks,ignore_index=True); m=regression_metrics(d.y_true,d.y_pred); rows.append({"bootstrap":b,**m})
    boot=pd.DataFrame(rows); summary=[]
    for col in ["mae","rmse","median_ae","r2"]:
        summary.append({"metric":col,"estimate":regression_metrics(pred.y_true,pred.y_pred)[col],"ci_low":boot[col].quantile(.025),"ci_high":boot[col].quantile(.975),"bootstrap_replicates":B})
    return pd.DataFrame(summary)
