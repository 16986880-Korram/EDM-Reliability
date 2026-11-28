from __future__ import annotations
import math
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from .utils import project_root, project_config, read_json, save_table, write_json
from .splits import verify_locked_test
from .manifest import freeze_file, write_lock


def _quantile_model(q:float,seed:int):
    cfg=project_config(); mi=int(cfg["modelling"].get("cqr_max_iter",350))
    return Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),
                     ("model",HistGradientBoostingRegressor(loss="quantile",quantile=q,learning_rate=0.05,max_iter=mi,max_leaf_nodes=31,l2_regularization=1.0,random_state=seed))])

def fit_cqr(train:pd.DataFrame,valid:pd.DataFrame,calibration:pd.DataFrame) -> dict:
    root=project_root(); cfg=project_config(); fr=read_json(root/"05_config"/"FROZEN_model_config.json"); features=fr["features"]; alpha=float(cfg["modelling"]["prediction_interval_alpha"]); seed=int(cfg["modelling"]["random_seed"])
    fit=pd.concat([train,valid],ignore_index=True); fit=fit[np.isfinite(pd.to_numeric(fit.duration_minutes,errors="coerce"))].copy(); calibration=calibration[np.isfinite(pd.to_numeric(calibration.duration_minutes,errors="coerce"))].copy()
    if not features: raise ValueError("Frozen model contains no features for CQR")
    if len(fit)<10 or len(calibration)<5: raise ValueError(f"Insufficient data for CQR: fit={len(fit)}, calibration={len(calibration)}")
    X=fit[features]; y=fit.duration_minutes.to_numpy(float)
    lo=_quantile_model(alpha/2,seed); hi=_quantile_model(1-alpha/2,seed+1); lo.fit(X,y);hi.fit(X,y)
    l=lo.predict(calibration[features]); u=hi.predict(calibration[features]); yc=calibration.duration_minutes.to_numpy(float)
    # Correct any numerical crossing before conformal calibration.
    lower=np.minimum(l,u); upper=np.maximum(l,u)
    scores=np.maximum(lower-yc,yc-upper)
    scores=scores[np.isfinite(scores)]; n=len(scores)
    if n<5: raise RuntimeError("Too few finite conformal calibration scores")
    level=min(1.0, math.ceil((n+1)*(1-alpha))/n)
    qhat=float(np.quantile(scores,level,method="higher"))
    if not np.isfinite(qhat): raise RuntimeError("Non-finite conformal correction")
    bundle={"lower_model":lo,"upper_model":hi,"features":features,"alpha":alpha,"qhat":qhat,"calibration_n":n,"calibration_quantile_level":level}
    model_path=root/"06_results"/"uncertainty"/"cqr_frozen.joblib"
    config_path=root/"06_results"/"uncertainty"/"cqr_config.json"
    dump(bundle,model_path)
    write_json({k:v for k,v in bundle.items() if k not in {"lower_model","upper_model"}},config_path)
    write_lock("frozen_uncertainty_artifacts",[
        freeze_file(model_path,"frozen_cqr_model",{"alpha":alpha}),
        freeze_file(config_path,"frozen_cqr_config",{"alpha":alpha})],
        {"rule":"CQR models and conformal correction frozen on 2024 train/validation/calibration before 2025 evaluation."})
    return bundle

def verify_frozen_uncertainty_artifacts() -> bool:
    root=project_root(); lock_path=root/"08_manifests"/"frozen_uncertainty_artifacts.lock.json"
    if not lock_path.exists(): raise FileNotFoundError("Frozen CQR artifact lock missing; fit uncertainty on 2024 before evaluating 2025.")
    from .utils import sha256_file
    lock=read_json(lock_path)
    for e in lock["entries"]:
        p=root/e["relative_path"]
        if not p.exists() or sha256_file(p)!=e["sha256"]:
            raise RuntimeError(f"Frozen CQR artifact hash mismatch: {e['relative_path']}")
    return True

def interval_metrics(y,lo,hi,alpha=.1):
    y=np.asarray(y,float);lo=np.asarray(lo,float);hi=np.asarray(hi,float);ok=np.isfinite(y)&np.isfinite(lo)&np.isfinite(hi);y=y[ok];lo=lo[ok];hi=hi[ok]
    cov=((y>=lo)&(y<=hi)); width=hi-lo
    # Winkler interval score
    score=width+(2/alpha)*(lo-y)*(y<lo)+(2/alpha)*(y-hi)*(y>hi)
    return {"n":len(y),"coverage":float(cov.mean()) if len(y) else np.nan,"mean_width":float(width.mean()) if len(y) else np.nan,"median_width":float(np.median(width)) if len(y) else np.nan,"mean_interval_score":float(score.mean()) if len(y) else np.nan}

def predict_cqr(df:pd.DataFrame,bundle=None) -> pd.DataFrame:
    root=project_root(); bundle=bundle or load(root/"06_results"/"uncertainty"/"cqr_frozen.joblib")
    l=bundle["lower_model"].predict(df[bundle["features"]]); u=bundle["upper_model"].predict(df[bundle["features"]]); lower=np.maximum(0,np.minimum(l,u)-bundle["qhat"]); upper=np.maximum(lower,np.maximum(l,u)+bundle["qhat"])
    return pd.DataFrame({"lower":lower,"upper":upper},index=df.index)

def evaluate_cqr(test:pd.DataFrame) -> pd.DataFrame:
    verify_frozen_uncertainty_artifacts(); verify_locked_test(); root=project_root(); bundle=load(root/"06_results"/"uncertainty"/"cqr_frozen.joblib"); ints=predict_cqr(test,bundle); identity=[c for c in ["event_uid","site_key","operator","event_start","duration_minutes"] if c in test.columns]; out=test[identity].copy(); out["lower"]=ints.lower;out["upper"]=ints.upper;out["inside_interval"]=(out.duration_minutes>=out.lower)&(out.duration_minutes<=out.upper);out["interval_width"]=out.upper-out.lower
    out.to_csv(root/"06_results"/"uncertainty"/"cqr_2025_intervals.csv",index=False)
    rows=[{"group":"overall","value":"all",**interval_metrics(out.duration_minutes,out.lower,out.upper,bundle["alpha"])}]
    for op,g in out.groupby("operator"):
        rows.append({"group":"operator","value":op,**interval_metrics(g.duration_minutes,g.lower,g.upper,bundle["alpha"])})
    m=pd.DataFrame(rows);m.to_csv(root/"06_results"/"uncertainty"/"cqr_2025_metrics.csv",index=False);return m
