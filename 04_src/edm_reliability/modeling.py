from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, ParameterGrid
from .utils import project_root, project_config, load_yaml, save_table, write_json, read_json, sha256_text
from .features import available_features
from .metrics import regression_metrics, site_cluster_bootstrap
from .splits import verify_locked_test
from .manifest import freeze_file, write_lock


def _transform_y(y, mode):
    y=np.asarray(y,float)
    return np.log1p(np.clip(y,0,None)) if mode=="log1p" else y

def _inverse_y(y, mode):
    y=np.asarray(y,float)
    return np.maximum(0,np.expm1(np.clip(y,-30,30))) if mode=="log1p" else y

def _base_estimator(name:str,seed:int,n_jobs:int=-1):
    if name=="ridge":
        return Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),("scale",StandardScaler()),("model",Ridge())])
    if name=="random_forest":
        return Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),("model",RandomForestRegressor(random_state=seed,n_jobs=n_jobs))])
    if name=="hist_gradient_boosting":
        return Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),("model",HistGradientBoostingRegressor(random_state=seed))])
    if name=="xgboost":
        from xgboost import XGBRegressor
        return Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),("model",XGBRegressor(random_state=seed,n_jobs=n_jobs,objective="reg:squarederror",tree_method="hist"))])
    if name=="lightgbm":
        from lightgbm import LGBMRegressor
        return Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),("model",LGBMRegressor(random_state=seed,n_jobs=n_jobs,verbosity=-1))])
    raise KeyError(name)

def _param_grid(name, spec):
    if name=="ridge": return {"model__alpha":spec["alpha"]}
    out={}
    for k,v in spec.items():
        if k=="enabled": continue
        out[f"model__{k}"]=v
    return out

def _cv_score(estimator,params,X,y,groups,mode,splits=5):
    uniq=pd.Series(groups).nunique(); ns=min(splits,uniq)
    if ns<2: return np.inf,[]
    cv=GroupKFold(ns); vals=[]
    yt=_transform_y(y,mode)
    for tr,va in cv.split(X,yt,groups):
        est=clone(estimator).set_params(**params); est.fit(X.iloc[tr],yt[tr]); p=_inverse_y(est.predict(X.iloc[va]),mode)
        vals.append(regression_metrics(np.asarray(y)[va],p)["mae"])
    return float(np.mean(vals)),vals

def baseline_predictions(train:pd.DataFrame, eval_df:pd.DataFrame) -> pd.DataFrame:
    global_med=float(train.duration_minutes.median())
    month_med=train.groupby("month").duration_minutes.median().to_dict() if "month" in train else {}
    out=pd.DataFrame({"site_key":eval_df.site_key,"y_true":eval_df.duration_minutes})
    out["global_median"]=global_med
    out["month_median"]=eval_df.get("month",pd.Series(index=eval_df.index,dtype=float)).map(month_med).fillna(global_med).to_numpy()
    if "site_prior_median_duration" in eval_df:
        out["strict_prior_site_median"]=eval_df.site_prior_median_duration.fillna(global_med).to_numpy()
    else: out["strict_prior_site_median"]=global_med
    return out

def tune_models(train:pd.DataFrame, valid:pd.DataFrame, feature_group="full") -> pd.DataFrame:
    root=project_root(); cfg=project_config(); specs=load_yaml(root/"05_config"/"models.yml")["models"]
    seed=int(cfg["modelling"]["random_seed"]); mode=cfg["modelling"]["target_transform"]; features=available_features(train,feature_group)
    if not features: raise ValueError(f"No available features for group {feature_group}")
    train=train[np.isfinite(pd.to_numeric(train.duration_minutes,errors="coerce"))].copy(); valid=valid[np.isfinite(pd.to_numeric(valid.duration_minutes,errors="coerce"))].copy()
    if len(train)<10 or len(valid)<2: raise ValueError(f"Insufficient finite-target rows for model tuning: train={len(train)}, validation={len(valid)}")
    X=train[features]; y=train.duration_minutes.to_numpy(float); groups=train.site_key.astype(str).to_numpy()
    Xv=valid[features]; yv=valid.duration_minutes.to_numpy(float)
    rows=[]; best={}
    for name,spec in specs.items():
        if spec.get("enabled",True) is False: continue
        try: base=_base_estimator(name,seed,int(cfg["modelling"]["n_jobs"]))
        except Exception as e:
            rows.append({"model":name,"status":"unavailable","error":repr(e)}); continue
        candidates=list(ParameterGrid(_param_grid(name,spec)))
        # Pre-specified deterministic cap protects runtime; candidates are evenly spread, not just first N.
        cap=int(cfg["modelling"].get("max_tuning_candidates_per_model",18))
        if len(candidates)>cap:
            idx=np.linspace(0,len(candidates)-1,cap,dtype=int); candidates=[candidates[i] for i in sorted(set(idx))]
        scored=[]
        for pars in candidates:
            cvmae,folds=_cv_score(base,pars,X,y,groups,mode,int(cfg["modelling"]["group_cv_splits"]))
            scored.append((cvmae,pars,folds))
        cvmae,pars,folds=min(scored,key=lambda z:z[0])
        est=clone(base).set_params(**pars); est.fit(X,_transform_y(y,mode)); pv=_inverse_y(est.predict(Xv),mode); met=regression_metrics(yv,pv)
        rows.append({"model":name,"status":"ok","cv_group_mae":cvmae,"validation_mae":met["mae"],"validation_rmse":met["rmse"],"validation_median_ae":met["median_ae"],"validation_r2":met["r2"],"params":json.dumps(pars,sort_keys=True),"cv_fold_mae":json.dumps(folds)})
        best[name]={"params":pars,"validation_metrics":met,"cv_group_mae":cvmae}
    results=pd.DataFrame(rows); results.to_csv(root/"06_results"/"models"/"model_tuning_2024.csv",index=False)
    ok=results[results.status=="ok"].sort_values("validation_mae")
    if len(ok)==0: raise RuntimeError("No model could be tuned")
    selected=ok.iloc[0].model
    write_json({"features":features,"feature_group":feature_group,"target_transform":mode,"random_seed":seed,"models":best,"selected_model":selected,
                "selection_rule":"lowest 2024 chronological validation MAE after site-grouped CV tuning; 2025 not inspected",
                "feature_hash":sha256_text("\n".join(features))},root/"05_config"/"FROZEN_model_config.json")
    return results

def refit_frozen_models(train:pd.DataFrame,valid:pd.DataFrame) -> dict:
    root=project_root(); cfg=project_config(); fr=read_json(root/"05_config"/"FROZEN_model_config.json"); features=fr["features"]; mode=fr["target_transform"]
    d=pd.concat([train,valid],ignore_index=True); d=d[np.isfinite(pd.to_numeric(d.duration_minutes,errors="coerce"))].copy()
    if not features or len(d)<2: raise ValueError("Cannot refit frozen models: no features or insufficient finite-target rows")
    X=d[features]; y=d.duration_minutes.to_numpy(float); paths={}
    for name,info in fr["models"].items():
        est=_base_estimator(name,int(fr["random_seed"]),int(cfg["modelling"]["n_jobs"])).set_params(**info["params"])
        est.fit(X,_transform_y(y,mode)); p=root/"06_results"/"models"/f"{name}_frozen.joblib"; dump({"estimator":est,"features":features,"target_transform":mode,"model_name":name},p); paths[name]=str(p.relative_to(root))
    fr["frozen_model_files"]=paths
    config_path=root/"05_config"/"FROZEN_model_config.json"
    write_json(fr,config_path)
    entries=[freeze_file(config_path,"frozen_model_config",{"selected_model":fr["selected_model"]})]
    for name,rel in paths.items():
        entries.append(freeze_file(root/rel,f"frozen_model_{name}",{"model":name}))
    write_lock("frozen_model_artifacts",entries,{"rule":"Model family, features and hyperparameters frozen using 2024 development data before 2025 test is loaded."})
    return paths

def verify_frozen_model_artifacts() -> bool:
    root=project_root(); lock_path=root/"08_manifests"/"frozen_model_artifacts.lock.json"
    if not lock_path.exists(): raise FileNotFoundError("Frozen model artifact lock does not exist; run model phase before opening the 2025 test.")
    lock=read_json(lock_path)
    from .utils import sha256_file
    for e in lock["entries"]:
        p=root/e["relative_path"]
        if not p.exists() or sha256_file(p)!=e["sha256"]:
            raise RuntimeError(f"Frozen model artifact hash mismatch: {e['relative_path']}")
    return True

def load_model(name:str):
    return load(project_root()/"06_results"/"models"/f"{name}_frozen.joblib")

def predict_bundle(bundle,df):
    missing=[c for c in bundle["features"] if c not in df.columns]
    if missing: raise ValueError(f"Prediction data missing frozen features: {missing}")
    if len(df)==0: return np.array([],dtype=float)
    p=bundle["estimator"].predict(df[bundle["features"]]); return _inverse_y(p,bundle["target_transform"])


def _prediction_identity(df:pd.DataFrame) -> dict:
    data={"site_key":df.site_key,"operator":df.operator,"event_start":df.event_start}
    if "event_uid" in df.columns: data["event_uid"]=df.event_uid
    return data

def evaluate_temporal(train:pd.DataFrame,test:pd.DataFrame) -> pd.DataFrame:
    verify_frozen_model_artifacts(); verify_locked_test(); root=project_root(); cfg=project_config(); fr=read_json(root/"05_config"/"FROZEN_model_config.json")
    rows=[]; predframes=[]
    # Baselines are frozen from 2024 training/development information.
    bp=baseline_predictions(train,test)
    for name in [c for c in bp.columns if c not in {"site_key","y_true"}]:
        m=regression_metrics(bp.y_true,bp[name]); rows.append({"model":name,**m})
        ident=_prediction_identity(test); ident.update({"y_true":bp.y_true,"y_pred":bp[name],"model":name}); predframes.append(pd.DataFrame(ident))
    for name in fr["models"]:
        b=load_model(name); p=predict_bundle(b,test); m=regression_metrics(test.duration_minutes,p); rows.append({"model":name,**m})
        ident=_prediction_identity(test); ident.update({"y_true":test.duration_minutes,"y_pred":p,"model":name}); predframes.append(pd.DataFrame(ident))
    metrics=pd.DataFrame(rows); metrics.to_csv(root/"06_results"/"temporal"/"temporal_2025_metrics.csv",index=False)
    preds=pd.concat(predframes,ignore_index=True); preds.to_csv(root/"06_results"/"temporal"/"temporal_2025_predictions.csv",index=False)
    B=int(cfg["modelling"]["bootstrap_replicates"]); cis=[]
    for name,g in preds.groupby("model"):
        ci=site_cluster_bootstrap(g,B, int(cfg["modelling"]["random_seed"])); ci.insert(0,"model",name);cis.append(ci)
    if cis: pd.concat(cis,ignore_index=True).to_csv(root/"06_results"/"temporal"/"temporal_2025_site_bootstrap_ci.csv",index=False)
    return metrics

def cross_operator_transfer(df2024:pd.DataFrame,df2025:pd.DataFrame|None=None) -> pd.DataFrame:
    """Nested leave-one-operator-out evaluation.

    The held-out operator is excluded not only from fitting, but also from model/hyperparameter
    selection. Each fold selects its model using only the remaining operators and site-grouped CV.
    This is stronger evidence of transfer than reusing a model selected with the held-out operator.
    """
    root=project_root(); cfg=project_config(); specs=load_yaml(root/"05_config"/"models.yml")["models"]
    seed=int(cfg["modelling"]["random_seed"]); mode=cfg["modelling"]["target_transform"]
    core_models=[n for n in ["ridge","random_forest","hist_gradient_boosting","xgboost","lightgbm"] if n in specs and specs[n].get("enabled",True)]
    features=available_features(df2024,"full")
    if not features: raise ValueError("No transferable features available for cross-operator evaluation")
    ops=sorted(df2024.operator.dropna().unique()); rows=[]; preds=[]
    for op in ops:
        tr=df2024[df2024.operator!=op].copy(); te24=df2024[df2024.operator==op].copy()
        if len(tr)==0 or len(te24)==0: continue
        X=tr[features];y=tr.duration_minutes.to_numpy(float);groups=tr.site_key.astype(str).to_numpy()
        candidates=[]
        for name in core_models:
            try: base=_base_estimator(name,seed,int(cfg["modelling"]["n_jobs"]))
            except Exception: continue
            grid=list(ParameterGrid(_param_grid(name,specs[name])))
            # Cross-operator nesting is computationally expensive; deterministic evenly-spaced subset remains pre-specified.
            cap=int(cfg["modelling"].get("max_cross_operator_candidates_per_model",8))
            if len(grid)>cap:
                idx=np.linspace(0,len(grid)-1,cap,dtype=int); grid=[grid[i] for i in sorted(set(idx))]
            for pars in grid:
                cvmae,_=_cv_score(base,pars,X,y,groups,mode,min(4,int(cfg["modelling"]["group_cv_splits"])))
                candidates.append((cvmae,name,pars))
        if not candidates: continue
        cvmae,name,pars=min(candidates,key=lambda z:z[0])
        est=_base_estimator(name,seed,int(cfg["modelling"]["n_jobs"])).set_params(**pars)
        est.fit(tr[features],_transform_y(y,mode))
        p=_inverse_y(est.predict(te24[features]),mode);m=regression_metrics(te24.duration_minutes,p)
        rows.append({"evaluation":"unseen_operator_2024","heldout_operator":op,"selected_model":name,"internal_cv_mae":cvmae,"params":json.dumps(pars,sort_keys=True),**m})
        pred24={"evaluation":"unseen_operator_2024","heldout_operator":op,"site_key":te24.site_key,"y_true":te24.duration_minutes,"y_pred":p,"selected_model":name};
        if "event_uid" in te24: pred24["event_uid"]=te24.event_uid
        preds.append(pd.DataFrame(pred24))
        if df2025 is not None:
            te25=df2025[df2025.operator==op].copy()
            if len(te25):
                p2=_inverse_y(est.predict(te25[features]),mode);m2=regression_metrics(te25.duration_minutes,p2)
                rows.append({"evaluation":"strict_temporal_plus_unseen_operator_2025","heldout_operator":op,"selected_model":name,"internal_cv_mae":cvmae,"params":json.dumps(pars,sort_keys=True),**m2})
                pred25={"evaluation":"strict_temporal_plus_unseen_operator_2025","heldout_operator":op,"site_key":te25.site_key,"y_true":te25.duration_minutes,"y_pred":p2,"selected_model":name};
                if "event_uid" in te25: pred25["event_uid"]=te25.event_uid
                preds.append(pd.DataFrame(pred25))
    out=pd.DataFrame(rows);out.to_csv(root/"06_results"/"cross_operator"/"leave_one_operator_out_metrics.csv",index=False)
    if preds: pd.concat(preds,ignore_index=True).to_csv(root/"06_results"/"cross_operator"/"leave_one_operator_out_predictions.csv",index=False)
    return out

