from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .utils import project_root


def run_eda(df:pd.DataFrame) -> dict:
    root=project_root(); outdir=root/"06_results"/"eda"; outdir.mkdir(parents=True,exist_ok=True)
    d=df.copy();
    summary=d.groupby("event_year").agg(events=("duration_minutes","size"),sites=("site_key","nunique"),operators=("operator","nunique"),median_duration_min=("duration_minutes","median"),mean_duration_min=("duration_minutes","mean"),p90_duration_min=("duration_minutes",lambda x:x.quantile(.9)),p99_duration_min=("duration_minutes",lambda x:x.quantile(.99))).reset_index()
    summary.to_csv(outdir/"year_summary.csv",index=False)
    op=d.groupby(["event_year","operator"]).agg(events=("duration_minutes","size"),sites=("site_key","nunique"),median_duration_min=("duration_minutes","median"),mean_duration_min=("duration_minutes","mean")).reset_index();op.to_csv(outdir/"operator_year_summary.csv",index=False)
    miss=d.isna().mean().sort_values(ascending=False).rename("missing_fraction").reset_index().rename(columns={"index":"variable"});miss.to_csv(outdir/"missingness.csv",index=False)
    num=[c for c in ["duration_minutes","rain_mm_1h","rain_mm_3h","rain_mm_6h","rain_mm_12h","rain_mm_24h","rain_mm_48h","rain_peak_15m_mm","station_distance_km"] if c in d]
    d[num].describe(percentiles=[.01,.05,.25,.5,.75,.9,.95,.99]).T.to_csv(outdir/"numeric_descriptives.csv")
    # Figures use defaults so appearance is reproducible without hard-coded styling.
    fig,ax=plt.subplots(figsize=(8,5)); vals=np.log1p(d.duration_minutes.dropna().clip(lower=0));ax.hist(vals,bins=60);ax.set_xlabel("log1p event duration (minutes)");ax.set_ylabel("Events");ax.set_title("Storm-overflow duration distribution");fig.tight_layout();fig.savefig(outdir/"duration_distribution_log.png",dpi=180);plt.close(fig)
    if "rain_mm_24h" in d:
        samp=d[["rain_mm_24h","duration_minutes","event_year"]].dropna();
        if len(samp)>30000: samp=samp.sample(30000,random_state=2026)
        fig,ax=plt.subplots(figsize=(8,5));ax.scatter(samp.rain_mm_24h,np.log1p(samp.duration_minutes),s=8,alpha=.25);ax.set_xlabel("Antecedent rainfall 24h (mm)");ax.set_ylabel("log1p duration (minutes)");ax.set_title("Rainfall-duration relationship (descriptive)");fig.tight_layout();fig.savefig(outdir/"rain24_duration_scatter.png",dpi=180);plt.close(fig)
    return {"year_summary":summary,"operator_summary":op}
