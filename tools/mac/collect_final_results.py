#!/usr/bin/env python3
from __future__ import annotations
import csv, json, shutil, zipfile
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'FINAL_RESULTS_FOR_DISSERTATION'
if OUT.exists(): shutil.rmtree(OUT)
OUT.mkdir(parents=True)

FILES=[
 '06_results/eda/year_summary.csv','06_results/eda/operator_year_summary.csv','06_results/eda/missingness.csv','06_results/eda/numeric_descriptives.csv','06_results/eda/duration_distribution_log.png','06_results/eda/rain24_duration_scatter.png',
 '06_results/models/model_tuning_2024.csv','05_config/FROZEN_model_config.json',
 '06_results/temporal/temporal_2025_metrics.csv','06_results/temporal/temporal_2025_site_bootstrap_ci.csv',
 '06_results/cross_operator/leave_one_operator_out_metrics.csv',
 '06_results/uncertainty/cqr_2025_metrics.csv','06_results/uncertainty/cqr_config.json',
 '06_results/shap/explanation_stability.json','06_results/shap/feature_importance_2024_validation.csv','06_results/shap/feature_importance_2025_test.csv',
 '06_results/ablation/feature_group_ablation_2025.csv',
 '06_results/anomaly/failure_taxonomy_summary.csv',
 '06_results/robustness/sensitivity_robustness_results.csv',
 '09_logs/qa_event_summary.csv','09_logs/annual_qa_summary.csv','09_logs/rainfall_station_linkage_summary.csv','09_logs/rainfall_feature_coverage_summary.csv','09_logs/hydrology_readings_acquisition.csv','09_logs/hydrology_acquisition_summary.json','02_interim/rainfall_readings_summary.csv',
 '08_manifests/experimental_splits.lock.json','08_manifests/frozen_model_artifacts.lock.json','08_manifests/result_evidence_manifest.csv','08_manifests/raw_file_manifest.csv',
 '11_artifact/model_cards/MODEL_CARD.md','07_reports/execution_status.json','07_reports/execution_status.csv'
]
index=[]
for rel in FILES:
    src=ROOT/rel
    if not src.exists(): continue
    dst=OUT/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
    index.append({'relative_path':rel,'bytes':src.stat().st_size})

# Preserve a manageable sample of event-level anomaly cases rather than duplicating a potentially huge file.
an=ROOT/'06_results/anomaly/statistically_atypical_rainfall_duration_relationships.csv'
if an.exists():
    try:
        d=pd.read_csv(an,low_memory=False)
        sort_col='absolute_error_minutes' if 'absolute_error_minutes' in d.columns else None
        if sort_col: d=d.sort_values(sort_col,ascending=False)
        sample=d.head(250)
        p=OUT/'06_results/anomaly/top_250_atypical_cases.csv'; p.parent.mkdir(parents=True,exist_ok=True); sample.to_csv(p,index=False)
        index.append({'relative_path':str(p.relative_to(OUT)),'bytes':p.stat().st_size})
    except Exception as e:
        (OUT/'ANOMALY_SAMPLE_ERROR.txt').write_text(repr(e))

pd.DataFrame(index).to_csv(OUT/'RESULTS_INDEX.csv',index=False)

def table(rel,max_rows=50):
    p=ROOT/rel
    if not p.exists(): return f'Not generated: {rel}'
    try:
        d=pd.read_csv(p,low_memory=False).head(max_rows)
        return '```\n'+d.to_string(index=False)+'\n```'
    except Exception as e: return f'Could not render {rel}: {e!r}'

def jtext(rel):
    p=ROOT/rel
    if not p.exists(): return f'Not generated: {rel}'
    try: return '```json\n'+json.dumps(json.loads(p.read_text()),indent=2)+'\n```'
    except Exception as e: return f'Could not render {rel}: {e!r}'

summary=[
 '# EDM-Reliability — Final Results Summary', '',
 f'Generated UTC: {datetime.now(timezone.utc).isoformat()}', '',
 'This is an automatically generated evidence summary. Numerical statements for the dissertation should be checked against the underlying CSV/JSON artefacts in this folder.', '',
 '## 2024→2025 temporal generalisation', table('06_results/temporal/temporal_2025_metrics.csv'), '',
 '## Site-clustered bootstrap confidence intervals', table('06_results/temporal/temporal_2025_site_bootstrap_ci.csv'), '',
 '## Leave-one-operator-out transfer', table('06_results/cross_operator/leave_one_operator_out_metrics.csv'), '',
 '## Calibrated predictive uncertainty', table('06_results/uncertainty/cqr_2025_metrics.csv'), '',
 '## Explainability stability', jtext('06_results/shap/explanation_stability.json'), '',
 '## Feature-group ablations', table('06_results/ablation/feature_group_ablation_2025.csv'), '',
 '## Failure/anomaly taxonomy', table('06_results/anomaly/failure_taxonomy_summary.csv'), '',
 '## Robustness/sensitivity', table('06_results/robustness/sensitivity_robustness_results.csv'), '',
 '## Rainfall coverage', table('09_logs/rainfall_feature_coverage_summary.csv'), '',
 '## Interpretation boundary',
 'An anomaly means a statistically atypical rainfall–duration relationship or an event outside the calibrated prediction interval. It is not evidence of illegality, regulatory breach, sewage volume, pollution load, or causality.'
]
(OUT/'FINAL_RESULTS_SUMMARY.md').write_text('\n'.join(summary),encoding='utf-8')
zip_path=ROOT/'EDM_Reliability_RESULTS_FOR_DISSERTATION.zip'
zip_path.unlink(missing_ok=True)
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in OUT.rglob('*'):
        if p.is_file(): z.write(p,p.relative_to(OUT.parent))
print(f'Created {OUT}')
print(f'Created {zip_path}')
