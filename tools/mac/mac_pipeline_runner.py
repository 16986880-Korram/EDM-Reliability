#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
LOG_DIR=ROOT/'09_logs'; LOG_DIR.mkdir(parents=True,exist_ok=True)
MARKER_DIR=LOG_DIR/'mac_stage_markers'; MARKER_DIR.mkdir(parents=True,exist_ok=True)

STAGES=[
    ('acquire',['acquire'],[
        '01_raw/edm_detailed/2024 Detailed EDM Start-Stop Data.zip',
        '01_raw/edm_detailed/2025 Detailed EDM Start-Stop Data.zip',
        '01_raw/edm_annual/EDM_2020_Storm_Overflow_Annual_Return.zip',
        '01_raw/edm_annual/EDM_2021_Storm_Overflow_Annual_Return.zip',
        '01_raw/edm_annual/EDM_2022_Storm_Overflow_Annual_Return.zip',
        '01_raw/edm_annual/EDM_2023_Storm_Overflow_Annual_Return.zip',
        '01_raw/edm_annual/EDM_2024_Storm_Overflow_Annual_Return.zip',
        '01_raw/edm_annual/EDM_2025_Storm_Overflow_Annual_Return.zip']),
    ('canonicalise',['canonicalise'],[
        '02_interim/edm_events_canonical.csv','02_interim/edm_annual_canonical.csv','02_interim/edm_events_geocoded.csv']),
    ('rainfall',['rainfall','--download-hydrology'],[
        '01_raw/hydrology/rainfall_stations.json','02_interim/rainfall_readings_summary.csv','02_interim/events_with_rainfall_features.csv']),
    ('features-freeze',['features-freeze'],[
        '03_processed/model_dataset_all_years.csv','08_manifests/experimental_splits.lock.json',
        '03_processed/splits/train_2024.csv','03_processed/splits/validation_2024.csv',
        '03_processed/splits/calibration_2024.csv','03_processed/splits/LOCKED_test_2025.csv']),
    ('eda',['eda'],['06_results/eda/year_summary.csv','06_results/eda/operator_year_summary.csv']),
    ('model',['model'],['05_config/FROZEN_model_config.json','08_manifests/frozen_model_artifacts.lock.json','06_results/models/model_tuning_2024.csv']),
    ('temporal',['temporal'],['06_results/temporal/temporal_2025_metrics.csv','06_results/temporal/temporal_2025_site_bootstrap_ci.csv']),
    ('cross-operator',['cross-operator'],['06_results/cross_operator/leave_one_operator_out_metrics.csv']),
    ('uncertainty',['uncertainty'],['06_results/uncertainty/cqr_2025_metrics.csv','06_results/uncertainty/cqr_2025_intervals.csv']),
    ('explain',['explain'],['06_results/shap/explanation_stability.json','06_results/shap/feature_importance_2025_test.csv']),
    ('ablate',['ablate'],['06_results/ablation/feature_group_ablation_2025.csv']),
    ('anomaly',['anomaly'],['06_results/anomaly/statistically_atypical_rainfall_duration_relationships.csv','06_results/anomaly/failure_taxonomy_summary.csv']),
    ('robustness',['robustness'],['06_results/robustness/sensitivity_robustness_results.csv']),
    ('report',['report'],['11_artifact/model_cards/MODEL_CARD.md','08_manifests/result_evidence_manifest.csv']),
]

def nonempty(rel:str)->bool:
    p=ROOT/rel
    return p.exists() and p.is_file() and p.stat().st_size>0

def stage_complete(outputs:list[str])->bool:
    return bool(outputs) and all(nonempty(x) for x in outputs)

def marker(stage:str)->Path: return MARKER_DIR/f'{stage}.json'

def write_marker(stage,cmd,outputs):
    marker(stage).write_text(json.dumps({
        'stage':stage,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'command':cmd,'outputs':outputs
    },indent=2),encoding='utf-8')

def print_disk():
    usage=shutil.disk_usage(ROOT)
    print(f'[disk] free={usage.free/1024**3:.1f} GiB total={usage.total/1024**3:.1f} GiB',flush=True)
    if usage.free < 15*1024**3:
        raise RuntimeError('Less than 15 GiB free. Free disk space before starting the full-data run.')
    if usage.free < 25*1024**3:
        print('[disk] WARNING: less than 25 GiB free. 25+ GiB is recommended because the full-data run creates multi-GB intermediates and predictions.',flush=True)

def run(cmd:list[str],stage:str|None=None):
    pretty=' '.join(cmd)
    print(f'\n>>> {pretty}',flush=True)
    start=time.time()
    subprocess.run(cmd,cwd=ROOT,check=True)
    print(f'<<< completed {stage or pretty} ({(time.time()-start)/60:.1f} min)',flush=True)

def main():
    ap=argparse.ArgumentParser(description='Resumable Mac runner for the complete EDM-Reliability research pipeline')
    ap.add_argument('--restart-stage',choices=[s[0] for s in STAGES],help='Force this stage and all later stages to run again')
    ap.add_argument('--from-stage',choices=[s[0] for s in STAGES],help='Start checking/running from this stage')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    os.chdir(ROOT)
    print('EDM-Reliability — Mac full-data runner',flush=True)
    print(f'Project: {ROOT}',flush=True); print_disk()

    run([sys.executable,'run_pipeline.py','doctor'])

    start_index=0
    if args.from_stage:
        start_index=[s[0] for s in STAGES].index(args.from_stage)
    restart_index=None
    if args.restart_stage:
        restart_index=[s[0] for s in STAGES].index(args.restart_stage)
        for stage,_,_ in STAGES[restart_index:]: marker(stage).unlink(missing_ok=True)

    for i,(stage,subargs,outputs) in enumerate(STAGES):
        if i<start_index: continue
        complete=stage_complete(outputs)
        forced=restart_index is not None and i>=restart_index
        # Acquisition is cheap and doubles as a source-integrity check, so run it unless dry-run.
        if stage!='acquire' and complete and not forced:
            print(f'[resume] SKIP {stage}: expected outputs already present.',flush=True)
            if not marker(stage).exists(): write_marker(stage,['existing outputs'],outputs)
            continue
        cmd=[sys.executable,'run_pipeline.py',*subargs]
        if args.dry_run:
            print(f'[dry-run] {stage}: {" ".join(cmd)} | complete={complete}',flush=True); continue
        try:
            run(cmd,stage)
            missing=[x for x in outputs if not nonempty(x)]
            if missing:
                raise RuntimeError(f'Stage {stage} returned successfully but expected outputs are missing: {missing}')
            write_marker(stage,cmd,outputs); print_disk()
        except Exception as e:
            print(f'\nFAILED AT STAGE: {stage}',file=sys.stderr,flush=True)
            print(f'{type(e).__name__}: {e}',file=sys.stderr,flush=True)
            print('The run is resumable. Fix the reported issue, then run RUN_ON_MAC.command again; completed stages will be skipped.',file=sys.stderr,flush=True)
            raise

    if args.dry_run:
        print('\nDRY RUN COMPLETE — no scientific stages were executed.',flush=True)
        return

    run([sys.executable,'run_pipeline.py','status'])
    run([sys.executable,'tools/mac/collect_final_results.py'])
    print('\nALL PIPELINE STAGES COMPLETE.',flush=True)
    print(f'Curated dissertation outputs: {ROOT/"FINAL_RESULTS_FOR_DISSERTATION"}',flush=True)
    print(f'Curated ZIP: {ROOT/"EDM_Reliability_RESULTS_FOR_DISSERTATION.zip"}',flush=True)

if __name__=='__main__':
    main()
