#!/usr/bin/env python3
from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"04_src"))
from edm_reliability import pipeline
from edm_reliability.acquisition_status import write_status
from edm_reliability.acquisition_status import print_status
from edm_reliability.acquire import raw_hashes
from edm_reliability.preflight import run_doctor
from edm_reliability.utils import ensure_project_layout


def main():
    ap=argparse.ArgumentParser(description="EDM-Reliability reproducible pipeline")
    ap.add_argument("command",choices=["doctor","acquire","canonicalise","rainfall","features-freeze","eda","model","temporal","cross-operator","uncertainty","explain","ablate","anomaly","robustness","report","hash-raw","status","all"])
    ap.add_argument("--download-hydrology",dest="download_hydrology",action="store_true",help="Download required official EA Hydrology API historical rainfall windows")
    ap.add_argument("--download-rainfall-archives",dest="download_hydrology",action="store_true",help=argparse.SUPPRESS)
    ap.add_argument("--force-lock",action="store_true",help="Replace experimental split lock; use only with documented reason")
    args=ap.parse_args(); ensure_project_layout()
    if args.command=="doctor":
        print(run_doctor(require_data=False).to_string(index=False))
    elif args.command=="acquire":
        log=pipeline.phase_acquire()
        cols=[c for c in ["source_id","resource_name","status","transfer_status","error"] if c in log.columns]
        print("ACQUIRE COMPLETE")
        if len(log): print(log[cols].to_string(index=False))
    elif args.command=="canonicalise":
        ev,annual=pipeline.phase_canonicalise()
        print("CANONICALISE COMPLETE")
        print(f"canonical_event_rows={len(ev):,}")
        print(f"canonical_annual_rows={len(annual):,}")
        if {"source_year","operator"}.issubset(ev.columns):
            print(f"operator_year_combinations={ev[["source_year","operator"]].drop_duplicates().shape[0]}")
    elif args.command=="rainfall":
        rf=pipeline.phase_rainfall(args.download_hydrology)
        print("RAINFALL COMPLETE")
        print(f"events_with_rainfall_features={len(rf):,}")
        if "rainfall_primary_usable" in rf.columns:
            print(f"rainfall_primary_usable={int(rf['rainfall_primary_usable'].fillna(False).sum()):,}")
    elif args.command=="features-freeze":
        df=pipeline.phase_features_and_freeze(args.force_lock)
        print("FEATURES-FREEZE COMPLETE")
        print(f"model_dataset_rows={len(df):,}")
    elif args.command=="eda": pipeline.phase_eda()
    elif args.command=="model": pipeline.phase_models()
    elif args.command=="temporal": pipeline.phase_temporal()
    elif args.command=="cross-operator": pipeline.phase_cross_operator()
    elif args.command=="uncertainty": pipeline.phase_uncertainty()
    elif args.command=="explain": pipeline.phase_explain()
    elif args.command=="ablate": pipeline.phase_ablation()
    elif args.command=="anomaly": pipeline.phase_anomaly()
    elif args.command=="robustness": pipeline.phase_robustness()
    elif args.command=="report": pipeline.phase_report()
    elif args.command=="hash-raw": raw_hashes()
    elif args.command=="status": print_status()
    elif args.command=="all":
        pipeline.phase_acquire();pipeline.phase_canonicalise();pipeline.phase_rainfall(args.download_hydrology);pipeline.phase_features_and_freeze(args.force_lock);pipeline.phase_eda();pipeline.phase_models();pipeline.phase_temporal();pipeline.phase_cross_operator();pipeline.phase_uncertainty();pipeline.phase_explain();pipeline.phase_ablation();pipeline.phase_anomaly();pipeline.phase_robustness();pipeline.phase_report()
    write_status()

if __name__=="__main__": main()
