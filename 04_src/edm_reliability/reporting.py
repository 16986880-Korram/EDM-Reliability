from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from .utils import project_root, read_json, write_json, sha256_file


def _read_if(path):
    p=project_root()/path
    return pd.read_csv(p) if p.exists() else None

def generate_model_card() -> Path:
    root=project_root(); fr=read_json(root/"05_config"/"FROZEN_model_config.json") if (root/"05_config"/"FROZEN_model_config.json").exists() else {}
    temp=_read_if("06_results/temporal/temporal_2025_metrics.csv"); cross=_read_if("06_results/cross_operator/leave_one_operator_out_metrics.csv"); unc=_read_if("06_results/uncertainty/cqr_2025_metrics.csv")
    lines=["# EDM-Reliability Model Card","",f"Generated: {datetime.now(timezone.utc).isoformat()}","",
           "## Intended use","Research evaluation of storm-overflow duration prediction reliability under temporal and cross-operator distribution shift.","",
           "## Out-of-scope uses","Do not use outputs as evidence of regulatory breach, illegality, pollution load, sewage volume, or causal attribution.","",
           "## Data","Official Environment Agency detailed EDM 2024-2025, lagged annual EDM context, and official rainfall/hydrology data. The detailed EDM publisher notes that these records have not undergone formal EA verification.","",
           "## Validation design","2024 development/tuning/calibration; cryptographically locked 2025 temporal test; leave-one-operator-out transfer; operator identity excluded as a predictor.",""]
    if fr: lines += ["## Frozen model",f"Selected family: **{fr.get('selected_model')}**",f"Feature group: {fr.get('feature_group')}",f"Target transform: {fr.get('target_transform')}",""]
    if temp is not None: lines += ["## 2025 temporal results","```",temp.to_string(index=False),"```",""]
    else: lines += ["## 2025 temporal results","Not generated: full official data pipeline has not completed in this runtime.",""]
    if cross is not None: lines += ["## Cross-operator results","```",cross.to_string(index=False),"```",""]
    if unc is not None: lines += ["## Uncertainty results","```",unc.to_string(index=False),"```",""]
    lines += ["## Known limitations","Rain-gauge spatial mismatch, data-quality/schema differences, unmeasured hydraulic/network factors, observational rather than causal design, and possible degradation under distribution shift."]
    p=root/"11_artifact"/"model_cards"/"MODEL_CARD.md";p.write_text("\n".join(lines),encoding="utf-8");return p

def generate_evidence_index() -> Path:
    root=project_root(); files=[]
    for p in sorted((root/"06_results").rglob("*")):
        if p.is_file(): files.append({"relative_path":str(p.relative_to(root)),"bytes":p.stat().st_size,"sha256":sha256_file(p)})
    pd.DataFrame(files,columns=["relative_path","bytes","sha256"]).to_csv(root/"08_manifests"/"result_evidence_manifest.csv",index=False)
    return root/"08_manifests"/"result_evidence_manifest.csv"
