# EDM-Reliability

**Reliable and Transferable Machine Learning for Storm-Overflow Duration Modelling: Temporal Generalisation, Cross-Operator Transfer and Rainfall-Conditioned Anomaly Detection using England's Event-Level EDM Data**

EDM-Reliability is a reproducible research pipeline for testing whether storm-overflow duration models trained on English 2024 Event Duration Monitoring (EDM) data remain useful in a later year and when transferred to wastewater operators excluded from model fitting.

The contribution is a **reliability evaluation framework**, not a new prediction algorithm. It combines provenance-controlled data engineering, leakage-safe rainfall and site-history features, a locked future-year test, leave-one-operator-out transfer, predictive uncertainty, SHAP stability, ablation, failure analysis and sensitivity testing.

## Research question

> How reliably do models trained on 2024 English EDM events generalise to 2025 and to unseen wastewater operators when estimating storm-overflow event duration?

## Evaluation design

```mermaid
flowchart TD
    A[Official EA EDM + Hydrology data] --> B[Canonicalisation and QA]
    B --> C[Rainfall linkage]
    C --> D[Leakage-safe 26-feature dataset]
    D --> E[2024 training]
    E --> F[2024 chronological validation]
    F --> G[Model freeze]
    D --> H[2024 calibration]
    G --> I[Locked 2025 temporal test]
    G --> J[Leave-one-operator-out transfer]
    H --> K[CQR calibration]
    K --> I
    I --> L[SHAP, ablation, failure and robustness analysis]
```

2024 contains the development, model-selection and calibration partitions. The final temporal test contains **599,740 2025 events** and is not used for model selection.

## Headline results

| Evidence | Executed result |
|---|---:|
| Locked 2025 test size | **599,740 events** |
| Pre-selected Random Forest MAE | **93.95 min** |
| Random Forest median absolute error | **5.92 min** |
| Random Forest R² | **0.036** |
| Lowest 2025 MAE | **LightGBM, 93.64 min** |
| Highest 2025 R² | **XGBoost, 0.067** |
| Nominal 90% CQR empirical coverage | **88.94%** |
| SHAP ranking stability, 2024→2025 | **Spearman ρ = 0.9945** |
| Strict unseen-operator 2025 MAE range | **30.46–440.50 min** |
| History-only ablation MAE | **96.21 min** |
| Rainfall-only ablation MAE | **108.48 min** |
| Longest 1% duration MAE | **4,718.14 min** |
| Automated validation | **38/38 tests pass** |

The central finding is **conditional rather than universal transferability**: aggregate and typical-event performance remains useful, but reliability varies substantially by operator and deteriorates sharply for extreme-duration events.

## Leakage-safe feature design

The full model contains **26 predictors**:

- 11 rainfall/spatial features;
- 7 temporal features;
- 8 historical/site-context features.

Same-site historical duration statistics use only events that had already **completed** before the event being predicted started. Prior-year annual EDM variables are joined from `t-1` only. The current target, current stop time, event identifier and operator identity are not part of the feature set.

See [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) for the complete feature dictionary.

## Repository structure

```text
04_src/edm_reliability/        research implementation
05_config/                     executed scientific configuration
08_manifests/                  official source registry and schema expectations
10_tests/                      automated software/scientific-contract tests
tools/                         acquisition and resumable execution helpers
docs/                          methodology and reproducibility documentation
evidence/                      compact evidence from the completed experiment
run_pipeline.py                stage-oriented command-line entry point
requirements-lock.txt          locked Python environment
```

Raw and intermediate data are intentionally excluded. They are reproducible from official sources and are too large for a clean GitHub artefact.

## Quick software validation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pytest -q
```

Expected result for this release:

```text
38 passed
```

## Reproducing the scientific pipeline

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). The full-data experiment is computationally intensive and requires the official EDM and hydrology inputs; GitHub Actions runs the software/synthetic validation suite rather than the multi-million-row national experiment.

## Executed evidence

The compact result package under [`evidence/`](evidence/) is deliberately separated from live pipeline outputs. Key files include:

- [`evidence/results/temporal/temporal_2025_metrics.csv`](evidence/results/temporal/temporal_2025_metrics.csv)
- [`evidence/results/cross_operator/leave_one_operator_out_metrics.csv`](evidence/results/cross_operator/leave_one_operator_out_metrics.csv)
- [`evidence/results/uncertainty/cqr_2025_metrics.csv`](evidence/results/uncertainty/cqr_2025_metrics.csv)
- [`evidence/results/shap/explanation_stability.json`](evidence/results/shap/explanation_stability.json)
- [`evidence/results/ablation/feature_group_ablation_2025.csv`](evidence/results/ablation/feature_group_ablation_2025.csv)
- [`evidence/results/robustness/sensitivity_robustness_results.csv`](evidence/results/robustness/sensitivity_robustness_results.csv)
- [`evidence/controls/FROZEN_model_config.json`](evidence/controls/FROZEN_model_config.json)

A readable interpretation is provided in [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md).

## Responsible interpretation

This project models recorded EDM event duration. It **does not** estimate sewage volume, pollution load, ecological harm, causality or legal/regulatory compliance. An anomaly means only a statistically atypical rainfall–duration relationship or an observation outside a calibrated prediction interval.

## Data provenance

Only official primary data are used for the core experiment. Dataset/resource identifiers, publisher URLs, licences and acquisition notes are recorded in [`08_manifests/source_registry.csv`](08_manifests/source_registry.csv). Unofficial mirrors are not required for reproduction.

## Further documentation

- [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) — all 26 model features and causal timing rules
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — environment, data acquisition, executed settings and commands
- [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) — main executed findings
- [`docs/VALIDATION_AND_SCOPE.md`](docs/VALIDATION_AND_SCOPE.md) — tests, leakage controls, Ridge diagnostic and interpretation boundary
- [`evidence/MODEL_CARD.md`](evidence/MODEL_CARD.md) — intended and prohibited uses
