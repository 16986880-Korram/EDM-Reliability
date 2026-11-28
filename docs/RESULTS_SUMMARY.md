# Executed results summary

These values are copied from the executed evidence files under `evidence/results/`.

## Locked 2025 temporal test

| Model | MAE (min) | RMSE (min) | Median AE (min) | R² |
|---|---:|---:|---:|---:|
| Global median | 106.19 | 862.17 | 6.95 | -0.014 |
| Strict prior-site median | 99.32 | 842.29 | **4.75** | 0.032 |
| Hist Gradient Boosting | 93.68 | 836.13 | 5.64 | 0.046 |
| LightGBM | **93.64** | 833.60 | 5.70 | 0.052 |
| Random Forest (pre-selected) | 93.95 | 840.67 | 5.92 | 0.036 |
| XGBoost | 94.67 | **827.15** | 5.93 | **0.067** |
| Ridge | 4.87e7 | 2.10e10 | 7.01 | -6.04e14 |

The Random Forest remained the primary model because it was selected by the pre-specified 2024 validation rule before the 2025 outcomes were inspected.

## Random Forest site-clustered bootstrap

- MAE: **93.95 min**, 95% CI **84.42–104.01**.
- RMSE: **840.67 min**, 95% CI **744.48–953.45**.
- Median AE: **5.92 min**, 95% CI **4.36–7.61**.
- R²: **0.036**, 95% CI **0.030–0.043**.
- Replicates: **1,000**, resampled by site.

## Cross-operator transfer

All ten strict 2025 unseen-operator folds selected XGBoost during their internal 2024-only selection. MAE ranged from **30.46 min (Wessex Water)** to **440.50 min (Thames Water)**, demonstrating substantial deployment-domain heterogeneity.

## Predictive uncertainty

Nominal 90% conformalized quantile intervals achieved **88.94% empirical coverage** overall on 599,740 events, with mean width **368.74 min** and median width **106.24 min**. Operator-level coverage and sharpness varied materially.

## Explainability and ablation

Feature-ranking stability between 2024 validation and the locked 2025 test was **Spearman ρ = 0.9945**. Site-history features dominated the leading attributions.

Ablation MAE:

- full 26-feature model: **93.95 min**;
- history only: **96.21 min**;
- rainfall + temporal: **106.72 min**;
- rainfall only: **108.48 min**.

## Robustness and failure boundary

Across five Random Forest seeds, MAE varied only from approximately **93.95 to 93.99 min**. Performance degraded sharply in the duration tail:

- longest 10%: MAE **801.11 min**, R² **-0.074**;
- longest 5%: MAE **1,452.74 min**, R² **-0.160**;
- longest 1%: MAE **4,718.14 min**, R² **-0.476**.

The evidence supports **conditional rather than universal transferability**.
