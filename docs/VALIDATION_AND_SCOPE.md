# Validation, leakage controls and interpretation scope

## Software validation

The curated release passes **38/38 automated tests**. The suite covers, among other contracts:

- official-source acquisition status;
- schema regressions for operator-specific EDM formats;
- rainfall missingness and streaming calculations;
- vectorised rainfall feature equivalence;
- temporal/history leakage controls;
- Mac/pandas compatibility;
- metrics and synthetic end-to-end execution.

## Preprocessing controls

Model preprocessing is contained inside each fitted scikit-learn-style pipeline. Missing numeric values are median-imputed with missingness indicators. Ridge additionally standardises predictors. The target is fitted on `log1p(duration)` and predictions are returned to minutes using a bounded inverse transform.

## Leakage controls

- rainfall windows include readings at or before event start only;
- current duration and event stop are not predictors;
- same-site history uses only events already completed at prediction time;
- annual site summaries are joined from the previous year only;
- 2024 is used for development, validation and conformal calibration;
- 2025 is locked for final temporal evaluation;
- operator identity is excluded from the transferable feature set.

## Ridge diagnostic

The extreme Ridge errors are not caused by an omitted scaler or imputer. Ridge uses median imputation, missingness indicators and `StandardScaler`. Instability was already present across the three 2024 grouped-CV folds and the chronological 2024 validation set. Rare linear extrapolations on the transformed target scale become extremely large when mapped back through the exponential inverse transform. The failed linear benchmark is therefore retained rather than hidden.

## Interpretation boundary

The anomaly component identifies **statistically atypical rainfall–duration relationships** or events outside calibrated prediction intervals. It does not establish regulatory breach, illegality, sewage volume, pollution load, environmental harm or causality.
