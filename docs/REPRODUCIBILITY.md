# Reproducibility guide

## Environment

The executed experiment used Python 3.12 and the versions in `requirements-lock.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pytest -q
```

The curated release passes **38/38 automated tests**.

## Official data

Raw datasets are not committed. The project uses official Environment Agency sources recorded in `08_manifests/source_registry.csv`:

- detailed EDM start/stop data for 2024 and 2025;
- annual EDM returns for 2020–2025;
- Environment Agency hydrological/rainfall observations and station metadata.

The helper under `tools/official_data_downloader/` can acquire the EDM archives. The pipeline also records provenance and validates archive structure before scientific processing.

## Executed scientific configuration

The final experiment used the following documented compute amendment without changing the data, feature definitions, locked test, target or metrics:

- site-grouped CV folds: **3**;
- maximum main tuning candidates per model: **6**;
- maximum cross-operator candidates per model: **2**;
- Random Forest: **300 trees** in the searched grid;
- Histogram Gradient Boosting: **300 maximum iterations** in the searched grid;
- SHAP global explanation sample: **500 observations per evaluation split**, fixed seed.

The exact active values are in `05_config/project.yml` and `05_config/models.yml`. The frozen model selected during the executed run is preserved in `evidence/controls/FROZEN_model_config.json`.

## Full pipeline

After official inputs are available:

```bash
python run_pipeline.py doctor
python run_pipeline.py acquire
python run_pipeline.py canonicalise
python run_pipeline.py rainfall --download-hydrology
python run_pipeline.py features-freeze
python run_pipeline.py eda
python run_pipeline.py model
python run_pipeline.py temporal
python run_pipeline.py cross-operator
python run_pipeline.py uncertainty
python run_pipeline.py explain
python run_pipeline.py ablate
python run_pipeline.py anomaly
python run_pipeline.py robustness
python run_pipeline.py report
```

On macOS, `tools/mac/mac_pipeline_runner.py` provides a resumable stage runner.

## Evaluation protocol

The executed split was chronological:

| Split | Year | Rows | Role |
|---|---:|---:|---|
| Training | 2024 | 745,945 | Model fitting |
| Validation | 2024 | 248,649 | Chronological model selection |
| Calibration | 2024 | 248,649 | Conformal calibration |
| Locked test | 2025 | 599,740 | Final temporal evaluation |

The 2025 outcomes were not used for model fitting, hyperparameter tuning, conformal calibration or primary model selection. Historical event features remain sequentially available at prediction time: an earlier event contributes only after it has completed.

## Cross-operator interpretation

Leave-one-operator-out evaluation excludes the target operator from model fitting and excludes operator identity from predictors. The held-out operator may still have its own causally available lagged site history. The experiment therefore measures parameter transfer to an unseen operator **with historical site context**, not a completely cold-start operator with no previous observations.

## Evidence versus live outputs

`evidence/` contains the compact, executed dissertation evidence. Large raw data, intermediate tables, per-event prediction files and multi-gigabyte model binaries are deliberately not stored in GitHub. The original full-run hashes are retained in `evidence/controls/` for traceability.
