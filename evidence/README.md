# Executed evidence

This directory contains compact evidence from the completed full-data experiment. It is separated from the live pipeline output folders so that a fresh clone cannot mistake committed results for a newly completed run.

Included:

- temporal test metrics and site-clustered bootstrap confidence intervals;
- leave-one-operator-out transfer metrics;
- conformal uncertainty metrics and configuration;
- SHAP feature rankings and rank-stability statistic;
- feature-group ablation;
- anomaly/failure taxonomy summary;
- robustness/sensitivity results;
- EDA summary tables;
- frozen model/split control files and the original evidence manifest;
- model card.

Not included because of size or responsible-release considerations:

- raw official datasets;
- multi-gigabyte intermediate modelling tables;
- per-event prediction files;
- calibrated interval files;
- multi-gigabyte Random Forest binary;
- full event-level anomaly export.

The control manifest records hashes for the complete run, including large artefacts omitted from GitHub.
