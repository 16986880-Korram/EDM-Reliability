# EDM-Reliability Model Card


## Intended use
Research evaluation of storm-overflow duration prediction reliability under temporal and cross-operator distribution shift.

## Out-of-scope uses
Do not use outputs as evidence of regulatory breach, illegality, pollution load, sewage volume, or causal attribution.

## Data
Official Environment Agency detailed EDM 2024-2025, lagged annual EDM context, and official rainfall/hydrology data. The detailed EDM publisher notes that these records have not undergone formal EA verification.

## Validation design
2024 development/tuning/calibration; cryptographically locked 2025 temporal test; leave-one-operator-out transfer; operator identity excluded as a predictor.

## Frozen model
Selected family: **random_forest**
Feature group: full
Target transform: log1p

## 2025 temporal results
```
                   model      n          mae         rmse  median_ae            r2
           global_median 599740 1.061924e+02 8.621694e+02   6.950000 -1.399007e-02
            month_median 599740 1.058642e+02 8.621488e+02   7.000000 -1.394162e-02
strict_prior_site_median 599740 9.931841e+01 8.422887e+02   4.750000  3.223384e-02
  hist_gradient_boosting 599740 9.368141e+01 8.361263e+02   5.641669  4.634280e-02
                lightgbm 599740 9.364407e+01 8.336017e+02   5.698925  5.209296e-02
           random_forest 599740 9.395245e+01 8.406706e+02   5.919281  3.594858e-02
                   ridge 599740 4.870516e+07 2.103584e+10   7.005279 -6.036262e+14
                 xgboost 599740 9.467154e+01 8.271503e+02   5.934838  6.670842e-02
```

## Cross-operator results
```
                               evaluation      heldout_operator selected_model  internal_cv_mae                                                                                                                                     params      n        mae        rmse  median_ae       r2
                     unseen_operator_2024         Anglian Water        xgboost       101.636318 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8} 115547  79.168659  305.845309   3.434988 0.086746
strict_temporal_plus_unseen_operator_2025         Anglian Water        xgboost       101.636318 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  28069  59.246438  201.671693   4.091278 0.118022
                     unseen_operator_2024 Dwr Cymru Welsh Water        xgboost        97.644379 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}   9944 113.137581  505.237684  17.397528 0.151392
strict_temporal_plus_unseen_operator_2025 Dwr Cymru Welsh Water        xgboost        97.644379 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}   3991 123.812868  537.339609  18.944464 0.075343
                     unseen_operator_2024    Northumbrian Water        xgboost        96.834910 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  53971 121.627464  856.638481  10.079995 0.045545
strict_temporal_plus_unseen_operator_2025    Northumbrian Water        xgboost        96.834910 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  21165  62.912877  406.092592   6.205490 0.075853
                     unseen_operator_2024    Severn Trent Water        xgboost        97.366087 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8} 203231 100.718488  672.850194   8.622012 0.083623
strict_temporal_plus_unseen_operator_2025    Severn Trent Water        xgboost        97.366087 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  76793 113.513360  669.462525  12.292573 0.048365
                     unseen_operator_2024      South West Water        xgboost        93.388931 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8} 179820 124.574655 1516.639475   3.490714 0.032436
strict_temporal_plus_unseen_operator_2025      South West Water        xgboost        93.388931 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8} 158268 104.457223 1114.118058   3.090591 0.053174
                     unseen_operator_2024        Southern Water        xgboost        93.049046 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  51972 210.199300 1905.615463   7.820216 0.039992
strict_temporal_plus_unseen_operator_2025        Southern Water        xgboost        93.049046 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  36799  97.248576  841.673494   4.234583 0.089274
                     unseen_operator_2024          Thames Water        xgboost        90.287264 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  23576 494.244149 3009.767317  50.615248 0.025152
strict_temporal_plus_unseen_operator_2025          Thames Water        xgboost        90.287264 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}   8780 440.498361 2249.636184  56.617552 0.047140
                     unseen_operator_2024      United Utilities        xgboost        97.745035 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8} 173683  98.992632  837.591714   9.416277 0.056848
strict_temporal_plus_unseen_operator_2025      United Utilities        xgboost        97.745035 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8} 134163  93.102827  693.382691  11.041231 0.067572
                     unseen_operator_2024          Wessex Water        xgboost       114.971050 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8} 299819  43.972308  642.081994   0.986751 0.066804
strict_temporal_plus_unseen_operator_2025          Wessex Water        xgboost       114.971050 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  79548  30.464950  481.082745   0.648600 0.068225
                     unseen_operator_2024       Yorkshire Water        xgboost        98.325428 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8} 131680  95.973557  805.029018   8.226712 0.059526
strict_temporal_plus_unseen_operator_2025       Yorkshire Water        xgboost        98.325428 {"model__colsample_bytree": 0.8, "model__learning_rate": 0.07, "model__max_depth": 7, "model__n_estimators": 400, "model__subsample": 0.8}  52164  98.582912  641.357717  12.134540 0.075950
```

## Uncertainty results
```
   group                 value      n  coverage  mean_width  median_width  mean_interval_score
 overall                   all 599740  0.889377  368.737009    106.243820          1079.733606
operator         Anglian Water  28069  0.920339  277.938129     64.689579           374.878838
operator Dwr Cymru Welsh Water   3991  0.923077  529.209921    270.938033          1295.228704
operator    Northumbrian Water  21165  0.856697  355.436826    153.575329           739.610474
operator    Severn Trent Water  76793  0.890745  447.814536    212.838872          1223.741494
operator      South West Water 158268  0.895077  312.458833     52.393072          1344.153124
operator        Southern Water  36799  0.915079  495.036853    114.900213           977.476939
operator          Thames Water   8780  0.933371 1313.315289    853.058574          4968.413922
operator      United Utilities 134163  0.900032  430.822805    204.743072          1025.134497
operator          Wessex Water  79548  0.824622  102.404002      2.451226           387.808191
operator       Yorkshire Water  52164  0.909900  463.431713    218.218528          1179.459096
```

## Known limitations
Rain-gauge spatial mismatch, data-quality/schema differences, unmeasured hydraulic/network factors, observational rather than causal design, and possible degradation under distribution shift.
