# Feature dictionary

The frozen full model uses **26 predictors**. The current event's duration, event stop time, event identifier and operator identity are explicitly excluded from the feature set.

## Rainfall and spatial features (11)

| Feature | Definition |
|---|---|
| `rain_mm_1h` | Total valid rainfall in the 1 hour ending at event start. |
| `rain_mm_3h` | Total valid rainfall in the 3 hours ending at event start. |
| `rain_mm_6h` | Total valid rainfall in the 6 hours ending at event start. |
| `rain_mm_12h` | Total valid rainfall in the 12 hours ending at event start. |
| `rain_mm_24h` | Total valid rainfall in the 24 hours ending at event start. |
| `rain_mm_48h` | Total valid rainfall in the 48 hours ending at event start. |
| `rain_peak_15m_mm` | Maximum valid 15-minute rainfall observation in the 48-hour antecedent window. |
| `antecedent_dry_hours` | Hours since the most recent 15-minute rainfall reading at or above 0.1 mm, capped at 168 hours. |
| `rain_recent_trend` | Rainfall total in the most recent 0–3 hours minus rainfall total in the preceding 3–6 hours; missing if either window has no valid readings. |
| `station_distance_km` | Distance from the EDM site to its primary linked rainfall station. |
| `rain_coverage_48h` | Fraction of expected 15-minute readings available in the 48-hour antecedent window, capped at 1.0. |

Primary rainfall eligibility requires `station_distance_km <= 20` and `rain_coverage_48h >= 0.75`.

## Temporal features (7)

| Feature | Definition |
|---|---|
| `month_sin` | Sine encoding of calendar month. |
| `month_cos` | Cosine encoding of calendar month. |
| `doy_sin` | Sine encoding of day of year using a 365.25-day cycle. |
| `doy_cos` | Cosine encoding of day of year using a 365.25-day cycle. |
| `hour_sin` | Sine encoding of event-start time of day. |
| `hour_cos` | Cosine encoding of event-start time of day. |
| `is_weekend` | Binary indicator for Saturday or Sunday at event start. |

## Historical/site-context features (8)

| Feature | Definition and leakage rule |
|---|---|
| `lag1_duration_minutes` | Duration of the most recent same-site event that had **already completed** by the current event start. An overlapping event cannot contribute its final duration. |
| `days_since_prev_event` | Time from the stop of the most recent completed same-site event to the current event start, in days. |
| `site_event_count_before` | Number of same-site events completed by the current event start. |
| `site_prior_median_duration` | Median duration across same-site events completed before the current event start. |
| `site_prior_mean_duration` | Mean duration across same-site events completed before the current event start. |
| `prior_year_spill_count` | Annual EDM spill count from year `t-1` joined to an event in year `t`. |
| `prior_year_total_duration_hours` | Annual EDM total duration from year `t-1` joined to an event in year `t`. |
| `prior_year_operability_percent` | Annual EDM monitor operability from year `t-1` joined to an event in year `t`. |

### Causal ordering guarantee

Within each site, events are ordered by start and stop time. Earlier-started events are held in a pending queue and become available to the historical aggregates only when their recorded stop time is at or before the start of the event being predicted. Prior-year annual features are joined from year `t-1` only. This prevents current-event, overlapping-event and future-year target leakage.
