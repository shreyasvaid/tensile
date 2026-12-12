# Backtest: redis

9 held-out windows, test dates 2023-06-15 to 2025-06-04, 180-day label horizon. Each window trains on the snapshot 180 days before its test date.

## Mean over windows (± standard deviation)

| Scorer | ROC-AUC | P@10 | P@20 | P@50 |
|---|---|---|---|---|
| **model** | 0.894 ± 0.077 | 0.789 ± 0.154 | 0.689 ± 0.114 | 0.487 ± 0.108 |
| churn_loc | 0.900 ± 0.053 | 0.700 ± 0.141 | 0.661 ± 0.086 | 0.449 ± 0.095 |
| recent_churn | 0.942 ± 0.023 | 0.678 ± 0.120 | 0.628 ± 0.067 | 0.482 ± 0.079 |
| loc | 0.906 ± 0.020 | 0.589 ± 0.105 | 0.644 ± 0.077 | 0.447 ± 0.074 |
| pagerank | 0.467 ± 0.027 | 0.167 ± 0.071 | 0.094 ± 0.053 | 0.073 ± 0.040 |

## Model minus baseline

Mean difference over windows, with a 95% paired-bootstrap interval over files. Wins count windows where the model scored higher; significant wins are windows whose own interval excludes zero.

| vs | Metric | Mean diff | 95% CI | Better / tied / worse | Significant better / worse |
|---|---|---|---|---|---|
| recent_churn | roc_auc | -0.049 | [-0.072, -0.027] | 3 / 0 / 6 | 1 / 3 |
| recent_churn | p@20 | +0.061 | [-0.022, +0.128] | 6 / 0 / 3 | 1 / 0 |
| churn_loc | roc_auc | -0.006 | [-0.030, +0.013] | 4 / 0 / 5 | 0 / 0 |
| churn_loc | p@20 | +0.028 | [-0.022, +0.094] | 4 / 3 / 2 | 1 / 0 |
| loc | roc_auc | -0.012 | [-0.037, +0.010] | 6 / 0 / 3 | 1 / 1 |
| loc | p@20 | +0.044 | [-0.006, +0.122] | 6 / 0 / 3 | 1 / 0 |

## Per window

| Test date | Files | Positives | Model AUC | Churn AUC | Churn+LOC AUC | Model P@20 | Churn P@20 | Churn+LOC P@20 |
|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | 492 | 35 (7%) | 0.897 | 0.892 | 0.902 | 0.75 | 0.65 | 0.75 |
| 2023-09-13 | 492 | 39 (8%) | 0.929 | 0.946 | 0.891 | 0.85 | 0.55 | 0.70 |
| 2023-12-12 | 497 | 34 (7%) | 0.899 | 0.961 | 0.916 | 0.80 | 0.65 | 0.70 |
| 2024-03-11 | 499 | 25 (5%) | 0.695 | 0.969 | 0.771 | 0.50 | 0.65 | 0.50 |
| 2024-06-09 | 503 | 25 (5%) | 0.928 | 0.951 | 0.921 | 0.55 | 0.50 | 0.55 |
| 2024-09-07 | 503 | 42 (8%) | 0.907 | 0.944 | 0.904 | 0.65 | 0.70 | 0.70 |
| 2024-12-06 | 507 | 47 (9%) | 0.898 | 0.952 | 0.900 | 0.65 | 0.70 | 0.75 |
| 2025-03-06 | 510 | 32 (6%) | 0.950 | 0.947 | 0.942 | 0.70 | 0.60 | 0.65 |
| 2025-06-04 | 518 | 33 (6%) | 0.943 | 0.920 | 0.955 | 0.75 | 0.65 | 0.65 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
