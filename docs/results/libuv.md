# Backtest: libuv

9 held-out windows, test dates 2023-06-15 to 2025-06-04, 180-day label horizon. Each window trains on the snapshot 180 days before its test date.

## Mean over windows (± standard deviation)

| Scorer | ROC-AUC | P@10 | P@20 | P@50 |
|---|---|---|---|---|
| **model** | 0.824 ± 0.085 | 0.456 ± 0.088 | 0.344 ± 0.063 | 0.193 ± 0.045 |
| churn_loc | 0.879 ± 0.040 | 0.522 ± 0.097 | 0.361 ± 0.055 | 0.233 ± 0.066 |
| recent_churn | 0.872 ± 0.041 | 0.500 ± 0.150 | 0.361 ± 0.111 | 0.227 ± 0.060 |
| loc | 0.888 ± 0.049 | 0.511 ± 0.145 | 0.356 ± 0.058 | 0.236 ± 0.064 |
| pagerank | 0.464 ± 0.046 | 0.156 ± 0.124 | 0.094 ± 0.063 | 0.038 ± 0.025 |

## Model minus baseline

Mean difference over windows, with a 95% paired-bootstrap interval over files. Wins count windows where the model scored higher; significant wins are windows whose own interval excludes zero.

| vs | Metric | Mean diff | 95% CI | Better / tied / worse | Significant better / worse |
|---|---|---|---|---|---|
| recent_churn | roc_auc | -0.048 | [-0.085, -0.013] | 2 / 0 / 7 | 0 / 1 |
| recent_churn | p@20 | -0.017 | [-0.067, +0.039] | 3 / 2 / 4 | 0 / 0 |
| churn_loc | roc_auc | -0.055 | [-0.090, -0.018] | 2 / 0 / 7 | 0 / 2 |
| churn_loc | p@20 | -0.017 | [-0.056, +0.033] | 2 / 3 / 4 | 0 / 0 |
| loc | roc_auc | -0.063 | [-0.099, -0.027] | 1 / 0 / 8 | 0 / 2 |
| loc | p@20 | -0.011 | [-0.067, +0.039] | 3 / 1 / 5 | 0 / 0 |

## Per window

| Test date | Files | Positives | Model AUC | Churn AUC | Churn+LOC AUC | Model P@20 | Churn P@20 | Churn+LOC P@20 |
|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | 152 | 10 (7%) | 0.856 | 0.893 | 0.892 | 0.30 | 0.30 | 0.30 |
| 2023-09-13 | 152 | 17 (11%) | 0.812 | 0.855 | 0.841 | 0.40 | 0.55 | 0.35 |
| 2023-12-12 | 152 | 15 (10%) | 0.705 | 0.825 | 0.843 | 0.30 | 0.35 | 0.40 |
| 2024-03-11 | 152 | 7 (5%) | 0.958 | 0.944 | 0.961 | 0.30 | 0.25 | 0.30 |
| 2024-06-09 | 152 | 18 (12%) | 0.728 | 0.809 | 0.860 | 0.35 | 0.35 | 0.40 |
| 2024-09-07 | 152 | 19 (12%) | 0.794 | 0.881 | 0.864 | 0.35 | 0.55 | 0.35 |
| 2024-12-06 | 153 | 9 (6%) | 0.846 | 0.861 | 0.842 | 0.25 | 0.30 | 0.30 |
| 2025-03-06 | 153 | 11 (7%) | 0.937 | 0.911 | 0.910 | 0.45 | 0.30 | 0.40 |
| 2025-06-04 | 153 | 14 (9%) | 0.784 | 0.869 | 0.899 | 0.40 | 0.30 | 0.45 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
