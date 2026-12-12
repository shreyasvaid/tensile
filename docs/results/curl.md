# Backtest: curl

9 held-out windows, test dates 2023-06-15 to 2025-06-04, 180-day label horizon. Each window trains on the snapshot 180 days before its test date.

## Mean over windows (± standard deviation)

| Scorer | ROC-AUC | P@10 | P@20 | P@50 |
|---|---|---|---|---|
| **model** | 0.811 ± 0.049 | 0.967 ± 0.050 | 0.894 ± 0.104 | 0.751 ± 0.147 |
| churn_loc | 0.849 ± 0.038 | 0.978 ± 0.044 | 0.933 ± 0.056 | 0.800 ± 0.092 |
| recent_churn | 0.782 ± 0.057 | 0.889 ± 0.093 | 0.844 ± 0.113 | 0.738 ± 0.097 |
| loc | 0.847 ± 0.039 | 0.944 ± 0.088 | 0.911 ± 0.042 | 0.804 ± 0.098 |
| pagerank | 0.354 ± 0.030 | 0.267 ± 0.112 | 0.256 ± 0.116 | 0.196 ± 0.102 |

## Model minus baseline

Mean difference over windows, with a 95% paired-bootstrap interval over files. Wins count windows where the model scored higher; significant wins are windows whose own interval excludes zero.

| vs | Metric | Mean diff | 95% CI | Better / tied / worse | Significant better / worse |
|---|---|---|---|---|---|
| recent_churn | roc_auc | +0.029 | [+0.016, +0.043] | 6 / 0 / 3 | 5 / 1 |
| recent_churn | p@20 | +0.050 | [-0.022, +0.106] | 6 / 3 / 0 | 0 / 0 |
| churn_loc | roc_auc | -0.038 | [-0.046, -0.028] | 1 / 0 / 8 | 0 / 5 |
| churn_loc | p@20 | -0.039 | [-0.089, +0.000] | 2 / 4 / 3 | 0 / 1 |
| loc | roc_auc | -0.036 | [-0.045, -0.027] | 2 / 0 / 7 | 0 / 5 |
| loc | p@20 | -0.017 | [-0.072, +0.033] | 4 / 2 / 3 | 0 / 0 |

## Per window

| Test date | Files | Positives | Model AUC | Churn AUC | Churn+LOC AUC | Model P@20 | Churn P@20 | Churn+LOC P@20 |
|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | 553 | 100 (18%) | 0.839 | 0.846 | 0.897 | 0.80 | 0.80 | 0.95 |
| 2023-09-13 | 558 | 109 (20%) | 0.707 | 0.777 | 0.862 | 0.70 | 0.65 | 0.95 |
| 2023-12-12 | 565 | 102 (18%) | 0.777 | 0.735 | 0.809 | 0.80 | 0.80 | 0.90 |
| 2024-03-11 | 578 | 140 (24%) | 0.816 | 0.746 | 0.814 | 0.90 | 0.70 | 0.85 |
| 2024-06-09 | 583 | 123 (21%) | 0.836 | 0.808 | 0.839 | 0.95 | 0.95 | 0.95 |
| 2024-09-07 | 583 | 121 (21%) | 0.829 | 0.758 | 0.832 | 0.95 | 0.90 | 0.85 |
| 2024-12-06 | 583 | 188 (32%) | 0.881 | 0.839 | 0.903 | 1.00 | 0.95 | 1.00 |
| 2025-03-06 | 594 | 184 (31%) | 0.819 | 0.848 | 0.881 | 1.00 | 0.95 | 1.00 |
| 2025-06-04 | 603 | 271 (45%) | 0.796 | 0.683 | 0.803 | 0.95 | 0.90 | 0.95 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
