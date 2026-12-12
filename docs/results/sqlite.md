# Backtest: sqlite

9 held-out windows, test dates 2023-06-15 to 2025-06-04, 180-day label horizon. Each window trains on the snapshot 180 days before its test date.

## Mean over windows (± standard deviation)

| Scorer | ROC-AUC | P@10 | P@20 | P@50 |
|---|---|---|---|---|
| **model** | 0.865 ± 0.016 | 0.933 ± 0.087 | 0.861 ± 0.074 | 0.627 ± 0.042 |
| churn_loc | 0.851 ± 0.028 | 0.933 ± 0.071 | 0.800 ± 0.094 | 0.638 ± 0.039 |
| recent_churn | 0.864 ± 0.025 | 0.867 ± 0.112 | 0.794 ± 0.081 | 0.618 ± 0.050 |
| loc | 0.839 ± 0.029 | 0.933 ± 0.050 | 0.772 ± 0.057 | 0.629 ± 0.018 |
| pagerank | 0.486 ± 0.022 | 0.200 ± 0.071 | 0.189 ± 0.070 | 0.136 ± 0.052 |

## Model minus baseline

Mean difference over windows, with a 95% paired-bootstrap interval over files. Wins count windows where the model scored higher; significant wins are windows whose own interval excludes zero.

| vs | Metric | Mean diff | 95% CI | Better / tied / worse | Significant better / worse |
|---|---|---|---|---|---|
| recent_churn | roc_auc | +0.001 | [-0.010, +0.013] | 6 / 0 / 3 | 0 / 1 |
| recent_churn | p@20 | +0.067 | [-0.006, +0.128] | 7 / 2 / 0 | 0 / 0 |
| churn_loc | roc_auc | +0.014 | [+0.001, +0.027] | 7 / 0 / 2 | 0 / 0 |
| churn_loc | p@20 | +0.061 | [-0.011, +0.094] | 6 / 3 / 0 | 0 / 0 |
| loc | roc_auc | +0.026 | [+0.012, +0.040] | 7 / 0 / 2 | 1 / 0 |
| loc | p@20 | +0.089 | [+0.017, +0.139] | 8 / 1 / 0 | 0 / 0 |

## Per window

| Test date | Files | Positives | Model AUC | Churn AUC | Churn+LOC AUC | Model P@20 | Churn P@20 | Churn+LOC P@20 |
|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | 361 | 61 (17%) | 0.878 | 0.874 | 0.854 | 0.80 | 0.80 | 0.80 |
| 2023-09-13 | 364 | 61 (17%) | 0.881 | 0.873 | 0.837 | 0.95 | 0.85 | 0.95 |
| 2023-12-12 | 366 | 60 (16%) | 0.877 | 0.857 | 0.844 | 0.90 | 0.80 | 0.75 |
| 2024-03-11 | 369 | 58 (16%) | 0.860 | 0.853 | 0.853 | 0.75 | 0.60 | 0.70 |
| 2024-06-09 | 370 | 55 (15%) | 0.868 | 0.864 | 0.872 | 0.80 | 0.80 | 0.70 |
| 2024-09-07 | 371 | 54 (15%) | 0.866 | 0.827 | 0.896 | 0.80 | 0.75 | 0.70 |
| 2024-12-06 | 366 | 68 (19%) | 0.872 | 0.888 | 0.857 | 0.90 | 0.85 | 0.90 |
| 2025-03-06 | 364 | 63 (17%) | 0.859 | 0.905 | 0.856 | 0.90 | 0.85 | 0.85 |
| 2025-06-04 | 360 | 67 (19%) | 0.827 | 0.834 | 0.791 | 0.95 | 0.85 | 0.85 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
