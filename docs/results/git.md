# Backtest: git

9 held-out windows, test dates 2023-06-15 to 2025-06-04, 180-day label horizon. Each window trains on the snapshot 180 days before its test date.

## Mean over windows (± standard deviation)

| Scorer | ROC-AUC | P@10 | P@20 | P@50 |
|---|---|---|---|---|
| **model** | 0.754 ± 0.060 | 0.689 ± 0.145 | 0.617 ± 0.175 | 0.500 ± 0.180 |
| churn_loc | 0.792 ± 0.051 | 0.633 ± 0.132 | 0.578 ± 0.154 | 0.527 ± 0.178 |
| recent_churn | 0.754 ± 0.039 | 0.578 ± 0.097 | 0.494 ± 0.107 | 0.400 ± 0.120 |
| loc | 0.791 ± 0.053 | 0.567 ± 0.132 | 0.572 ± 0.160 | 0.516 ± 0.188 |
| pagerank | 0.416 ± 0.051 | 0.167 ± 0.112 | 0.133 ± 0.071 | 0.093 ± 0.051 |

## Model minus baseline

Mean difference over windows, with a 95% paired-bootstrap interval over files. Wins count windows where the model scored higher; significant wins are windows whose own interval excludes zero.

| vs | Metric | Mean diff | 95% CI | Better / tied / worse | Significant better / worse |
|---|---|---|---|---|---|
| recent_churn | roc_auc | -0.000 | [-0.016, +0.015] | 4 / 0 / 5 | 4 / 2 |
| recent_churn | p@20 | +0.122 | [+0.028, +0.206] | 7 / 0 / 2 | 1 / 0 |
| churn_loc | roc_auc | -0.039 | [-0.052, -0.026] | 2 / 0 / 7 | 0 / 4 |
| churn_loc | p@20 | +0.039 | [-0.033, +0.106] | 5 / 0 / 4 | 0 / 0 |
| loc | roc_auc | -0.038 | [-0.052, -0.024] | 2 / 0 / 7 | 0 / 4 |
| loc | p@20 | +0.044 | [-0.033, +0.122] | 4 / 1 / 4 | 0 / 0 |

## Per window

| Test date | Files | Positives | Model AUC | Churn AUC | Churn+LOC AUC | Model P@20 | Churn P@20 | Churn+LOC P@20 |
|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | 866 | 64 (7%) | 0.846 | 0.792 | 0.867 | 0.65 | 0.40 | 0.40 |
| 2023-09-13 | 877 | 60 (7%) | 0.811 | 0.707 | 0.800 | 0.50 | 0.35 | 0.40 |
| 2023-12-12 | 882 | 68 (8%) | 0.751 | 0.686 | 0.788 | 0.45 | 0.40 | 0.55 |
| 2024-03-11 | 890 | 151 (17%) | 0.744 | 0.762 | 0.816 | 0.85 | 0.55 | 0.70 |
| 2024-06-09 | 897 | 244 (27%) | 0.736 | 0.736 | 0.785 | 0.90 | 0.70 | 0.80 |
| 2024-09-07 | 901 | 214 (24%) | 0.787 | 0.748 | 0.783 | 0.70 | 0.55 | 0.80 |
| 2024-12-06 | 910 | 108 (12%) | 0.645 | 0.784 | 0.712 | 0.40 | 0.50 | 0.50 |
| 2025-03-06 | 924 | 105 (11%) | 0.692 | 0.771 | 0.726 | 0.50 | 0.55 | 0.55 |
| 2025-06-04 | 932 | 58 (6%) | 0.771 | 0.797 | 0.851 | 0.60 | 0.45 | 0.50 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
