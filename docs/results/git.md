# Backtest: git

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.748 ± 0.063 | 0.635 ± 0.078 | 0.733 ± 0.132 | 0.633 ± 0.164 | 0.487 ± 0.194 |
| `logreg_log` | 0.755 ± 0.063 | 0.641 ± 0.083 | 0.589 ± 0.215 | 0.561 ± 0.222 | 0.458 ± 0.157 |
| `hgb` | 0.747 ± 0.055 | 0.645 ± 0.070 | 0.522 ± 0.228 | 0.506 ± 0.186 | 0.429 ± 0.166 |
| `logreg@3` | 0.762 ± 0.061 | 0.645 ± 0.079 | 0.667 ± 0.187 | 0.617 ± 0.190 | 0.507 ± 0.203 |
| `logreg_log@3` | 0.773 ± 0.064 | 0.654 ± 0.084 | 0.700 ± 0.166 | 0.600 ± 0.180 | 0.500 ± 0.195 |
| `hgb@3` | 0.752 ± 0.044 | 0.640 ± 0.062 | 0.567 ± 0.180 | 0.489 ± 0.178 | 0.464 ± 0.173 |
| `logreg:+h_recent_churn,c_loc` | 0.792 ± 0.051 | 0.691 ± 0.066 | 0.633 ± 0.132 | 0.578 ± 0.154 | 0.527 ± 0.178 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.799 ± 0.046 | 0.694 ± 0.060 | 0.733 ± 0.112 | 0.672 ± 0.168 | 0.542 ± 0.167 |
| `hgb@3:+h_recent_churn,c_loc` | 0.768 ± 0.034 | 0.667 ± 0.047 | 0.689 ± 0.190 | 0.639 ± 0.162 | 0.496 ± 0.130 |
| `recent_churn` | 0.754 ± 0.039 | 0.643 ± 0.043 | 0.578 ± 0.097 | 0.494 ± 0.107 | 0.400 ± 0.120 |
| `loc` | 0.791 ± 0.053 | 0.690 ± 0.067 | 0.567 ± 0.132 | 0.572 ± 0.160 | 0.516 ± 0.188 |
| `pagerank` | 0.416 ± 0.051 | 0.477 ± 0.052 | 0.167 ± 0.112 | 0.133 ± 0.071 | 0.093 ± 0.051 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.774 ± 0.043 | 0.669 ± 0.043 | 0.760 ± 0.114 | 0.660 ± 0.134 | 0.524 ± 0.188 |
| `logreg_log` | 0.783 ± 0.030 | 0.674 ± 0.041 | 0.600 ± 0.235 | 0.590 ± 0.210 | 0.476 ± 0.163 |
| `hgb` | 0.764 ± 0.047 | 0.672 ± 0.045 | 0.580 ± 0.228 | 0.530 ± 0.175 | 0.448 ± 0.193 |
| `logreg@3` | 0.783 ± 0.037 | 0.678 ± 0.055 | 0.700 ± 0.212 | 0.700 ± 0.180 | 0.544 ± 0.220 |
| `logreg_log@3` | 0.798 ± 0.039 | 0.691 ± 0.059 | 0.720 ± 0.217 | 0.640 ± 0.227 | 0.520 ± 0.227 |
| `hgb@3` | 0.761 ± 0.023 | 0.667 ± 0.033 | 0.620 ± 0.148 | 0.500 ± 0.162 | 0.460 ± 0.181 |
| `logreg:+h_recent_churn,c_loc` | 0.811 ± 0.033 | 0.717 ± 0.044 | 0.680 ± 0.148 | 0.570 ± 0.179 | 0.520 ± 0.207 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.815 ± 0.033 | 0.718 ± 0.043 | 0.700 ± 0.100 | 0.620 ± 0.202 | 0.548 ± 0.208 |
| `hgb@3:+h_recent_churn,c_loc` | 0.771 ± 0.027 | 0.677 ± 0.037 | 0.640 ± 0.230 | 0.610 ± 0.210 | 0.512 ± 0.159 |
| `recent_churn` | 0.736 ± 0.042 | 0.624 ± 0.042 | 0.600 ± 0.122 | 0.480 ± 0.144 | 0.356 ± 0.093 |
| `loc` | 0.814 ± 0.032 | 0.722 ± 0.042 | 0.580 ± 0.179 | 0.540 ± 0.198 | 0.532 ± 0.223 |
| `pagerank` | 0.394 ± 0.023 | 0.456 ± 0.028 | 0.160 ± 0.089 | 0.120 ± 0.057 | 0.092 ± 0.041 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.715 ± 0.074 | 0.593 ± 0.098 | 0.700 ± 0.163 | 0.600 ± 0.212 | 0.440 ± 0.219 |
| `logreg_log` | 0.720 ± 0.080 | 0.600 ± 0.110 | 0.575 ± 0.222 | 0.525 ± 0.263 | 0.435 ± 0.171 |
| `hgb` | 0.725 ± 0.062 | 0.612 ± 0.088 | 0.450 ± 0.238 | 0.475 ± 0.222 | 0.405 ± 0.149 |
| `logreg@3` | 0.737 ± 0.080 | 0.603 ± 0.092 | 0.625 ± 0.171 | 0.512 ± 0.165 | 0.460 ± 0.202 |
| `logreg_log@3` | 0.742 ± 0.081 | 0.608 ± 0.095 | 0.675 ± 0.096 | 0.550 ± 0.108 | 0.475 ± 0.178 |
| `hgb@3` | 0.742 ± 0.065 | 0.607 ± 0.079 | 0.500 ± 0.216 | 0.475 ± 0.222 | 0.470 ± 0.189 |
| `logreg:+h_recent_churn,c_loc` | 0.768 ± 0.063 | 0.659 ± 0.081 | 0.575 ± 0.096 | 0.588 ± 0.144 | 0.535 ± 0.164 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.779 ± 0.056 | 0.664 ± 0.071 | 0.775 ± 0.126 | 0.737 ± 0.103 | 0.535 ± 0.129 |
| `hgb@3:+h_recent_churn,c_loc` | 0.765 ± 0.046 | 0.654 ± 0.059 | 0.750 ± 0.129 | 0.675 ± 0.087 | 0.475 ± 0.100 |
| `recent_churn` | 0.775 ± 0.021 | 0.666 ± 0.035 | 0.550 ± 0.058 | 0.513 ± 0.048 | 0.455 ± 0.140 |
| `loc` | 0.763 ± 0.065 | 0.650 ± 0.076 | 0.550 ± 0.058 | 0.613 ± 0.111 | 0.495 ± 0.165 |
| `pagerank` | 0.442 ± 0.068 | 0.504 ± 0.067 | 0.175 ± 0.150 | 0.150 ± 0.091 | 0.095 ± 0.068 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | -0.006 | [-0.022, +0.009] | 5 / 4 | 2 / 2 |
| `logreg` | `recent_churn` | AUC | changed | -0.008 | [-0.027, +0.010] | 5 / 4 | 2 / 2 |
| `logreg` | `recent_churn` | P@20 | +0.139 | [+0.039, +0.211] | 7 / 2 | 1 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.044 | [-0.058, -0.032] | 1 / 8 | 0 / 4 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.056 | [-0.071, -0.040] | 0 / 9 | 0 / 5 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.056 | [-0.033, +0.128] | 5 / 3 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | +0.002 | [-0.013, +0.017] | 6 / 3 | 2 / 2 |
| `logreg_log` | `recent_churn` | AUC | changed | -0.002 | [-0.020, +0.017] | 7 / 2 | 2 / 2 |
| `logreg_log` | `recent_churn` | P@20 | +0.067 | [-0.022, +0.156] | 4 / 3 | 1 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.037 | [-0.049, -0.025] | 0 / 9 | 0 / 4 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.050 | [-0.064, -0.037] | 0 / 9 | 0 / 4 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.017 | [-0.083, +0.061] | 3 / 4 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | -0.007 | [-0.022, +0.008] | 3 / 6 | 3 / 2 |
| `hgb` | `recent_churn` | AUC | changed | +0.003 | [-0.017, +0.021] | 7 / 2 | 2 / 2 |
| `hgb` | `recent_churn` | P@20 | +0.011 | [-0.072, +0.100] | 3 / 3 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.046 | [-0.058, -0.034] | 0 / 9 | 0 / 6 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.046 | [-0.060, -0.030] | 0 / 9 | 0 / 3 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.072 | [-0.161, +0.011] | 2 / 7 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | +0.009 | [-0.006, +0.023] | 7 / 2 | 4 / 2 |
| `logreg@3` | `recent_churn` | AUC | changed | +0.002 | [-0.016, +0.022] | 6 / 3 | 4 / 2 |
| `logreg@3` | `recent_churn` | P@20 | +0.122 | [+0.022, +0.206] | 6 / 2 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.030 | [-0.041, -0.017] | 1 / 8 | 0 / 4 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.046 | [-0.060, -0.032] | 2 / 7 | 0 / 4 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.039 | [-0.039, +0.106] | 4 / 4 | 1 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | +0.020 | [+0.006, +0.033] | 7 / 2 | 6 / 2 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.011 | [-0.008, +0.029] | 7 / 2 | 4 / 2 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.106 | [+0.022, +0.189] | 7 / 1 | 1 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.019 | [-0.028, -0.009] | 3 / 6 | 0 / 2 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.037 | [-0.050, -0.026] | 1 / 8 | 0 / 4 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.022 | [-0.050, +0.100] | 5 / 3 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.025 | [-0.035, -0.016] | 0 / 9 | 0 / 3 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.040 | [-0.052, -0.029] | 1 / 8 | 0 / 4 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.072 | [-0.133, +0.000] | 2 / 5 | 0 / 1 |
| `hgb@3` | `recent_churn` | ROC-AUC | -0.001 | [-0.016, +0.014] | 6 / 3 | 1 / 2 |
| `hgb@3` | `recent_churn` | AUC | changed | -0.003 | [-0.022, +0.018] | 6 / 3 | 1 / 2 |
| `hgb@3` | `recent_churn` | P@20 | -0.006 | [-0.083, +0.100] | 5 / 4 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.040 | [-0.052, -0.028] | 1 / 8 | 0 / 5 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.051 | [-0.066, -0.035] | 0 / 9 | 0 / 5 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.089 | [-0.156, +0.011] | 3 / 6 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | -0.016 | [-0.029, -0.002] | 2 / 7 | 0 / 1 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | -0.026 | [-0.044, -0.010] | 1 / 8 | 0 / 2 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | -0.150 | [-0.211, -0.050] | 0 / 7 | 0 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.045 | [+0.032, +0.057] | 7 / 2 | 7 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.051 | [+0.035, +0.067] | 7 / 2 | 7 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.178 | [+0.089, +0.250] | 8 / 0 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.007 | [+0.004, +0.009] | 8 / 1 | 4 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.003 | [-0.001, +0.007] | 6 / 3 | 3 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.094 | [+0.033, +0.156] | 8 / 1 | 1 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.015 | [-0.001, +0.029] | 7 / 2 | 2 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.024 | [+0.006, +0.042] | 7 / 2 | 1 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.144 | [+0.050, +0.228] | 8 / 1 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.024 | [-0.033, -0.014] | 2 / 7 | 0 / 4 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.024 | [-0.036, -0.011] | 2 / 7 | 0 / 3 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.061 | [-0.022, +0.128] | 7 / 2 | 0 / 0 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | -0.061 | [-0.086, -0.038] | 1 / 3 | 0 / 2 |
| `logreg` | `recent_churn` | AUC | changed | -0.073 | [-0.104, -0.043] | 1 / 3 | 0 / 2 |
| `logreg` | `recent_churn` | P@20 | +0.087 | [-0.050, +0.225] | 2 / 2 | 1 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.054 | [-0.073, -0.034] | 0 / 4 | 0 / 2 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.066 | [-0.089, -0.043] | 0 / 4 | 0 / 3 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.012 | [-0.125, +0.125] | 2 / 2 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | -0.055 | [-0.077, -0.035] | 1 / 3 | 0 / 2 |
| `logreg_log` | `recent_churn` | AUC | changed | -0.065 | [-0.092, -0.038] | 2 / 2 | 0 / 2 |
| `logreg_log` | `recent_churn` | P@20 | +0.012 | [-0.112, +0.163] | 1 / 3 | 1 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.048 | [-0.066, -0.029] | 0 / 4 | 0 / 2 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.058 | [-0.078, -0.037] | 0 / 4 | 0 / 2 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.063 | [-0.175, +0.050] | 1 / 3 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | -0.050 | [-0.072, -0.031] | 0 / 4 | 0 / 2 |
| `hgb` | `recent_churn` | AUC | changed | -0.053 | [-0.079, -0.030] | 2 / 2 | 0 / 2 |
| `hgb` | `recent_churn` | P@20 | -0.038 | [-0.162, +0.113] | 2 / 2 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.043 | [-0.061, -0.026] | 0 / 4 | 0 / 3 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.046 | [-0.069, -0.025] | 0 / 4 | 0 / 1 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.113 | [-0.237, +0.012] | 1 / 3 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | -0.039 | [-0.060, -0.016] | 2 / 2 | 1 / 2 |
| `logreg@3` | `recent_churn` | AUC | changed | -0.063 | [-0.093, -0.031] | 1 / 3 | 1 / 2 |
| `logreg@3` | `recent_churn` | P@20 | -0.000 | [-0.113, +0.162] | 1 / 2 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.031 | [-0.050, -0.015] | 1 / 3 | 0 / 3 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.056 | [-0.076, -0.037] | 1 / 3 | 0 / 3 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.075 | [-0.188, +0.050] | 0 / 3 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | -0.033 | [-0.055, -0.013] | 2 / 2 | 1 / 2 |
| `logreg_log@3` | `recent_churn` | AUC | changed | -0.058 | [-0.088, -0.028] | 2 / 2 | 0 / 2 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.037 | [-0.087, +0.200] | 3 / 1 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.026 | [-0.039, -0.014] | 1 / 3 | 0 / 2 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.051 | [-0.068, -0.036] | 0 / 4 | 0 / 3 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.038 | [-0.138, +0.075] | 1 / 2 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.036 | [-0.050, -0.025] | 0 / 4 | 0 / 2 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.056 | [-0.074, -0.040] | 0 / 4 | 0 / 3 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.188 | [-0.275, -0.075] | 0 / 4 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | -0.033 | [-0.054, -0.011] | 2 / 2 | 0 / 2 |
| `hgb@3` | `recent_churn` | AUC | changed | -0.059 | [-0.093, -0.028] | 1 / 3 | 0 / 2 |
| `hgb@3` | `recent_churn` | P@20 | -0.038 | [-0.150, +0.125] | 2 / 2 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.026 | [-0.042, -0.011] | 1 / 3 | 0 / 2 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.052 | [-0.074, -0.031] | 0 / 4 | 0 / 2 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.113 | [-0.238, +0.012] | 1 / 3 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | -0.023 | [-0.040, -0.004] | 1 / 3 | 0 / 1 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | -0.047 | [-0.070, -0.023] | 0 / 4 | 0 / 2 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | -0.200 | [-0.312, -0.062] | 0 / 3 | 0 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.003 | [-0.014, +0.023] | 2 / 2 | 2 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | -0.002 | [-0.026, +0.022] | 2 / 2 | 2 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.225 | [+0.100, +0.363] | 4 / 0 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.010 | [+0.006, +0.014] | 4 / 0 | 3 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.005 | [-0.000, +0.011] | 3 / 1 | 2 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.150 | [+0.062, +0.225] | 4 / 0 | 1 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.010 | [-0.032, +0.010] | 2 / 2 | 0 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | -0.012 | [-0.040, +0.015] | 2 / 2 | 0 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.162 | [+0.037, +0.300] | 4 / 0 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.003 | [-0.018, +0.011] | 2 / 2 | 0 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.005 | [-0.022, +0.013] | 2 / 2 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.087 | [-0.038, +0.200] | 3 / 1 | 0 / 0 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg` AUC | `logreg_log` AUC | `hgb` AUC | `logreg@3` AUC | `logreg_log@3` AUC | `hgb@3` AUC | `logreg:+h_recent_churn,c_loc` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC | `hgb@3:+h_recent_churn,c_loc` AUC | `recent_churn` AUC | `loc` AUC | `pagerank` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 866 | 64 (7%) | 454 | 0.832 | 0.833 | 0.840 | 0.838 | 0.854 | 0.801 | 0.867 | 0.871 | 0.818 | 0.792 | 0.867 | 0.409 |
| 2023-09-13 | select | 877 | 60 (7%) | 387 | 0.809 | 0.786 | 0.759 | 0.759 | 0.777 | 0.746 | 0.800 | 0.799 | 0.758 | 0.707 | 0.807 | 0.423 |
| 2023-12-12 | select | 882 | 68 (8%) | 439 | 0.754 | 0.766 | 0.752 | 0.742 | 0.752 | 0.748 | 0.788 | 0.791 | 0.752 | 0.686 | 0.785 | 0.392 |
| 2024-03-11 | select | 890 | 151 (17%) | 496 | 0.733 | 0.772 | 0.759 | 0.794 | 0.817 | 0.746 | 0.816 | 0.818 | 0.772 | 0.762 | 0.816 | 0.381 |
| 2024-06-09 | select | 897 | 244 (27%) | 567 | 0.743 | 0.759 | 0.710 | 0.781 | 0.791 | 0.763 | 0.785 | 0.795 | 0.755 | 0.736 | 0.797 | 0.365 |
| 2024-09-07 | confirm | 901 | 214 (24%) | 529 | 0.776 | 0.775 | 0.743 | 0.795 | 0.786 | 0.773 | 0.783 | 0.788 | 0.763 | 0.748 | 0.782 | 0.358 |
| 2024-12-06 | confirm | 910 | 108 (12%) | 457 | 0.625 | 0.619 | 0.647 | 0.657 | 0.657 | 0.659 | 0.712 | 0.736 | 0.719 | 0.784 | 0.706 | 0.487 |
| 2025-03-06 | confirm | 924 | 105 (11%) | 442 | 0.683 | 0.694 | 0.713 | 0.679 | 0.694 | 0.728 | 0.726 | 0.735 | 0.749 | 0.771 | 0.717 | 0.506 |
| 2025-06-04 | confirm | 932 | 58 (6%) | 401 | 0.774 | 0.793 | 0.796 | 0.815 | 0.832 | 0.809 | 0.851 | 0.855 | 0.828 | 0.797 | 0.846 | 0.417 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
