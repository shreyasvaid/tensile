# Backtest: libuv

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.832 ± 0.071 | 0.686 ± 0.138 | 0.511 ± 0.060 | 0.328 ± 0.044 | 0.213 ± 0.057 |
| `logreg_log` | 0.854 ± 0.057 | 0.700 ± 0.131 | 0.489 ± 0.078 | 0.361 ± 0.049 | 0.224 ± 0.065 |
| `hgb` | 0.830 ± 0.068 | 0.646 ± 0.097 | 0.400 ± 0.132 | 0.367 ± 0.061 | 0.211 ± 0.049 |
| `logreg@3` | 0.852 ± 0.069 | 0.707 ± 0.147 | 0.500 ± 0.122 | 0.367 ± 0.079 | 0.222 ± 0.062 |
| `logreg_log@3` | 0.867 ± 0.067 | 0.724 ± 0.147 | 0.500 ± 0.166 | 0.417 ± 0.115 | 0.222 ± 0.060 |
| `hgb@3` | 0.857 ± 0.061 | 0.694 ± 0.126 | 0.467 ± 0.141 | 0.367 ± 0.083 | 0.216 ± 0.053 |
| `logreg:+h_recent_churn,c_loc` | 0.879 ± 0.040 | 0.677 ± 0.127 | 0.522 ± 0.097 | 0.361 ± 0.055 | 0.233 ± 0.066 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.897 ± 0.045 | 0.699 ± 0.137 | 0.511 ± 0.078 | 0.378 ± 0.075 | 0.233 ± 0.059 |
| `hgb@3:+h_recent_churn,c_loc` | 0.841 ± 0.046 | 0.612 ± 0.104 | 0.389 ± 0.145 | 0.306 ± 0.092 | 0.213 ± 0.065 |
| `recent_churn` | 0.872 ± 0.041 | 0.698 ± 0.118 | 0.500 ± 0.150 | 0.361 ± 0.111 | 0.227 ± 0.060 |
| `loc` | 0.888 ± 0.049 | 0.676 ± 0.149 | 0.511 ± 0.145 | 0.356 ± 0.058 | 0.236 ± 0.064 |
| `pagerank` | 0.464 ± 0.046 | 0.446 ± 0.051 | 0.156 ± 0.124 | 0.094 ± 0.063 | 0.038 ± 0.025 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.828 ± 0.079 | 0.678 ± 0.156 | 0.480 ± 0.045 | 0.320 ± 0.027 | 0.216 ± 0.062 |
| `logreg_log` | 0.851 ± 0.065 | 0.684 ± 0.147 | 0.500 ± 0.071 | 0.340 ± 0.022 | 0.228 ± 0.081 |
| `hgb` | 0.843 ± 0.074 | 0.631 ± 0.092 | 0.360 ± 0.167 | 0.370 ± 0.057 | 0.216 ± 0.057 |
| `logreg@3` | 0.848 ± 0.080 | 0.682 ± 0.178 | 0.500 ± 0.122 | 0.350 ± 0.050 | 0.220 ± 0.066 |
| `logreg_log@3` | 0.870 ± 0.075 | 0.708 ± 0.182 | 0.520 ± 0.179 | 0.400 ± 0.127 | 0.224 ± 0.068 |
| `hgb@3` | 0.872 ± 0.066 | 0.698 ± 0.155 | 0.480 ± 0.084 | 0.380 ± 0.091 | 0.224 ± 0.061 |
| `logreg:+h_recent_churn,c_loc` | 0.879 ± 0.050 | 0.650 ± 0.154 | 0.520 ± 0.110 | 0.350 ± 0.050 | 0.236 ± 0.073 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.887 ± 0.059 | 0.663 ± 0.173 | 0.500 ± 0.071 | 0.360 ± 0.074 | 0.232 ± 0.069 |
| `hgb@3:+h_recent_churn,c_loc` | 0.857 ± 0.057 | 0.609 ± 0.145 | 0.340 ± 0.114 | 0.310 ± 0.042 | 0.232 ± 0.069 |
| `recent_churn` | 0.865 ± 0.054 | 0.677 ± 0.153 | 0.520 ± 0.164 | 0.360 ± 0.114 | 0.224 ± 0.061 |
| `loc` | 0.880 ± 0.063 | 0.646 ± 0.179 | 0.520 ± 0.192 | 0.340 ± 0.055 | 0.236 ± 0.073 |
| `pagerank` | 0.454 ± 0.061 | 0.440 ± 0.071 | 0.160 ± 0.152 | 0.090 ± 0.082 | 0.036 ± 0.033 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.836 ± 0.073 | 0.695 ± 0.136 | 0.550 ± 0.058 | 0.338 ± 0.063 | 0.210 ± 0.058 |
| `logreg_log` | 0.859 ± 0.054 | 0.718 ± 0.127 | 0.475 ± 0.096 | 0.387 ± 0.063 | 0.220 ± 0.049 |
| `hgb` | 0.815 ± 0.067 | 0.666 ± 0.112 | 0.450 ± 0.058 | 0.362 ± 0.075 | 0.205 ± 0.044 |
| `logreg@3` | 0.858 ± 0.065 | 0.738 ± 0.116 | 0.500 ± 0.141 | 0.388 ± 0.111 | 0.225 ± 0.066 |
| `logreg_log@3` | 0.862 ± 0.068 | 0.743 ± 0.112 | 0.475 ± 0.171 | 0.438 ± 0.111 | 0.220 ± 0.059 |
| `hgb@3` | 0.839 ± 0.057 | 0.689 ± 0.101 | 0.450 ± 0.208 | 0.350 ± 0.082 | 0.205 ± 0.047 |
| `logreg:+h_recent_churn,c_loc` | 0.879 ± 0.032 | 0.711 ± 0.091 | 0.525 ± 0.096 | 0.375 ± 0.065 | 0.230 ± 0.068 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.908 ± 0.022 | 0.744 ± 0.070 | 0.525 ± 0.096 | 0.400 ± 0.082 | 0.235 ± 0.055 |
| `hgb@3:+h_recent_churn,c_loc` | 0.820 ± 0.012 | 0.614 ± 0.029 | 0.450 ± 0.173 | 0.300 ± 0.141 | 0.190 ± 0.060 |
| `recent_churn` | 0.881 ± 0.022 | 0.724 ± 0.065 | 0.475 ± 0.150 | 0.363 ± 0.125 | 0.230 ± 0.068 |
| `loc` | 0.898 ± 0.032 | 0.714 ± 0.115 | 0.500 ± 0.082 | 0.375 ± 0.065 | 0.235 ± 0.062 |
| `pagerank` | 0.475 ± 0.021 | 0.455 ± 0.015 | 0.150 ± 0.100 | 0.100 ± 0.041 | 0.040 ± 0.016 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | -0.040 | [-0.072, -0.009] | 2 / 7 | 0 / 0 |
| `logreg` | `recent_churn` | AUC | changed | -0.012 | [-0.061, +0.038] | 4 / 5 | 1 / 1 |
| `logreg` | `recent_churn` | P@20 | -0.033 | [-0.078, +0.028] | 3 / 4 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.047 | [-0.095, -0.005] | 2 / 7 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.009 | [-0.047, +0.067] | 5 / 4 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.033 | [-0.078, +0.022] | 1 / 5 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | -0.018 | [-0.046, +0.009] | 3 / 6 | 0 / 0 |
| `logreg_log` | `recent_churn` | AUC | changed | +0.002 | [-0.050, +0.052] | 5 / 4 | 1 / 1 |
| `logreg_log` | `recent_churn` | P@20 | -0.000 | [-0.050, +0.056] | 4 / 2 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.025 | [-0.066, +0.015] | 1 / 8 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.023 | [-0.025, +0.075] | 7 / 2 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.000 | [-0.056, +0.044] | 2 / 3 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | -0.042 | [-0.069, -0.014] | 1 / 8 | 0 / 2 |
| `hgb` | `recent_churn` | AUC | changed | -0.052 | [-0.103, +0.002] | 2 / 7 | 0 / 1 |
| `hgb` | `recent_churn` | P@20 | +0.006 | [-0.056, +0.056] | 4 / 2 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.049 | [-0.092, -0.007] | 1 / 8 | 0 / 2 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.031 | [-0.088, +0.027] | 3 / 6 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.061, +0.056] | 4 / 2 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | -0.020 | [-0.051, +0.012] | 4 / 5 | 1 / 0 |
| `logreg@3` | `recent_churn` | AUC | changed | +0.009 | [-0.047, +0.057] | 5 / 4 | 0 / 0 |
| `logreg@3` | `recent_churn` | P@20 | +0.006 | [-0.050, +0.072] | 4 / 4 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.027 | [-0.068, +0.018] | 2 / 7 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.030 | [-0.026, +0.090] | 6 / 3 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.045, +0.067] | 3 / 3 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | -0.006 | [-0.036, +0.023] | 5 / 4 | 1 / 0 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.026 | [-0.023, +0.082] | 5 / 4 | 3 / 0 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.056 | [-0.017, +0.111] | 5 / 2 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.012 | [-0.053, +0.031] | 5 / 4 | 1 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.047 | [-0.007, +0.111] | 6 / 3 | 2 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.056 | [-0.011, +0.094] | 5 / 1 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.030 | [-0.061, -0.001] | 5 / 4 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.025 | [-0.026, +0.071] | 6 / 3 | 2 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.039 | [-0.022, +0.072] | 4 / 0 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | -0.015 | [-0.039, +0.010] | 4 / 5 | 0 / 1 |
| `hgb@3` | `recent_churn` | AUC | changed | -0.004 | [-0.057, +0.045] | 6 / 3 | 0 / 0 |
| `hgb@3` | `recent_churn` | P@20 | +0.006 | [-0.044, +0.078] | 5 / 4 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.022 | [-0.060, +0.021] | 2 / 7 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.017 | [-0.041, +0.078] | 7 / 2 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.050, +0.072] | 4 / 4 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | +0.016 | [-0.007, +0.038] | 5 / 4 | 1 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | +0.082 | [+0.035, +0.129] | 8 / 1 | 2 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | +0.061 | [+0.006, +0.106] | 7 / 2 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.025 | [+0.005, +0.045] | 8 / 1 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.001 | [-0.045, +0.048] | 6 / 3 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.017 | [-0.028, +0.078] | 4 / 3 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.018 | [+0.001, +0.045] | 6 / 2 | 2 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.022 | [-0.004, +0.050] | 5 / 4 | 2 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.011, +0.061] | 4 / 3 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.031 | [-0.056, -0.008] | 2 / 7 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | -0.087 | [-0.138, -0.036] | 0 / 9 | 0 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | -0.056 | [-0.100, +0.017] | 0 / 4 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.038 | [-0.074, +0.001] | 1 / 8 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.066 | [-0.120, -0.010] | 2 / 7 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.056 | [-0.100, +0.006] | 1 / 7 | 0 / 1 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | -0.044 | [-0.100, +0.005] | 1 / 3 | 0 / 0 |
| `logreg` | `recent_churn` | AUC | changed | -0.029 | [-0.116, +0.057] | 1 / 3 | 0 / 1 |
| `logreg` | `recent_churn` | P@20 | -0.025 | [-0.100, +0.075] | 2 / 2 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.042 | [-0.120, +0.039] | 1 / 3 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.015 | [-0.103, +0.078] | 1 / 3 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.038 | [-0.113, +0.050] | 1 / 3 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | -0.021 | [-0.074, +0.022] | 1 / 3 | 0 / 0 |
| `logreg_log` | `recent_churn` | AUC | changed | -0.005 | [-0.090, +0.067] | 2 / 2 | 1 / 1 |
| `logreg_log` | `recent_churn` | P@20 | +0.025 | [-0.062, +0.100] | 2 / 1 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.020 | [-0.093, +0.067] | 1 / 3 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.008 | [-0.078, +0.091] | 2 / 2 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.013 | [-0.075, +0.087] | 1 / 1 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | -0.066 | [-0.119, -0.019] | 0 / 4 | 0 / 1 |
| `hgb` | `recent_churn` | AUC | changed | -0.058 | [-0.120, +0.015] | 1 / 3 | 0 / 1 |
| `hgb` | `recent_churn` | P@20 | +0.000 | [-0.075, +0.075] | 1 / 1 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.064 | [-0.147, +0.017] | 0 / 4 | 0 / 1 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.044 | [-0.129, +0.052] | 0 / 4 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.012 | [-0.100, +0.062] | 1 / 1 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | -0.023 | [-0.062, +0.016] | 2 / 2 | 0 / 0 |
| `logreg@3` | `recent_churn` | AUC | changed | +0.014 | [-0.058, +0.087] | 2 / 2 | 0 / 0 |
| `logreg@3` | `recent_churn` | P@20 | +0.025 | [-0.050, +0.113] | 2 / 2 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.021 | [-0.100, +0.067] | 1 / 3 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.028 | [-0.063, +0.121] | 3 / 1 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.012 | [-0.063, +0.100] | 1 / 2 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | -0.018 | [-0.057, +0.018] | 2 / 2 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.020 | [-0.038, +0.079] | 2 / 2 | 1 / 0 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.075 | [-0.012, +0.150] | 2 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.017 | [-0.098, +0.069] | 2 / 2 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.033 | [-0.052, +0.135] | 3 / 1 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.063 | [-0.013, +0.125] | 2 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.046 | [-0.099, -0.002] | 2 / 2 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.001 | [-0.066, +0.069] | 3 / 1 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.038 | [-0.050, +0.088] | 2 / 0 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | -0.042 | [-0.084, -0.006] | 1 / 3 | 0 / 1 |
| `hgb@3` | `recent_churn` | AUC | changed | -0.035 | [-0.115, +0.034] | 2 / 2 | 0 / 1 |
| `hgb@3` | `recent_churn` | P@20 | -0.013 | [-0.100, +0.087] | 2 / 2 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.040 | [-0.119, +0.042] | 0 / 4 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.021 | [-0.121, +0.083] | 3 / 1 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.113, +0.062] | 1 / 3 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | +0.019 | [-0.010, +0.049] | 2 / 2 | 1 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | +0.075 | [+0.016, +0.140] | 3 / 1 | 2 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | +0.050 | [-0.025, +0.113] | 3 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.028 | [-0.005, +0.059] | 4 / 0 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.020 | [-0.050, +0.086] | 3 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.038 | [-0.025, +0.125] | 2 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.029 | [-0.005, +0.087] | 3 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.034 | [-0.009, +0.086] | 3 / 1 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.025 | [-0.025, +0.088] | 1 / 1 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.061 | [-0.101, -0.024] | 0 / 4 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | -0.110 | [-0.189, -0.027] | 0 / 4 | 0 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | -0.062 | [-0.137, +0.038] | 0 / 3 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.059 | [-0.128, +0.020] | 0 / 4 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.096 | [-0.202, +0.005] | 1 / 3 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.075 | [-0.162, +0.025] | 1 / 3 | 0 / 1 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg` AUC | `logreg_log` AUC | `hgb` AUC | `logreg@3` AUC | `logreg_log@3` AUC | `hgb@3` AUC | `logreg:+h_recent_churn,c_loc` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC | `hgb@3:+h_recent_churn,c_loc` AUC | `recent_churn` AUC | `loc` AUC | `pagerank` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 152 | 10 (7%) | 29 | 0.820 | 0.844 | 0.889 | 0.818 | 0.821 | 0.919 | 0.892 | 0.895 | 0.896 | 0.893 | 0.880 | 0.387 |
| 2023-09-13 | select | 152 | 17 (11%) | 33 | 0.811 | 0.813 | 0.796 | 0.809 | 0.810 | 0.835 | 0.841 | 0.854 | 0.839 | 0.855 | 0.838 | 0.497 |
| 2023-12-12 | select | 152 | 15 (10%) | 29 | 0.798 | 0.790 | 0.873 | 0.830 | 0.859 | 0.833 | 0.843 | 0.843 | 0.802 | 0.825 | 0.835 | 0.512 |
| 2024-03-11 | select | 152 | 7 (5%) | 41 | 0.962 | 0.960 | 0.918 | 0.989 | 0.998 | 0.965 | 0.961 | 0.986 | 0.936 | 0.944 | 0.987 | 0.390 |
| 2024-06-09 | select | 152 | 18 (12%) | 49 | 0.752 | 0.848 | 0.738 | 0.793 | 0.861 | 0.808 | 0.860 | 0.858 | 0.812 | 0.809 | 0.859 | 0.486 |
| 2024-09-07 | confirm | 152 | 19 (12%) | 45 | 0.829 | 0.853 | 0.732 | 0.797 | 0.799 | 0.794 | 0.864 | 0.885 | 0.817 | 0.881 | 0.852 | 0.480 |
| 2024-12-06 | confirm | 153 | 9 (6%) | 44 | 0.831 | 0.836 | 0.814 | 0.813 | 0.812 | 0.786 | 0.842 | 0.933 | 0.807 | 0.861 | 0.924 | 0.448 |
| 2025-03-06 | confirm | 153 | 11 (7%) | 48 | 0.931 | 0.936 | 0.896 | 0.936 | 0.938 | 0.901 | 0.910 | 0.919 | 0.835 | 0.911 | 0.915 | 0.499 |
| 2025-06-04 | confirm | 153 | 14 (9%) | 46 | 0.754 | 0.811 | 0.818 | 0.886 | 0.901 | 0.874 | 0.899 | 0.896 | 0.821 | 0.869 | 0.899 | 0.474 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
