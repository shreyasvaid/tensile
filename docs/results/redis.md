# Backtest: redis

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.898 ± 0.074 | 0.747 ± 0.091 | 0.789 ± 0.136 | 0.661 ± 0.119 | 0.462 ± 0.112 |
| `logreg_log` | 0.930 ± 0.021 | 0.772 ± 0.072 | 0.733 ± 0.166 | 0.672 ± 0.109 | 0.484 ± 0.091 |
| `hgb` | 0.918 ± 0.022 | 0.763 ± 0.069 | 0.711 ± 0.105 | 0.706 ± 0.095 | 0.478 ± 0.077 |
| `logreg@3` | 0.930 ± 0.036 | 0.762 ± 0.078 | 0.811 ± 0.078 | 0.678 ± 0.123 | 0.491 ± 0.118 |
| `logreg_log@3` | 0.942 ± 0.025 | 0.770 ± 0.082 | 0.767 ± 0.150 | 0.700 ± 0.112 | 0.484 ± 0.110 |
| `hgb@3` | 0.939 ± 0.018 | 0.769 ± 0.074 | 0.833 ± 0.087 | 0.683 ± 0.103 | 0.489 ± 0.092 |
| `logreg:+h_recent_churn,c_loc` | 0.900 ± 0.053 | 0.783 ± 0.089 | 0.700 ± 0.141 | 0.661 ± 0.086 | 0.449 ± 0.095 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.940 ± 0.020 | 0.805 ± 0.098 | 0.844 ± 0.113 | 0.728 ± 0.091 | 0.500 ± 0.091 |
| `hgb@3:+h_recent_churn,c_loc` | 0.923 ± 0.028 | 0.771 ± 0.085 | 0.789 ± 0.105 | 0.667 ± 0.061 | 0.473 ± 0.074 |
| `recent_churn` | 0.942 ± 0.023 | 0.767 ± 0.104 | 0.678 ± 0.120 | 0.628 ± 0.067 | 0.482 ± 0.079 |
| `loc` | 0.906 ± 0.020 | 0.795 ± 0.080 | 0.589 ± 0.105 | 0.644 ± 0.077 | 0.447 ± 0.074 |
| `pagerank` | 0.467 ± 0.027 | 0.416 ± 0.051 | 0.167 ± 0.071 | 0.094 ± 0.053 | 0.073 ± 0.040 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.874 ± 0.096 | 0.714 ± 0.111 | 0.740 ± 0.134 | 0.610 ± 0.143 | 0.416 ± 0.121 |
| `logreg_log` | 0.931 ± 0.023 | 0.757 ± 0.090 | 0.700 ± 0.224 | 0.630 ± 0.125 | 0.448 ± 0.089 |
| `hgb` | 0.925 ± 0.024 | 0.750 ± 0.091 | 0.680 ± 0.084 | 0.670 ± 0.104 | 0.444 ± 0.078 |
| `logreg@3` | 0.926 ± 0.050 | 0.765 ± 0.101 | 0.820 ± 0.084 | 0.640 ± 0.152 | 0.476 ± 0.145 |
| `logreg_log@3` | 0.941 ± 0.035 | 0.757 ± 0.099 | 0.720 ± 0.148 | 0.660 ± 0.134 | 0.456 ± 0.132 |
| `hgb@3` | 0.937 ± 0.026 | 0.753 ± 0.090 | 0.800 ± 0.100 | 0.640 ± 0.096 | 0.456 ± 0.084 |
| `logreg:+h_recent_churn,c_loc` | 0.880 ± 0.062 | 0.739 ± 0.081 | 0.620 ± 0.084 | 0.640 ± 0.108 | 0.388 ± 0.076 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.939 ± 0.022 | 0.776 ± 0.109 | 0.820 ± 0.130 | 0.680 ± 0.076 | 0.456 ± 0.082 |
| `hgb@3:+h_recent_churn,c_loc` | 0.908 ± 0.030 | 0.748 ± 0.101 | 0.720 ± 0.084 | 0.630 ± 0.027 | 0.432 ± 0.052 |
| `recent_churn` | 0.944 ± 0.030 | 0.752 ± 0.127 | 0.620 ± 0.084 | 0.600 ± 0.071 | 0.440 ± 0.047 |
| `loc` | 0.901 ± 0.011 | 0.763 ± 0.087 | 0.540 ± 0.089 | 0.610 ± 0.082 | 0.400 ± 0.055 |
| `pagerank` | 0.470 ± 0.026 | 0.431 ± 0.062 | 0.160 ± 0.055 | 0.080 ± 0.027 | 0.068 ± 0.039 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.928 ± 0.014 | 0.787 ± 0.039 | 0.850 ± 0.129 | 0.725 ± 0.029 | 0.520 ± 0.075 |
| `logreg_log` | 0.927 ± 0.021 | 0.791 ± 0.045 | 0.775 ± 0.050 | 0.725 ± 0.065 | 0.530 ± 0.081 |
| `hgb` | 0.908 ± 0.017 | 0.780 ± 0.030 | 0.750 ± 0.129 | 0.750 ± 0.071 | 0.520 ± 0.059 |
| `logreg@3` | 0.936 ± 0.007 | 0.759 ± 0.052 | 0.800 ± 0.082 | 0.725 ± 0.065 | 0.510 ± 0.089 |
| `logreg_log@3` | 0.944 ± 0.007 | 0.786 ± 0.063 | 0.825 ± 0.150 | 0.750 ± 0.058 | 0.520 ± 0.077 |
| `hgb@3` | 0.940 ± 0.002 | 0.788 ± 0.054 | 0.875 ± 0.050 | 0.738 ± 0.095 | 0.530 ± 0.095 |
| `logreg:+h_recent_churn,c_loc` | 0.925 ± 0.027 | 0.838 ± 0.070 | 0.800 ± 0.141 | 0.688 ± 0.048 | 0.525 ± 0.050 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.942 ± 0.022 | 0.842 ± 0.082 | 0.875 ± 0.096 | 0.787 ± 0.075 | 0.555 ± 0.075 |
| `hgb@3:+h_recent_churn,c_loc` | 0.942 ± 0.009 | 0.801 ± 0.061 | 0.875 ± 0.050 | 0.712 ± 0.063 | 0.525 ± 0.068 |
| `recent_churn` | 0.941 ± 0.014 | 0.785 ± 0.081 | 0.750 ± 0.129 | 0.662 ± 0.048 | 0.535 ± 0.084 |
| `loc` | 0.912 ± 0.028 | 0.834 ± 0.058 | 0.650 ± 0.100 | 0.688 ± 0.048 | 0.505 ± 0.050 |
| `pagerank` | 0.462 ± 0.031 | 0.397 ± 0.030 | 0.175 ± 0.096 | 0.112 ± 0.075 | 0.080 ± 0.046 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | -0.044 | [-0.068, -0.023] | 2 / 7 | 1 / 2 |
| `logreg` | `recent_churn` | AUC | changed | -0.020 | [-0.054, +0.017] | 4 / 5 | 1 / 1 |
| `logreg` | `recent_churn` | P@20 | +0.033 | [-0.044, +0.111] | 5 / 2 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.002 | [-0.023, +0.019] | 4 / 5 | 1 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.036 | [-0.068, -0.004] | 2 / 7 | 1 / 3 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.000 | [-0.039, +0.078] | 4 / 5 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | -0.013 | [-0.025, +0.000] | 3 / 6 | 1 / 3 |
| `logreg_log` | `recent_churn` | AUC | changed | +0.005 | [-0.027, +0.034] | 4 / 5 | 1 / 1 |
| `logreg_log` | `recent_churn` | P@20 | +0.044 | [-0.050, +0.100] | 7 / 1 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.029 | [+0.013, +0.048] | 7 / 2 | 2 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.011 | [-0.039, +0.015] | 3 / 6 | 1 / 1 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.011 | [-0.050, +0.083] | 3 / 2 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | -0.025 | [-0.038, -0.013] | 1 / 8 | 0 / 3 |
| `hgb` | `recent_churn` | AUC | changed | -0.003 | [-0.030, +0.025] | 3 / 6 | 1 / 0 |
| `hgb` | `recent_churn` | P@20 | +0.078 | [-0.028, +0.122] | 7 / 1 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.017 | [-0.001, +0.037] | 4 / 5 | 2 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.019 | [-0.050, +0.011] | 4 / 5 | 0 / 2 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.044 | [-0.039, +0.100] | 6 / 1 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | -0.012 | [-0.027, +0.002] | 3 / 6 | 2 / 1 |
| `logreg@3` | `recent_churn` | AUC | changed | -0.004 | [-0.038, +0.026] | 4 / 5 | 1 / 1 |
| `logreg@3` | `recent_churn` | P@20 | +0.050 | [-0.028, +0.106] | 6 / 2 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.030 | [+0.014, +0.049] | 7 / 2 | 3 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.020 | [-0.049, +0.008] | 4 / 5 | 1 / 3 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.028, +0.100] | 4 / 1 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | -0.000 | [-0.013, +0.011] | 5 / 4 | 2 / 1 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.003 | [-0.030, +0.034] | 5 / 4 | 1 / 1 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.072 | [-0.022, +0.117] | 7 / 2 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.042 | [+0.026, +0.059] | 8 / 1 | 5 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.013 | [-0.043, +0.012] | 4 / 5 | 1 / 2 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.039 | [-0.028, +0.094] | 7 / 1 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.002 | [-0.011, +0.014] | 5 / 4 | 2 / 2 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.036 | [-0.062, -0.010] | 2 / 7 | 1 / 3 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.028 | [-0.106, +0.022] | 5 / 4 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | -0.004 | [-0.018, +0.009] | 3 / 6 | 0 / 0 |
| `hgb@3` | `recent_churn` | AUC | changed | +0.002 | [-0.025, +0.030] | 4 / 5 | 0 / 0 |
| `hgb@3` | `recent_churn` | P@20 | +0.056 | [-0.033, +0.122] | 5 / 1 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.038 | [+0.023, +0.057] | 7 / 2 | 4 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.014 | [-0.044, +0.014] | 2 / 7 | 0 / 2 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.022 | [-0.039, +0.106] | 5 / 4 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | +0.015 | [-0.001, +0.031] | 6 / 3 | 3 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | -0.003 | [-0.031, +0.025] | 3 / 6 | 1 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.056, +0.067] | 5 / 3 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.002 | [-0.013, +0.009] | 3 / 5 | 1 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.039 | [+0.022, +0.057] | 9 / 0 | 3 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.100 | [+0.039, +0.139] | 9 / 0 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.040 | [+0.026, +0.059] | 9 / 0 | 8 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.023 | [+0.004, +0.044] | 7 / 2 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.067 | [+0.011, +0.139] | 4 / 1 | 1 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.019 | [-0.032, -0.007] | 3 / 6 | 0 / 2 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.005 | [-0.023, +0.030] | 5 / 4 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.039 | [-0.039, +0.111] | 5 / 1 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.023 | [+0.004, +0.042] | 4 / 5 | 3 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.011 | [-0.040, +0.018] | 2 / 7 | 1 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.039, +0.089] | 4 / 3 | 0 / 0 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | -0.013 | [-0.028, +0.002] | 1 / 3 | 1 / 1 |
| `logreg` | `recent_churn` | AUC | changed | +0.002 | [-0.038, +0.043] | 2 / 2 | 0 / 0 |
| `logreg` | `recent_churn` | P@20 | +0.062 | [-0.075, +0.150] | 3 / 0 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.003 | [-0.017, +0.021] | 2 / 2 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.050 | [-0.085, -0.015] | 0 / 4 | 0 / 2 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.037 | [-0.087, +0.112] | 3 / 1 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | -0.014 | [-0.034, +0.004] | 1 / 3 | 0 / 2 |
| `logreg_log` | `recent_churn` | AUC | changed | +0.006 | [-0.036, +0.045] | 2 / 2 | 0 / 0 |
| `logreg_log` | `recent_churn` | P@20 | +0.063 | [-0.100, +0.138] | 3 / 0 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.002 | [-0.014, +0.018] | 2 / 2 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.047 | [-0.080, -0.012] | 0 / 4 | 0 / 1 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.038 | [-0.125, +0.100] | 2 / 0 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | -0.033 | [-0.055, -0.014] | 1 / 3 | 0 / 2 |
| `hgb` | `recent_churn` | AUC | changed | -0.005 | [-0.041, +0.030] | 1 / 3 | 1 / 0 |
| `hgb` | `recent_churn` | P@20 | +0.088 | [-0.063, +0.150] | 4 / 0 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.017 | [-0.038, +0.006] | 0 / 4 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.057 | [-0.095, -0.020] | 1 / 3 | 0 / 3 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.063 | [-0.088, +0.138] | 3 / 0 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | -0.005 | [-0.017, +0.007] | 1 / 3 | 0 / 0 |
| `logreg@3` | `recent_churn` | AUC | changed | -0.026 | [-0.066, +0.013] | 1 / 3 | 0 / 0 |
| `logreg@3` | `recent_churn` | P@20 | +0.063 | [-0.075, +0.150] | 3 / 0 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.011 | [-0.007, +0.030] | 2 / 2 | 2 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.078 | [-0.118, -0.037] | 0 / 4 | 0 / 3 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.038 | [-0.087, +0.113] | 2 / 0 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | +0.003 | [-0.011, +0.019] | 2 / 2 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.001 | [-0.040, +0.039] | 2 / 2 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.088 | [-0.062, +0.175] | 4 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.019 | [+0.003, +0.037] | 3 / 1 | 2 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.052 | [-0.088, -0.017] | 0 / 4 | 0 / 2 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.062 | [-0.075, +0.125] | 4 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.003 | [-0.010, +0.017] | 2 / 2 | 1 / 1 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.056 | [-0.089, -0.026] | 0 / 4 | 0 / 3 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.038 | [-0.150, +0.062] | 2 / 2 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | -0.001 | [-0.013, +0.012] | 1 / 3 | 0 / 0 |
| `hgb@3` | `recent_churn` | AUC | changed | +0.003 | [-0.035, +0.038] | 2 / 2 | 0 / 0 |
| `hgb@3` | `recent_churn` | P@20 | +0.075 | [-0.063, +0.162] | 3 / 0 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.015 | [-0.001, +0.031] | 2 / 2 | 1 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.049 | [-0.091, -0.015] | 0 / 4 | 0 / 2 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.050 | [-0.087, +0.125] | 3 / 1 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | -0.002 | [-0.014, +0.010] | 2 / 2 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | -0.013 | [-0.050, +0.020] | 1 / 3 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | +0.025 | [-0.088, +0.125] | 2 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.001 | [-0.015, +0.016] | 2 / 2 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.056 | [+0.032, +0.084] | 4 / 0 | 3 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.125 | [+0.025, +0.175] | 4 / 0 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.016 | [+0.009, +0.025] | 4 / 0 | 3 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.004 | [-0.013, +0.023] | 3 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.100 | [-0.025, +0.163] | 3 / 0 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.002 | [-0.010, +0.013] | 3 / 1 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.016 | [-0.024, +0.055] | 3 / 1 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.050 | [-0.075, +0.137] | 3 / 0 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.017 | [-0.000, +0.037] | 2 / 2 | 2 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.037 | [-0.072, -0.003] | 0 / 4 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.025 | [-0.088, +0.100] | 2 / 0 | 0 / 0 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg` AUC | `logreg_log` AUC | `hgb` AUC | `logreg@3` AUC | `logreg_log@3` AUC | `hgb@3` AUC | `logreg:+h_recent_churn,c_loc` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC | `hgb@3:+h_recent_churn,c_loc` AUC | `recent_churn` AUC | `loc` AUC | `pagerank` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 492 | 35 (7%) | 65 | 0.897 | 0.911 | 0.891 | 0.933 | 0.937 | 0.929 | 0.902 | 0.919 | 0.873 | 0.892 | 0.893 | 0.495 |
| 2023-09-13 | select | 492 | 39 (8%) | 74 | 0.935 | 0.964 | 0.914 | 0.978 | 0.976 | 0.957 | 0.891 | 0.915 | 0.885 | 0.946 | 0.891 | 0.499 |
| 2023-12-12 | select | 497 | 34 (7%) | 153 | 0.909 | 0.940 | 0.955 | 0.951 | 0.963 | 0.959 | 0.916 | 0.947 | 0.911 | 0.961 | 0.916 | 0.443 |
| 2024-03-11 | select | 499 | 25 (5%) | 149 | 0.705 | 0.907 | 0.934 | 0.845 | 0.884 | 0.897 | 0.771 | 0.965 | 0.944 | 0.969 | 0.894 | 0.467 |
| 2024-06-09 | select | 503 | 25 (5%) | 69 | 0.925 | 0.936 | 0.931 | 0.923 | 0.943 | 0.943 | 0.921 | 0.951 | 0.928 | 0.951 | 0.912 | 0.448 |
| 2024-09-07 | confirm | 503 | 42 (8%) | 77 | 0.922 | 0.899 | 0.900 | 0.940 | 0.941 | 0.943 | 0.904 | 0.918 | 0.946 | 0.944 | 0.886 | 0.488 |
| 2024-12-06 | confirm | 507 | 47 (9%) | 140 | 0.911 | 0.926 | 0.888 | 0.944 | 0.952 | 0.939 | 0.900 | 0.927 | 0.954 | 0.952 | 0.896 | 0.483 |
| 2025-03-06 | confirm | 510 | 32 (6%) | 152 | 0.938 | 0.946 | 0.923 | 0.935 | 0.949 | 0.940 | 0.942 | 0.958 | 0.936 | 0.947 | 0.918 | 0.454 |
| 2025-06-04 | confirm | 518 | 33 (6%) | 97 | 0.942 | 0.937 | 0.922 | 0.927 | 0.936 | 0.939 | 0.955 | 0.963 | 0.934 | 0.920 | 0.950 | 0.422 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
