# Backtest: sqlite

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.860 ± 0.018 | 0.775 ± 0.053 | 0.911 ± 0.127 | 0.806 ± 0.073 | 0.631 ± 0.041 |
| `logreg_log` | 0.868 ± 0.019 | 0.777 ± 0.051 | 0.922 ± 0.067 | 0.839 ± 0.070 | 0.642 ± 0.029 |
| `hgb` | 0.856 ± 0.022 | 0.777 ± 0.054 | 0.878 ± 0.097 | 0.767 ± 0.056 | 0.611 ± 0.047 |
| `logreg@3` | 0.871 ± 0.019 | 0.786 ± 0.051 | 0.933 ± 0.087 | 0.833 ± 0.066 | 0.656 ± 0.028 |
| `logreg_log@3` | 0.876 ± 0.021 | 0.788 ± 0.057 | 0.956 ± 0.073 | 0.861 ± 0.042 | 0.664 ± 0.037 |
| `hgb@3` | 0.859 ± 0.036 | 0.780 ± 0.040 | 0.867 ± 0.100 | 0.828 ± 0.067 | 0.618 ± 0.035 |
| `logreg:+h_recent_churn,c_loc` | 0.851 ± 0.028 | 0.756 ± 0.043 | 0.933 ± 0.071 | 0.800 ± 0.094 | 0.638 ± 0.039 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.863 ± 0.024 | 0.771 ± 0.046 | 0.922 ± 0.083 | 0.856 ± 0.092 | 0.651 ± 0.040 |
| `hgb@3:+h_recent_churn,c_loc` | 0.851 ± 0.024 | 0.760 ± 0.053 | 0.867 ± 0.071 | 0.811 ± 0.065 | 0.587 ± 0.046 |
| `recent_churn` | 0.864 ± 0.025 | 0.777 ± 0.076 | 0.867 ± 0.112 | 0.794 ± 0.081 | 0.618 ± 0.050 |
| `loc` | 0.839 ± 0.029 | 0.739 ± 0.043 | 0.933 ± 0.050 | 0.772 ± 0.057 | 0.629 ± 0.018 |
| `pagerank` | 0.486 ± 0.022 | 0.488 ± 0.039 | 0.200 ± 0.071 | 0.189 ± 0.070 | 0.136 ± 0.052 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.870 ± 0.013 | 0.765 ± 0.065 | 0.940 ± 0.134 | 0.810 ± 0.089 | 0.628 ± 0.052 |
| `logreg_log` | 0.880 ± 0.012 | 0.770 ± 0.069 | 0.960 ± 0.055 | 0.820 ± 0.076 | 0.636 ± 0.026 |
| `hgb` | 0.865 ± 0.021 | 0.762 ± 0.070 | 0.820 ± 0.084 | 0.750 ± 0.061 | 0.604 ± 0.057 |
| `logreg@3` | 0.879 ± 0.011 | 0.773 ± 0.064 | 0.940 ± 0.089 | 0.830 ± 0.076 | 0.664 ± 0.033 |
| `logreg_log@3` | 0.890 ± 0.008 | 0.779 ± 0.076 | 0.980 ± 0.045 | 0.870 ± 0.045 | 0.668 ± 0.036 |
| `hgb@3` | 0.879 ± 0.008 | 0.779 ± 0.053 | 0.880 ± 0.084 | 0.840 ± 0.065 | 0.632 ± 0.030 |
| `logreg:+h_recent_churn,c_loc` | 0.852 ± 0.013 | 0.752 ± 0.047 | 0.940 ± 0.089 | 0.780 ± 0.104 | 0.640 ± 0.020 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.868 ± 0.016 | 0.769 ± 0.060 | 0.900 ± 0.100 | 0.830 ± 0.091 | 0.648 ± 0.048 |
| `hgb@3:+h_recent_churn,c_loc` | 0.850 ± 0.014 | 0.741 ± 0.066 | 0.860 ± 0.089 | 0.830 ± 0.076 | 0.584 ± 0.054 |
| `recent_churn` | 0.864 ± 0.009 | 0.760 ± 0.081 | 0.840 ± 0.134 | 0.770 ± 0.097 | 0.608 ± 0.027 |
| `loc` | 0.847 ± 0.016 | 0.746 ± 0.046 | 0.960 ± 0.055 | 0.770 ± 0.067 | 0.628 ± 0.011 |
| `pagerank` | 0.482 ± 0.030 | 0.497 ± 0.052 | 0.220 ± 0.084 | 0.200 ± 0.094 | 0.116 ± 0.059 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.847 ± 0.015 | 0.788 ± 0.036 | 0.875 ± 0.126 | 0.800 ± 0.058 | 0.635 ± 0.030 |
| `logreg_log` | 0.852 ± 0.014 | 0.786 ± 0.016 | 0.875 ± 0.050 | 0.863 ± 0.063 | 0.650 ± 0.035 |
| `hgb` | 0.846 ± 0.020 | 0.795 ± 0.025 | 0.950 ± 0.058 | 0.787 ± 0.048 | 0.620 ± 0.037 |
| `logreg@3` | 0.862 ± 0.024 | 0.803 ± 0.028 | 0.925 ± 0.096 | 0.838 ± 0.063 | 0.645 ± 0.019 |
| `logreg_log@3` | 0.858 ± 0.017 | 0.800 ± 0.024 | 0.925 ± 0.096 | 0.850 ± 0.041 | 0.660 ± 0.043 |
| `hgb@3` | 0.834 ± 0.042 | 0.781 ± 0.025 | 0.850 ± 0.129 | 0.812 ± 0.075 | 0.600 ± 0.037 |
| `logreg:+h_recent_churn,c_loc` | 0.850 ± 0.043 | 0.762 ± 0.045 | 0.925 ± 0.050 | 0.825 ± 0.087 | 0.635 ± 0.060 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.858 ± 0.034 | 0.774 ± 0.031 | 0.950 ± 0.058 | 0.887 ± 0.095 | 0.655 ± 0.034 |
| `hgb@3:+h_recent_churn,c_loc` | 0.852 ± 0.035 | 0.785 ± 0.016 | 0.875 ± 0.050 | 0.788 ± 0.048 | 0.590 ± 0.042 |
| `recent_churn` | 0.863 ± 0.039 | 0.798 ± 0.075 | 0.900 ± 0.082 | 0.825 ± 0.050 | 0.630 ± 0.074 |
| `loc` | 0.828 ± 0.039 | 0.732 ± 0.044 | 0.900 ± 0.000 | 0.775 ± 0.050 | 0.630 ± 0.026 |
| `pagerank` | 0.492 ± 0.007 | 0.478 ± 0.007 | 0.175 ± 0.050 | 0.175 ± 0.029 | 0.160 ± 0.033 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | -0.004 | [-0.016, +0.010] | 4 / 5 | 0 / 1 |
| `logreg` | `recent_churn` | AUC | changed | -0.002 | [-0.023, +0.019] | 5 / 4 | 1 / 2 |
| `logreg` | `recent_churn` | P@20 | +0.011 | [-0.033, +0.111] | 2 / 3 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.009 | [-0.006, +0.024] | 5 / 4 | 1 / 1 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.019 | [-0.001, +0.040] | 5 / 4 | 2 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.039, +0.072] | 3 / 3 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | +0.004 | [-0.009, +0.018] | 7 / 2 | 0 / 1 |
| `logreg_log` | `recent_churn` | AUC | changed | +0.001 | [-0.020, +0.021] | 5 / 4 | 1 / 1 |
| `logreg_log` | `recent_churn` | P@20 | +0.044 | [-0.022, +0.128] | 4 / 1 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.016 | [+0.004, +0.029] | 7 / 2 | 3 / 1 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.021 | [+0.000, +0.043] | 6 / 3 | 1 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.039 | [-0.033, +0.089] | 5 / 2 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | -0.007 | [-0.021, +0.007] | 3 / 6 | 0 / 2 |
| `hgb` | `recent_churn` | AUC | changed | -0.000 | [-0.021, +0.020] | 5 / 4 | 1 / 1 |
| `hgb` | `recent_churn` | P@20 | -0.028 | [-0.100, +0.050] | 2 / 5 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.005 | [-0.009, +0.020] | 4 / 5 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.020 | [-0.003, +0.043] | 6 / 3 | 2 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.033 | [-0.122, +0.028] | 3 / 4 | 0 / 1 |
| `logreg@3` | `recent_churn` | ROC-AUC | +0.007 | [-0.004, +0.020] | 6 / 3 | 2 / 1 |
| `logreg@3` | `recent_churn` | AUC | changed | +0.009 | [-0.011, +0.028] | 5 / 4 | 1 / 1 |
| `logreg@3` | `recent_churn` | P@20 | +0.039 | [-0.006, +0.139] | 4 / 1 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.020 | [+0.007, +0.033] | 6 / 3 | 2 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.030 | [+0.009, +0.048] | 7 / 2 | 1 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.033 | [-0.006, +0.094] | 4 / 1 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | +0.012 | [-0.001, +0.024] | 7 / 2 | 3 / 1 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.012 | [-0.007, +0.032] | 6 / 3 | 1 / 1 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.067 | [+0.006, +0.150] | 6 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.024 | [+0.014, +0.037] | 7 / 2 | 5 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.032 | [+0.013, +0.051] | 7 / 2 | 3 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.061 | [-0.006, +0.111] | 5 / 1 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.013 | [+0.003, +0.023] | 7 / 2 | 2 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.017 | [+0.001, +0.034] | 7 / 2 | 1 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.050, +0.056] | 3 / 4 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | -0.005 | [-0.020, +0.009] | 6 / 3 | 1 / 2 |
| `hgb@3` | `recent_churn` | AUC | changed | +0.003 | [-0.019, +0.026] | 5 / 4 | 1 / 2 |
| `hgb@3` | `recent_churn` | P@20 | +0.033 | [-0.039, +0.106] | 5 / 1 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.008 | [-0.006, +0.022] | 6 / 3 | 0 / 1 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.023 | [+0.002, +0.046] | 5 / 3 | 1 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.028 | [-0.061, +0.078] | 5 / 2 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | +0.008 | [-0.005, +0.022] | 7 / 2 | 1 / 1 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | +0.019 | [-0.000, +0.040] | 7 / 2 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.044, +0.083] | 5 / 3 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.001 | [-0.012, +0.010] | 4 / 5 | 2 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | -0.005 | [-0.022, +0.012] | 4 / 5 | 1 / 3 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.061 | [+0.011, +0.133] | 7 / 0 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.012 | [+0.007, +0.017] | 8 / 1 | 4 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.015 | [+0.004, +0.025] | 7 / 2 | 4 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.056 | [-0.006, +0.106] | 7 / 0 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.013 | [-0.026, -0.001] | 1 / 8 | 1 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | -0.017 | [-0.037, +0.004] | 2 / 7 | 1 / 2 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.017 | [-0.061, +0.078] | 3 / 3 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.001 | [-0.012, +0.011] | 6 / 3 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.004 | [-0.015, +0.022] | 5 / 4 | 1 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.011 | [-0.072, +0.050] | 5 / 3 | 0 / 0 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | -0.016 | [-0.037, +0.005] | 1 / 3 | 0 / 1 |
| `logreg` | `recent_churn` | AUC | changed | -0.010 | [-0.038, +0.019] | 2 / 2 | 1 / 2 |
| `logreg` | `recent_churn` | P@20 | -0.025 | [-0.100, +0.112] | 0 / 1 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.003 | [-0.022, +0.016] | 1 / 3 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.026 | [-0.002, +0.054] | 2 / 2 | 2 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.100, +0.063] | 1 / 2 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | -0.011 | [-0.033, +0.009] | 2 / 2 | 0 / 1 |
| `logreg_log` | `recent_churn` | AUC | changed | -0.012 | [-0.042, +0.016] | 2 / 2 | 1 / 1 |
| `logreg_log` | `recent_churn` | P@20 | +0.038 | [-0.063, +0.150] | 2 / 0 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.002 | [-0.013, +0.019] | 2 / 2 | 1 / 1 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.024 | [-0.001, +0.050] | 3 / 1 | 1 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.038 | [-0.050, +0.112] | 2 / 0 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | -0.018 | [-0.040, +0.004] | 1 / 3 | 0 / 2 |
| `hgb` | `recent_churn` | AUC | changed | -0.004 | [-0.034, +0.023] | 1 / 3 | 1 / 2 |
| `hgb` | `recent_churn` | P@20 | -0.037 | [-0.138, +0.075] | 1 / 2 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.004 | [-0.028, +0.018] | 1 / 3 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.033 | [+0.006, +0.062] | 3 / 1 | 2 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.037 | [-0.162, +0.062] | 1 / 2 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | -0.002 | [-0.022, +0.018] | 2 / 2 | 1 / 1 |
| `logreg@3` | `recent_churn` | AUC | changed | +0.004 | [-0.023, +0.034] | 2 / 2 | 1 / 1 |
| `logreg@3` | `recent_churn` | P@20 | +0.013 | [-0.062, +0.162] | 1 / 0 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.012 | [-0.006, +0.029] | 1 / 3 | 1 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.041 | [+0.013, +0.065] | 3 / 1 | 2 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.013 | [-0.050, +0.100] | 1 / 0 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | -0.006 | [-0.026, +0.015] | 2 / 2 | 1 / 2 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.002 | [-0.027, +0.030] | 2 / 2 | 1 / 1 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.025 | [-0.062, +0.150] | 2 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.008 | [-0.007, +0.023] | 2 / 2 | 1 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.038 | [+0.013, +0.061] | 3 / 1 | 2 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.025 | [-0.050, +0.112] | 1 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.000 | [-0.015, +0.013] | 2 / 2 | 1 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.026 | [+0.005, +0.046] | 3 / 1 | 1 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.037 | [-0.100, +0.050] | 1 / 3 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | -0.030 | [-0.055, -0.006] | 1 / 3 | 1 / 2 |
| `hgb@3` | `recent_churn` | AUC | changed | -0.017 | [-0.050, +0.013] | 2 / 2 | 1 / 2 |
| `hgb@3` | `recent_churn` | P@20 | -0.012 | [-0.125, +0.100] | 1 / 1 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.016 | [-0.038, +0.005] | 1 / 3 | 0 / 1 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.019 | [-0.010, +0.047] | 1 / 2 | 1 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.012 | [-0.112, +0.063] | 1 / 1 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | -0.018 | [-0.042, +0.002] | 2 / 2 | 0 / 1 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | -0.004 | [-0.031, +0.027] | 2 / 2 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | +0.025 | [-0.075, +0.100] | 2 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.006 | [-0.022, +0.011] | 1 / 3 | 1 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | -0.024 | [-0.049, -0.002] | 1 / 3 | 1 / 3 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.062 | [-0.025, +0.175] | 3 / 0 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.008 | [+0.001, +0.014] | 3 / 1 | 3 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.012 | [+0.000, +0.023] | 3 / 1 | 3 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.062 | [-0.025, +0.125] | 4 / 0 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | -0.012 | [-0.031, +0.009] | 1 / 3 | 1 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | -0.014 | [-0.040, +0.014] | 1 / 3 | 1 / 1 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | -0.037 | [-0.137, +0.100] | 0 / 2 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.002 | [-0.016, +0.018] | 3 / 1 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | +0.023 | [-0.003, +0.047] | 3 / 1 | 1 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.037 | [-0.138, +0.062] | 1 / 3 | 0 / 0 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg` AUC | `logreg_log` AUC | `hgb` AUC | `logreg@3` AUC | `logreg_log@3` AUC | `hgb@3` AUC | `logreg:+h_recent_churn,c_loc` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC | `hgb@3:+h_recent_churn,c_loc` AUC | `recent_churn` AUC | `loc` AUC | `pagerank` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 361 | 61 (17%) | 130 | 0.873 | 0.881 | 0.895 | 0.888 | 0.900 | 0.889 | 0.854 | 0.875 | 0.866 | 0.874 | 0.852 | 0.514 |
| 2023-09-13 | select | 364 | 61 (17%) | 132 | 0.867 | 0.898 | 0.863 | 0.864 | 0.880 | 0.875 | 0.837 | 0.855 | 0.846 | 0.873 | 0.828 | 0.513 |
| 2023-12-12 | select | 366 | 60 (16%) | 98 | 0.889 | 0.882 | 0.868 | 0.892 | 0.893 | 0.888 | 0.844 | 0.850 | 0.847 | 0.857 | 0.840 | 0.451 |
| 2024-03-11 | select | 369 | 58 (16%) | 131 | 0.853 | 0.863 | 0.837 | 0.872 | 0.882 | 0.870 | 0.853 | 0.868 | 0.830 | 0.853 | 0.845 | 0.463 |
| 2024-06-09 | select | 370 | 55 (15%) | 151 | 0.866 | 0.875 | 0.860 | 0.879 | 0.895 | 0.874 | 0.872 | 0.890 | 0.859 | 0.864 | 0.872 | 0.466 |
| 2024-09-07 | confirm | 371 | 54 (15%) | 174 | 0.857 | 0.852 | 0.870 | 0.895 | 0.881 | 0.886 | 0.896 | 0.879 | 0.886 | 0.827 | 0.880 | 0.486 |
| 2024-12-06 | confirm | 366 | 68 (19%) | 170 | 0.853 | 0.871 | 0.852 | 0.856 | 0.845 | 0.845 | 0.857 | 0.869 | 0.859 | 0.888 | 0.822 | 0.490 |
| 2025-03-06 | confirm | 364 | 63 (17%) | 138 | 0.855 | 0.848 | 0.840 | 0.855 | 0.859 | 0.789 | 0.856 | 0.875 | 0.861 | 0.905 | 0.827 | 0.490 |
| 2025-06-04 | confirm | 360 | 67 (19%) | 151 | 0.825 | 0.837 | 0.822 | 0.840 | 0.845 | 0.814 | 0.791 | 0.807 | 0.802 | 0.834 | 0.784 | 0.502 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
