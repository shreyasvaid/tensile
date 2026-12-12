# Backtest: curl

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.813 ± 0.034 | 0.748 ± 0.039 | 0.967 ± 0.050 | 0.889 ± 0.074 | 0.747 ± 0.140 |
| `logreg_log` | 0.819 ± 0.032 | 0.751 ± 0.043 | 0.933 ± 0.087 | 0.861 ± 0.082 | 0.769 ± 0.105 |
| `hgb` | 0.791 ± 0.017 | 0.731 ± 0.026 | 0.956 ± 0.053 | 0.878 ± 0.051 | 0.742 ± 0.116 |
| `logreg@3` | 0.835 ± 0.033 | 0.765 ± 0.046 | 0.978 ± 0.044 | 0.922 ± 0.067 | 0.776 ± 0.102 |
| `logreg_log@3` | 0.832 ± 0.042 | 0.761 ± 0.056 | 0.944 ± 0.073 | 0.917 ± 0.050 | 0.771 ± 0.091 |
| `hgb@3` | 0.807 ± 0.023 | 0.742 ± 0.035 | 0.922 ± 0.083 | 0.889 ± 0.082 | 0.756 ± 0.109 |
| `logreg:+h_recent_churn,c_loc` | 0.849 ± 0.038 | 0.777 ± 0.057 | 0.978 ± 0.044 | 0.933 ± 0.056 | 0.800 ± 0.092 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.849 ± 0.040 | 0.776 ± 0.059 | 0.978 ± 0.044 | 0.917 ± 0.050 | 0.809 ± 0.092 |
| `hgb@3:+h_recent_churn,c_loc` | 0.817 ± 0.038 | 0.752 ± 0.045 | 0.933 ± 0.087 | 0.883 ± 0.075 | 0.793 ± 0.094 |
| `recent_churn` | 0.782 ± 0.057 | 0.715 ± 0.055 | 0.889 ± 0.093 | 0.844 ± 0.113 | 0.738 ± 0.097 |
| `loc` | 0.847 ± 0.039 | 0.776 ± 0.060 | 0.944 ± 0.088 | 0.911 ± 0.042 | 0.804 ± 0.098 |
| `pagerank` | 0.354 ± 0.030 | 0.370 ± 0.030 | 0.267 ± 0.112 | 0.256 ± 0.116 | 0.196 ± 0.102 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.800 ± 0.034 | 0.729 ± 0.033 | 0.960 ± 0.055 | 0.840 ± 0.055 | 0.648 ± 0.076 |
| `logreg_log` | 0.807 ± 0.028 | 0.734 ± 0.040 | 0.920 ± 0.084 | 0.830 ± 0.057 | 0.704 ± 0.043 |
| `hgb` | 0.794 ± 0.023 | 0.728 ± 0.032 | 0.940 ± 0.055 | 0.870 ± 0.057 | 0.660 ± 0.037 |
| `logreg@3` | 0.831 ± 0.037 | 0.753 ± 0.052 | 0.980 ± 0.045 | 0.910 ± 0.074 | 0.708 ± 0.023 |
| `logreg_log@3` | 0.823 ± 0.045 | 0.743 ± 0.058 | 0.940 ± 0.089 | 0.900 ± 0.050 | 0.708 ± 0.018 |
| `hgb@3` | 0.806 ± 0.025 | 0.732 ± 0.038 | 0.880 ± 0.084 | 0.850 ± 0.079 | 0.684 ± 0.055 |
| `logreg:+h_recent_churn,c_loc` | 0.844 ± 0.036 | 0.765 ± 0.058 | 0.980 ± 0.045 | 0.920 ± 0.045 | 0.740 ± 0.069 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.844 ± 0.039 | 0.763 ± 0.058 | 0.980 ± 0.045 | 0.900 ± 0.035 | 0.756 ± 0.059 |
| `hgb@3:+h_recent_churn,c_loc` | 0.813 ± 0.041 | 0.745 ± 0.051 | 0.920 ± 0.084 | 0.850 ± 0.071 | 0.732 ± 0.077 |
| `recent_churn` | 0.782 ± 0.045 | 0.720 ± 0.045 | 0.880 ± 0.110 | 0.780 ± 0.115 | 0.680 ± 0.055 |
| `loc` | 0.841 ± 0.037 | 0.762 ± 0.061 | 0.940 ± 0.089 | 0.900 ± 0.035 | 0.748 ± 0.081 |
| `pagerank` | 0.344 ± 0.029 | 0.368 ± 0.021 | 0.220 ± 0.084 | 0.200 ± 0.100 | 0.148 ± 0.048 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg` | 0.829 ± 0.029 | 0.771 ± 0.036 | 0.975 ± 0.050 | 0.950 ± 0.041 | 0.870 ± 0.089 |
| `logreg_log` | 0.833 ± 0.035 | 0.772 ± 0.043 | 0.950 ± 0.100 | 0.900 ± 0.100 | 0.850 ± 0.105 |
| `hgb` | 0.788 ± 0.009 | 0.735 ± 0.019 | 0.975 ± 0.050 | 0.888 ± 0.048 | 0.845 ± 0.091 |
| `logreg@3` | 0.839 ± 0.031 | 0.780 ± 0.039 | 0.975 ± 0.050 | 0.938 ± 0.063 | 0.860 ± 0.099 |
| `logreg_log@3` | 0.844 ± 0.041 | 0.785 ± 0.050 | 0.950 ± 0.058 | 0.938 ± 0.048 | 0.850 ± 0.082 |
| `hgb@3` | 0.808 ± 0.023 | 0.753 ± 0.031 | 0.975 ± 0.050 | 0.938 ± 0.063 | 0.845 ± 0.093 |
| `logreg:+h_recent_churn,c_loc` | 0.855 ± 0.045 | 0.793 ± 0.061 | 0.975 ± 0.050 | 0.950 ± 0.071 | 0.875 ± 0.053 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.855 ± 0.048 | 0.792 ± 0.064 | 0.975 ± 0.050 | 0.938 ± 0.063 | 0.875 ± 0.085 |
| `hgb@3:+h_recent_churn,c_loc` | 0.823 ± 0.039 | 0.761 ± 0.042 | 0.950 ± 0.100 | 0.925 ± 0.065 | 0.870 ± 0.038 |
| `recent_churn` | 0.782 ± 0.077 | 0.709 ± 0.072 | 0.900 ± 0.082 | 0.925 ± 0.029 | 0.810 ± 0.093 |
| `loc` | 0.855 ± 0.045 | 0.795 ± 0.062 | 0.950 ± 0.100 | 0.925 ± 0.050 | 0.875 ± 0.072 |
| `pagerank` | 0.366 ± 0.031 | 0.372 ± 0.043 | 0.325 ± 0.126 | 0.325 ± 0.104 | 0.255 ± 0.128 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | +0.031 | [+0.018, +0.044] | 6 / 3 | 5 / 0 |
| `logreg` | `recent_churn` | AUC | changed | +0.033 | [+0.017, +0.048] | 8 / 1 | 3 / 0 |
| `logreg` | `recent_churn` | P@20 | +0.044 | [-0.011, +0.111] | 4 / 1 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.036 | [-0.045, -0.026] | 0 / 9 | 0 / 5 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.030 | [-0.041, -0.018] | 3 / 6 | 0 / 4 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.044 | [-0.083, +0.011] | 2 / 5 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | +0.037 | [+0.024, +0.049] | 6 / 3 | 4 / 0 |
| `logreg_log` | `recent_churn` | AUC | changed | +0.036 | [+0.020, +0.051] | 7 / 2 | 3 / 0 |
| `logreg_log` | `recent_churn` | P@20 | +0.017 | [-0.050, +0.083] | 4 / 2 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.030 | [-0.039, -0.022] | 0 / 9 | 0 / 6 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.026 | [-0.036, -0.016] | 1 / 8 | 0 / 5 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.072 | [-0.122, -0.017] | 1 / 7 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | +0.009 | [-0.003, +0.022] | 5 / 4 | 2 / 2 |
| `hgb` | `recent_churn` | AUC | changed | +0.016 | [+0.001, +0.032] | 5 / 4 | 3 / 0 |
| `hgb` | `recent_churn` | P@20 | +0.033 | [-0.028, +0.111] | 4 / 4 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.057 | [-0.068, -0.047] | 0 / 9 | 0 / 8 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.046 | [-0.058, -0.034] | 1 / 8 | 0 / 4 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.056 | [-0.100, +0.006] | 1 / 7 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | +0.053 | [+0.040, +0.064] | 8 / 1 | 6 / 0 |
| `logreg@3` | `recent_churn` | AUC | changed | +0.050 | [+0.037, +0.065] | 9 / 0 | 4 / 0 |
| `logreg@3` | `recent_churn` | P@20 | +0.078 | [+0.017, +0.128] | 6 / 1 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.014 | [-0.020, -0.008] | 4 / 5 | 0 / 5 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.012 | [-0.020, -0.004] | 4 / 5 | 0 / 3 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.011 | [-0.056, +0.033] | 2 / 4 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | +0.050 | [+0.038, +0.063] | 9 / 0 | 6 / 0 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.046 | [+0.034, +0.061] | 8 / 1 | 4 / 0 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.072 | [+0.000, +0.122] | 5 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.017 | [-0.022, -0.011] | 2 / 7 | 0 / 4 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.016 | [-0.023, -0.008] | 2 / 7 | 0 / 3 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.017 | [-0.072, +0.028] | 2 / 5 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.016 | [-0.022, -0.011] | 2 / 7 | 0 / 4 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.015 | [-0.021, -0.008] | 2 / 7 | 0 / 4 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.067, +0.028] | 3 / 4 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | +0.025 | [+0.012, +0.036] | 6 / 3 | 5 / 1 |
| `hgb@3` | `recent_churn` | AUC | changed | +0.027 | [+0.010, +0.043] | 6 / 3 | 3 / 0 |
| `hgb@3` | `recent_churn` | P@20 | +0.044 | [-0.022, +0.111] | 5 / 1 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.042 | [-0.050, -0.033] | 0 / 9 | 0 / 6 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.036 | [-0.047, -0.025] | 1 / 8 | 0 / 5 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.044 | [-0.094, +0.011] | 1 / 4 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | -0.010 | [-0.021, +0.000] | 4 / 5 | 0 / 2 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | -0.011 | [-0.024, +0.002] | 3 / 6 | 0 / 1 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.061, +0.044] | 4 / 3 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.067 | [+0.057, +0.076] | 9 / 0 | 8 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.061 | [+0.048, +0.074] | 9 / 0 | 7 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.072 | [+0.028, +0.139] | 6 / 2 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.000 | [-0.002, +0.002] | 4 / 5 | 1 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.001 | [-0.004, +0.001] | 3 / 6 | 1 / 2 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.017 | [-0.022, +0.017] | 0 / 3 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.035 | [+0.022, +0.047] | 7 / 2 | 4 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.037 | [+0.022, +0.053] | 8 / 1 | 4 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.039 | [-0.000, +0.111] | 4 / 2 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.031 | [-0.040, -0.023] | 0 / 9 | 0 / 5 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.025 | [-0.035, -0.015] | 1 / 8 | 0 / 4 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.050 | [-0.072, +0.011] | 0 / 5 | 0 / 0 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg` | `recent_churn` | ROC-AUC | +0.047 | [+0.033, +0.063] | 3 / 1 | 3 / 0 |
| `logreg` | `recent_churn` | AUC | changed | +0.061 | [+0.041, +0.080] | 4 / 0 | 3 / 0 |
| `logreg` | `recent_churn` | P@20 | +0.025 | [-0.013, +0.125] | 2 / 0 | 0 / 0 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.026 | [-0.036, -0.015] | 0 / 4 | 0 / 2 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.022 | [-0.035, -0.009] | 1 / 3 | 0 / 2 |
| `logreg` | `logreg:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.038, +0.050] | 1 / 1 | 0 / 0 |
| `logreg_log` | `recent_churn` | ROC-AUC | +0.051 | [+0.037, +0.067] | 3 / 1 | 3 / 0 |
| `logreg_log` | `recent_churn` | AUC | changed | +0.062 | [+0.042, +0.082] | 4 / 0 | 3 / 0 |
| `logreg_log` | `recent_churn` | P@20 | -0.025 | [-0.075, +0.088] | 1 / 1 | 0 / 0 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.022 | [-0.032, -0.012] | 0 / 4 | 0 / 2 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.021 | [-0.034, -0.008] | 0 / 4 | 0 / 2 |
| `logreg_log` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.050 | [-0.100, +0.025] | 0 / 3 | 0 / 0 |
| `hgb` | `recent_churn` | ROC-AUC | +0.006 | [-0.011, +0.023] | 2 / 2 | 1 / 2 |
| `hgb` | `recent_churn` | AUC | changed | +0.026 | [+0.004, +0.046] | 2 / 2 | 2 / 0 |
| `hgb` | `recent_churn` | P@20 | -0.038 | [-0.100, +0.087] | 0 / 3 | 0 / 0 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.067 | [-0.081, -0.053] | 0 / 4 | 0 / 4 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.058 | [-0.076, -0.040] | 0 / 4 | 0 / 2 |
| `hgb` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.062 | [-0.125, +0.025] | 0 / 3 | 0 / 0 |
| `logreg@3` | `recent_churn` | ROC-AUC | +0.057 | [+0.043, +0.074] | 3 / 1 | 3 / 0 |
| `logreg@3` | `recent_churn` | AUC | changed | +0.070 | [+0.052, +0.092] | 4 / 0 | 3 / 0 |
| `logreg@3` | `recent_churn` | P@20 | +0.012 | [-0.025, +0.100] | 2 / 1 | 0 / 0 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.016 | [-0.024, -0.007] | 2 / 2 | 0 / 2 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.013 | [-0.026, -0.003] | 2 / 2 | 0 / 1 |
| `logreg@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.013 | [-0.075, +0.050] | 1 / 2 | 0 / 0 |
| `logreg_log@3` | `recent_churn` | ROC-AUC | +0.062 | [+0.048, +0.078] | 4 / 0 | 3 / 0 |
| `logreg_log@3` | `recent_churn` | AUC | changed | +0.075 | [+0.056, +0.093] | 4 / 0 | 3 / 0 |
| `logreg_log@3` | `recent_churn` | P@20 | +0.013 | [-0.038, +0.112] | 1 / 0 | 0 / 0 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.011 | [-0.019, -0.003] | 1 / 3 | 0 / 1 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.008 | [-0.019, +0.001] | 1 / 3 | 0 / 1 |
| `logreg_log@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.012 | [-0.063, +0.050] | 1 / 2 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.011 | [-0.019, -0.003] | 1 / 3 | 0 / 1 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.007 | [-0.017, +0.003] | 1 / 3 | 1 / 1 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.075, +0.038] | 1 / 1 | 0 / 0 |
| `hgb@3` | `recent_churn` | ROC-AUC | +0.026 | [+0.008, +0.043] | 3 / 1 | 2 / 1 |
| `hgb@3` | `recent_churn` | AUC | changed | +0.044 | [+0.023, +0.064] | 3 / 1 | 2 / 0 |
| `hgb@3` | `recent_churn` | P@20 | +0.012 | [-0.038, +0.125] | 2 / 1 | 0 / 0 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.046 | [-0.060, -0.033] | 0 / 4 | 0 / 2 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.040 | [-0.058, -0.023] | 0 / 4 | 0 / 2 |
| `hgb@3` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.013 | [-0.062, +0.062] | 0 / 1 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | ROC-AUC | -0.014 | [-0.028, +0.000] | 1 / 3 | 0 / 1 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | AUC | changed | -0.008 | [-0.025, +0.010] | 1 / 3 | 0 / 0 |
| `hgb@3` | `hgb@3:+h_recent_churn,c_loc` | P@20 | +0.012 | [-0.062, +0.063] | 2 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.073 | [+0.058, +0.087] | 4 / 0 | 4 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.083 | [+0.067, +0.100] | 4 / 0 | 4 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.012 | [-0.025, +0.125] | 2 / 1 | 0 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | +0.000 | [-0.001, +0.002] | 2 / 2 | 1 / 0 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.001 | [-0.003, +0.001] | 1 / 3 | 1 / 1 |
| `logreg_log@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.013 | [-0.013, +0.025] | 0 / 1 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | ROC-AUC | +0.041 | [+0.025, +0.057] | 3 / 1 | 2 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | AUC | changed | +0.052 | [+0.030, +0.073] | 4 / 0 | 3 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `recent_churn` | P@20 | +0.000 | [-0.038, +0.100] | 1 / 1 | 0 / 0 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | ROC-AUC | -0.032 | [-0.042, -0.022] | 0 / 4 | 0 / 4 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | AUC | changed | -0.032 | [-0.046, -0.019] | 0 / 4 | 0 / 3 |
| `hgb@3:+h_recent_churn,c_loc` | `logreg:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.062, +0.050] | 0 / 2 | 0 / 0 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg` AUC | `logreg_log` AUC | `hgb` AUC | `logreg@3` AUC | `logreg_log@3` AUC | `hgb@3` AUC | `logreg:+h_recent_churn,c_loc` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC | `hgb@3:+h_recent_churn,c_loc` AUC | `recent_churn` AUC | `loc` AUC | `pagerank` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 553 | 100 (18%) | 303 | 0.821 | 0.842 | 0.815 | 0.879 | 0.876 | 0.840 | 0.897 | 0.901 | 0.881 | 0.846 | 0.895 | 0.338 |
| 2023-09-13 | select | 558 | 109 (20%) | 352 | 0.750 | 0.820 | 0.815 | 0.838 | 0.836 | 0.821 | 0.862 | 0.861 | 0.813 | 0.777 | 0.863 | 0.320 |
| 2023-12-12 | select | 565 | 102 (18%) | 352 | 0.781 | 0.767 | 0.767 | 0.779 | 0.757 | 0.783 | 0.809 | 0.806 | 0.773 | 0.735 | 0.806 | 0.317 |
| 2024-03-11 | select | 578 | 140 (24%) | 361 | 0.811 | 0.805 | 0.799 | 0.817 | 0.806 | 0.805 | 0.814 | 0.813 | 0.792 | 0.746 | 0.812 | 0.355 |
| 2024-06-09 | select | 583 | 123 (21%) | 361 | 0.835 | 0.802 | 0.774 | 0.843 | 0.839 | 0.781 | 0.839 | 0.839 | 0.806 | 0.808 | 0.831 | 0.389 |
| 2024-09-07 | confirm | 583 | 121 (21%) | 350 | 0.830 | 0.827 | 0.791 | 0.836 | 0.838 | 0.804 | 0.832 | 0.830 | 0.808 | 0.758 | 0.831 | 0.386 |
| 2024-12-06 | confirm | 583 | 188 (32%) | 399 | 0.867 | 0.881 | 0.799 | 0.881 | 0.894 | 0.840 | 0.903 | 0.903 | 0.864 | 0.839 | 0.903 | 0.339 |
| 2025-03-06 | confirm | 594 | 184 (31%) | 429 | 0.823 | 0.828 | 0.782 | 0.836 | 0.852 | 0.802 | 0.881 | 0.885 | 0.843 | 0.848 | 0.879 | 0.398 |
| 2025-06-04 | confirm | 603 | 271 (45%) | 513 | 0.796 | 0.797 | 0.781 | 0.804 | 0.793 | 0.787 | 0.803 | 0.800 | 0.776 | 0.683 | 0.804 | 0.341 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
