# Backtest: libuv

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.867 ± 0.067 | 0.724 ± 0.147 | 0.500 ± 0.166 | 0.417 ± 0.115 | 0.222 ± 0.060 |
| `logreg_log@3:-g_` | 0.866 ± 0.066 | 0.701 ± 0.145 | 0.489 ± 0.162 | 0.394 ± 0.101 | 0.227 ± 0.064 |
| `logreg_log@3:-c_` | 0.863 ± 0.064 | 0.699 ± 0.141 | 0.544 ± 0.167 | 0.389 ± 0.117 | 0.220 ± 0.056 |
| `logreg_log@3:-g_,c_` | 0.873 ± 0.062 | 0.687 ± 0.160 | 0.500 ± 0.173 | 0.394 ± 0.129 | 0.229 ± 0.065 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.883 ± 0.056 | 0.726 ± 0.128 | 0.522 ± 0.148 | 0.394 ± 0.104 | 0.231 ± 0.064 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.872 ± 0.062 | 0.732 ± 0.141 | 0.489 ± 0.117 | 0.406 ± 0.092 | 0.229 ± 0.062 |
| `logreg_log@3:-h_cochange` | 0.869 ± 0.065 | 0.720 ± 0.143 | 0.489 ± 0.162 | 0.411 ± 0.105 | 0.229 ± 0.063 |
| `logreg_log@3:-h_` | 0.888 ± 0.052 | 0.705 ± 0.145 | 0.522 ± 0.109 | 0.394 ± 0.068 | 0.238 ± 0.068 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.897 ± 0.045 | 0.699 ± 0.137 | 0.511 ± 0.078 | 0.378 ± 0.075 | 0.233 ± 0.059 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.870 ± 0.075 | 0.708 ± 0.182 | 0.520 ± 0.179 | 0.400 ± 0.127 | 0.224 ± 0.068 |
| `logreg_log@3:-g_` | 0.872 ± 0.070 | 0.682 ± 0.186 | 0.540 ± 0.182 | 0.380 ± 0.110 | 0.228 ± 0.073 |
| `logreg_log@3:-c_` | 0.867 ± 0.075 | 0.686 ± 0.179 | 0.580 ± 0.192 | 0.370 ± 0.125 | 0.224 ± 0.068 |
| `logreg_log@3:-g_,c_` | 0.877 ± 0.074 | 0.659 ± 0.206 | 0.540 ± 0.182 | 0.380 ± 0.144 | 0.232 ± 0.078 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.882 ± 0.062 | 0.709 ± 0.152 | 0.520 ± 0.205 | 0.370 ± 0.115 | 0.232 ± 0.069 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.877 ± 0.064 | 0.722 ± 0.172 | 0.460 ± 0.055 | 0.390 ± 0.096 | 0.232 ± 0.069 |
| `logreg_log@3:-h_cochange` | 0.870 ± 0.073 | 0.704 ± 0.172 | 0.500 ± 0.200 | 0.390 ± 0.108 | 0.232 ± 0.069 |
| `logreg_log@3:-h_` | 0.884 ± 0.061 | 0.676 ± 0.164 | 0.520 ± 0.084 | 0.380 ± 0.057 | 0.240 ± 0.069 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.887 ± 0.059 | 0.663 ± 0.173 | 0.500 ± 0.071 | 0.360 ± 0.074 | 0.232 ± 0.069 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.862 ± 0.068 | 0.743 ± 0.112 | 0.475 ± 0.171 | 0.438 ± 0.111 | 0.220 ± 0.059 |
| `logreg_log@3:-g_` | 0.858 ± 0.070 | 0.724 ± 0.093 | 0.425 ± 0.126 | 0.412 ± 0.103 | 0.225 ± 0.062 |
| `logreg_log@3:-c_` | 0.857 ± 0.059 | 0.716 ± 0.099 | 0.500 ± 0.141 | 0.412 ± 0.118 | 0.215 ± 0.044 |
| `logreg_log@3:-g_,c_` | 0.868 ± 0.053 | 0.722 ± 0.092 | 0.450 ± 0.173 | 0.413 ± 0.125 | 0.225 ± 0.055 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.885 ± 0.057 | 0.747 ± 0.108 | 0.525 ± 0.050 | 0.425 ± 0.096 | 0.230 ± 0.068 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.865 ± 0.068 | 0.745 ± 0.117 | 0.525 ± 0.171 | 0.425 ± 0.096 | 0.225 ± 0.062 |
| `logreg_log@3:-h_cochange` | 0.868 ± 0.064 | 0.741 ± 0.119 | 0.475 ± 0.126 | 0.438 ± 0.111 | 0.225 ± 0.066 |
| `logreg_log@3:-h_` | 0.893 ± 0.047 | 0.742 ± 0.130 | 0.525 ± 0.150 | 0.412 ± 0.085 | 0.235 ± 0.077 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.908 ± 0.022 | 0.744 ± 0.070 | 0.525 ± 0.096 | 0.400 ± 0.082 | 0.235 ± 0.055 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.030 | [-0.060, -0.004] | 5 / 4 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.025 | [-0.019, +0.068] | 6 / 3 | 1 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.039 | [-0.022, +0.067] | 4 / 0 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.031 | [-0.063, -0.003] | 4 / 4 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.002 | [-0.041, +0.048] | 5 / 4 | 1 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.036, +0.061] | 3 / 1 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.034 | [-0.062, -0.005] | 3 / 6 | 0 / 1 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.000 | [-0.049, +0.049] | 5 / 4 | 0 / 1 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.011 | [-0.044, +0.044] | 3 / 3 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.023 | [-0.053, +0.001] | 4 / 4 | 1 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.012 | [-0.053, +0.031] | 6 / 3 | 1 / 2 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.033, +0.058] | 4 / 3 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.013 | [-0.034, +0.008] | 5 / 4 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.027 | [-0.014, +0.068] | 5 / 4 | 2 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.028, +0.056] | 3 / 2 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.025 | [-0.053, +0.004] | 5 / 4 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.033 | [-0.013, +0.079] | 7 / 2 | 1 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.028 | [-0.020, +0.070] | 4 / 0 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.028 | [-0.056, -0.001] | 5 / 4 | 0 / 1 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.021 | [-0.035, +0.071] | 5 / 4 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.033 | [-0.033, +0.056] | 4 / 0 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.009 | [-0.029, +0.008] | 5 / 4 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.007 | [-0.031, +0.046] | 6 / 3 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.039, +0.044] | 4 / 1 | 0 / 0 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.046 | [-0.096, +0.005] | 2 / 2 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.001 | [-0.063, +0.066] | 3 / 1 | 0 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.038 | [-0.050, +0.112] | 2 / 0 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.050 | [-0.108, -0.004] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.020 | [-0.083, +0.052] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.013 | [-0.063, +0.087] | 1 / 0 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.051 | [-0.111, -0.010] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.029 | [-0.097, +0.041] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.012 | [-0.075, +0.063] | 1 / 1 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.040 | [-0.089, -0.002] | 1 / 2 | 0 / 1 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.023 | [-0.080, +0.039] | 3 / 1 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.013 | [-0.062, +0.075] | 2 / 1 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.023 | [-0.063, +0.007] | 2 / 2 | 0 / 1 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.003 | [-0.062, +0.060] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.025 | [-0.062, +0.082] | 1 / 0 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.043 | [-0.098, +0.013] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.000 | [-0.063, +0.072] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.025 | [-0.044, +0.094] | 1 / 0 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.041 | [-0.091, +0.005] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.003 | [-0.072, +0.054] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.038 | [-0.050, +0.088] | 2 / 0 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.015 | [-0.055, +0.020] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.002 | [-0.061, +0.069] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.012 | [-0.087, +0.062] | 2 / 1 | 0 / 0 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg_log@3` AUC | `logreg_log@3:-g_` AUC | `logreg_log@3:-c_` AUC | `logreg_log@3:-g_,c_` AUC | `logreg_log@3:-h_bugfix,h_recent_bugfixes` AUC | `logreg_log@3:-h_top_author,h_minor_authors` AUC | `logreg_log@3:-h_cochange` AUC | `logreg_log@3:-h_` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 152 | 10 (7%) | 29 | 0.821 | 0.828 | 0.808 | 0.809 | 0.863 | 0.862 | 0.828 | 0.899 | 0.895 |
| 2023-09-13 | select | 152 | 17 (11%) | 33 | 0.810 | 0.821 | 0.815 | 0.820 | 0.830 | 0.824 | 0.810 | 0.855 | 0.854 |
| 2023-12-12 | select | 152 | 15 (10%) | 29 | 0.859 | 0.858 | 0.858 | 0.857 | 0.864 | 0.853 | 0.856 | 0.845 | 0.843 |
| 2024-03-11 | select | 152 | 7 (5%) | 41 | 0.998 | 0.992 | 0.994 | 0.990 | 0.990 | 0.988 | 0.995 | 0.983 | 0.986 |
| 2024-06-09 | select | 152 | 18 (12%) | 49 | 0.861 | 0.858 | 0.858 | 0.910 | 0.862 | 0.861 | 0.859 | 0.837 | 0.858 |
| 2024-09-07 | confirm | 152 | 19 (12%) | 45 | 0.799 | 0.789 | 0.806 | 0.838 | 0.807 | 0.797 | 0.811 | 0.825 | 0.885 |
| 2024-12-06 | confirm | 153 | 9 (6%) | 44 | 0.812 | 0.809 | 0.808 | 0.809 | 0.886 | 0.820 | 0.816 | 0.910 | 0.933 |
| 2025-03-06 | confirm | 153 | 11 (7%) | 48 | 0.938 | 0.932 | 0.916 | 0.919 | 0.941 | 0.943 | 0.941 | 0.933 | 0.919 |
| 2025-06-04 | confirm | 153 | 14 (9%) | 46 | 0.901 | 0.902 | 0.900 | 0.906 | 0.906 | 0.901 | 0.902 | 0.903 | 0.896 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
