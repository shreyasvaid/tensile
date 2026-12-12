# Backtest: redis

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.942 ± 0.025 | 0.770 ± 0.082 | 0.767 ± 0.150 | 0.700 ± 0.112 | 0.484 ± 0.110 |
| `logreg_log@3:-g_` | 0.945 ± 0.023 | 0.783 ± 0.076 | 0.800 ± 0.141 | 0.706 ± 0.101 | 0.496 ± 0.104 |
| `logreg_log@3:-c_` | 0.947 ± 0.023 | 0.773 ± 0.092 | 0.767 ± 0.112 | 0.689 ± 0.132 | 0.504 ± 0.113 |
| `logreg_log@3:-g_,c_` | 0.949 ± 0.021 | 0.787 ± 0.084 | 0.822 ± 0.097 | 0.689 ± 0.129 | 0.520 ± 0.113 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.945 ± 0.023 | 0.774 ± 0.082 | 0.756 ± 0.142 | 0.683 ± 0.117 | 0.498 ± 0.109 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.943 ± 0.027 | 0.770 ± 0.081 | 0.789 ± 0.145 | 0.672 ± 0.112 | 0.489 ± 0.103 |
| `logreg_log@3:-h_cochange` | 0.943 ± 0.025 | 0.769 ± 0.082 | 0.767 ± 0.150 | 0.700 ± 0.112 | 0.482 ± 0.110 |
| `logreg_log@3:-h_` | 0.920 ± 0.014 | 0.783 ± 0.061 | 0.756 ± 0.073 | 0.622 ± 0.100 | 0.424 ± 0.091 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.940 ± 0.020 | 0.805 ± 0.098 | 0.844 ± 0.113 | 0.728 ± 0.091 | 0.500 ± 0.091 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.941 ± 0.035 | 0.757 ± 0.099 | 0.720 ± 0.148 | 0.660 ± 0.134 | 0.456 ± 0.132 |
| `logreg_log@3:-g_` | 0.945 ± 0.032 | 0.776 ± 0.092 | 0.780 ± 0.148 | 0.690 ± 0.134 | 0.480 ± 0.126 |
| `logreg_log@3:-c_` | 0.945 ± 0.029 | 0.762 ± 0.105 | 0.700 ± 0.071 | 0.630 ± 0.115 | 0.468 ± 0.132 |
| `logreg_log@3:-g_,c_` | 0.949 ± 0.027 | 0.782 ± 0.093 | 0.780 ± 0.110 | 0.630 ± 0.125 | 0.496 ± 0.137 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.942 ± 0.031 | 0.756 ± 0.098 | 0.720 ± 0.164 | 0.620 ± 0.120 | 0.464 ± 0.128 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.941 ± 0.037 | 0.760 ± 0.096 | 0.780 ± 0.179 | 0.640 ± 0.139 | 0.468 ± 0.123 |
| `logreg_log@3:-h_cochange` | 0.941 ± 0.035 | 0.754 ± 0.099 | 0.720 ± 0.148 | 0.660 ± 0.134 | 0.456 ± 0.131 |
| `logreg_log@3:-h_` | 0.919 ± 0.016 | 0.761 ± 0.070 | 0.760 ± 0.089 | 0.570 ± 0.067 | 0.368 ± 0.064 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.939 ± 0.022 | 0.776 ± 0.109 | 0.820 ± 0.130 | 0.680 ± 0.076 | 0.456 ± 0.082 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.944 ± 0.007 | 0.786 ± 0.063 | 0.825 ± 0.150 | 0.750 ± 0.058 | 0.520 ± 0.077 |
| `logreg_log@3:-g_` | 0.946 ± 0.008 | 0.791 ± 0.062 | 0.825 ± 0.150 | 0.725 ± 0.050 | 0.515 ± 0.082 |
| `logreg_log@3:-c_` | 0.948 ± 0.015 | 0.786 ± 0.087 | 0.850 ± 0.100 | 0.762 ± 0.125 | 0.550 ± 0.076 |
| `logreg_log@3:-g_,c_` | 0.949 ± 0.016 | 0.793 ± 0.084 | 0.875 ± 0.050 | 0.762 ± 0.103 | 0.550 ± 0.081 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.948 ± 0.008 | 0.797 ± 0.062 | 0.800 ± 0.115 | 0.762 ± 0.048 | 0.540 ± 0.077 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.946 ± 0.008 | 0.783 ± 0.068 | 0.800 ± 0.115 | 0.713 ± 0.063 | 0.515 ± 0.082 |
| `logreg_log@3:-h_cochange` | 0.946 ± 0.008 | 0.788 ± 0.063 | 0.825 ± 0.150 | 0.750 ± 0.058 | 0.515 ± 0.082 |
| `logreg_log@3:-h_` | 0.921 ± 0.014 | 0.810 ± 0.039 | 0.750 ± 0.058 | 0.688 ± 0.103 | 0.495 ± 0.068 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.942 ± 0.022 | 0.842 ± 0.082 | 0.875 ± 0.096 | 0.787 ± 0.075 | 0.555 ± 0.075 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.002 | [-0.010, +0.015] | 5 / 4 | 2 / 2 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.036 | [-0.061, -0.012] | 2 / 7 | 1 / 4 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.028 | [-0.106, +0.022] | 5 / 4 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.005 | [-0.007, +0.015] | 5 / 4 | 2 / 2 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.023 | [-0.050, +0.003] | 2 / 7 | 1 / 3 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.022 | [-0.083, +0.047] | 4 / 5 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.006 | [-0.005, +0.019] | 6 / 3 | 3 / 2 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.033 | [-0.061, -0.008] | 3 / 6 | 1 / 2 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.039 | [-0.108, +0.020] | 3 / 5 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.009 | [-0.004, +0.019] | 6 / 3 | 3 / 1 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.019 | [-0.048, +0.007] | 2 / 7 | 1 / 2 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.039 | [-0.089, +0.033] | 2 / 4 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.004 | [-0.008, +0.014] | 6 / 3 | 2 / 1 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.031 | [-0.050, -0.004] | 3 / 6 | 1 / 3 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.044 | [-0.103, +0.017] | 3 / 4 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.003 | [-0.011, +0.015] | 5 / 4 | 2 / 2 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.035 | [-0.059, -0.008] | 2 / 7 | 1 / 3 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.056 | [-0.108, +0.020] | 2 / 5 | 0 / 1 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.003 | [-0.008, +0.015] | 5 / 4 | 2 / 2 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.036 | [-0.061, -0.010] | 2 / 7 | 1 / 3 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.028 | [-0.106, +0.017] | 5 / 4 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.021 | [-0.032, -0.010] | 1 / 8 | 0 / 4 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.022 | [-0.047, +0.004] | 3 / 6 | 0 / 2 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.106 | [-0.161, -0.033] | 1 / 7 | 0 / 1 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.003 | [-0.011, +0.018] | 2 / 2 | 0 / 1 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.056 | [-0.089, -0.025] | 0 / 4 | 0 / 2 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.038 | [-0.138, +0.069] | 2 / 2 | 0 / 1 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.004 | [-0.008, +0.018] | 2 / 2 | 1 / 1 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.050 | [-0.083, -0.018] | 0 / 4 | 0 / 2 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.063 | [-0.150, +0.062] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.007 | [-0.006, +0.021] | 3 / 1 | 2 / 1 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.055 | [-0.089, -0.027] | 0 / 4 | 0 / 1 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.137, +0.062] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.008 | [-0.007, +0.022] | 3 / 1 | 2 / 1 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.049 | [-0.085, -0.018] | 0 / 4 | 0 / 1 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.137, +0.063] | 1 / 2 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.006 | [-0.005, +0.018] | 3 / 1 | 1 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.044 | [-0.077, -0.016] | 1 / 3 | 0 / 2 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.125, +0.069] | 2 / 1 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.004 | [-0.009, +0.018] | 2 / 2 | 1 / 1 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.058 | [-0.090, -0.028] | 0 / 4 | 0 / 2 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.075 | [-0.150, +0.025] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.004 | [-0.008, +0.018] | 2 / 2 | 1 / 1 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.053 | [-0.086, -0.021] | 0 / 4 | 0 / 2 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.038 | [-0.150, +0.050] | 2 / 2 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.021 | [-0.035, -0.009] | 0 / 4 | 0 / 2 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.031 | [-0.062, -0.004] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.100 | [-0.188, +0.025] | 1 / 2 | 0 / 0 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg_log@3` AUC | `logreg_log@3:-g_` AUC | `logreg_log@3:-c_` AUC | `logreg_log@3:-g_,c_` AUC | `logreg_log@3:-h_bugfix,h_recent_bugfixes` AUC | `logreg_log@3:-h_top_author,h_minor_authors` AUC | `logreg_log@3:-h_cochange` AUC | `logreg_log@3:-h_` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 492 | 35 (7%) | 65 | 0.937 | 0.937 | 0.945 | 0.947 | 0.937 | 0.936 | 0.938 | 0.915 | 0.919 |
| 2023-09-13 | select | 492 | 39 (8%) | 74 | 0.976 | 0.979 | 0.976 | 0.979 | 0.975 | 0.978 | 0.976 | 0.941 | 0.915 |
| 2023-12-12 | select | 497 | 34 (7%) | 153 | 0.963 | 0.963 | 0.965 | 0.964 | 0.961 | 0.966 | 0.962 | 0.917 | 0.947 |
| 2024-03-11 | select | 499 | 25 (5%) | 149 | 0.884 | 0.895 | 0.900 | 0.908 | 0.893 | 0.882 | 0.885 | 0.896 | 0.965 |
| 2024-06-09 | select | 503 | 25 (5%) | 69 | 0.943 | 0.949 | 0.940 | 0.948 | 0.944 | 0.945 | 0.942 | 0.925 | 0.951 |
| 2024-09-07 | confirm | 503 | 42 (8%) | 77 | 0.941 | 0.943 | 0.949 | 0.949 | 0.939 | 0.944 | 0.943 | 0.915 | 0.918 |
| 2024-12-06 | confirm | 507 | 47 (9%) | 140 | 0.952 | 0.953 | 0.959 | 0.960 | 0.948 | 0.954 | 0.955 | 0.913 | 0.927 |
| 2025-03-06 | confirm | 510 | 32 (6%) | 152 | 0.949 | 0.952 | 0.958 | 0.960 | 0.958 | 0.949 | 0.949 | 0.913 | 0.958 |
| 2025-06-04 | confirm | 518 | 33 (6%) | 97 | 0.936 | 0.936 | 0.928 | 0.927 | 0.947 | 0.936 | 0.936 | 0.941 | 0.963 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
