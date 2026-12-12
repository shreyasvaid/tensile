# Backtest: git

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.773 ± 0.064 | 0.654 ± 0.084 | 0.700 ± 0.166 | 0.600 ± 0.180 | 0.500 ± 0.195 |
| `logreg_log@3:-g_` | 0.775 ± 0.062 | 0.662 ± 0.083 | 0.733 ± 0.173 | 0.650 ± 0.166 | 0.491 ± 0.193 |
| `logreg_log@3:-c_` | 0.781 ± 0.064 | 0.659 ± 0.084 | 0.711 ± 0.196 | 0.617 ± 0.197 | 0.502 ± 0.190 |
| `logreg_log@3:-g_,c_` | 0.785 ± 0.057 | 0.669 ± 0.079 | 0.733 ± 0.180 | 0.589 ± 0.164 | 0.507 ± 0.187 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.775 ± 0.066 | 0.656 ± 0.087 | 0.700 ± 0.158 | 0.611 ± 0.162 | 0.498 ± 0.199 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.772 ± 0.065 | 0.653 ± 0.085 | 0.711 ± 0.136 | 0.600 ± 0.160 | 0.509 ± 0.181 |
| `logreg_log@3:-h_cochange` | 0.777 ± 0.053 | 0.655 ± 0.077 | 0.722 ± 0.164 | 0.606 ± 0.165 | 0.504 ± 0.186 |
| `logreg_log@3:-h_` | 0.782 ± 0.059 | 0.659 ± 0.077 | 0.644 ± 0.142 | 0.528 ± 0.142 | 0.520 ± 0.168 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.799 ± 0.046 | 0.694 ± 0.060 | 0.733 ± 0.112 | 0.672 ± 0.168 | 0.542 ± 0.167 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.798 ± 0.039 | 0.691 ± 0.059 | 0.720 ± 0.217 | 0.640 ± 0.227 | 0.520 ± 0.227 |
| `logreg_log@3:-g_` | 0.796 ± 0.039 | 0.698 ± 0.057 | 0.720 ± 0.217 | 0.650 ± 0.215 | 0.512 ± 0.218 |
| `logreg_log@3:-c_` | 0.811 ± 0.039 | 0.699 ± 0.059 | 0.660 ± 0.230 | 0.660 ± 0.230 | 0.512 ± 0.210 |
| `logreg_log@3:-g_,c_` | 0.805 ± 0.044 | 0.703 ± 0.061 | 0.680 ± 0.217 | 0.600 ± 0.190 | 0.508 ± 0.227 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.798 ± 0.039 | 0.690 ± 0.060 | 0.720 ± 0.217 | 0.650 ± 0.203 | 0.520 ± 0.229 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.798 ± 0.039 | 0.691 ± 0.059 | 0.700 ± 0.158 | 0.620 ± 0.196 | 0.532 ± 0.204 |
| `logreg_log@3:-h_cochange` | 0.796 ± 0.039 | 0.688 ± 0.058 | 0.720 ± 0.217 | 0.640 ± 0.204 | 0.512 ± 0.213 |
| `logreg_log@3:-h_` | 0.808 ± 0.035 | 0.695 ± 0.054 | 0.700 ± 0.141 | 0.570 ± 0.168 | 0.552 ± 0.183 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.815 ± 0.033 | 0.718 ± 0.043 | 0.700 ± 0.100 | 0.620 ± 0.202 | 0.548 ± 0.208 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.742 ± 0.081 | 0.608 ± 0.095 | 0.675 ± 0.096 | 0.550 ± 0.108 | 0.475 ± 0.178 |
| `logreg_log@3:-g_` | 0.747 ± 0.082 | 0.617 ± 0.096 | 0.750 ± 0.129 | 0.650 ± 0.108 | 0.465 ± 0.185 |
| `logreg_log@3:-c_` | 0.744 ± 0.075 | 0.609 ± 0.090 | 0.775 ± 0.150 | 0.562 ± 0.160 | 0.490 ± 0.194 |
| `logreg_log@3:-g_,c_` | 0.760 ± 0.066 | 0.626 ± 0.085 | 0.800 ± 0.115 | 0.575 ± 0.150 | 0.505 ± 0.158 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.745 ± 0.086 | 0.613 ± 0.104 | 0.675 ± 0.050 | 0.562 ± 0.095 | 0.470 ± 0.182 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.740 ± 0.082 | 0.606 ± 0.096 | 0.725 ± 0.126 | 0.575 ± 0.126 | 0.480 ± 0.174 |
| `logreg_log@3:-h_cochange` | 0.753 ± 0.066 | 0.614 ± 0.086 | 0.725 ± 0.096 | 0.562 ± 0.111 | 0.495 ± 0.177 |
| `logreg_log@3:-h_` | 0.750 ± 0.072 | 0.613 ± 0.085 | 0.575 ± 0.126 | 0.475 ± 0.096 | 0.480 ± 0.163 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.779 ± 0.056 | 0.664 ± 0.071 | 0.775 ± 0.126 | 0.737 ± 0.103 | 0.535 ± 0.129 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.025 | [-0.036, -0.016] | 0 / 9 | 0 / 4 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.040 | [-0.051, -0.029] | 1 / 8 | 0 / 4 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.072 | [-0.136, +0.006] | 2 / 5 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.024 | [-0.034, -0.015] | 2 / 7 | 0 / 3 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.032 | [-0.043, -0.021] | 1 / 8 | 0 / 4 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.022 | [-0.103, +0.028] | 2 / 4 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.018 | [-0.026, -0.009] | 2 / 7 | 0 / 3 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.035 | [-0.048, -0.024] | 1 / 8 | 0 / 4 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.056 | [-0.100, +0.025] | 3 / 5 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.014 | [-0.021, -0.005] | 1 / 8 | 0 / 1 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.025 | [-0.034, -0.016] | 2 / 7 | 0 / 4 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.083 | [-0.131, +0.000] | 1 / 6 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.024 | [-0.032, -0.015] | 1 / 8 | 0 / 3 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.038 | [-0.049, -0.028] | 0 / 9 | 0 / 4 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.061 | [-0.133, +0.000] | 2 / 6 | 0 / 1 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.026 | [-0.036, -0.017] | 1 / 8 | 0 / 4 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.041 | [-0.053, -0.030] | 1 / 8 | 0 / 4 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.072 | [-0.125, +0.011] | 2 / 6 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.022 | [-0.031, -0.014] | 1 / 8 | 0 / 4 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.039 | [-0.050, -0.027] | 0 / 9 | 0 / 5 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.067 | [-0.120, +0.022] | 2 / 6 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.016 | [-0.022, -0.010] | 4 / 5 | 0 / 4 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.035 | [-0.046, -0.026] | 0 / 9 | 0 / 4 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.144 | [-0.206, -0.069] | 1 / 8 | 0 / 3 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.036 | [-0.049, -0.025] | 0 / 4 | 0 / 3 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.056 | [-0.073, -0.039] | 0 / 4 | 0 / 3 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.188 | [-0.282, -0.087] | 0 / 4 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.031 | [-0.041, -0.019] | 1 / 3 | 0 / 2 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.047 | [-0.061, -0.034] | 0 / 4 | 0 / 3 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.087 | [-0.213, -0.013] | 0 / 3 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.035 | [-0.047, -0.025] | 0 / 4 | 0 / 3 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.055 | [-0.070, -0.041] | 0 / 4 | 0 / 3 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.175 | [-0.262, -0.081] | 0 / 4 | 0 / 1 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.019 | [-0.027, -0.010] | 0 / 4 | 0 / 1 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.038 | [-0.052, -0.027] | 0 / 4 | 0 / 3 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.163 | [-0.225, -0.031] | 0 / 4 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.034 | [-0.047, -0.021] | 0 / 4 | 0 / 2 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.051 | [-0.067, -0.035] | 0 / 4 | 0 / 3 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.175 | [-0.287, -0.087] | 0 / 4 | 0 / 1 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.038 | [-0.051, -0.024] | 1 / 3 | 0 / 2 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.059 | [-0.074, -0.043] | 0 / 4 | 0 / 3 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.163 | [-0.269, -0.062] | 0 / 4 | 0 / 1 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.025 | [-0.036, -0.014] | 0 / 4 | 0 / 2 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.050 | [-0.064, -0.037] | 0 / 4 | 0 / 3 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.175 | [-0.250, -0.062] | 0 / 4 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.028 | [-0.040, -0.018] | 1 / 3 | 0 / 3 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.051 | [-0.066, -0.037] | 0 / 4 | 0 / 3 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.263 | [-0.362, -0.150] | 0 / 4 | 0 / 4 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg_log@3` AUC | `logreg_log@3:-g_` AUC | `logreg_log@3:-c_` AUC | `logreg_log@3:-g_,c_` AUC | `logreg_log@3:-h_bugfix,h_recent_bugfixes` AUC | `logreg_log@3:-h_top_author,h_minor_authors` AUC | `logreg_log@3:-h_cochange` AUC | `logreg_log@3:-h_` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 866 | 64 (7%) | 454 | 0.854 | 0.850 | 0.867 | 0.869 | 0.853 | 0.854 | 0.850 | 0.859 | 0.871 |
| 2023-09-13 | select | 877 | 60 (7%) | 387 | 0.777 | 0.767 | 0.789 | 0.770 | 0.779 | 0.780 | 0.773 | 0.800 | 0.799 |
| 2023-12-12 | select | 882 | 68 (8%) | 439 | 0.752 | 0.753 | 0.769 | 0.762 | 0.751 | 0.751 | 0.754 | 0.763 | 0.791 |
| 2024-03-11 | select | 890 | 151 (17%) | 496 | 0.817 | 0.815 | 0.832 | 0.831 | 0.818 | 0.815 | 0.819 | 0.819 | 0.818 |
| 2024-06-09 | select | 897 | 244 (27%) | 567 | 0.791 | 0.796 | 0.796 | 0.794 | 0.790 | 0.792 | 0.782 | 0.798 | 0.795 |
| 2024-09-07 | confirm | 901 | 214 (24%) | 529 | 0.786 | 0.788 | 0.780 | 0.778 | 0.787 | 0.788 | 0.783 | 0.790 | 0.788 |
| 2024-12-06 | confirm | 910 | 108 (12%) | 457 | 0.657 | 0.660 | 0.666 | 0.690 | 0.656 | 0.655 | 0.692 | 0.689 | 0.736 |
| 2025-03-06 | confirm | 924 | 105 (11%) | 442 | 0.694 | 0.701 | 0.700 | 0.727 | 0.694 | 0.688 | 0.706 | 0.690 | 0.735 |
| 2025-06-04 | confirm | 932 | 58 (6%) | 401 | 0.832 | 0.840 | 0.830 | 0.843 | 0.843 | 0.829 | 0.832 | 0.831 | 0.855 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
