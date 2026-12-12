# Backtest: sqlite

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.876 ± 0.021 | 0.788 ± 0.057 | 0.956 ± 0.073 | 0.861 ± 0.042 | 0.664 ± 0.037 |
| `logreg_log@3:-g_` | 0.878 ± 0.017 | 0.792 ± 0.055 | 0.956 ± 0.073 | 0.861 ± 0.049 | 0.662 ± 0.029 |
| `logreg_log@3:-c_` | 0.883 ± 0.022 | 0.796 ± 0.056 | 0.933 ± 0.100 | 0.856 ± 0.073 | 0.656 ± 0.022 |
| `logreg_log@3:-g_,c_` | 0.886 ± 0.019 | 0.800 ± 0.051 | 0.933 ± 0.071 | 0.867 ± 0.050 | 0.669 ± 0.028 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.874 ± 0.016 | 0.778 ± 0.064 | 0.922 ± 0.083 | 0.833 ± 0.066 | 0.647 ± 0.044 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.877 ± 0.021 | 0.789 ± 0.057 | 0.967 ± 0.071 | 0.872 ± 0.057 | 0.653 ± 0.033 |
| `logreg_log@3:-h_cochange` | 0.876 ± 0.021 | 0.789 ± 0.058 | 0.944 ± 0.073 | 0.856 ± 0.046 | 0.667 ± 0.042 |
| `logreg_log@3:-h_` | 0.848 ± 0.027 | 0.749 ± 0.059 | 0.933 ± 0.050 | 0.783 ± 0.071 | 0.598 ± 0.041 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.863 ± 0.024 | 0.771 ± 0.046 | 0.922 ± 0.083 | 0.856 ± 0.092 | 0.651 ± 0.040 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.890 ± 0.008 | 0.779 ± 0.076 | 0.980 ± 0.045 | 0.870 ± 0.045 | 0.668 ± 0.036 |
| `logreg_log@3:-g_` | 0.889 ± 0.008 | 0.778 ± 0.072 | 0.980 ± 0.045 | 0.860 ± 0.055 | 0.668 ± 0.033 |
| `logreg_log@3:-c_` | 0.895 ± 0.013 | 0.787 ± 0.077 | 0.980 ± 0.045 | 0.870 ± 0.067 | 0.668 ± 0.018 |
| `logreg_log@3:-g_,c_` | 0.896 ± 0.013 | 0.787 ± 0.068 | 0.980 ± 0.045 | 0.880 ± 0.045 | 0.668 ± 0.027 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.882 ± 0.011 | 0.765 ± 0.084 | 0.900 ± 0.100 | 0.830 ± 0.076 | 0.652 ± 0.048 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.891 ± 0.008 | 0.779 ± 0.075 | 1.000 ± 0.000 | 0.860 ± 0.074 | 0.668 ± 0.027 |
| `logreg_log@3:-h_cochange` | 0.890 ± 0.010 | 0.779 ± 0.078 | 0.960 ± 0.055 | 0.850 ± 0.050 | 0.680 ± 0.045 |
| `logreg_log@3:-h_` | 0.859 ± 0.019 | 0.753 ± 0.077 | 0.960 ± 0.055 | 0.760 ± 0.089 | 0.596 ± 0.043 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.868 ± 0.016 | 0.769 ± 0.060 | 0.900 ± 0.100 | 0.830 ± 0.091 | 0.648 ± 0.048 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.858 ± 0.017 | 0.800 ± 0.024 | 0.925 ± 0.096 | 0.850 ± 0.041 | 0.660 ± 0.043 |
| `logreg_log@3:-g_` | 0.864 ± 0.016 | 0.809 ± 0.025 | 0.925 ± 0.096 | 0.863 ± 0.048 | 0.655 ± 0.025 |
| `logreg_log@3:-c_` | 0.868 ± 0.022 | 0.807 ± 0.016 | 0.875 ± 0.126 | 0.838 ± 0.085 | 0.640 ± 0.016 |
| `logreg_log@3:-g_,c_` | 0.874 ± 0.020 | 0.817 ± 0.011 | 0.875 ± 0.050 | 0.850 ± 0.058 | 0.670 ± 0.035 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.863 ± 0.017 | 0.793 ± 0.028 | 0.950 ± 0.058 | 0.838 ± 0.063 | 0.640 ± 0.043 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.859 ± 0.018 | 0.802 ± 0.025 | 0.925 ± 0.096 | 0.887 ± 0.025 | 0.635 ± 0.034 |
| `logreg_log@3:-h_cochange` | 0.858 ± 0.018 | 0.800 ± 0.024 | 0.925 ± 0.096 | 0.863 ± 0.048 | 0.650 ± 0.038 |
| `logreg_log@3:-h_` | 0.834 ± 0.032 | 0.743 ± 0.035 | 0.900 ± 0.000 | 0.812 ± 0.025 | 0.600 ± 0.043 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.858 ± 0.034 | 0.774 ± 0.031 | 0.950 ± 0.058 | 0.887 ± 0.095 | 0.655 ± 0.034 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.013 | [+0.001, +0.024] | 7 / 2 | 2 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.017 | [+0.001, +0.031] | 7 / 2 | 1 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.050, +0.050] | 3 / 4 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.015 | [+0.004, +0.024] | 7 / 2 | 2 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.020 | [+0.004, +0.038] | 8 / 1 | 1 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.006 | [-0.056, +0.056] | 2 / 4 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.020 | [+0.010, +0.029] | 8 / 1 | 4 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.025 | [+0.011, +0.043] | 6 / 3 | 3 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.053, +0.056] | 4 / 4 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.023 | [+0.014, +0.032] | 8 / 1 | 4 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.029 | [+0.014, +0.044] | 8 / 1 | 3 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.011 | [-0.039, +0.070] | 4 / 4 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.011 | [+0.002, +0.022] | 7 / 2 | 2 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.006 | [-0.007, +0.022] | 5 / 4 | 1 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.022 | [-0.072, +0.022] | 1 / 4 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.014 | [+0.003, +0.025] | 7 / 2 | 2 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.018 | [+0.003, +0.034] | 7 / 2 | 1 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.017 | [-0.050, +0.064] | 2 / 4 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.013 | [+0.003, +0.023] | 7 / 2 | 2 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.017 | [+0.002, +0.035] | 7 / 2 | 1 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.056, +0.056] | 2 / 4 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.015 | [-0.026, -0.003] | 1 / 8 | 0 / 2 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.023 | [-0.040, -0.006] | 1 / 8 | 0 / 2 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.072 | [-0.120, -0.003] | 1 / 7 | 0 / 0 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.000 | [-0.014, +0.014] | 2 / 2 | 1 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.026 | [+0.004, +0.047] | 3 / 1 | 1 / 0 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.037 | [-0.094, +0.038] | 1 / 3 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.006 | [-0.008, +0.020] | 2 / 2 | 1 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.035 | [+0.012, +0.060] | 4 / 0 | 1 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.100, +0.050] | 1 / 3 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.010 | [-0.004, +0.024] | 3 / 1 | 1 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.034 | [+0.013, +0.053] | 4 / 0 | 1 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.050 | [-0.113, +0.025] | 1 / 2 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.016 | [+0.001, +0.030] | 3 / 1 | 1 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.043 | [+0.023, +0.065] | 4 / 0 | 1 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.037 | [-0.100, +0.044] | 1 / 3 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.006 | [-0.006, +0.020] | 2 / 2 | 1 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.020 | [-0.001, +0.038] | 3 / 1 | 1 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.050 | [-0.112, +0.025] | 0 / 3 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.002 | [-0.012, +0.013] | 2 / 2 | 1 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.028 | [+0.004, +0.047] | 3 / 1 | 1 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.087, +0.050] | 1 / 2 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | +0.000 | [-0.012, +0.013] | 2 / 2 | 1 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | +0.026 | [+0.004, +0.046] | 3 / 1 | 1 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.107, +0.038] | 1 / 2 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.024 | [-0.041, -0.010] | 0 / 4 | 0 / 2 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.031 | [-0.052, -0.009] | 0 / 4 | 0 / 2 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.075 | [-0.150, +0.025] | 1 / 3 | 0 / 0 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg_log@3` AUC | `logreg_log@3:-g_` AUC | `logreg_log@3:-c_` AUC | `logreg_log@3:-g_,c_` AUC | `logreg_log@3:-h_bugfix,h_recent_bugfixes` AUC | `logreg_log@3:-h_top_author,h_minor_authors` AUC | `logreg_log@3:-h_cochange` AUC | `logreg_log@3:-h_` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 361 | 61 (17%) | 130 | 0.900 | 0.897 | 0.915 | 0.914 | 0.897 | 0.899 | 0.902 | 0.879 | 0.875 |
| 2023-09-13 | select | 364 | 61 (17%) | 132 | 0.880 | 0.880 | 0.897 | 0.899 | 0.876 | 0.880 | 0.879 | 0.836 | 0.855 |
| 2023-12-12 | select | 366 | 60 (16%) | 98 | 0.893 | 0.894 | 0.891 | 0.896 | 0.881 | 0.892 | 0.894 | 0.846 | 0.850 |
| 2024-03-11 | select | 369 | 58 (16%) | 131 | 0.882 | 0.881 | 0.880 | 0.879 | 0.870 | 0.889 | 0.881 | 0.859 | 0.868 |
| 2024-06-09 | select | 370 | 55 (15%) | 151 | 0.895 | 0.893 | 0.892 | 0.890 | 0.890 | 0.897 | 0.895 | 0.878 | 0.890 |
| 2024-09-07 | confirm | 371 | 54 (15%) | 174 | 0.881 | 0.887 | 0.888 | 0.894 | 0.880 | 0.883 | 0.883 | 0.874 | 0.879 |
| 2024-12-06 | confirm | 366 | 68 (19%) | 170 | 0.845 | 0.851 | 0.874 | 0.878 | 0.852 | 0.845 | 0.848 | 0.824 | 0.869 |
| 2025-03-06 | confirm | 364 | 63 (17%) | 138 | 0.859 | 0.864 | 0.872 | 0.875 | 0.875 | 0.863 | 0.859 | 0.840 | 0.875 |
| 2025-06-04 | confirm | 360 | 67 (19%) | 151 | 0.845 | 0.854 | 0.837 | 0.847 | 0.846 | 0.845 | 0.841 | 0.798 | 0.807 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
