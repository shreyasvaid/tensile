# Backtest: curl

9 held-out windows, test dates 2023-06-15 to 2025-06-04, every 90 days, 180-day label horizon. Windows up to 2024-06-09 (5) are for choosing between scorers; the remaining 4 confirm the choice.

*AUC | changed* is ROC-AUC among files that changed in the label window: does the ranking separate fixed files from files that were merely busy?

## All windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.832 ± 0.042 | 0.761 ± 0.056 | 0.944 ± 0.073 | 0.917 ± 0.050 | 0.771 ± 0.091 |
| `logreg_log@3:-g_` | 0.832 ± 0.039 | 0.762 ± 0.056 | 0.944 ± 0.073 | 0.928 ± 0.051 | 0.791 ± 0.093 |
| `logreg_log@3:-c_` | 0.836 ± 0.052 | 0.765 ± 0.068 | 0.956 ± 0.053 | 0.917 ± 0.035 | 0.800 ± 0.088 |
| `logreg_log@3:-g_,c_` | 0.835 ± 0.049 | 0.764 ± 0.066 | 0.967 ± 0.050 | 0.928 ± 0.044 | 0.798 ± 0.092 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.834 ± 0.044 | 0.762 ± 0.058 | 0.933 ± 0.071 | 0.894 ± 0.077 | 0.782 ± 0.095 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.833 ± 0.041 | 0.761 ± 0.055 | 0.933 ± 0.071 | 0.906 ± 0.058 | 0.776 ± 0.081 |
| `logreg_log@3:-h_cochange` | 0.833 ± 0.042 | 0.762 ± 0.056 | 0.944 ± 0.073 | 0.911 ± 0.049 | 0.773 ± 0.092 |
| `logreg_log@3:-h_` | 0.838 ± 0.038 | 0.766 ± 0.054 | 0.922 ± 0.044 | 0.894 ± 0.053 | 0.791 ± 0.107 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.849 ± 0.040 | 0.776 ± 0.059 | 0.978 ± 0.044 | 0.917 ± 0.050 | 0.809 ± 0.092 |

## Selection windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.823 ± 0.045 | 0.743 ± 0.058 | 0.940 ± 0.089 | 0.900 ± 0.050 | 0.708 ± 0.018 |
| `logreg_log@3:-g_` | 0.823 ± 0.042 | 0.742 ± 0.058 | 0.940 ± 0.089 | 0.900 ± 0.035 | 0.728 ± 0.030 |
| `logreg_log@3:-c_` | 0.828 ± 0.052 | 0.750 ± 0.068 | 0.960 ± 0.055 | 0.910 ± 0.042 | 0.744 ± 0.052 |
| `logreg_log@3:-g_,c_` | 0.826 ± 0.051 | 0.747 ± 0.068 | 0.980 ± 0.045 | 0.940 ± 0.042 | 0.744 ± 0.061 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.825 ± 0.047 | 0.746 ± 0.062 | 0.920 ± 0.084 | 0.870 ± 0.057 | 0.728 ± 0.039 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.824 ± 0.044 | 0.743 ± 0.059 | 0.940 ± 0.089 | 0.880 ± 0.067 | 0.716 ± 0.017 |
| `logreg_log@3:-h_cochange` | 0.825 ± 0.044 | 0.745 ± 0.058 | 0.940 ± 0.089 | 0.890 ± 0.042 | 0.708 ± 0.023 |
| `logreg_log@3:-h_` | 0.832 ± 0.038 | 0.752 ± 0.057 | 0.940 ± 0.055 | 0.870 ± 0.045 | 0.716 ± 0.052 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.844 ± 0.039 | 0.763 ± 0.058 | 0.980 ± 0.045 | 0.900 ± 0.035 | 0.756 ± 0.059 |

## Confirmation windows: mean ± standard deviation

| Scorer | ROC-AUC | AUC | changed | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| `logreg_log@3` | 0.844 ± 0.041 | 0.785 ± 0.050 | 0.950 ± 0.058 | 0.938 ± 0.048 | 0.850 ± 0.082 |
| `logreg_log@3:-g_` | 0.844 ± 0.036 | 0.786 ± 0.047 | 0.950 ± 0.058 | 0.962 ± 0.048 | 0.870 ± 0.082 |
| `logreg_log@3:-c_` | 0.846 ± 0.057 | 0.784 ± 0.072 | 0.950 ± 0.058 | 0.925 ± 0.029 | 0.870 ± 0.074 |
| `logreg_log@3:-g_,c_` | 0.846 ± 0.051 | 0.785 ± 0.065 | 0.950 ± 0.058 | 0.912 ± 0.048 | 0.865 ± 0.084 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | 0.844 ± 0.044 | 0.784 ± 0.053 | 0.950 ± 0.058 | 0.925 ± 0.096 | 0.850 ± 0.105 |
| `logreg_log@3:-h_top_author,h_minor_authors` | 0.843 ± 0.041 | 0.782 ± 0.050 | 0.925 ± 0.050 | 0.937 ± 0.025 | 0.850 ± 0.062 |
| `logreg_log@3:-h_cochange` | 0.844 ± 0.042 | 0.783 ± 0.051 | 0.950 ± 0.058 | 0.938 ± 0.048 | 0.855 ± 0.077 |
| `logreg_log@3:-h_` | 0.845 ± 0.042 | 0.784 ± 0.052 | 0.900 ± 0.000 | 0.925 ± 0.050 | 0.885 ± 0.077 |
| `logreg_log@3:+h_recent_churn,c_loc` | 0.855 ± 0.048 | 0.792 ± 0.064 | 0.975 ± 0.050 | 0.938 ± 0.063 | 0.875 ± 0.085 |

## Model minus baseline (all windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.016 | [-0.022, -0.011] | 2 / 7 | 0 / 4 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.015 | [-0.021, -0.008] | 2 / 7 | 1 / 4 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.064, +0.022] | 3 / 4 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.017 | [-0.021, -0.012] | 2 / 7 | 0 / 5 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.014 | [-0.021, -0.009] | 3 / 6 | 0 / 4 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.011 | [-0.050, +0.033] | 4 / 2 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.013 | [-0.017, -0.008] | 0 / 9 | 0 / 2 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.011 | [-0.017, -0.004] | 2 / 7 | 0 / 2 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.053, +0.033] | 3 / 3 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.014 | [-0.019, -0.009] | 0 / 9 | 0 / 4 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.012 | [-0.017, -0.006] | 0 / 9 | 0 / 2 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.011 | [-0.042, +0.033] | 3 / 2 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.015 | [-0.020, -0.011] | 1 / 8 | 0 / 4 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.013 | [-0.020, -0.007] | 3 / 6 | 0 / 2 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.022 | [-0.072, +0.022] | 4 / 4 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.016 | [-0.021, -0.011] | 2 / 7 | 0 / 4 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.015 | [-0.022, -0.009] | 2 / 7 | 0 / 4 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.011 | [-0.072, +0.017] | 3 / 5 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.015 | [-0.021, -0.011] | 2 / 7 | 0 / 4 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.014 | [-0.022, -0.007] | 2 / 7 | 0 / 4 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.006 | [-0.056, +0.025] | 3 / 4 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.011 | [-0.015, -0.006] | 1 / 8 | 0 / 3 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.010 | [-0.016, -0.004] | 1 / 8 | 0 / 2 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.022 | [-0.089, +0.011] | 1 / 3 | 0 / 0 |

## Model minus baseline (confirmation windows)

Mean difference over windows with a 95% paired-bootstrap interval over files; windows better / worse; windows whose own interval excludes zero.

| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |
|---|---|---|---|---|---|---|
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.011 | [-0.018, -0.003] | 1 / 3 | 0 / 1 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.007 | [-0.018, +0.003] | 1 / 3 | 0 / 1 |
| `logreg_log@3` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.069, +0.050] | 1 / 1 | 0 / 0 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.011 | [-0.018, -0.004] | 2 / 2 | 0 / 1 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.006 | [-0.014, +0.003] | 2 / 2 | 1 / 1 |
| `logreg_log@3:-g_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.025 | [-0.038, +0.075] | 2 / 0 | 0 / 0 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.009 | [-0.015, -0.002] | 0 / 4 | 0 / 1 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.008 | [-0.016, +0.000] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.012 | [-0.063, +0.050] | 1 / 2 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.009 | [-0.014, -0.003] | 0 / 4 | 0 / 1 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.007 | [-0.014, +0.001] | 0 / 4 | 0 / 0 |
| `logreg_log@3:-g_,c_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.025 | [-0.094, +0.025] | 0 / 2 | 0 / 0 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.011 | [-0.019, -0.002] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.009 | [-0.018, +0.001] | 2 / 2 | 0 / 1 |
| `logreg_log@3:-h_bugfix,h_recent_bugfixes` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.012 | [-0.087, +0.044] | 2 / 1 | 0 / 0 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.011 | [-0.019, -0.004] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.010 | [-0.021, -0.000] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_top_author,h_minor_authors` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.075, +0.038] | 1 / 2 | 0 / 0 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.011 | [-0.019, -0.004] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.009 | [-0.019, +0.002] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_cochange` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | +0.000 | [-0.075, +0.038] | 1 / 1 | 0 / 0 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | ROC-AUC | -0.009 | [-0.016, -0.003] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | AUC | changed | -0.008 | [-0.017, +0.000] | 1 / 3 | 0 / 1 |
| `logreg_log@3:-h_` | `logreg_log@3:+h_recent_churn,c_loc` | P@20 | -0.013 | [-0.100, +0.037] | 0 / 1 | 0 / 0 |

## Per window

| Test date | Split | Files | Bug-fixed | Changed | `logreg_log@3` AUC | `logreg_log@3:-g_` AUC | `logreg_log@3:-c_` AUC | `logreg_log@3:-g_,c_` AUC | `logreg_log@3:-h_bugfix,h_recent_bugfixes` AUC | `logreg_log@3:-h_top_author,h_minor_authors` AUC | `logreg_log@3:-h_cochange` AUC | `logreg_log@3:-h_` AUC | `logreg_log@3:+h_recent_churn,c_loc` AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-06-15 | select | 553 | 100 (18%) | 303 | 0.876 | 0.875 | 0.898 | 0.896 | 0.885 | 0.877 | 0.882 | 0.884 | 0.901 |
| 2023-09-13 | select | 558 | 109 (20%) | 352 | 0.836 | 0.838 | 0.843 | 0.842 | 0.840 | 0.837 | 0.836 | 0.845 | 0.861 |
| 2023-12-12 | select | 565 | 102 (18%) | 352 | 0.757 | 0.764 | 0.757 | 0.760 | 0.759 | 0.760 | 0.762 | 0.782 | 0.806 |
| 2024-03-11 | select | 578 | 140 (24%) | 361 | 0.806 | 0.800 | 0.806 | 0.799 | 0.805 | 0.807 | 0.805 | 0.811 | 0.813 |
| 2024-06-09 | select | 583 | 123 (21%) | 361 | 0.839 | 0.835 | 0.833 | 0.831 | 0.836 | 0.840 | 0.840 | 0.836 | 0.839 |
| 2024-09-07 | confirm | 583 | 121 (21%) | 350 | 0.838 | 0.837 | 0.821 | 0.825 | 0.837 | 0.836 | 0.835 | 0.835 | 0.830 |
| 2024-12-06 | confirm | 583 | 188 (32%) | 399 | 0.894 | 0.889 | 0.901 | 0.895 | 0.897 | 0.892 | 0.894 | 0.897 | 0.903 |
| 2025-03-06 | confirm | 594 | 184 (31%) | 429 | 0.852 | 0.849 | 0.884 | 0.880 | 0.853 | 0.854 | 0.853 | 0.853 | 0.885 |
| 2025-06-04 | confirm | 603 | 271 (45%) | 513 | 0.793 | 0.801 | 0.777 | 0.784 | 0.790 | 0.792 | 0.793 | 0.796 | 0.800 |

Test windows overlap when the step is shorter than the horizon, so windows are not independent. Labels are inferred from commit messages.
