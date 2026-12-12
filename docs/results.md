# Results: five C repositories, nine held-out windows each

Run on 2026-12-12 with `tensile backtest`. Every number is out of time: each
window trains on snapshots from before its test date and is scored on files
and bug fixes the model never saw.

## Setup

| | |
|---|---|
| Repositories | SQLite, curl, Redis, Git, libuv |
| Test dates | 2023-06-15 to 2025-06-04, every 90 days (9 windows) |
| Selection windows | the first 5 (to 2024-06-09): used to choose the model |
| Confirmation windows | the last 4 (2024-09-07 to 2025-06-04): used only to check the choice |
| Training | the snapshot 180 days before the test date, or 3 snapshots 90 days apart (`@3`); every training label ends by the test date |
| Label | file touched by a bug-fix commit in the 180 days after the test date |
| Intervals | 95% paired bootstrap over files |

**Metrics**
- **ROC-AUC:** how well the whole ranking separates files that got a bug fix from those that didn't.
- **AUC | changed:** ROC-AUC among files that changed at all in the label window. Busy files get more commits of every kind, so this asks whether a ranking finds *fixes* or just *activity*.
- **P@20:** the share of the top 20 files that went on to get a bug fix.

**Learners** (fixed hyperparameters, not tuned on these windows)
- `logreg`: standardized logistic regression (the original model).
- `logreg_log`: the same after a signed log transform, so a few huge files can't dominate.
- `hgb`: gradient-boosted trees.

**Baselines**
- `recent_churn`: recency-weighted lines changed. No training.
- **churn+LOC:** a learner given only recent churn and file size. Every learner is compared with its own churn+LOC twin, so a gain from a better learner isn't mistaken for a gain from better features.

## 1. Choosing a learner (selection windows)

ROC-AUC, all features, mean of the 5 selection windows:

| Repo | `logreg` | `logreg_log` | `hgb` | `logreg@3` | `logreg_log@3` | `hgb@3` |
|---|---|---|---|---|---|---|
| SQLite | 0.870 | 0.880 | 0.865 | 0.879 | **0.890** | 0.879 |
| curl | 0.800 | 0.807 | 0.794 | **0.831** | 0.823 | 0.806 |
| Redis | 0.874 | 0.931 | 0.925 | 0.926 | **0.941** | 0.937 |
| Git | 0.774 | 0.783 | 0.764 | 0.783 | **0.798** | 0.761 |
| libuv | 0.828 | 0.851 | 0.843 | 0.848 | 0.870 | **0.872** |

Log scaling and pooling three training snapshots each help, and help most together. `logreg_log@3` is best or within 0.008 in every repo. Gradient-boosted trees don't win: a few hundred files per snapshot is not enough data for them.

## 2. Choosing features (ablation of `logreg_log@3`)

ROC-AUC, mean of all 9 windows, with one feature group removed at a time:

| Repo | All features | No graph | No code | **No graph or code** | No past fixes | No ownership | No co-change | No history |
|---|---|---|---|---|---|---|---|---|
| SQLite | 0.876 | 0.878 | 0.883 | **0.886** | 0.874 | 0.877 | 0.876 | 0.848 |
| curl | 0.832 | 0.832 | 0.836 | 0.835 | 0.834 | 0.833 | 0.833 | **0.838** |
| Redis | 0.942 | 0.945 | 0.947 | **0.949** | 0.945 | 0.943 | 0.943 | 0.920 |
| Git | 0.773 | 0.775 | 0.781 | **0.785** | 0.775 | 0.772 | 0.777 | 0.782 |
| libuv | 0.867 | 0.866 | 0.863 | **0.873** | 0.883 | 0.872 | 0.869 | 0.888 |

Removing the include-graph and lexical code features raises ROC-AUC in all five repos, and it does so on the selection windows alone (+0.003 to +0.008) as well as the confirmation windows (+0.002 to +0.018). Past bug fixes, ownership and co-change each move ROC-AUC by less than 0.01 on average.

**Chosen default: `logreg_log@3:-g_,c_`**: log-scaled logistic regression, three pooled training snapshots, history features only.

## 3. Confirmation windows

Means over the 4 confirmation windows. *Original* is the first version's model (23 features, one training snapshot), from the earlier run on the same windows. *Twin* is `logreg_log@3` given only churn and LOC. The last column is default − twin with its 95% interval.

**ROC-AUC**

| Repo | Original | **Default** | Twin (churn+LOC) | Recent churn | Default − twin |
|---|---|---|---|---|---|
| SQLite | 0.856 | **0.874** | 0.858 | 0.863 | +0.016 [+0.001, +0.030] |
| curl | 0.831 | 0.846 | **0.855** | 0.782 | −0.009 [−0.014, −0.003] |
| Redis | 0.924 | **0.949** | 0.942 | 0.941 | +0.008 [−0.007, +0.022] |
| Git | 0.724 | 0.760 | **0.779** | 0.775 | −0.019 [−0.027, −0.010] |
| libuv | 0.840 | 0.868 | **0.908** | 0.881 | −0.040 [−0.089, −0.002] |

**AUC | changed**

| Repo | **Default** | Twin (churn+LOC) | Recent churn | Default − twin |
|---|---|---|---|---|
| SQLite | **0.817** | 0.774 | 0.798 | +0.043 [+0.023, +0.065] |
| curl | 0.785 | **0.792** | 0.709 | −0.007 [−0.014, +0.001] |
| Redis | 0.793 | **0.842** | 0.785 | −0.049 [−0.085, −0.018] |
| Git | 0.626 | 0.664 | **0.666** | −0.038 [−0.052, −0.027] |
| libuv | 0.722 | **0.744** | 0.724 | −0.023 [−0.080, +0.039] |

**P@20**

| Repo | Original | **Default** | Twin (churn+LOC) | Recent churn |
|---|---|---|---|---|
| SQLite | **0.89** | 0.85 | **0.89** | 0.83 |
| curl | **0.98** | 0.91 | 0.94 | 0.92 |
| Redis | 0.69 | 0.76 | **0.79** | 0.66 |
| Git | 0.55 | 0.57 | **0.74** | 0.51 |
| libuv | 0.36 | **0.41** | 0.40 | 0.36 |

## What this says

1. **The new model is clearly better than the original.** On windows it was not chosen on, its ROC-AUC beats the original's in all five repos, by +0.015 to +0.036. P@20 rises in Redis, Git and libuv and falls in SQLite and curl.
2. **How churn and size are modeled matters more than adding features.** The same learner given only churn and LOC (the twin) matches or beats the default in three of five repos. Averaged over the five repos, the two are tied on the selection windows, and the twin is ahead by 0.009 on the confirmation windows.
3. **Richer history helps on SQLite and nowhere else clearly.** On SQLite the default beats its twin on both ROC-AUC and AUC | changed, with intervals above zero. Redis ties; curl, Git and libuv favour the twin.
4. **Structure hurts.** Include-graph and lexical code features lower ROC-AUC in every repo, and PageRank alone scores below 0.5 everywhere: central headers get *fewer* bug fixes than average.
5. **Separating risk from activity is hard.** Among files that changed, every ranking drops to 0.63–0.84 AUC. Much of what any of these rankings predicts is which files will be busy.

The default keeps the history features, despite being tied with the twin overall, because it explains files in more useful terms: past fixes, ownership and co-change, not just "it changed a lot". If you only want the best average ROC-AUC on these repos, `logreg_log@3:+h_recent_churn,c_loc` is as good.

## Caveats

- Test windows are 90 days apart but 180 days long, so neighbouring windows share half their labels and are not independent. The intervals cover which files were sampled, not year-to-year drift.
- The ablation used all nine windows. The decision it supports (dropping graph and code features) also holds on the selection windows alone.
- Labels come from a regular expression on commit subjects (`fix`, `bug`, `crash`, `leak`, ...), which moves the base rate between projects (7% of files per window in Redis, 26% in curl) and adds noise.
- Files under `test/`, `tests/` and build-output directories are excluded. Git's tests live in `t/`, so its test helpers are included.

## Reproduce

```bash
git clone https://github.com/curl/curl.git   # likewise redis/redis, git/git, libuv/libuv, sqlite/sqlite
poetry run tensile backtest path/to/curl --start 2023-06-15 --end 2025-06-15 \
  --step-days 90 --select-until 2024-06-09
poetry run tensile backtest-summary data/backtest/*/backtest.json --split select
```

The ablation adds `--scorer` flags, e.g. `--scorer logreg_log@3:-g_,c_`. The windows read history only up to 2025-12-01, so any later checkout gives the same numbers. Commits used: curl `859596cdf89a`, Redis `666220065b7c`, Git `effcdde351a5`, libuv `156e63c9988f`, SQLite `174dabe09679`.

Raw results: per repo in [results/](results/) (all learners and baselines) and [results/ablation/](results/ablation/) (feature groups), as JSON and Markdown.
