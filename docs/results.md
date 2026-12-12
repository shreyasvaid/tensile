# Results: five C repositories, nine held-out windows each

Run on 2026-12-12 with `tensile backtest`. Every number below is out of time:
each window trains on a snapshot 180 days before its test date and is scored
on files and bug fixes the model never saw.

## Setup

| | |
|---|---|
| Repositories | SQLite, curl, Redis, Git, libuv |
| Test dates | 2023-06-15 to 2025-06-04, every 90 days (9 windows) |
| Training date | test date − 180 days |
| Label | file touched by a bug-fix commit in the 180 days after the test date |
| Features | include-graph, git-history and lexical code features (23 columns) |
| Model | standardized, class-balanced logistic regression |
| Intervals | 95% paired bootstrap over files, 1,000 resamples |

Baselines, all scored on the same files:
- **recent_churn**: recency-weighted lines changed (30-day half-life). No training.
- **loc**: non-empty lines of code. No training.
- **churn_loc**: the same logistic regression as the model, trained on the same
  snapshot, but given only recent churn and LOC. This is the bar a richer
  feature set has to clear.
- **pagerank**: include-graph PageRank. No training.

## Summary

Mean over 9 windows. The bracketed interval is for the mean of
(model − recent churn) across windows.

| Repo | Files | Bug-fixed | Model AUC | Churn AUC | Churn+LOC AUC | AUC: model − churn | Model P@20 | Churn P@20 | Churn+LOC P@20 | P@20: model − churn |
|---|---|---|---|---|---|---|---|---|---|---|
| SQLite | 360–371 | 17% | **0.865** | 0.864 | 0.851 | +0.001 [−0.010, +0.013] | **0.86** | 0.79 | 0.80 | +0.067 [−0.006, +0.128] |
| curl | 553–603 | 26% | 0.811 | 0.782 | **0.849** | +0.029 [+0.016, +0.043] | 0.89 | 0.84 | **0.93** | +0.050 [−0.022, +0.106] |
| Redis | 492–518 | 7% | 0.894 | **0.942** | 0.900 | −0.049 [−0.072, −0.027] | **0.69** | 0.63 | 0.66 | +0.061 [−0.022, +0.128] |
| Git | 866–932 | 13% | 0.754 | 0.754 | **0.792** | −0.000 [−0.016, +0.015] | **0.62** | 0.49 | 0.58 | +0.122 [+0.028, +0.206] |
| libuv | 152–153 | 9% | 0.824 | 0.872 | **0.879** | −0.048 [−0.085, −0.013] | 0.34 | **0.36** | **0.36** | −0.017 [−0.067, +0.039] |

Model minus the churn+LOC model, same format:

| Repo | AUC | P@20 |
|---|---|---|
| SQLite | +0.014 [+0.001, +0.027] | +0.061 [−0.011, +0.094] |
| curl | −0.038 [−0.046, −0.028] | −0.039 [−0.089, +0.000] |
| Redis | −0.006 [−0.030, +0.013] | +0.028 [−0.022, +0.094] |
| Git | −0.039 [−0.052, −0.026] | +0.039 [−0.033, +0.106] |
| libuv | −0.055 [−0.090, −0.018] | −0.017 [−0.056, +0.033] |

## What this says

1. **The full model does not reliably beat a two-feature model.** Against
   churn+LOC it is clearly worse on ROC-AUC in three repos (curl, Git, libuv),
   tied in one (Redis) and slightly better in one (SQLite). The extra 21
   features mostly add variance.
2. **Its one consistent edge is at the very top of the list, over raw churn.**
   P@20 beats recent churn in 4 of 5 repos, by 5–12 points, though only Git's
   interval excludes zero. That edge mostly disappears against churn+LOC.
3. **Change history and size carry the signal.** Recent churn alone reaches
   0.75–0.94 ROC-AUC. Any ranking that uses it is far better than chance.
4. **Include-graph centrality points the wrong way.** PageRank scores 0.35–0.49
   ROC-AUC in every repo: central headers get *fewer* bug fixes than the
   average file. The graph features, the project's original premise, do not
   help as currently built.
5. **The original single SQLite result was a fair draw.** Over 9 windows SQLite
   gives the model its best showing (0.865 ± 0.016), in line with the 0.837
   reported for 2025-06-15 alone.

## Caveats

- Test windows are 90 days apart but 180 days long, so neighbouring windows
  share half their labels and are not independent. The intervals capture
  which files were sampled, not how results shift from year to year.
- Labels come from a regular expression on commit subjects (`fix`, `bug`,
  `crash`, `leak`, ...). Projects word their commits differently, which moves
  the base rate (7% for Redis, 26% for curl) and adds noise.
- Files under `test/`, `tests/` and build-output directories are excluded. Git's tests live in
  `t/`, so its test helpers are included.

## Reproduce

```bash
git clone https://github.com/curl/curl.git   # likewise redis/redis, git/git, libuv/libuv, sqlite/sqlite
poetry run tensile backtest path/to/curl --start 2023-06-15 --end 2025-06-15 --step-days 90
poetry run tensile backtest-summary data/backtest/*/backtest.json
```

The windows only read history up to 2025-12-01, so any later checkout gives the
same numbers. Commits used: curl `859596cdf89a`, Redis `666220065b7c`, Git
`effcdde351a5`, libuv `156e63c9988f`, SQLite `174dabe09679`. Each window's
test-snapshot commit is in the JSON files next to this document. Per-repo
detail, including every window: [SQLite](results/sqlite.md),
[curl](results/curl.md), [Redis](results/redis.md), [Git](results/git.md),
[libuv](results/libuv.md).
