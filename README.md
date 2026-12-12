# Tensile

[![CI](https://github.com/shreyasvaid/tensile/actions/workflows/ci.yml/badge.svg)](https://github.com/shreyasvaid/tensile/actions/workflows/ci.yml)

**Which files in a C codebase will need a bug fix next? Tensile ranks them, then checks the ranking against the fixes that actually came.**

> **Summary**
> - **The problem:** in a large C project, reviewers and auditors can't look hard at every file, and fragility is unevenly spread. Knowing which few files are likely to need fixing next tells you where to spend scrutiny.
> - **What I built:** a CLI that rebuilds a repository as it was on a past date, computes include-graph, git-history and code features for every `.c`/`.h` file, trains a model on an earlier snapshot, and ranks files by risk of a bug fix in the next 180 days, with a per-file explanation.
> - **What's different:** it is evaluated honestly. Every result is out of time (trained on the past, scored on a future it never saw), point in time (features come from the code as it was, not today's checkout), and compared against simple baselines with confidence intervals, across five real repositories.
> - **The finding:** recent churn and file size carry almost all the signal. The full model beats raw churn at the very top of the list (P@20 higher in 4 of 5 repos), but does **not** reliably beat a two-feature churn + size model, and include-graph centrality predicts *fewer* fixes, not more. [Full results](docs/results.md).
> - **Evidence:** 45 held-out windows over SQLite, curl, Redis, Git and libuv; 40 tests, run in CI on every push.

**Interactive view of one SQLite ranking: https://shreyasvaid.com/projects/tensile**

> Tensile measures relative risk for prioritizing review. It is not a bug finder, and a high score is not a verdict on anyone's code.

---

## Results

Five C repositories, nine held-out windows each (test dates every 90 days from 2023-06 to 2025-06, 180-day label horizon). Means over windows; brackets are 95% paired-bootstrap intervals for the mean difference.

| Repo | Files | Bug-fixed | Model AUC | Churn AUC | Churn+LOC AUC | Model P@20 | Churn P@20 | P@20: model − churn |
|---|---|---|---|---|---|---|---|---|
| SQLite | ~365 | 17% | **0.865** | 0.864 | 0.851 | **0.86** | 0.79 | +0.07 [−0.01, +0.13] |
| curl | ~580 | 26% | 0.811 | 0.782 | **0.849** | 0.89 | 0.84 | +0.05 [−0.02, +0.11] |
| Redis | ~505 | 7% | 0.894 | **0.942** | 0.900 | **0.69** | 0.63 | +0.06 [−0.02, +0.13] |
| Git | ~900 | 13% | 0.754 | 0.754 | **0.792** | **0.62** | 0.49 | +0.12 [+0.03, +0.21] |
| libuv | ~150 | 9% | 0.824 | 0.872 | **0.879** | 0.34 | **0.36** | −0.02 [−0.07, +0.04] |

*Churn* is recency-weighted lines changed; *Churn+LOC* is the same logistic regression as the model, trained on the same snapshot but given only churn and size. *P@20* is the share of the top 20 files that went on to get a bug fix.

What the numbers say:
1. **History beats structure.** Recent churn alone reaches 0.75–0.94 ROC-AUC. Include-graph PageRank scores 0.35–0.49 in every repo: central headers get *fewer* bug fixes than average.
2. **More features didn't help.** Against the two-feature model, the full model is worse on ROC-AUC in curl, Git and libuv, tied in Redis, and slightly better only in SQLite.
3. **The model's edge is at the top of the list.** Its top 20 beat raw churn's in 4 of 5 repos, though only Git's interval excludes zero.

Per-window tables, methodology, caveats and reproduction steps: [docs/results.md](docs/results.md).

---

## How it works

```mermaid
flowchart LR
    R["Git repo"] --> L["Read history once<br/>(git log --numstat -M)"]
    R --> A["Export the tree at date T<br/>(git archive, no checkout)"]
    A --> G["Include graph<br/>degree, PageRank, SCC"]
    A --> C["Code features<br/>LOC, pointers, malloc/free, goto"]
    L --> H["History up to T<br/>churn, authors, age, recency"]
    L --> Y["Labels: touched by a bug-fix<br/>commit in (T, T+180d]"]
    G & C & H --> F["Feature table at T"]
    F & Y --> M["Train at T−180d,<br/>score at T"]
    M --> E["Ranking, explanation,<br/>held-out evaluation"]
```

For a test date **T** and horizon **H** (default 180 days):

| Snapshot | Features from | Labels from | Used to |
|---|---|---|---|
| Train | code and history at **T − H** | bug fixes in (T − H, T] | fit the model |
| Test | code and history at **T** | bug fixes in (T, T + H] | rank and evaluate |

The two label windows don't overlap, so nothing from the test period reaches training.

**Features** (23 per file):
- **Include graph:** in/out degree, PageRank, strongly connected component size. Edges are `#include "..."` directives that resolve to a file in the repo.
- **Git history:** commits, authors, lines added and deleted, days since last change, file age, and recency-weighted churn and commit counts (30-day half-life). Renames are followed back.
- **Code:** non-empty lines, and per-line densities of `*`, `->`, `malloc`/`calloc`/`realloc`, `free`, `memcpy`-family calls, `goto`, `extern` and `static`.

**Labels:** a file is positive if a commit whose subject matches `fix|bug|crash|segfault|overflow|leak|regression|uaf|use-after-free|null` touched it during the label window.

**Model:** standardized, class-balanced logistic regression, chosen so that every score decomposes into per-feature contributions (`tensile explain`).

---

## Decisions and tradeoffs

Each choice says what I picked, why, and what it costs.

**Evaluation**
- **Out of time, never in-sample.** An earlier version reported 0.947 ROC-AUC from an in-sample run with features taken from a later checkout. Evaluated out of time and point in time, the figure was 0.837. *Cost:* the honest number is less impressive, and needs 180 days of history after the test date.
- **Point-in-time features.** Graph and code features come from `git archive` of the last commit at or before T, so a file's later growth can't leak into its past features. *Cost:* each snapshot exports a full source tree.
- **A trained two-feature baseline, not just raw features.** Beating raw churn is easy for any model that also sees file size. Churn+LOC with the same learner is the fair bar, and the model mostly fails to clear it. *Cost:* the headline is "the extra features don't help yet". I'd rather report that than hide it.
- **Many windows, many repos, bootstrap intervals.** One split on one repo let 2 files decide the original claim. *Cost:* adjacent windows overlap by half, so they aren't independent; the intervals cover file sampling, not year-to-year drift.

**Data**
- **Commit-message labels.** Cheap and available for any repo. *Cost:* noisy, and projects word commits differently (Redis: 7% of files bug-fixed per window; curl: 26%). Tracing each fix back to the lines it repaired (SZZ) would be cleaner.
- **One parsed history, shared by every snapshot.** The first version ran two `git log --follow` processes per file per snapshot, which took minutes per SQLite snapshot. Reading `git log --numstat -M` once and following renames in memory takes seconds per snapshot and makes 5-repo backtests practical. *Cost:* it follows renames but not copies (the old `--follow` credited `fts3_hash.c` with the history of the file it was copied from), and skips merge commits. On SQLite this changes 1 label in 388 and leaves the recency features nearly identical.
- **Lexical code features, not a C parser.** No build system or compiler needed, so it runs on any C repo. *Cost:* macros, conditional compilation and generated files are invisible.

**Scope**
- **C only, file level.** Includes give a dependency graph for free. *Cost:* no call graph, no function-level ranking.
- **Interpretable model over a stronger one.** Logistic regression explains every score. *Cost:* it is sensitive to heavy-tailed features, which likely explains its window-to-window variance on Redis and libuv.

---

## Installation

Requires Python 3.10+, Git, and macOS or Linux.

```bash
git clone https://github.com/shreyasvaid/tensile.git
cd tensile
pip install poetry
poetry install
poetry run tensile --help
```

## Usage

**Rank and evaluate at one date.**
```bash
poetry run tensile analyze /path/to/repo --asof 2025-06-15
```
This trains on the snapshot at 2024-12-17, ranks files as of 2025-06-15, evaluates against the next 180 days of bug fixes, and writes `data/cache/report.md`. To rank files *today*, pass today's date: the report then says the ranking can't be validated yet.

**Backtest across many dates.**
```bash
poetry run tensile backtest /path/to/repo --start 2023-06-15 --end 2025-06-15 --step-days 90
poetry run tensile backtest-summary data/backtest/*/backtest.json
```
Writes `data/backtest/<repo>/backtest.json` and `backtest.md`, with per-window scores, model-versus-baseline differences and bootstrap intervals. Windows whose label period runs past the end of history are skipped.

**Inspect the latest `analyze` run.**
```bash
poetry run tensile report --top 20          # top-K files, hit rate and lift
poetry run tensile explain src/where.c      # why one file scored high
poetry run tensile export-json --out tensile.json --repo-name SQLite   # for visualizations
```

<details>
<summary>All options and lower-level commands</summary>

`analyze` options:
- `--asof`: date to rank files at; the held-out window starts here (required)
- `--horizon-days`: label window length (default 180)
- `--train-asof`: training snapshot date (default `asof − horizon`); must be at least `horizon` days before `--asof`
- `--half-life-days`: half-life for recency-weighted history features (default 30)
- `--top`: number of files in the report
- `--out-md / --no-out-md`: write `data/cache/report.md` (default on)
- `--force`: recompute everything

`analyze` caches its artifacts and recomputes automatically when the repo, dates, horizon or half-life change.

Pipeline steps, for debugging:
- `snapshot REPO --asof DATE --name NAME`: build one labeled point-in-time dataset
- `train --snapshot train`: train on a snapshot
- `evaluate-model --snapshot test`: evaluate on a held-out snapshot

Artifacts in `data/cache/`: one folder per snapshot (`graph.json`, `metrics.csv`, `history.csv`, `code_stats.csv`, `dataset.csv`, `labels.csv`, `dataset_labeled.csv`, `snapshot.json`), plus `model.joblib`, `eval.json`, `report.md` and `run_meta.json`.

</details>

---

## Evidence

- **Backtests** ([docs/results.md](docs/results.md)): 5 repositories × 9 held-out windows, with per-window scores and raw JSON in [docs/results/](docs/results/).
- **40 tests** (`make test`): log parsing, rename following, end-of-day cutoffs on both sides of the as-of date, label windows, missing-history handling, graph metrics, an end-to-end `analyze` and an end-to-end `backtest` on throwaway git repos with controlled commit dates.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): ruff, black and the test suite on Python 3.10 and 3.12, on every push and pull request.
- **Old-versus-new history check:** on 388 SQLite files, the single-pass history reader reproduces the per-file `git log --follow` features (recency features match on 385 or more of 388 files, 1 label changed) in 33 seconds instead of 387.

**Known limitations:** labels come from commit messages; windows overlap; C only; lexical features miss macros and conditional compilation; files under `test/`, `tests/` and build-output directories are excluded, but other test layouts (Git's `t/`) are not.

---

## What I'd do next

1. **Fix the learner before adding features.** Log-transform heavy-tailed counts and try gradient boosting, then check whether the full feature set finally beats churn + size across the five repos.
2. **Better labels.** Trace each bug fix back to the commits that introduced the lines it changed (SZZ), and hand-check a sample of labeled commits per repo to measure label precision.
3. **Drop or rethink graph features.** Centrality points the wrong way as built; try graph features that capture change propagation (co-change between included files) instead of static position.
4. **Function-level ranking**, so the output narrows to something a reviewer can read in one sitting.
5. **A pull-request mode** that flags when a change touches a top-ranked file.

---

## Project layout

```
src/tensile/
  cli.py              commands
  pipeline.py         one point-in-time labeled snapshot
  backtest.py         rolling-origin evaluation and bootstrap intervals
  snapshot.py         git archive export at a date
  history/            single-pass git log reader, history features, labels
  graph/              include graph and its metrics
  features/           lexical code features, feature table
  risk/               model, evaluation, report, explanations, JSON export
docs/
  spec.md             design specification
  results.md          five-repo backtest results
tests/                unit and git-integration tests
```

## License

MIT. See [LICENSE](LICENSE).
