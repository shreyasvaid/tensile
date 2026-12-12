# Tensile

[![CI](https://github.com/shreyasvaid/tensile/actions/workflows/ci.yml/badge.svg)](https://github.com/shreyasvaid/tensile/actions/workflows/ci.yml)

**Which files in a C codebase will need a bug fix next? Tensile ranks them, then checks the ranking against the fixes that actually came.**

> **Summary**
> - **The problem:** in a large C project, reviewers and auditors can't look hard at every file, and fragility is unevenly spread. Knowing which few files are likely to need fixing next tells you where to spend scrutiny.
> - **What I built:** a CLI that rebuilds a repository as it was on any past date, computes git-history, include-graph and code features for every `.c`/`.h` file, trains on earlier snapshots, and ranks files by their chance of a bug fix in the next 180 days, with a per-file explanation. A backtesting harness compares learners and feature sets across many dates and repositories.
> - **What's different:** it is evaluated like a forecast, not a classifier. Every number is out of time (trained on the past, scored on a future it never saw) and point in time (features come from the code as it was). The model was chosen on early windows and confirmed on later ones, against baselines that use the same learner, with confidence intervals.
> - **The result:** the model chosen this way beats the original on all five repos it was confirmed on (+0.015 to +0.036 ROC-AUC), and its top 20 files are about 3–10× more likely than average to need a fix. It also found something less flattering: include-graph and code features *lower* accuracy everywhere, and a well-built churn + size model is about as accurate on average. [Full results](docs/results.md).
> - **Evidence:** 5 repositories × 9 held-out windows, 19 scorers (six learners, their churn + size twins, raw baselines and a feature ablation); 53 tests, run in CI on every push.

**Interactive view of one SQLite ranking (earlier model): https://shreyasvaid.com/projects/tensile**

> Tensile measures relative risk for prioritizing review. It is not a bug finder, and a high score is not a verdict on anyone's code.

---

## Results

Five C repositories, nine held-out windows each: test dates every 90 days from 2023-06 to 2025-06, a 180-day label horizon. The model was chosen on the first five windows. The table shows the four later windows it was **not** chosen on.

| Repo | Files | Bug-fixed | Original AUC | **Tensile AUC** | Churn+LOC twin AUC | Recent churn AUC | Tensile P@20 |
|---|---|---|---|---|---|---|---|
| SQLite | ~365 | 17% | 0.856 | **0.874** | 0.858 | 0.863 | 0.85 |
| curl | ~580 | 32% | 0.831 | 0.846 | **0.855** | 0.782 | 0.91 |
| Redis | ~505 | 8% | 0.924 | **0.949** | 0.942 | 0.941 | 0.76 |
| Git | ~900 | 13% | 0.724 | 0.760 | **0.779** | 0.775 | 0.57 |
| libuv | ~150 | 9% | 0.840 | 0.868 | **0.908** | 0.881 | 0.41 |

*Original* is the first version's model. *Churn+LOC twin* is Tensile's own learner and training setup given only recent churn and file size. *P@20* is the share of the top 20 files that went on to get a bug fix (compare with the bug-fixed rate).

What the numbers say:
1. **Better modeling, not more features, made the gain.** Log-scaling heavy-tailed counts and pooling three training snapshots raised ROC-AUC in every repo.
2. **Structure hurts.** Removing the include-graph and code features improved ROC-AUC in all five repos, on both the selection and confirmation windows. Include-graph PageRank alone scores below 0.5 everywhere: central headers get *fewer* bug fixes than average.
3. **History beyond churn helps on SQLite only.** There, past fixes, ownership and co-change beat the churn+LOC twin with intervals above zero (+0.016 ROC-AUC, +0.043 AUC among changed files). Redis ties; curl, Git and libuv favour the twin.
4. **Risk is hard to separate from activity.** Among files that changed at all, every ranking drops to 0.63–0.84 AUC. Much of what any ranking predicts is which files stay busy.

Learner comparison, feature ablation, per-window tables and reproduction steps: [docs/results.md](docs/results.md).

---

## How it works

```mermaid
flowchart LR
    R["Git repo"] --> L["Read history once<br/>(git log --numstat -M)"]
    R --> A["Export the tree at date T<br/>(git archive, no checkout)"]
    A --> G["Include graph<br/>degree, PageRank, SCC"]
    A --> C["Code features<br/>LOC, pointers, malloc/free, goto"]
    L --> H["History up to T<br/>churn, fixes, ownership, co-change"]
    L --> Y["Labels: touched by a bug-fix<br/>commit in (T, T+180d]"]
    G & C & H --> F["Feature table at T"]
    F & Y --> M["Train on snapshots before T,<br/>score at T"]
    M --> E["Ranking, explanation,<br/>held-out evaluation"]
```

For a test date **T** and horizon **H** (default 180 days):

| Snapshot | Features from | Labels from | Used to |
|---|---|---|---|
| Train | code and history at **T − H**, T − H − 90d, T − H − 180d | bug fixes in the H days after each | fit the model |
| Test | code and history at **T** | bug fixes in (T, T + H] | rank and evaluate |

Every training label window ends by T, so nothing from the test period reaches training.

**Features** (30 per file; the default model uses the 17 history features):
- **Git history:** commits, authors, lines added and deleted, days since last change, file age, recency-weighted churn and commits (30-day half-life), commits in the last 90 days, past bug-fix commits (all-time, recency-weighted, and per commit), the top author's share of commits, minor authors (under 5% of commits), and co-change partners in the past year. Renames are followed back.
- **Include graph:** in/out degree, PageRank, strongly connected component size. Edges are `#include "..."` directives that resolve to a file in the repo.
- **Code:** non-empty lines, and per-line densities of `*`, `->`, `malloc`/`calloc`/`realloc`, `free`, `memcpy`-family calls, `goto`, `extern` and `static`.

**Labels:** a file is positive if a commit whose subject matches `fix|bug|crash|segfault|overflow|leak|regression|uaf|use-after-free|null` touched it during the label window.

**Models** are named by a spec, `LEARNER[@POOL][:+cols | :-prefixes]`:
- the learner: `logreg`, `logreg_log` (signed log scaling first) or `hgb` (gradient-boosted trees);
- how many training snapshots to pool;
- which features to keep or drop.

The default is `logreg_log@3:-g_,c_`. Every score is explained per file by how much it drops when one feature is set to its training median (`tensile explain`), which works for any learner.

---

## Decisions and tradeoffs

Each choice says what I picked, why, and what it costs.

**Evaluation**
- **Out of time, never in-sample.** An earlier version reported 0.947 ROC-AUC from an in-sample run with features taken from a later checkout. Evaluated out of time and point in time, the figure was 0.837. *Cost:* the honest number is less impressive, and needs 180 days of history after the test date.
- **Point-in-time features.** Graph and code features come from `git archive` of the last commit at or before T, so a file's later growth can't leak into its past features. *Cost:* each snapshot exports a full source tree.
- **Choose on early windows, confirm on later ones.** Six learners were compared on 2023-06 to 2024-06 and the winner was checked on 2024-09 to 2025-06. *Cost:* fewer windows behind each claim. Without the split, picking the best of 12 scorers would flatter whichever won.
- **Every learner gets a churn+LOC twin.** Comparing a log-scaled, pooled model with a plain two-feature regression would credit the features for what the learner did. *Cost:* a harder bar, which the default clears only on SQLite. I'd rather report that than hide it.
- **A risk-versus-activity metric.** AUC among files that changed at all in the label window checks whether a ranking finds fixes or just busy files. *Cost:* it is noisier, because fewer files enter it.
- **Many windows, many repos, bootstrap intervals.** One split on one repo let 2 files decide the original claim. *Cost:* adjacent windows overlap by half, so they aren't independent; the intervals cover file sampling, not year-to-year drift.

**Modeling**
- **Logistic regression over gradient boosting.** Trees lost to log-scaled logistic regression in 4 of 5 repos: a few hundred files per snapshot is too little data for them. *Cost:* no interactions between features.
- **Pool three training snapshots.** More rows and less dependence on one half-year's luck. *Cost:* needs a year more history; younger repos fall back to fewer snapshots.
- **Keep richer history features though the twin ties overall.** They are clearly better on SQLite, and they explain a file in terms a reviewer can act on (fixed often before, many occasional authors, changes together with many files) rather than only "changed a lot". *Cost:* on curl, Git and libuv the plainer model ranks better; `--model logreg_log@3:+h_recent_churn,c_loc` gives it.

**Data**
- **Commit-message labels.** Cheap and available for any repo. *Cost:* noisy, and projects word commits differently (Redis: 7% of files bug-fixed per window; curl: 26%). Tracing each fix back to the lines it repaired (SZZ) would be cleaner.
- **One parsed history, shared by every snapshot.** The first version ran two `git log --follow` processes per file per snapshot, which took minutes per SQLite snapshot. Reading `git log --numstat -M` once and following renames in memory takes seconds per snapshot and makes these backtests practical. *Cost:* it follows renames but not copies (the old `--follow` credited `fts3_hash.c` with the history of the file it was copied from), and skips merge commits. On SQLite this changes 1 label in 388 and leaves the recency features nearly identical.
- **Lexical code features, not a C parser.** No build system or compiler needed, so it runs on any C repo. *Cost:* macros, conditional compilation and generated files are invisible, which may be why these features didn't help.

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
This trains on snapshots at 2024-12-17, 2024-09-18 and 2024-06-20, ranks files as of 2025-06-15, evaluates against the next 180 days of bug fixes, and writes `data/cache/report.md`. To rank files *today*, pass today's date: the report then says the ranking can't be validated yet. Pick another model with `--model`, e.g. `--model hgb@3` or `--model logreg_log@3:+h_recent_churn,c_loc`.

**Backtest across many dates.**
```bash
poetry run tensile backtest /path/to/repo --start 2023-06-15 --end 2025-06-15 \
  --step-days 90 --select-until 2024-06-09
poetry run tensile backtest-summary data/backtest/*/backtest.json --split confirm
```
Scores every learner (one or three training snapshots) and baseline at each date, or only the `--scorer` specs you give, e.g. `--scorer hgb@3 --scorer logreg_log@3:-g_`. Writes `data/backtest/<repo>/backtest.json` and `backtest.md`, with per-window scores, each learner's difference from its baselines and churn+LOC twin, and bootstrap intervals, split into selection and confirmation windows. Windows whose label period runs past the end of history are skipped.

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
- `--train-asof`: newest training snapshot date (default `asof − horizon`); must be at least `horizon` days before `--asof`
- `--model`: model spec (default `logreg_log@3:-g_,c_`)
- `--pool-step-days`: days between pooled training snapshots (default 90)
- `--half-life-days`: half-life for recency-weighted history features (default 30)
- `--top`: number of files in the report
- `--out-md / --no-out-md`: write `data/cache/report.md` (default on)
- `--force`: recompute everything

`analyze` caches its artifacts and recomputes automatically when the repo, dates, horizon, half-life, model or pool step change.

Pipeline steps, for debugging:
- `snapshot REPO --asof DATE --name NAME`: build one labeled point-in-time dataset
- `train --snapshot train --snapshot train2 --model SPEC`: train on one or more snapshots
- `evaluate-model --snapshot test`: evaluate on a held-out snapshot

Artifacts in `data/cache/`: one folder per snapshot (`train`, `train2`, `train3`, `test`; each with `graph.json`, `metrics.csv`, `history.csv`, `code_stats.csv`, `dataset.csv`, `labels.csv`, `dataset_labeled.csv`, `snapshot.json`), plus `model.joblib`, `eval.json`, `report.md` and `run_meta.json`.

</details>

---

## Evidence

- **Backtests** ([docs/results.md](docs/results.md)): 5 repositories × 9 held-out windows, six learners and their churn+LOC twins, a feature-group ablation, and a selection/confirmation split, with per-window scores and raw JSON in [docs/results/](docs/results/).
- **53 tests** (`make test`): log parsing, rename following, end-of-day cutoffs on both sides of the as-of date, label windows, history features (bug fixes, ownership, co-change), a guard that label-window columns never become features, every learner training and explaining, model specs, pooled training dates, and end-to-end `analyze` and `backtest` runs on throwaway git repos with controlled commit dates.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): ruff, black and the test suite on Python 3.10 and 3.12, on every push and pull request.
- **Old-versus-new history check:** on 388 SQLite files, the single-pass history reader reproduces the per-file `git log --follow` features (recency features match on 385 or more of 388 files, 1 label changed) in 33 seconds instead of 387.

**Known limitations:** labels come from commit messages; windows overlap; C only; lexical features miss macros and conditional compilation; files under `test/`, `tests/` and build-output directories are excluded, but other test layouts (Git's `t/`) are not.

---

## What I'd do next

1. **Better labels.** Trace each bug fix back to the commits that introduced the lines it changed (SZZ), and hand-check a sample of labeled commits per repo to measure label precision. Label noise now probably limits accuracy more than the model does.
2. **Predict risk, not activity.** Train directly on "fixed, given that it changed" so the ranking stops rewarding busy files, and report it with AUC among changed files.
3. **Train across repositories.** Pool snapshots from many C projects, which would also give gradient boosting enough data to show whether interactions matter.
4. **Rethink structure.** Static centrality points the wrong way; try features of change propagation, such as how often a file's includes were recently fixed.
5. **Function-level ranking and a pull-request mode**, so the output narrows to something a reviewer can read in one sitting.

---

## Project layout

```
src/tensile/
  cli.py              commands
  pipeline.py         one point-in-time labeled snapshot
  backtest.py         rolling-origin evaluation, scorer specs, bootstrap intervals
  snapshot.py         git archive export at a date
  history/            single-pass git log reader, history features, labels
  graph/              include graph and its metrics
  features/           lexical code features, feature table
  risk/               learners and model specs, training, evaluation, report,
                      explanations, JSON export
docs/
  spec.md             design specification
  results.md          five-repo learner comparison, ablation and confirmation
tests/                unit and git-integration tests
```

## License

MIT. See [LICENSE](LICENSE).
