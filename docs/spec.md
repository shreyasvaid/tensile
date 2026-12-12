# TENSILE — Design Specification

This document defines the authoritative specification for TENSILE’s
graph model, features, and learning setup.

---

## 1. Scope

- **Language:** C
- **Applicability:** Any sufficiently large C codebase
- **Benchmark:** SQLite (used for evaluation)
- **Goal:** Predict structural fragility, not detect bugs directly

---

## 2. Graph Model

### Nodes
- One node per source file (`.c`, `.h`)
- Node ID: repository-relative path

Excluded by default:
- `.git/`
- `test/`, `tests/` (configurable)

---

### Edges

#### Include Edges (v1)
For each file `A`:
- If `A` contains `#include X` and `X` resolves to file `B` in the repo,
  create a directed edge:

A -> B


Unresolved system includes are ignored.

#### Call Edges (v2)
Optional enhancement:
- Cross-file function call dependencies
- Best-effort resolution using symbol mapping

---

## 3. Feature Sets

### Graph Features
- In-degree / out-degree (unique neighbors)
- PageRank
- Betweenness centrality (optional)
- Strongly connected component size

---

### Point-in-Time Rule

Every feature for as-of date `T` uses only information available at `T`:
- Graph and code features are computed from the source tree of the last
  commit at or before the end of day `T` (UTC), exported from Git
- History features use commits up to the end of day `T` (UTC)

---

### History Features (as-of time T)
- Commit count
- Author count
- Lines added / deleted
- Total churn
- Days since last modification
- Recency-weighted churn (exponential decay)
- No-history flag (file had no commits before `T`)
- Commits in the last 90 days
- Past bug-fix commits (same message heuristic as the labels, before `T`
  only), recency-weighted bug fixes, and bug fixes per commit
- Ownership: share of commits by the top author, and the number of minor
  authors (under 5% of the file's commits)
- Co-change partners: distinct files changed in the same commits during the
  past year, ignoring commits that touch more than 50 files

History is read once per repo with `git log --no-merges -M --numstat`.
Renames are followed back from each file's name at `T`, and lines changed
under an earlier name count toward the file. Copies are not followed, and
merge commits are not counted.

---

### Code Features
- Lines of code (LOC)
- Pointer token density
- Memory-related call density (`malloc`, `free`, `memcpy`, etc.)
- `goto` frequency
- `extern` / `static` declaration density

---

## 4. Labels (Supervised Learning)

For an as-of date `T` and horizon `Δ`:

- A file is labeled **1 (risky)** if it is modified by any
  bug-fix commit in `(T, T + Δ]`, in whole UTC days (day `T` itself is
  history, not label)
- Bug-fix commits are identified via message heuristics
  (e.g., `fix`, `bug`, `crash`, `leak`, `regression`)
- If the repo history ends before `T + Δ`, the labels are truncated and
  TENSILE reports how many days were actually covered

---

## 5. Evaluation

Out-of-time, for test date `T` and horizon `Δ`:

- **Train snapshot** at `T_train ≤ T − Δ` (default `T − Δ`): features at
  `T_train`, labels from `(T_train, T_train + Δ]`, which ends by `T`
- **Test snapshot** at `T`: features at `T`, labels from `(T, T + Δ]`

A model is named by a spec, `LEARNER[@POOL][:+cols | :-prefixes]`: the
learner (`logreg`, `logreg_log`, `hgb`), how many training snapshots to
stack (`T − Δ`, then every 90 days earlier, each with labels ending by `T`),
and which features to keep or drop. The default, `logreg_log@3:-g_,c_`, was
chosen on the backtest's 2023-06 to 2024-06 windows and confirmed on later
ones; repos too young for three training snapshots use as many as exist.

A backtest (`tensile backtest`) repeats this at many test dates. Each window
reports ROC-AUC and Precision@K for the model and every baseline, plus a
learned baseline (the same model given only recent churn and LOC), with 95%
paired-bootstrap intervals over files for the model-minus-baseline difference.
- The model is fit on the train snapshot only and evaluated on the test
  snapshot with ROC-AUC and Precision@K, against single-feature baselines
  (recent churn, LOC, PageRank)

---

## 6. Outputs

Per snapshot (`data/cache/train/`, `data/cache/test/`):
- Dependency graph (`graph.json`) and graph metrics (`metrics.csv`)
- History and code features (`history.csv`, `code_stats.csv`)
- Feature table (`dataset.csv`)
- Labels and labeled dataset (`labels.csv`, `dataset_labeled.csv`)
- Snapshot metadata (`snapshot.json`)

Per run (`data/cache/`):
- Trained model (`model.joblib`)
- Held-out evaluation (`eval.json`)
- Ranked risk report (`report.md`)
- Per-file risk explanations (`tensile explain`)
- Optional JSON export for visualizations (`tensile export-json`)

---

## 7. Non-Goals

- Full C semantic correctness
- Compilation or build-system integration
- Bug detection or vulnerability scanning

TENSILE intentionally focuses on **risk modeling**, not correctness checking.
