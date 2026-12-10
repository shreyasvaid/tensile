# TENSILE

**TENSILE** is a static and historical risk analysis tool for large **C codebases**.  
It identifies files that are *most likely to require bug fixes in the near future* by combining:

- Dependency graph structure  
- Git history dynamics  
- Code-level complexity signals  
- Supervised machine learning  

TENSILE is designed for **maintainers, reviewers, and engineers** working in large, legacy, or safety-critical C projects.

---

## What TENSILE Does

Given a C repository and a point in time T, TENSILE:

1. Rebuilds the code as it was at T (from Git, without touching your checkout)
2. Builds a file-level dependency graph (currently include-based)
3. Extracts historical change and ownership signals from Git up to T
4. Computes static code features (pointer density, memory usage, etc.)
5. Trains a supervised risk model on an *earlier* snapshot, using the bug-fix
   commits that followed it as labels
6. Ranks files at T by predicted risk, and checks the ranking against the bug
   fixes that actually happened after T
7. Explains *why* a file is risky

The output is a ranked list of files with:
- A risk score
- Supporting metrics
- Optional Markdown reports
- Per-file feature explanations

---

## Why This Is Important

Large C codebases fail in **predictable places**:

- Heavily coupled headers  
- Frequently modified core files  
- Pointer-dense, memory-heavy modules  
- Code owned by many contributors  

Yet most review processes treat all files equally.

TENSILE helps teams:
- Focus review effort where it matters most
- Prioritize refactors and audits
- Reduce regressions
- Surface “hidden risk” in legacy systems

This is **risk triage**, not bug detection.

---

## Installation

### Prerequisites

- Python **3.10+**
- Git (for history extraction)
- A C codebase under Git version control
- macOS or Linux (Windows not tested)

### Clone and Install

```bash
git clone https://github.com/shreyasvaid/tensile.git
cd tensile
```

Install dependencies using Poetry:
```bash
pip install poetry
poetry install
```

Verify installation:
```bash
poetry run tensile --help
```

## QUICK START:
Analyze a C repository in one command:
```bash
poetry run tensile analyze /path/to/repo --asof 2025-06-15
```
This will:
- Build a **train** snapshot at `asof - horizon` (2024-12-17), labeled by bug
  fixes up to `asof`
- Build a **test** snapshot at `asof`, labeled by bug fixes in the
  following `horizon` days
- Train on the train snapshot only
- Rank the test snapshot's files and evaluate against its held-out labels
- Generate a risk report

Results are cached automatically for fast re-runs.

## Core Commands
`analyze` (Recommended Entry Point): Runs the full pipeline with caching.
```bash
poetry run tensile analyze /path/to/repo \
  --asof 2025-06-15 \
  --horizon-days 180 \
  --top 20
```
Options:
- --asof – date to rank files at; the held-out evaluation window starts here (required)
- --horizon-days – future window for labeling (default: 180)
- --train-asof – training snapshot date (default: asof minus horizon). Must be
  at least `horizon` days before `--asof`, so training labels never overlap the
  evaluation window
- --half-life-days – half-life for recency-weighted history features (default: 30)
- --top – number of risky files to report
- --out-md / --no-out-md – write data/cache/report.md (default: on)
- --force – recompute all artifacts (ignore cache)

To rank files *today*, pass today's date as `--asof`. The model is still
trained on past data; the report says the ranking is not yet validated, because
the future bug fixes haven't happened.

`report`: Print the top-K risky files using cached artifacts.
```bash
poetry run tensile report --top 20 --out-md
```

`explain`: Explain why a specific file is risky.
```bash
poetry run tensile explain src/alter.c
```

`export-json`: Write the held-out ranking, labels, include edges and evaluation
as one JSON file, e.g. for a visualization.
```bash
poetry run tensile export-json --out tensile.json --repo-name SQLite
```

### Advanced / Pipeline Commands
`analyze` runs these for you; they are useful for debugging or research:
- `snapshot REPO --asof DATE --name NAME` – build one point-in-time labeled dataset
- `train --snapshot train` – train on a snapshot
- `evaluate-model --snapshot test` – evaluate on a held-out snapshot

## Output Artifacts
All outputs are written to `data/cache/` in the directory you run from.

- `train/`, `test/` – one folder per snapshot:
  - `graph.json` – file dependency graph at the snapshot date
  - `metrics.csv` – graph metrics
  - `history.csv` – Git history features
  - `code_stats.csv` – code features
  - `dataset.csv` – joined feature table
  - `labels.csv`, `dataset_labeled.csv` – labels and the supervised dataset
  - `snapshot.json` – snapshot date, commit, label window and label coverage
- `model.joblib` – model trained on `train/`
- `eval.json` – evaluation on `test/` with baselines
- `report.md` – Markdown risk report
- `run_meta.json` – settings of the last `analyze` run

These artifacts are intentionally cached and should not be committed.

## Common Pitfalls and Nuances

### Cache Reuse
`analyze` records its settings and recomputes automatically when the repo,
dates, horizon or half-life change. Use `--force` to recompute anyway.

### Label Window Coverage
Labels need `horizon` days of history after `--asof`. If your checkout ends
sooner, TENSILE warns that labels are truncated. Pull newer history or pick an
earlier `--asof`.

### Git History Cost
Initial runs may take several minutes on large repositories.
`analyze` builds two snapshots, so it costs about twice a single pass.
Subsequent runs are fast (≈1–2 seconds) due to caching.

### Label Noise

Bug-fix labels are inferred from commit messages.
They are heuristic, not perfect ground truth.

TENSILE measures relative risk, not certainty.

### Model Interpretation

High risk does not mean bad code. Often it indicates:
- Central dependency position
- High change frequency
- Complex ownership or interface role

### Accuracy and Validation

TENSILE evaluates itself out of time: the model is trained on an earlier
snapshot and scored on a later one it has never seen, with features computed
only from code and history available at each snapshot date. It reports:
- ROC-AUC
- Precision@K
- Baseline comparisons (recent churn, LOC, PageRank)

Results from one repo and one time window are a single data point. Labels are heuristic, performance varies by time window, and as such, results should be interpreted comparatively.

The tool is intended for prioritization, not blame.

## Disclaimer

TENSILE provides probabilistic risk signals.
It does not guarantee bugs, defects, or security issues.





