"""
Rolling-origin backtest: repeat the held-out evaluation at many dates.

One train/test split is a single data point. A backtest picks test dates
T1 < T2 < ... and, for each, trains on snapshots before T - horizon and scores
the snapshot at T, exactly as `analyze` does. Snapshots are shared between
windows, so the repo's history is read once and each date is built once.

What gets scored is a list of *scorer specs*:

    recent_churn, loc, pagerank      a raw feature, no training
    LEARNER[@POOL][:FEATURES]        a model from tensile.risk.models

POOL is how many training snapshots to stack (T-H, T-H-step, ...; default 1;
every one's labels end by T). FEATURES is `+a,b` to use only those columns or
`-g_,c_` to drop columns with those prefixes. `logreg:+h_recent_churn,c_loc`
is the churn-and-size baseline for a learner.

Metrics per window: ROC-AUC; Precision@K; and ROC-AUC among files that changed
in the label window (`auc_given_change`), which asks whether a ranking
separates fixed files from files that were merely busy.

Windows up to `select_until` are for choosing between scorers; the later
ones confirm the choice. Model-vs-baseline differences get 95% paired
bootstrap intervals over files, per window and for the mean over windows.
Test windows overlap when the step is shorter than the horizon, so windows
are not independent; the intervals reflect which files happened to be in each
sample, not how much results move from year to year.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tensile.history.gitlog import RepoLog
from tensile.history.labels import effective_horizon_days, latest_commit_time
from tensile.paths import SnapshotPaths
from tensile.pipeline import build_snapshot, read_snapshot_meta, shift_date
from tensile.risk.models import MODEL_NAMES
from tensile.risk.train import CHANGED_COL, LABEL_COL, feature_columns, fit_model

RAW_BASELINES = {"recent_churn": "h_recent_churn", "loc": "c_loc", "pagerank": "g_pagerank"}
CHURN_LOC = "logreg:+h_recent_churn,c_loc"
DEFAULT_SCORERS = [
    "logreg",
    "logreg_log",
    "hgb",
    "logreg@3",
    "logreg_log@3",
    "hgb@3",
    CHURN_LOC,
    "logreg_log@3:+h_recent_churn,c_loc",
    "hgb@3:+h_recent_churn,c_loc",
    *RAW_BASELINES,
]
DEFAULT_COMPARE_TO = ["recent_churn", CHURN_LOC]
COMPARE_METRICS = ("roc_auc", "auc_given_change", "p@20")

# Bump when cached snapshots from an older version can't be reused.
BACKTEST_VERSION = 2


@dataclass(frozen=True)
class Spec:
    text: str
    learner: str | None  # None for a raw baseline
    pool: int = 1
    keep: tuple[str, ...] = ()
    drop_prefixes: tuple[str, ...] = ()

    @property
    def baseline_of(self) -> str | None:
        """For a learned scorer, its churn-and-size twin (same learner and pool)."""
        if self.learner is None or self.keep:
            return None
        return f"{self.learner}{'' if self.pool == 1 else f'@{self.pool}'}:+h_recent_churn,c_loc"

    def columns(self, available: list[str]) -> list[str]:
        if self.keep:
            return [c for c in self.keep if c in available]
        return [c for c in available if not c.startswith(self.drop_prefixes or ("\0",))]


def parse_spec(text: str) -> Spec:
    if text in RAW_BASELINES:
        return Spec(text, None)
    head, _, feats = text.partition(":")
    learner, _, pool = head.partition("@")
    if learner not in MODEL_NAMES:
        raise ValueError(
            f"Unknown scorer {text!r}: learner must be one of {', '.join(MODEL_NAMES)}"
        )
    if pool and not (pool.isdigit() and int(pool) >= 1):
        raise ValueError(f"Bad pool size in {text!r}")
    keep: tuple[str, ...] = ()
    drop: tuple[str, ...] = ()
    if feats.startswith("+"):
        keep = tuple(f for f in feats[1:].split(",") if f)
    elif feats.startswith("-"):
        drop = tuple(f for f in feats[1:].split(",") if f)
    elif feats:
        raise ValueError(f"Features in {text!r} must start with + (keep) or - (drop)")
    return Spec(text, learner, int(pool or 1), keep, drop)


def window_dates(start: str, end: str, step_days: int) -> list[str]:
    """start, start+step, ... up to and including end."""
    out, d = [], start
    while d <= end:
        out.append(d)
        d = shift_date(d, step_days)
    return out


def train_dates(test_asof: str, horizon_days: int, step_days: int, pool: int) -> list[str]:
    """Training snapshots for a window, newest first; each one's labels end by test_asof."""
    first = shift_date(test_asof, -horizon_days)
    return [shift_date(first, -i * step_days) for i in range(pool)]


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = min(k, len(y))
    if k <= 0:
        return 0.0
    idx = np.argsort(-scores, kind="stable")[:k]
    return float(y[idx].mean())


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def _metric(name: str, y: np.ndarray, changed: np.ndarray, s: np.ndarray) -> float:
    if name == "roc_auc":
        return _auc(y, s)
    if name == "auc_given_change":
        m = changed == 1
        return _auc(y[m], s[m])
    return precision_at_k(y, s, int(name.split("@")[1]))


@dataclass
class Window:
    test_asof: str
    y: np.ndarray
    changed: np.ndarray
    scores: dict[str, np.ndarray]
    test_meta: dict


def _snapshot_params_ok(sp: SnapshotPaths, params: dict) -> bool:
    if not (sp.meta_json.exists() and sp.dataset_labeled_csv.exists()):
        return False
    return read_snapshot_meta(sp).get("backtest_params") == params


def _score_window(
    specs: list[Spec], train_csvs: list[Path], test_csv: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    trains = [pd.read_csv(p) for p in train_csvs]  # newest first
    test = pd.read_csv(test_csv)
    available = feature_columns(trains[0])
    scores: dict[str, np.ndarray] = {}
    for spec in specs:
        if spec.learner is None:
            col = RAW_BASELINES[spec.text]
            scores[spec.text] = test.get(col, pd.Series(0.0, index=test.index)).to_numpy(float)
            continue
        cols = spec.columns(available)
        train = pd.concat(trains[: spec.pool], ignore_index=True)
        model = fit_model(train, cols, spec.learner)
        X = test.reindex(columns=cols, fill_value=0).astype(float).to_numpy()
        scores[spec.text] = model.predict_proba(X)[:, 1]
    y = test[LABEL_COL].astype(int).to_numpy()
    changed = test.get(CHANGED_COL, pd.Series(1, index=test.index)).astype(int).to_numpy()
    return y, changed, scores


def _ci(a: np.ndarray) -> tuple[float, float]:
    a = a[~np.isnan(a)]
    if not len(a):
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(a, [2.5, 97.5])
    return (float(lo), float(hi))


def _bootstrap_diffs(
    windows: list[Window],
    metric: str,
    model: str,
    other: str,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    """95% intervals for (model - other) on `metric`: per window, and for their mean."""
    draws = np.full((n_boot, len(windows)), np.nan)
    for j, w in enumerate(windows):
        n = len(w.y)
        a, b = w.scores[model], w.scores[other]
        for i in range(n_boot):
            idx = rng.integers(0, n, n)
            y, ch = w.y[idx], w.changed[idx]
            draws[i, j] = _metric(metric, y, ch, a[idx]) - _metric(metric, y, ch, b[idx])
    with warnings.catch_warnings():
        # A resample can have no changed files, so AUC | changed is undefined there.
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_draws = np.nanmean(draws, axis=1)
    return [_ci(draws[:, j]) for j in range(len(windows))], _ci(mean_draws)


def _mean_sd(vals: list[float]) -> dict:
    a = np.array(vals, dtype=float)
    a = a[~np.isnan(a)]
    if not len(a):
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


def run_backtest(
    repo_root: Path,
    dates: list[str],
    horizon_days: int,
    half_life_days: float,
    out_dir: Path,
    step_days: int,
    scorers: list[str] | None = None,
    compare_to: list[str] | None = None,
    select_until: str | None = None,
    ks: tuple[int, ...] = (10, 20, 50),
    n_boot: int = 1000,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    repo_root = repo_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [parse_spec(s) for s in (scorers or DEFAULT_SCORERS)]
    compare_to = compare_to or DEFAULT_COMPARE_TO
    for c in compare_to:
        if c not in {s.text for s in specs}:
            specs.append(parse_spec(c))
    by_text = {s.text: s for s in specs}
    max_pool = max(s.pool for s in specs)
    latest = latest_commit_time(repo_root)

    # Windows whose labels the checkout can't fully cover would be biased toward 0.
    usable = []
    for d in dates:
        eff = effective_horizon_days(d, horizon_days, latest)
        if eff is not None and eff < horizon_days:
            log(f"Skipping {d}: history covers only {eff:.0f} of {horizon_days} label days")
            continue
        usable.append(d)
    if not usable:
        raise ValueError("No test date has a complete label window in this checkout.")

    params = {
        "repo": str(repo_root),
        "horizon_days": horizon_days,
        "half_life_days": half_life_days,
        "head": latest.isoformat() if latest else None,
        "version": BACKTEST_VERSION,
    }
    snap_dates = sorted(
        {t for t in usable}
        | {d for t in usable for d in train_dates(t, horizon_days, step_days, max_pool)}
    )
    snap = {d: SnapshotPaths(out_dir / "snapshots" / d) for d in snap_dates}
    repo_log: RepoLog | None = None
    for d in snap_dates:
        sp = snap[d]
        if _snapshot_params_ok(sp, params):
            continue
        if repo_log is None:
            log("Reading git history...")
            repo_log = RepoLog.load(repo_root)
            log(f"  {len(repo_log.commits)} non-merge commits")
        try:
            meta = build_snapshot(repo_root, d, horizon_days, half_life_days, sp, log, repo_log)
        except ValueError as e:  # e.g. no commits yet at an early pooled date
            log(f"[{d}] {e}")
            continue
        meta["backtest_params"] = params
        sp.meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    windows: list[Window] = []
    for t in usable:
        tds = train_dates(t, horizon_days, step_days, max_pool)
        missing = [d for d in tds if not snap[d].dataset_labeled_csv.exists()]
        if missing or not snap[t].dataset_labeled_csv.exists():
            log(f"Skipping {t}: missing snapshots {missing or [t]}")
            continue
        try:
            y, changed, scores = _score_window(
                specs, [snap[d].dataset_labeled_csv for d in tds], snap[t].dataset_labeled_csv
            )
        except ValueError as e:
            log(f"Skipping {t}: {e}")
            continue
        if not 0 < y.sum() < len(y):
            log(f"Skipping {t}: held-out labels are all {int(y[0])}")
            continue
        windows.append(Window(t, y, changed, scores, read_snapshot_meta(snap[t])))
        log(f"[{t}] scored {len(specs)} scorers")
    if not windows:
        raise ValueError("No usable windows.")

    metrics = ["roc_auc", "auc_given_change", *[f"p@{k}" for k in ks]]
    rng = np.random.default_rng(seed)
    select_until = select_until or windows[-1].test_asof
    splits = {
        "all": windows,
        "select": [w for w in windows if w.test_asof <= select_until],
        "confirm": [w for w in windows if w.test_asof > select_until],
    }

    per_window = []
    for w in windows:
        per_window.append(
            {
                "test_asof": w.test_asof,
                "split": "select" if w.test_asof <= select_until else "confirm",
                "test_commit": w.test_meta.get("commit"),
                "n_files": int(len(w.y)),
                "n_positive": int(w.y.sum()),
                "n_changed": int(w.changed.sum()),
                "positive_rate": float(w.y.mean()),
                "bugfix_commits": w.test_meta.get("bugfix_commit_count"),
                "scores": {
                    s.text: {m: _metric(m, w.y, w.changed, w.scores[s.text]) for m in metrics}
                    for s in specs
                },
            }
        )

    summary = {
        split: {
            s.text: {
                m: _mean_sd(
                    [
                        pw["scores"][s.text][m]
                        for pw in per_window
                        if pw["split"] == split or split == "all"
                    ]
                )
                for m in metrics
            }
            for s in specs
        }
        for split in splits
        if splits[split]
    }

    comparisons: dict = {}
    learned = [s for s in specs if s.learner is not None and s.text not in compare_to]
    for split in ("all", "confirm"):
        ws = splits[split]
        if not ws:
            continue
        comparisons[split] = {}
        for s in learned:
            others = list(compare_to)
            twin = s.baseline_of
            if twin and twin in by_text and twin not in others:
                others.append(twin)
            comparisons[split][s.text] = {}
            for other in others:
                comparisons[split][s.text][other] = {}
                for m in COMPARE_METRICS:
                    diffs = np.array(
                        [
                            _metric(m, w.y, w.changed, w.scores[s.text])
                            - _metric(m, w.y, w.changed, w.scores[other])
                            for w in ws
                        ]
                    )
                    win_cis, mean_ci = _bootstrap_diffs(ws, m, s.text, other, n_boot, rng)
                    comparisons[split][s.text][other][m] = {
                        "mean_diff": float(np.nanmean(diffs)),
                        "ci95": list(mean_ci),
                        "windows_better": int((diffs > 1e-12).sum()),
                        "windows_worse": int((diffs < -1e-12).sum()),
                        "windows_significant_better": sum(1 for c in win_cis if c[0] > 0),
                        "windows_significant_worse": sum(1 for c in win_cis if c[1] < 0),
                    }

    result = {
        "repo": str(repo_root),
        "repo_head": params["head"],
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "horizon_days": horizon_days,
        "step_days": step_days,
        "half_life_days": half_life_days,
        "select_until": select_until,
        "n_windows": len(windows),
        "scorers": [s.text for s in specs],
        "compare_to": compare_to,
        "metrics": metrics,
        "n_boot": n_boot,
        "summary": summary,
        "comparisons": comparisons,
        "windows": per_window,
    }
    (out_dir / "backtest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _fmt(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{x:.{nd}f}"


def _signed(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{x:+.3f}"


def _label(m: str) -> str:
    return {"roc_auc": "ROC-AUC", "auc_given_change": "AUC | changed"}.get(m, m.upper())


def backtest_markdown(res: dict, name: str) -> str:
    metrics = res["metrics"]
    ws = res["windows"]
    n_sel = sum(1 for w in ws if w["split"] == "select")
    lines = [
        f"# Backtest: {name}",
        "",
        f"{res['n_windows']} held-out windows, test dates {ws[0]['test_asof']} to "
        f"{ws[-1]['test_asof']}, every {res['step_days']} days, {res['horizon_days']}-day "
        f"label horizon. Windows up to {res['select_until']} ({n_sel}) are for choosing "
        f"between scorers; the remaining {len(ws) - n_sel} confirm the choice.",
        "",
        "*AUC | changed* is ROC-AUC among files that changed in the label window: does the "
        "ranking separate fixed files from files that were merely busy?",
    ]
    for split, title in (
        ("all", "All windows"),
        ("select", "Selection windows"),
        ("confirm", "Confirmation windows"),
    ):
        if split not in res["summary"]:
            continue
        lines += [
            "",
            f"## {title}: mean ± standard deviation",
            "",
            "| Scorer | " + " | ".join(_label(m) for m in metrics) + " |",
            "|---|" + "---|" * len(metrics),
        ]
        for s, row in res["summary"][split].items():
            cells = [f"{_fmt(row[m]['mean'])} ± {_fmt(row[m]['sd'])}" for m in metrics]
            lines.append(f"| `{s}` | " + " | ".join(cells) + " |")

    for split, comp in res["comparisons"].items():
        lines += [
            "",
            f"## Model minus baseline ({'all' if split == 'all' else 'confirmation'} windows)",
            "",
            "Mean difference over windows with a 95% paired-bootstrap interval over files; "
            "windows better / worse; windows whose own interval excludes zero.",
            "",
            "| Model | vs | Metric | Mean diff | 95% CI | Better / worse | Significant better / worse |",
            "|---|---|---|---|---|---|---|",
        ]
        for model, by_other in comp.items():
            for other, by_m in by_other.items():
                for m, c in by_m.items():
                    lines.append(
                        f"| `{model}` | `{other}` | {_label(m)} | {_signed(c['mean_diff'])} | "
                        f"[{_signed(c['ci95'][0])}, {_signed(c['ci95'][1])}] | "
                        f"{c['windows_better']} / {c['windows_worse']} | "
                        f"{c['windows_significant_better']} / {c['windows_significant_worse']} |"
                    )

    lines += [
        "",
        "## Per window",
        "",
        "| Test date | Split | Files | Bug-fixed | Changed | "
        + " | ".join(f"`{s}` AUC" for s in res["scorers"])
        + " |",
        "|---|---|---|---|---|" + "---|" * len(res["scorers"]),
    ]
    for w in ws:
        aucs = " | ".join(_fmt(w["scores"][s]["roc_auc"]) for s in res["scorers"])
        lines.append(
            f"| {w['test_asof']} | {w['split']} | {w['n_files']} | {w['n_positive']} "
            f"({w['positive_rate']:.0%}) | {w['n_changed']} | {aucs} |"
        )
    lines += [
        "",
        "Test windows overlap when the step is shorter than the horizon, so windows are "
        "not independent. Labels are inferred from commit messages.",
        "",
    ]
    return "\n".join(lines)


def summary_markdown(
    results: list[tuple[str, dict]], scorers: list[str], split: str = "confirm"
) -> str:
    """One table per metric: repos as rows, `scorers` as columns, means over `split` windows."""
    out = []
    metrics = ["roc_auc", "auc_given_change", "p@20"]
    for m in metrics:
        out += [
            f"**{_label(m)}** ({split} windows)",
            "",
            "| Repo | " + " | ".join(f"`{s}`" for s in scorers) + " |",
            "|---|" + "---|" * len(scorers),
        ]
        for name, r in results:
            row = r["summary"].get(split, r["summary"]["all"])
            vals = [row.get(s, {}).get(m, {}).get("mean", float("nan")) for s in scorers]
            best = np.nanmax(vals) if not all(np.isnan(v) for v in vals) else None
            cells = [
                (f"**{_fmt(v)}**" if best is not None and v == best else _fmt(v)) for v in vals
            ]
            out.append(f"| {name} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)
