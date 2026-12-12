"""
Rolling-origin backtest: repeat the held-out evaluation at many dates.

One train/test split is a single data point. A backtest picks test dates
T1 < T2 < ... and, for each, trains on the snapshot at T - horizon and scores
the snapshot at T, exactly as `analyze` does. Snapshots are shared between
windows (with a step of horizon/2, window i trains on window i-2's test date),
so the repo's history is read once and each date is built once.

Each scorer gets ROC-AUC and Precision@K per window. The model is compared
with each baseline by a paired bootstrap over files: per window, and for the
mean over windows (files resampled within every window, then the per-window
differences averaged). Test windows overlap when the step is shorter than the
horizon, so the windows are not independent; the intervals reflect which files
happened to be in each sample, not how much results move from year to year.
"""

from __future__ import annotations

import json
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
from tensile.risk.train import DROP_COLS, LABEL_COL, fit_logreg

MODEL = "model"
# Single-feature baselines rank by the raw feature. churn_loc is the same
# logistic regression as the model, fit on the same training snapshot, but
# given only recent churn and size: the simplest learned alternative.
SINGLE_BASELINES = {"recent_churn": "h_recent_churn", "loc": "c_loc", "pagerank": "g_pagerank"}
CHURN_LOC = "churn_loc"
CHURN_LOC_FEATURES = ["h_recent_churn", "c_loc"]
SCORERS = [MODEL, CHURN_LOC, *SINGLE_BASELINES]
COMPARE_TO = ["recent_churn", CHURN_LOC, "loc"]

# Bump when cached snapshots from an older version can't be reused.
BACKTEST_VERSION = 1


def window_dates(start: str, end: str, step_days: int) -> list[str]:
    """start, start+step, ... up to and including end."""
    out, d = [], start
    while d <= end:
        out.append(d)
        d = shift_date(d, step_days)
    return out


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = min(k, len(y))
    if k <= 0:
        return 0.0
    idx = np.argsort(-scores, kind="stable")[:k]
    return float(y[idx].mean())


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def _metric(name: str, y: np.ndarray, s: np.ndarray) -> float:
    return _auc(y, s) if name == "roc_auc" else precision_at_k(y, s, int(name.split("@")[1]))


@dataclass
class Window:
    test_asof: str
    train_asof: str
    y: np.ndarray
    scores: dict[str, np.ndarray]
    train_meta: dict
    test_meta: dict


def _score_window(train_csv: Path, test_csv: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)
    feature_cols = [c for c in train.columns if c not in DROP_COLS]

    def predict(cols: list[str]) -> np.ndarray:
        model = fit_logreg(train, cols)
        X = test.reindex(columns=cols, fill_value=0).astype(float).to_numpy()
        return model.predict_proba(X)[:, 1]

    scores = {MODEL: predict(feature_cols), CHURN_LOC: predict(CHURN_LOC_FEATURES)}
    for name, col in SINGLE_BASELINES.items():
        scores[name] = test.get(col, pd.Series(0.0, index=test.index)).astype(float).to_numpy()
    return test[LABEL_COL].astype(int).to_numpy(), scores


def _bootstrap_diffs(
    windows: list[Window], metric: str, other: str, n_boot: int, rng: np.random.Generator
) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    """
    95% intervals for (model - other) on `metric`: one per window, and one for
    the mean over windows.
    """
    per_window = np.full((n_boot, len(windows)), np.nan)
    for j, w in enumerate(windows):
        n = len(w.y)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            y = w.y[idx]
            per_window[b, j] = _metric(metric, y, w.scores[MODEL][idx]) - _metric(
                metric, y, w.scores[other][idx]
            )

    def ci(a: np.ndarray) -> tuple[float, float]:
        a = a[~np.isnan(a)]
        if not len(a):
            return (float("nan"), float("nan"))
        lo, hi = np.percentile(a, [2.5, 97.5])
        return (float(lo), float(hi))

    return [ci(per_window[:, j]) for j in range(len(windows))], ci(np.nanmean(per_window, axis=1))


def _snapshot_params_ok(sp: SnapshotPaths, params: dict) -> bool:
    if not (sp.meta_json.exists() and sp.dataset_labeled_csv.exists()):
        return False
    saved = read_snapshot_meta(sp).get("backtest_params")
    return saved == params


def run_backtest(
    repo_root: Path,
    dates: list[str],
    horizon_days: int,
    half_life_days: float,
    out_dir: Path,
    ks: tuple[int, ...] = (10, 20, 50),
    n_boot: int = 1000,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    repo_root = repo_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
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
    snap_dates = sorted({d for t in usable for d in (shift_date(t, -horizon_days), t)})
    repo_log: RepoLog | None = None
    for d in snap_dates:
        sp = SnapshotPaths(out_dir / "snapshots" / d)
        if _snapshot_params_ok(sp, params):
            log(f"[{d}] using cached snapshot")
            continue
        if repo_log is None:
            log("Reading git history...")
            repo_log = RepoLog.load(repo_root)
            log(f"  {len(repo_log.commits)} non-merge commits")
        meta = build_snapshot(repo_root, d, horizon_days, half_life_days, sp, log, repo_log)
        meta["backtest_params"] = params
        sp.meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    windows: list[Window] = []
    for t in usable:
        train_asof = shift_date(t, -horizon_days)
        tr, te = SnapshotPaths(out_dir / "snapshots" / train_asof), SnapshotPaths(
            out_dir / "snapshots" / t
        )
        try:
            y, scores = _score_window(tr.dataset_labeled_csv, te.dataset_labeled_csv)
        except ValueError as e:
            log(f"Skipping {t}: {e}")
            continue
        if not 0 < y.sum() < len(y):
            log(f"Skipping {t}: held-out labels are all {int(y[0])}")
            continue
        windows.append(
            Window(t, train_asof, y, scores, read_snapshot_meta(tr), read_snapshot_meta(te))
        )
    if not windows:
        raise ValueError("No usable windows.")

    metrics = ["roc_auc", *[f"p@{k}" for k in ks]]
    rng = np.random.default_rng(seed)

    per_window = []
    for w in windows:
        per_window.append(
            {
                "test_asof": w.test_asof,
                "train_asof": w.train_asof,
                "test_commit": w.test_meta.get("commit"),
                "n_files": int(len(w.y)),
                "n_positive": int(w.y.sum()),
                "positive_rate": float(w.y.mean()),
                "train_n_positive": w.train_meta.get("n_positive"),
                "bugfix_commits": w.test_meta.get("bugfix_commit_count"),
                "scores": {s: {m: _metric(m, w.y, w.scores[s]) for m in metrics} for s in SCORERS},
            }
        )

    summary: dict = {}
    for s in SCORERS:
        summary[s] = {}
        for m in metrics:
            vals = np.array([pw["scores"][s][m] for pw in per_window], dtype=float)
            summary[s][m] = {
                "mean": float(np.nanmean(vals)),
                "sd": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(np.nanmin(vals)),
                "max": float(np.nanmax(vals)),
            }

    comparisons: dict = {}
    for other in COMPARE_TO:
        comparisons[other] = {}
        for m in ("roc_auc", "p@20"):
            if m not in metrics:
                continue
            diffs = np.array(
                [pw["scores"][MODEL][m] - pw["scores"][other][m] for pw in per_window], dtype=float
            )
            win_cis, mean_ci = _bootstrap_diffs(windows, m, other, n_boot, rng)
            for pw, c in zip(per_window, win_cis, strict=True):
                pw.setdefault("model_minus", {}).setdefault(other, {})[m] = {
                    "diff": pw["scores"][MODEL][m] - pw["scores"][other][m],
                    "ci95": list(c),
                }
            comparisons[other][m] = {
                "mean_diff": float(np.nanmean(diffs)),
                "ci95": list(mean_ci),
                "windows_model_better": int((diffs > 1e-12).sum()),
                "windows_tied": int((np.abs(diffs) <= 1e-12).sum()),
                "windows_model_worse": int((diffs < -1e-12).sum()),
                "windows_significant_better": sum(1 for c in win_cis if c[0] > 0),
                "windows_significant_worse": sum(1 for c in win_cis if c[1] < 0),
            }

    result = {
        "repo": str(repo_root),
        "repo_head": params["head"],
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "horizon_days": horizon_days,
        "half_life_days": half_life_days,
        "n_windows": len(windows),
        "metrics": metrics,
        "n_boot": n_boot,
        "summary": summary,
        "model_vs": comparisons,
        "windows": per_window,
    }
    (out_dir / "backtest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _fmt(x: float, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _signed(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{x:+.3f}"


def backtest_markdown(res: dict, name: str) -> str:
    metrics = res["metrics"]
    lines = [
        f"# Backtest: {name}",
        "",
        f"{res['n_windows']} held-out windows, test dates "
        f"{res['windows'][0]['test_asof']} to {res['windows'][-1]['test_asof']}, "
        f"{res['horizon_days']}-day label horizon. Each window trains on the snapshot "
        f"{res['horizon_days']} days before its test date.",
        "",
        "## Mean over windows (± standard deviation)",
        "",
        "| Scorer | " + " | ".join(m.upper().replace("ROC_AUC", "ROC-AUC") for m in metrics) + " |",
        "|---|" + "---|" * len(metrics),
    ]
    for s, row in res["summary"].items():
        cells = [f"{_fmt(row[m]['mean'])} ± {_fmt(row[m]['sd'])}" for m in metrics]
        label = f"**{s}**" if s == MODEL else s
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Model minus baseline",
        "",
        "Mean difference over windows, with a 95% paired-bootstrap interval over files. "
        "Wins count windows where the model scored higher; significant wins are windows "
        "whose own interval excludes zero.",
        "",
        "| vs | Metric | Mean diff | 95% CI | Better / tied / worse | Significant better / worse |",
        "|---|---|---|---|---|---|",
    ]
    for other, by_m in res["model_vs"].items():
        for m, c in by_m.items():
            lines.append(
                f"| {other} | {m} | {_signed(c['mean_diff'])} | "
                f"[{_signed(c['ci95'][0])}, {_signed(c['ci95'][1])}] | "
                f"{c['windows_model_better']} / {c['windows_tied']} / {c['windows_model_worse']} | "
                f"{c['windows_significant_better']} / {c['windows_significant_worse']} |"
            )

    lines += [
        "",
        "## Per window",
        "",
        "| Test date | Files | Positives | Model AUC | Churn AUC | Churn+LOC AUC | Model P@20 | Churn P@20 | Churn+LOC P@20 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for w in res["windows"]:
        sc = w["scores"]
        lines.append(
            f"| {w['test_asof']} | {w['n_files']} | {w['n_positive']} "
            f"({w['positive_rate']:.0%}) | {_fmt(sc[MODEL]['roc_auc'])} | "
            f"{_fmt(sc['recent_churn']['roc_auc'])} | {_fmt(sc[CHURN_LOC]['roc_auc'])} | "
            f"{_fmt(sc[MODEL].get('p@20', float('nan')), 2)} | "
            f"{_fmt(sc['recent_churn'].get('p@20', float('nan')), 2)} | "
            f"{_fmt(sc[CHURN_LOC].get('p@20', float('nan')), 2)} |"
        )
    lines += [
        "",
        "Test windows overlap when the step is shorter than the horizon, so windows are "
        "not independent. Labels are inferred from commit messages.",
        "",
    ]
    return "\n".join(lines)


def summary_markdown(results: list[tuple[str, dict]]) -> str:
    """One row per repo: mean ROC-AUC and P@20 for the model and the main baselines."""
    lines = [
        "| Repo | Windows | Files | Positive rate | Model AUC | Churn AUC | Churn+LOC AUC "
        "| AUC: model − churn (95% CI) | Model P@20 | Churn P@20 | Churn+LOC P@20 "
        "| P@20: model − churn (95% CI) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results:
        s, vs = r["summary"], r["model_vs"]["recent_churn"]
        files = [w["n_files"] for w in r["windows"]]
        rate = np.mean([w["positive_rate"] for w in r["windows"]])

        def diff(m: str, vs: dict = vs) -> str:
            c = vs[m]
            return f"{_signed(c['mean_diff'])} [{_signed(c['ci95'][0])}, {_signed(c['ci95'][1])}]"

        lines.append(
            f"| {name} | {r['n_windows']} | {min(files)}–{max(files)} | {rate:.0%} | "
            f"{_fmt(s[MODEL]['roc_auc']['mean'])} | {_fmt(s['recent_churn']['roc_auc']['mean'])} | "
            f"{_fmt(s[CHURN_LOC]['roc_auc']['mean'])} | {diff('roc_auc')} | "
            f"{_fmt(s[MODEL]['p@20']['mean'], 2)} | {_fmt(s['recent_churn']['p@20']['mean'], 2)} | "
            f"{_fmt(s[CHURN_LOC]['p@20']['mean'], 2)} | {diff('p@20')} |"
        )
    return "\n".join(lines) + "\n"
