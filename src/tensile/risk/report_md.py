from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _fmt(v: float | None, spec: str = ".3f") -> str:
    return "n/a" if v is None else format(float(v), spec)


def _snapshot_line(name: str, snap: dict) -> str:
    if not snap:
        return f"- {name}: unknown\n"
    eff = snap.get("effective_horizon_days")
    h = snap.get("horizon_days")
    covered = "" if eff is None or h is None or eff >= h else f", **truncated to {eff:.1f} days**"
    commit = snap.get("commit", "")[:12]
    return (
        f"- {name}: as of `{snap.get('asof', '')}` (commit `{commit}`), "
        f"labels {snap.get('label_window', '')}{covered}, "
        f"{snap.get('n_positive', '?')}/{snap.get('n_files', '?')} files positive\n"
    )


def write_report_md(
    out_path: Path,
    ranked: pd.DataFrame,
    eval_json: Path,
    meta: dict,
    top: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eval_data = {}
    if eval_json.exists():
        eval_data = json.loads(eval_json.read_text(encoding="utf-8"))

    labels_known = meta.get("labels_known", True)
    lines = ["# TENSILE Risk Report\n", "\n## Setup\n"]
    lines.append(f"- Repo: `{meta.get('repo', '')}`\n")
    lines.append(_snapshot_line("Trained on", meta.get("train", {})))
    lines.append(_snapshot_line("Evaluated on (held out)", meta.get("test", {})))
    lines.append(
        "- Features for each snapshot come from the code and history as of its date; "
        "the model never sees the evaluation window.\n"
    )

    lines.append("\n## Held-out Results\n")
    if not labels_known:
        lines.append(
            "No bug fixes have happened after the as-of date in this checkout yet, so the "
            "ranking below is a prediction, not a validated result.\n"
        )
    else:
        lines.append(
            f"- Positive rate: **{meta.get('positive_rate', 0):.3f}** "
            f"({meta.get('n_pos', '')}/{meta.get('n_files', '')})\n"
        )
        lines.append(
            f"- Hit rate in top {top}: **{meta.get('hits', '')}/{top} = "
            f"{meta.get('hit_rate', 0):.2f}**\n"
        )
        if meta.get("lift") is not None:
            lines.append(f"- Lift vs base rate: **{meta['lift']:.1f}x**\n")
        model = eval_data.get("model", {})
        if model:
            lines.append(f"- Model ROC-AUC: **{_fmt(model.get('roc_auc'))}**\n")
            p20 = model.get("precision_at_k", {}).get("20")
            lines.append(f"- Model Precision@20: **{_fmt(p20)}**\n")
        baselines = eval_data.get("baselines", {})
        if baselines:
            lines.append("\n| Baseline | ROC-AUC | Precision@20 |\n|---|---:|---:|\n")
            for name, b in baselines.items():
                p20 = b.get("precision_at_k", {}).get("20")
                lines.append(f"| {name} | {_fmt(b.get('roc_auc'))} | {_fmt(p20)} |\n")

    lines.append("\n## Top Risky Files\n")
    lines.append("| Rank | File | Risk score | Label |\n")
    lines.append("|---:|---|---:|---:|\n")
    for i, r in enumerate(ranked.head(top).itertuples(index=False), start=1):
        label = int(r.y_bugfix_next) if labels_known else "?"
        lines.append(f"| {i} | `{r.file}` | {r.risk_score:.4f} | {label} |\n")

    out_path.write_text("".join(lines), encoding="utf-8")
