"""Export a held-out analysis as one JSON file for visualizations (e.g. a web page)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tensile.graph.io import read_graph_json
from tensile.risk.train import ID_COL, LABEL_COL, load_model

# Plain-language reasons, keyed by feature column. A file's tags are the
# features pushing its score up the most.
WHY = {
    "c_loc": "large file",
    "c_ptr_tokens_per_loc": "pointer-dense",
    "c_arrow_tokens_per_loc": "heavy struct access",
    "c_malloc_calls_per_loc": "malloc-heavy",
    "c_free_calls_per_loc": "free-heavy",
    "c_mem_calls_per_loc": "manual memory management",
    "c_goto_per_loc": "goto-heavy",
    "c_extern_per_loc": "many extern declarations",
    "c_static_per_loc": "many static declarations",
    "g_in_nbrs": "included by many files",
    "g_out_nbrs": "includes many files",
    "g_pagerank": "central in the include graph",
    "g_scc_size": "in an include cycle",
    "g_betweenness": "bridges parts of the include graph",
    "h_commit_count": "changed often",
    "h_author_count": "many authors",
    "h_loc_added": "lines added",
    "h_loc_deleted": "lines deleted",
    "h_loc_churn": "high churn",
    "h_days_since_last_change": "long since last change",
    "h_file_age_days": "file age",
    "h_recent_churn": "recent churn",
    "h_recent_commits": "recent commits",
    "h_no_history": "no history before the as-of date",
}


def export_json(
    dataset_labeled_csv: Path,
    graph_json: Path,
    model_path: Path,
    eval_json: Path,
    out_path: Path,
    repo_name: str,
    train_meta: dict,
    test_meta: dict,
    n_why: int = 2,
) -> dict:
    df = pd.read_csv(dataset_labeled_csv)
    model, feat_cols = load_model(model_path)
    X = df.reindex(columns=feat_cols, fill_value=0).astype(float).to_numpy()
    risk = model.predict_proba(X)[:, 1]

    # Per-feature contribution in standardized space: coef * z (same as `explain`)
    z = model.named_steps["scaler"].transform(X)
    contrib = z * model.named_steps["clf"].coef_.reshape(1, -1)
    order = np.argsort(-contrib, axis=1, kind="stable")

    nodes = []
    for i, row in enumerate(df.itertuples(index=False)):
        why = [WHY.get(feat_cols[j], feat_cols[j]) for j in order[i] if contrib[i, j] > 0][:n_why]
        nodes.append(
            {
                "id": getattr(row, ID_COL),
                "risk": round(float(risk[i]), 4),
                "bug": int(getattr(row, LABEL_COL)),
                "loc": int(getattr(row, "c_loc", 0)),
                "commits": int(getattr(row, "h_commit_count", 0)),
                "why": why,
            }
        )

    _, edges, _ = read_graph_json(graph_json)
    ids = {n["id"] for n in nodes}
    edge_list = sorted({(e.src, e.dst) for e in edges if e.src in ids and e.dst in ids})

    payload = {
        "repo": repo_name,
        "asof": test_meta.get("asof"),
        "horizon": test_meta.get("horizon_days"),
        "train_asof": train_meta.get("asof"),
        "evaluation": "held-out: trained on an earlier snapshot, scored on the window after asof",
        "label_window": test_meta.get("label_window"),
        "effective_horizon_days": test_meta.get("effective_horizon_days"),
        "eval": json.loads(eval_json.read_text(encoding="utf-8")),
        "nodes": nodes,
        "edges": [list(e) for e in edge_list],
    }
    # Snapshot metadata already lives at the top level; keep eval compact.
    for k in ("train_snapshot", "test_snapshot", "evaluated_on"):
        payload["eval"].pop(k, None)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(", ", ": ")), encoding="utf-8")
    return payload
