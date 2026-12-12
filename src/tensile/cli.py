import json
import shutil
from pathlib import Path

import typer

from tensile.history.gitlog import RepoLog
from tensile.paths import TEST, TRAIN, artifact_paths
from tensile.pipeline import build_snapshot, read_snapshot_meta, shift_date
from tensile.risk.evaluate import evaluate
from tensile.risk.explain import explain_file
from tensile.risk.models import DEFAULT_MODEL, MODEL_NAMES, parse_model_spec
from tensile.risk.report import rank_files
from tensile.risk.report_md import write_report_md
from tensile.risk.train import LABEL_COL, save_model, train_model

app = typer.Typer(help="Tensile: rank the files in a C codebase most likely to need a bug fix next")

# Bump when a change makes previously cached artifacts incompatible
# (new feature columns, different label window, cache layout, etc.).
PIPELINE_VERSION = 5


def _cache_mismatch(run_meta_path: Path, run_params: dict) -> str | None:
    """
    Explain why cached artifacts can't be reused for `run_params`, or return None
    if they can. Artifacts with no run record are treated as unknown, not reusable.
    """
    if not run_meta_path.exists():
        cache_dir = run_meta_path.parent
        if cache_dir.exists() and any(cache_dir.iterdir()):
            return "no record of the settings used"
        return None
    try:
        saved = json.loads(run_meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unreadable run record"
    diffs = [f"{k}: {saved.get(k)!r} -> {v!r}" for k, v in run_params.items() if saved.get(k) != v]
    return ", ".join(diffs) or None


def _resolve_train_asof(asof: str, horizon_days: int, train_asof: str) -> str:
    """
    Training labels cover (train_asof, train_asof + H]. That window must end by the
    test as-of date, or bug fixes from the test period would leak into training.
    """
    if not train_asof:
        return shift_date(asof, -horizon_days)
    if train_asof >= asof:
        raise typer.BadParameter("--train-asof must be earlier than --asof")
    if shift_date(train_asof, horizon_days) > asof:
        raise typer.BadParameter(
            f"Training labels would run to {shift_date(train_asof, horizon_days)}, past "
            f"--asof {asof}. Use --train-asof {shift_date(asof, -horizon_days)} or earlier."
        )
    return train_asof


MODEL_HELP = (
    "Model spec LEARNER[@POOL][:+cols | :-prefixes], learners "
    + ", ".join(MODEL_NAMES)
    + f" (default {DEFAULT_MODEL})"
)


def _model_spec(model: str):
    try:
        return parse_model_spec(model)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e


def _pool_names(pool: int) -> list[str]:
    """Snapshot folders for a pooled model: train, train2, train3, ..."""
    return [TRAIN] + [f"{TRAIN}{i}" for i in range(2, pool + 1)]


def _repo_root(repo: str) -> Path:
    repo_root = Path(repo).resolve()
    if not repo_root.is_dir():
        typer.echo(f"Error: repo path does not exist or is not a directory: {repo_root}")
        raise typer.Exit(code=2)
    return repo_root


def _warn_truncated(meta: dict, role: str) -> None:
    eff = meta.get("effective_horizon_days")
    h = meta["horizon_days"]
    if eff is None:
        typer.echo(f"Warning: could not check the {role} label window against repo history.")
    elif eff < h:
        typer.echo(
            f"Warning: {role} labels are truncated. Repo history covers {eff:.1f} of the "
            f"{h} days after {meta['asof']}. Pull newer history or use an earlier --asof."
        )


@app.command()
def snapshot(
    repo: str,
    asof: str = typer.Option(..., help="As-of date YYYY-MM-DD"),
    horizon_days: int = typer.Option(180, help="Label horizon in days"),
    half_life_days: float = typer.Option(30.0, help="Half-life for git recency features"),
    name: str = typer.Option(TEST, help="Snapshot folder name under data/cache"),
):
    """Build one point-in-time labeled dataset (advanced; `analyze` runs this twice)."""
    repo_root = _repo_root(repo)
    out = artifact_paths(Path.cwd()).snapshot(name)
    try:
        meta = build_snapshot(repo_root, asof, horizon_days, half_life_days, out, log=typer.echo)
    except (ValueError, RuntimeError) as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=2) from e
    _warn_truncated(meta, name)
    typer.echo(f"Wrote snapshot: {out.dir}")


@app.command()
def train(
    snapshot: list[str] = typer.Option(  # noqa: B008
        [], help="Snapshot(s) to train on, newest first (default: train, train2, ... per pool)"
    ),
    model: str = typer.Option(DEFAULT_MODEL, help=MODEL_HELP),
):
    """Train the risk model on one or more snapshots' labeled datasets."""
    ap = artifact_paths(Path.cwd())
    spec = _model_spec(model)
    names = snapshot or [
        n for n in _pool_names(spec.pool) if ap.snapshot(n).dataset_labeled_csv.exists()
    ]
    paths = [ap.snapshot(n).dataset_labeled_csv for n in names]
    for p in paths:
        if not p.exists():
            typer.echo(f"Error: {p} not found. Run `tensile snapshot` or `tensile analyze` first.")
            raise typer.Exit(code=2)
    try:
        tr = train_model(paths, model)
    except ValueError as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=2) from e
    save_model(ap.model_path, tr)
    typer.echo(f"Saved {tr.name} model: {ap.model_path} ({len(tr.feature_cols)} features)")


@app.command()
def evaluate_model(snapshot: str = typer.Option(TEST, help="Held-out snapshot to evaluate on")):
    """Evaluate the model and baselines on a held-out snapshot (Precision@K, ROC-AUC)."""
    ap = artifact_paths(Path.cwd())
    sp = ap.snapshot(snapshot)
    if not sp.dataset_labeled_csv.exists() or not ap.model_path.exists():
        typer.echo("Error: missing snapshot dataset or model. Run `tensile analyze` first.")
        raise typer.Exit(code=2)

    extra: dict = {"evaluated_on": snapshot}
    for name in (TRAIN, TEST):
        p = ap.snapshot(name)
        if p.meta_json.exists():
            extra[f"{name}_snapshot"] = read_snapshot_meta(p)
    res = evaluate(sp.dataset_labeled_csv, ap.model_path, ap.eval_json, extra=extra)

    auc = res["model"]["roc_auc"]
    typer.echo(f"Wrote eval: {ap.eval_json}")
    typer.echo(f"   Model ROC-AUC: {auc:.3f}" if auc is not None else "   Model ROC-AUC: n/a")
    for k, v in res["model"]["precision_at_k"].items():
        typer.echo(f"   Model P@{k}: {v:.3f}")
    typer.echo("   Baselines (ROC-AUC / P@20):")
    for name, b in res["baselines"].items():
        b_auc = f"{b['roc_auc']:.3f}" if b["roc_auc"] is not None else "n/a"
        typer.echo(f"   - {name}: {b_auc} / {b['precision_at_k'].get('20', 0.0):.3f}")


@app.command()
def explain(file: str, topn: int = typer.Option(8, help="Number of contributing features to show")):
    """Explain a file's risk score (test snapshot) using model contributions."""
    ap = artifact_paths(Path.cwd())
    sp = ap.snapshot(TEST)
    if not sp.dataset_labeled_csv.exists() or not ap.model_path.exists():
        typer.echo("Error: missing snapshot dataset or model. Run `tensile analyze` first.")
        raise typer.Exit(code=2)

    try:
        ex = explain_file(sp.dataset_labeled_csv, ap.model_path, file=file, topn=topn)
    except ValueError as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=2) from e

    typer.echo(f"File: {ex.file}")
    typer.echo(f"Risk score: {ex.score:.4f}")
    typer.echo(
        "Raises the score most (score minus score with this feature at its training median):"
    )
    for f, v in ex.top_positive:
        typer.echo(f"  + {f}: {v:.4f}")
    typer.echo("Lowers the score most:")
    for f, v in ex.top_negative:
        typer.echo(f"  - {f}: {v:.4f}")


@app.command()
def report(
    top: int = typer.Option(20, help="Show top K risky files"),
    out_md: bool = typer.Option(False, help="Write Markdown report to data/cache/report.md"),
    quiet: bool = typer.Option(
        False, help="Suppress printing the ranked list (still writes report.md)"
    ),
):
    """Rank files in the test snapshot and compare against held-out labels."""
    ap = artifact_paths(Path.cwd())
    sp = ap.snapshot(TEST)
    if not sp.dataset_labeled_csv.exists() or not ap.model_path.exists():
        typer.echo("Error: missing snapshot dataset or model. Run `tensile analyze` first.")
        raise typer.Exit(code=2)

    run = json.loads(ap.run_meta_json.read_text("utf-8")) if ap.run_meta_json.exists() else {}
    test_meta = read_snapshot_meta(sp) if sp.meta_json.exists() else {}
    train_sp = ap.snapshot(TRAIN)
    train_meta = read_snapshot_meta(train_sp) if train_sp.meta_json.exists() else {}

    full = rank_files(sp.dataset_labeled_csv, ap.model_path)
    ranked = full.head(top)
    n = len(full)
    k = min(top, n)
    total_pos = int(full[LABEL_COL].sum())
    hits = int(ranked[LABEL_COL].sum())
    eff = test_meta.get("effective_horizon_days")
    labels_known = eff is None or eff > 0

    typer.echo(f"Top {k} risky files as of {test_meta.get('asof', '?')}:")
    if labels_known and total_pos:
        lift = (hits / k) / (total_pos / n)
        typer.echo(f"Hit rate in top {k}: {hits}/{k} = {hits / k:.2f}")
        typer.echo(f"Base rate: {total_pos}/{n} = {total_pos / n:.3f}")
        typer.echo(f"Lift vs base rate: {lift:.1f}x")
    else:
        lift = None
        typer.echo("No held-out bug fixes yet; this is a ranking only, not a validated result.")
    if test_meta:
        _warn_truncated(test_meta, "held-out")
    typer.echo("")

    if not quiet:
        for i, r in enumerate(ranked.itertuples(index=False), start=1):
            label = int(r.y_bugfix_next) if labels_known else "?"
            typer.echo(f"{i:>2}. {r.file}  score={r.risk_score:.4f}  label={label}")

    if out_md:
        meta = {
            "repo": run.get("repo", ""),
            "train": train_meta,
            "test": test_meta,
            "labels_known": labels_known,
            "n_files": n,
            "n_pos": total_pos,
            "positive_rate": total_pos / n if n else 0.0,
            "hits": hits,
            "hit_rate": hits / k if k else 0.0,
            "lift": lift,
        }
        write_report_md(ap.report_md, full, ap.eval_json, meta, top=k)
        typer.echo(f"Wrote report: {ap.report_md}")


@app.command("export-json")
def export_json_cmd(
    out: str = typer.Option(..., help="Output JSON path"),
    repo_name: str = typer.Option(..., help="Display name for the repo, e.g. SQLite"),
):
    """Export the held-out ranking, labels, include edges and eval as one JSON file."""
    from tensile.risk.export import export_json

    ap = artifact_paths(Path.cwd())
    sp = ap.snapshot(TEST)
    needed = [sp.dataset_labeled_csv, sp.graph_json, sp.meta_json, ap.model_path, ap.eval_json]
    if not all(p.exists() for p in needed):
        typer.echo("Error: missing analysis artifacts. Run `tensile analyze` first.")
        raise typer.Exit(code=2)
    test_meta = read_snapshot_meta(sp)
    train_sp = ap.snapshot(TRAIN)
    train_meta = read_snapshot_meta(train_sp) if train_sp.meta_json.exists() else {}
    eff = test_meta.get("effective_horizon_days")
    if eff is not None and eff < test_meta["horizon_days"]:
        _warn_truncated(test_meta, "held-out")
    payload = export_json(
        sp.dataset_labeled_csv,
        sp.graph_json,
        ap.model_path,
        ap.eval_json,
        Path(out),
        repo_name,
        train_meta,
        test_meta,
    )
    typer.echo(f"Wrote {out} ({len(payload['nodes'])} files, {len(payload['edges'])} edges)")


@app.command()
def analyze(
    repo: str,
    asof: str = typer.Option(..., help="Test as-of date YYYY-MM-DD: rank files as of this day"),
    horizon_days: int = typer.Option(180, help="Label horizon in days"),
    train_asof: str = typer.Option(
        "", help="Training as-of date (default: --asof minus --horizon-days)"
    ),
    top: int = typer.Option(20, help="Top-K for report"),
    out_md: bool = typer.Option(True, help="Write report.md"),
    force: bool = typer.Option(False, help="Recompute all artifacts"),
    half_life_days: float = typer.Option(30.0, help="Half-life for git recency features"),
    model: str = typer.Option(DEFAULT_MODEL, help=MODEL_HELP),
    pool_step_days: int = typer.Option(90, help="Days between pooled training snapshots"),
):
    """
    Train on earlier snapshots, then rank and evaluate files at --asof.

    The model never sees the test period: it is trained on features at
    --train-asof (and, for a pooled model, at earlier dates every
    --pool-step-days) labeled by fixes up to --asof at the latest, then scored
    on features at --asof labeled by fixes in the following --horizon-days.
    """
    spec = _model_spec(model)
    repo_root = _repo_root(repo)
    train_asof = _resolve_train_asof(asof, horizon_days, train_asof)
    train_days = [shift_date(train_asof, -i * pool_step_days) for i in range(spec.pool)]
    ap = artifact_paths(Path.cwd())

    run_params = {
        "repo": str(repo_root),
        "asof": asof,
        "train_asof": train_asof,
        "horizon_days": horizon_days,
        "half_life_days": half_life_days,
        "model": model,
        "pool_step_days": pool_step_days,
        "pipeline_version": PIPELINE_VERSION,
    }
    if not force:
        reason = _cache_mismatch(ap.run_meta_json, run_params)
        if reason:
            typer.echo(f"Cache was built for different settings ({reason}); recomputing.")
            force = True
    if force:
        # Drop the old run record first so an interrupted run can't leave
        # mixed artifacts that look like they belong to the previous settings.
        ap.run_meta_json.unlink(missing_ok=True)

    for day in train_days:
        typer.echo(f"Train snapshot: {day}, labels ({day}, {shift_date(day, horizon_days)}]")
    typer.echo(f"Test snapshot:  {asof}, labels ({asof}, {shift_date(asof, horizon_days)}]")

    repo_log = None
    pool_names = _pool_names(spec.pool)
    built: list[str] = []
    for name, day in [*zip(pool_names, train_days, strict=True), (TEST, asof)]:
        sp = ap.snapshot(name)
        if force or not (sp.meta_json.exists() and sp.dataset_labeled_csv.exists()):
            try:
                if repo_log is None:
                    typer.echo("Reading git history...")
                    repo_log = RepoLog.load(repo_root)
                build_snapshot(
                    repo_root, day, horizon_days, half_life_days, sp, typer.echo, repo_log
                )
            except (ValueError, RuntimeError) as e:
                if name in pool_names[1:] and isinstance(e, ValueError):
                    # An older pooled snapshot the repo is too young for: use fewer.
                    typer.echo(f"Skipping pooled training snapshot {day}: {e}")
                    shutil.rmtree(sp.dir, ignore_errors=True)
                    continue
                typer.echo(f"Error: {e}")
                raise typer.Exit(code=2) from e
        else:
            typer.echo(f"Using cached {name} snapshot: {sp.dir}")
        built.append(name)
    train_names = [n for n in pool_names if n in built]

    if force or not ap.model_path.exists():
        train(snapshot=train_names, model=model)
    else:
        typer.echo(f"Using cached model: {ap.model_path}")

    if force or not ap.eval_json.exists():
        evaluate_model(snapshot=TEST)
    else:
        typer.echo(f"Using cached eval: {ap.eval_json}")

    ap.run_meta_json.write_text(json.dumps(run_params, indent=2), encoding="utf-8")

    report(top=top, out_md=out_md, quiet=True)


@app.command()
def backtest(
    repo: str,
    start: str = typer.Option(..., help="First test date YYYY-MM-DD"),
    end: str = typer.Option(..., help="Last test date YYYY-MM-DD (inclusive)"),
    step_days: int = typer.Option(90, help="Days between test dates (and pooled snapshots)"),
    horizon_days: int = typer.Option(180, help="Label horizon in days"),
    half_life_days: float = typer.Option(30.0, help="Half-life for git recency features"),
    scorer: list[str] = typer.Option(  # noqa: B008
        [], help="Scorer spec, repeatable (default: every learner, pooled or not, and baselines)"
    ),
    compare_to: list[str] = typer.Option(  # noqa: B008
        [], help="Baseline spec to compare learners with, repeatable"
    ),
    select_until: str = typer.Option(
        "", help="Last test date used for choosing scorers; later windows confirm"
    ),
    name: str = typer.Option("", help="Display name and output folder (default: repo folder name)"),
    out_dir: str = typer.Option("data/backtest", help="Parent folder for results"),
    n_boot: int = typer.Option(1000, help="Bootstrap resamples for confidence intervals"),
):
    """
    Repeat the held-out evaluation at many test dates and compare learners with
    baselines, with bootstrap confidence intervals. See tensile.backtest for
    the scorer spec syntax (e.g. hgb@3, logreg_log:-g_, logreg:+h_recent_churn,c_loc).
    """
    from tensile.backtest import backtest_markdown, parse_spec, run_backtest, window_dates

    repo_root = _repo_root(repo)
    try:
        for s in [*scorer, *compare_to]:
            parse_spec(s)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    name = name or repo_root.name
    dest = Path(out_dir) / name
    dates = window_dates(start, end, step_days)
    typer.echo(f"{name}: {len(dates)} test dates from {dates[0]} to {dates[-1]}")
    try:
        res = run_backtest(
            repo_root,
            dates,
            horizon_days,
            half_life_days,
            dest,
            step_days=step_days,
            scorers=scorer or None,
            compare_to=compare_to or None,
            select_until=select_until or None,
            n_boot=n_boot,
            log=typer.echo,
        )
    except (ValueError, RuntimeError) as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=2) from e
    md = backtest_markdown(res, name)
    (dest / "backtest.md").write_text(md, encoding="utf-8")
    typer.echo(f"Wrote {dest / 'backtest.json'} and {dest / 'backtest.md'}")


@app.command("backtest-summary")
def backtest_summary(
    results: list[str] = typer.Argument(..., help="backtest.json files"),  # noqa: B008
    scorer: list[str] = typer.Option(  # noqa: B008
        [], help="Columns to show, repeatable (default: every scorer in the first file)"
    ),
    split: str = typer.Option("confirm", help="all, select or confirm windows"),
    out: str = typer.Option("", help="Also write the tables to this Markdown file"),
):
    """Combine several repos' backtests into one table per metric."""
    from tensile.backtest import summary_markdown

    loaded = []
    for r in results:
        p = Path(r)
        loaded.append((p.parent.name, json.loads(p.read_text(encoding="utf-8"))))
    md = summary_markdown(loaded, scorer or loaded[0][1]["scorers"], split)
    typer.echo(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")
        typer.echo(f"Wrote {out}")


if __name__ == "__main__":
    app()
