"""Drift report: compare recent predictions with a reference window.

    # from the API's prediction log, windows chosen by traffic tag or time
    uv run poe drift run --db outputs/monitoring/predictions.db \\
        --reference-tag replay:val --current-tag replay:politifact --name politifact

    # from exported samples (what the weekly GitHub Action does)
    uv run poe drift run --reference reports/drift/samples/reference.parquet \\
        --current reports/drift/samples/current_ood.parquet --name weekly --no-mlflow

    # export a window of the log to parquet
    uv run poe drift export --db outputs/monitoring/predictions.db --tag replay:val \\
        --out reports/drift/samples/reference.parquet

``run`` writes reports/drift/<name>/{summary.md, drift.json, evidently.html} and logs them to
the MLflow "drift" experiment. Our own checks (fakenews.monitoring.drift) decide the verdict;
Evidently only renders the HTML report, in an isolated environment because it does not support
pandas 3 yet (docs/decisions/004-monitoring.md). Exit code 0 either way: read drift.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from fakenews.config import load_config
from fakenews.monitoring.drift import compare
from fakenews.monitoring.store import read_predictions

ROOT = Path(__file__).resolve().parents[1]
EVIDENTLY = ["evidently==0.7.23", "pandas<3", "pyarrow"]  # pinned: the report must be reproducible
EXPORT_COLUMNS = [
    "ts", "tag", "model_version", "text", "n_chars", "n_words", "upper_share",
    "p_fake", "label", "truncated", "true_label",
]  # fmt: skip


def window(
    db: Path | None, file: Path | None, tag: str | None, since_hours: float | None
) -> pd.DataFrame:
    if file is not None:
        return pd.read_parquet(file)
    if db is None:
        sys.exit("give --db or a parquet file for each window")
    since = time.time() - since_hours * 3600 if since_hours else None
    return read_predictions(db, tag=tag, since=since)


def render_evidently(reference: Path, current: Path, out: Path) -> bool:
    cmd = ["uv", "run", "--isolated", "--no-project"]
    for req in EVIDENTLY:
        cmd += ["--with", req]
    cmd += [
        "python",
        str(ROOT / "scripts" / "render_evidently.py"),
        str(reference),
        str(current),
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("Evidently report failed (the drift verdict is unaffected):", result.stderr[-2000:])
        return False
    return True


def run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    reference = window(args.db, args.reference, args.reference_tag, None)
    current = window(args.db, args.current, args.current_tag, args.current_since_hours)
    report = compare(reference, current, config.monitoring, seed=config.seed)

    out = ROOT / "reports" / "drift" / args.name
    out.mkdir(parents=True, exist_ok=True)
    title = f"Drift report: {args.name}"
    (out / "summary.md").write_text(report.to_markdown(title), encoding="utf-8", newline="\n")
    (out / "drift.json").write_text(
        json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    files = [out / "summary.md", out / "drift.json"]

    if args.evidently and report.enough_data:
        ref_file, cur_file = out / "_reference.parquet", out / "_current.parquet"
        cols = [c for c in EXPORT_COLUMNS if c in reference and c in current]
        reference[cols].to_parquet(ref_file, index=False)
        current[cols].to_parquet(cur_file, index=False)
        if render_evidently(ref_file, cur_file, out / "evidently.html"):
            files.append(out / "evidently.html")
        ref_file.unlink()
        cur_file.unlink()

    if args.mlflow:
        import mlflow

        from fakenews.tracking import start_run

        params = {
            "name": args.name,
            "reference": str(args.reference or args.reference_tag),
            "current": str(args.current or args.current_tag),
            "current_since_hours": args.current_since_hours,
            "n_reference": report.n_reference,
            "n_current": report.n_current,
        }
        with start_run(
            "drift", config, run_name=f"drift-{args.name}", params=params, tags={"phase": "8"}
        ):
            mlflow.log_metrics({c.name: c.value for c in report.checks})
            mlflow.log_metric("drifted", float(report.drifted))
            for f in files:
                mlflow.log_artifact(str(f))

    print(report.to_markdown(title))
    print(f"Wrote {', '.join(str(f.relative_to(ROOT)) for f in files)}")


def export(args: argparse.Namespace) -> None:
    df = read_predictions(args.db, tag=args.tag)
    if args.n and len(df) > args.n:
        df = df.sample(args.n, random_state=42).sort_values("ts")
    if not args.keep_time:  # relative times only: the sample says nothing about when it ran
        df["ts"] = df["ts"] - df["ts"].min()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[[c for c in EXPORT_COLUMNS if c in df]].to_parquet(args.out, index=False)
    print(f"Wrote {len(df)} predictions to {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="compare two windows and write the report")
    p.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    p.add_argument("--db", type=Path, help="SQLite prediction log")
    p.add_argument("--reference", type=Path, help="parquet export instead of --db")
    p.add_argument("--current", type=Path, help="parquet export instead of --db")
    p.add_argument("--reference-tag", help="traffic tag of the reference window, e.g. replay:val")
    p.add_argument("--current-tag", help="traffic tag of the current window")
    p.add_argument("--current-since-hours", type=float, help="current window = the last N hours")
    p.add_argument("--name", default="latest", help="report folder under reports/drift/")
    p.add_argument("--evidently", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(func=run)

    e = sub.add_parser("export", help="write a window of the prediction log to parquet")
    e.add_argument("--db", type=Path, required=True)
    e.add_argument("--tag")
    e.add_argument("--n", type=int, default=0, help="random sample of this size (0 = all)")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--keep-time", action="store_true", help="keep absolute timestamps")
    e.set_defaults(func=export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
