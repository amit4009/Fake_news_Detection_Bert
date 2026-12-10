"""Replay held-out or out-of-domain headlines through a running API.

The demo deployment has no real users, so monitoring is exercised with replayed traffic
(docs/decisions/002). Each request carries ``X-Traffic-Tag: replay:<source>`` so the prediction
log can be split by source, and a share of predictions gets feedback with the true label.

    uv run poe replay --source val --n 1000                     # reference window
    uv run poe replay --source test --n 1000                    # in-domain: expect no drift
    uv run poe replay --source politifact --n 600               # out-of-domain: simulated drift
    uv run poe replay --source test --n 0 --rps 3 --minutes 10  # steady load for the dashboard

Sources: val, test, test_neutral (``--split`` random or temporal) and the OOD sets politifact,
gossipcop. Uses only the standard library plus pandas to read the parquet files.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OOD = ("politifact", "gossipcop")


def load_source(source: str, split: str) -> pd.DataFrame:
    processed = ROOT / "data" / "processed"
    path = (
        processed / "ood" / f"{source}.parquet"
        if source in OOD
        else processed / split / f"{source}.parquet"
    )
    if not path.exists():
        sys.exit(f"{path} not found: run `uv run poe data` first")
    return pd.read_parquet(path, columns=["title", "label"])


def post(url: str, body: Any, headers: dict[str, str], timeout: float = 120) -> tuple[int, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--source", required=True, choices=["val", "test", "test_neutral", *OOD])
    parser.add_argument("--split", default="random", choices=["random", "temporal"])
    parser.add_argument(
        "--n", type=int, default=1000, help="titles to send; 0 = cycle until --minutes"
    )
    parser.add_argument("--batch", type=int, default=16, help="titles per request (1 = /predict)")
    parser.add_argument("--feedback", type=float, default=0.2, help="share of predictions labelled")
    parser.add_argument(
        "--rps", type=float, default=0, help="requests per second cap (0 = as fast as possible)"
    )
    parser.add_argument("--minutes", type=float, default=0, help="with --n 0: how long to run")
    parser.add_argument("--tag", default=None, help="X-Traffic-Tag (default replay:<source>)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.n == 0 and args.minutes <= 0:
        parser.error("--n 0 needs --minutes")

    base = args.url.rstrip("/")
    tag = args.tag or f"replay:{args.source}"
    rng = random.Random(args.seed)
    df = load_source(args.source, args.split).sample(frac=1.0, random_state=args.seed)
    if args.n:
        df = df.head(args.n)
    rows = list(df.itertuples(index=False))

    stats: Counter[str] = Counter()
    deadline = time.monotonic() + args.minutes * 60 if args.n == 0 else float("inf")
    start = time.monotonic()
    i = 0
    while True:
        if args.n and i >= len(rows):
            break
        if args.n == 0 and time.monotonic() > deadline:
            break
        chunk = (
            [rows[(i + k) % len(rows)] for k in range(args.batch)]
            if args.n == 0
            else rows[i : i + args.batch]
        )
        i += len(chunk)
        sent = time.monotonic()
        headers = {"X-Traffic-Tag": tag}
        if args.batch == 1:
            status, body = post(f"{base}/predict", {"text": chunk[0].title}, headers)
            preds = [body] if status == 200 else []
        else:
            status, body = post(
                f"{base}/predict/batch", {"texts": [r.title for r in chunk]}, headers
            )
            preds = body["predictions"] if status == 200 else []
        stats[f"http_{status}"] += 1
        for row, pred in zip(chunk, preds, strict=False):
            stats["predicted"] += 1
            truth = "fake" if row.label == 1 else "true"
            stats["correct"] += pred["label"] == truth
            if rng.random() < args.feedback:
                fb_status, _ = post(
                    f"{base}/feedback", {"prediction_id": pred["prediction_id"], "label": truth}, {}
                )
                stats[f"feedback_{fb_status}"] += 1
        if args.rps > 0:
            time.sleep(max(0.0, 1 / args.rps - (time.monotonic() - sent)))
        if stats["predicted"] and stats["predicted"] % 320 < args.batch:
            print(f"  {stats['predicted']} titles, {time.monotonic() - start:.0f} s", flush=True)

    elapsed = time.monotonic() - start
    n = stats["predicted"]
    print(
        json.dumps(
            {
                "source": args.source,
                "tag": tag,
                "titles": n,
                "seconds": round(elapsed, 1),
                "titles_per_s": round(n / elapsed, 2) if elapsed else None,
                "accuracy": round(stats["correct"] / n, 4) if n else None,
                **{k: v for k, v in stats.items() if k.startswith(("http_", "feedback_"))},
            }
        )
    )


if __name__ == "__main__":
    main()
