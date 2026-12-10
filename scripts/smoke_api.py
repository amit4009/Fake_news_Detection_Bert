"""End-to-end check of a running API (local server, container or deployed Space).

    uv run poe smoke-api                                   # http://127.0.0.1:8000
    uv run poe smoke-api --url https://<space>.hf.space --wait 600

Standard library only, so it runs anywhere. Exits non-zero on the first failed check.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any

FAKE_STYLE = "BREAKING: Hillary Clinton's SHOCKING secret EXPOSED by insiders"
NEWS_STYLE = "Senate passes bipartisan infrastructure bill after weeks of talks"


def call(url: str, body: Any = None, timeout: float = 60) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def check(name: str, ok: bool, detail: Any = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        sys.exit(1)


def wait_ready(base: str, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            status, body = call(f"{base}/health", timeout=5)
            if status == 200 and body.get("model_loaded"):
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        if time.monotonic() > deadline:
            check("server ready", False, f"no healthy /health within {seconds:.0f} s")
        time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--wait", type=float, default=180, help="seconds to wait for /health")
    parser.add_argument("--repeat", type=int, default=10, help="calls for the latency summary")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    wait_ready(base, args.wait)
    status, health = call(f"{base}/health")
    check("/health", status == 200 and health["model_loaded"], health)

    status, meta = call(f"{base}/metadata")
    check("/metadata", status == 200 and meta["max_batch"] >= 1, f"model v{meta['model_version']}")

    status, fake = call(f"{base}/predict", {"text": FAKE_STYLE})
    check("/predict fake-style", status == 200 and fake["label"] == "fake", fake["p_fake"])
    status, true = call(f"{base}/predict", {"text": NEWS_STYLE})
    check("/predict news-style", status == 200 and true["label"] == "true", true["p_fake"])

    status, batch = call(f"{base}/predict/batch", {"texts": [FAKE_STYLE, NEWS_STYLE]})
    labels = [p["label"] for p in batch.get("predictions", [])]
    check("/predict/batch order", status == 200 and labels == ["fake", "true"], labels)

    status, err = call(f"{base}/predict", {"text": "   "})
    check("empty text -> 422", status == 422, err)
    too_many = ["headline"] * (meta["max_batch"] + 1)
    status, err = call(f"{base}/predict/batch", {"texts": too_many})
    check("batch over limit -> 422", status == 422, err)

    wall = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        call(f"{base}/predict", {"text": NEWS_STYLE})
        wall.append((time.perf_counter() - start) * 1000)
    wall.sort()
    p95 = wall[min(len(wall) - 1, round(0.95 * (len(wall) - 1)))]
    print(
        f"latency over {args.repeat} calls: p50 {statistics.median(wall):.0f} ms, p95 {p95:.0f} ms"
    )


if __name__ == "__main__":
    main()
