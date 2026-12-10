"""Prediction and feedback log in SQLite.

Every served prediction gets a row: an id the client can quote, timestamp, model version, the
calibrated probability and label, text features, and a SHA-256 of the text. The raw text is
stored only when the deployment opts in (``FAKENEWS_LOG_RAW_TEXT=1``): titles a user sends may
be private, and length, style and score drift can be measured without them.

Feedback (``POST /feedback``) stores the correct label against a prediction id, so live accuracy
can be estimated on the labelled subset.

SQLite fits one API process writing at a few requests per second. With several replicas the
same schema would move to Postgres.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fakenews.monitoring.features import text_features, text_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    ts            REAL NOT NULL,      -- unix seconds
    request_id    TEXT,
    tag           TEXT,               -- X-Traffic-Tag header, e.g. "replay:val"
    model_version TEXT,
    text_sha256   TEXT NOT NULL,
    text          TEXT,               -- NULL unless raw text logging is enabled
    n_chars       INTEGER NOT NULL,
    n_words       INTEGER NOT NULL,
    upper_share   REAL NOT NULL,
    p_fake        REAL NOT NULL,
    label         TEXT NOT NULL,
    truncated     INTEGER NOT NULL,
    latency_ms    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS predictions_ts ON predictions (ts);
CREATE INDEX IF NOT EXISTS predictions_tag ON predictions (tag);
CREATE TABLE IF NOT EXISTS feedback (
    prediction_id TEXT PRIMARY KEY REFERENCES predictions (prediction_id),
    label         TEXT NOT NULL,
    ts            REAL NOT NULL
);
"""


@dataclass(frozen=True)
class LoggedPrediction:
    prediction_id: str
    text: str
    p_fake: float
    label: str
    truncated: bool
    model_version: str | None
    latency_ms: float


class UnknownPredictionError(KeyError):
    """Feedback for a prediction id that is not in the log."""


class PredictionStore:
    def __init__(self, path: str | Path, *, log_raw_text: bool = False) -> None:
        self.path = Path(path)
        self.log_raw_text = log_raw_text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by FastAPI's worker threads, serialized by a lock.
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the API
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def log(
        self,
        predictions: list[LoggedPrediction],
        *,
        request_id: str | None = None,
        tag: str | None = None,
        ts: float | None = None,
    ) -> None:
        now = time.time() if ts is None else ts
        rows = []
        for p in predictions:
            f = text_features(p.text)
            rows.append(
                (
                    p.prediction_id,
                    now,
                    request_id,
                    tag,
                    p.model_version,
                    text_hash(p.text),
                    p.text if self.log_raw_text else None,
                    f.n_chars,
                    f.n_words,
                    f.upper_share,
                    p.p_fake,
                    p.label,
                    int(p.truncated),
                    p.latency_ms,
                )
            )
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )

    def add_feedback(self, prediction_id: str, label: str, *, ts: float | None = None) -> str:
        """Store the correct label (the latest feedback wins); return the predicted label."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT label FROM predictions WHERE prediction_id = ?", (prediction_id,)
            ).fetchone()
            if row is None:
                raise UnknownPredictionError(prediction_id)
            self._conn.execute(
                "INSERT INTO feedback VALUES (?, ?, ?) ON CONFLICT (prediction_id) "
                "DO UPDATE SET label = excluded.label, ts = excluded.ts",
                (prediction_id, label, time.time() if ts is None else ts),
            )
        return str(row[0])

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])


def read_predictions(
    path: str | Path,
    *,
    tag: str | None = None,
    since: float | None = None,
    until: float | None = None,
) -> pd.DataFrame:
    """Predictions joined with their feedback label (``true_label``, NULL when none).

    Filters: ``tag`` (exact match) and a ``[since, until)`` window in unix seconds.
    """
    query = (
        "SELECT p.*, f.label AS true_label FROM predictions p "
        "LEFT JOIN feedback f USING (prediction_id) WHERE 1 = 1"
    )
    args: list[str | float] = []
    if tag is not None:
        query += " AND p.tag = ?"
        args.append(tag)
    if since is not None:
        query += " AND p.ts >= ?"
        args.append(since)
    if until is not None:
        query += " AND p.ts < ?"
        args.append(until)
    query += " ORDER BY p.ts"
    # Read-only URI: a report never locks or changes the API's database.
    with closing(sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(query, conn, params=args)


def snapshot(source: str | Path, dest: str | Path) -> int:
    """Consistent copy of a live log (SQLite online backup, WAL included); returns row count."""
    Path(dest).unlink(missing_ok=True)
    with (
        closing(sqlite3.connect(f"file:{Path(source).as_posix()}?mode=ro", uri=True)) as src,
        closing(sqlite3.connect(dest)) as dst,
    ):
        src.backup(dst)
        return int(dst.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])


if __name__ == "__main__":  # python -m fakenews.monitoring.store <live.db> <snapshot.db>
    import sys

    print(f"{snapshot(sys.argv[1], sys.argv[2])} predictions copied to {sys.argv[2]}")
