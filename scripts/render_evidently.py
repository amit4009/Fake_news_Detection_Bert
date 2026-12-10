"""Render an Evidently data drift report as HTML.

Runs in its own environment, because Evidently 0.7 does not support pandas 3 (the project's
version). scripts/drift_report.py calls it like this:

    uv run --isolated --no-project --with evidently==0.7.23 --with "pandas<3" --with pyarrow \\
        python scripts/render_evidently.py reference.parquet current.parquet evidently.html

The project's own checks decide whether there is drift; this report is for people to explore.
Do not import project code here: it would run against a different pandas.
"""

from __future__ import annotations

import sys
import warnings

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

NUMERIC = ["n_chars", "n_words", "upper_share", "p_fake"]


def main(reference_path: str, current_path: str, out_path: str) -> None:
    warnings.filterwarnings("ignore")
    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_path)
    numeric = [c for c in NUMERIC if c in reference and c in current]
    categorical = [c for c in ("label",) if c in reference and c in current]
    text = (
        ["text"]
        if "text" in reference
        and "text" in current
        and reference["text"].notna().all()
        and current["text"].notna().all()
        else []
    )
    columns = numeric + categorical + text
    definition = DataDefinition(
        numerical_columns=numeric, categorical_columns=categorical, text_columns=text
    )
    ref = Dataset.from_pandas(reference[columns], data_definition=definition)
    cur = Dataset.from_pandas(current[columns], data_definition=definition)
    snapshot = Report([DataDriftPreset()]).run(cur, ref)
    snapshot.save_html(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
