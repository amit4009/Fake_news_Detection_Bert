"""Small synthetic stand-ins for the raw datasets, so data tests run in milliseconds."""

from pathlib import Path

import pandas as pd
import pytest


def make_isot(n_per_class: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """True and fake frames with ISOT's columns, both spanning the same dates."""
    dates = pd.date_range("2016-01-01", periods=n_per_class, freq="D")
    true = pd.DataFrame(
        {
            "title": [f"Officials discuss budget plan number {i}" for i in range(n_per_class)],
            "text": "WASHINGTON (Reuters) - body",
            "subject": "politicsNews",
            "date": [d.strftime("%B %d, %Y ") for d in dates],
        }
    )
    fake = pd.DataFrame(
        {
            "title": [f"WATCH: Shocking scandal story {i} [Video]" for i in range(n_per_class)],
            "text": "body",
            "subject": "News",
            "date": [d.strftime("%b %d, %Y") for d in dates],
        }
    )
    return true, fake


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """A data/raw folder with True.csv, Fake.csv and tiny FakeNewsNet CSVs."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    true, fake = make_isot()
    true.to_csv(raw / "True.csv", index=False)
    fake.to_csv(raw / "Fake.csv", index=False)

    ood = raw / "fakenewsnet"
    ood.mkdir()
    pd.DataFrame(
        {
            "id": [1, 2, 3],
            "title": ["Senate passes bill", "Mayor opens park", "Court rules on case"],
        }
    ).to_csv(ood / "politifact_real.csv", index=False)
    pd.DataFrame(
        {"id": [4, 5], "title": ["Celebrity secretly an alien", "Miracle cure found"]}
    ).to_csv(ood / "politifact_fake.csv", index=False)
    return raw
