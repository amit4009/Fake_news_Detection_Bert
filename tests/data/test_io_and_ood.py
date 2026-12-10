from pathlib import Path

import pandas as pd
import pytest

from fakenews.config import DataConfig
from fakenews.data.io import load_isot, sha256_file, verify_raw_files
from fakenews.data.ood import load_ood_source, remove_seen


def test_verify_raw_files_reports_missing_file_with_download_hint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="kaggle"):
        verify_raw_files(tmp_path, DataConfig())


def test_verify_raw_files_checks_hashes(raw_dir: Path) -> None:
    actual = verify_raw_files(raw_dir, DataConfig())
    assert actual["True.csv"] == sha256_file(raw_dir / "True.csv")

    verify_raw_files(raw_dir, DataConfig(expected_sha256=actual))  # matching hashes pass
    with pytest.raises(ValueError, match="expected"):
        verify_raw_files(raw_dir, DataConfig(expected_sha256={"True.csv": "0" * 64}))


def test_load_isot_labels(raw_dir: Path) -> None:
    df = load_isot(raw_dir, DataConfig())
    assert set(df["label"]) == {0, 1}
    assert df.loc[df["subject"] == "politicsNews", "label"].eq(0).all()


def test_load_ood_source_cleans_and_labels(raw_dir: Path) -> None:
    ood_dir = raw_dir / "fakenewsnet"
    pd.DataFrame({"title": ["Senate passes bill!", None, "Fresh story"]}).to_csv(
        ood_dir / "gossipcop_real.csv", index=False
    )
    pd.DataFrame({"title": ["senate passes bill", "Fake thing"]}).to_csv(
        ood_dir / "gossipcop_fake.csv", index=False
    )
    df = load_ood_source(ood_dir, "gossipcop")
    # missing title dropped; "senate passes bill" appears as both labels -> dropped
    assert sorted(df["title"]) == ["Fake thing", "Fresh story"]
    assert set(df["source"]) == {"gossipcop"}


def test_remove_seen_drops_titles_already_in_isot(raw_dir: Path) -> None:
    ood = load_ood_source(raw_dir / "fakenewsnet", "politifact")
    kept, removed = remove_seen(ood, {"mayor opens park"})
    assert removed == 1
    assert "Mayor opens park" not in set(kept["title"])
