import pandas as pd

from fakenews.data.clean import clean_and_dedupe, clean_title, norm_key, parse_dates


def test_clean_title_normalizes_unicode_and_whitespace() -> None:
    assert clean_title("  Trump\u00a0 says\n\tyes  ") == "Trump says yes"
    assert clean_title("\uff21BC") == "ABC"  # full-width letters -> ASCII via NFKC


def test_clean_title_keeps_case_and_punctuation() -> None:
    assert clean_title("WATCH: It's HUGE!") == "WATCH: It's HUGE!"


def test_norm_key_ignores_case_and_punctuation() -> None:
    assert norm_key("TRUMP says X!") == norm_key("Trump says, x") == "trump says x"


def test_parse_dates_handles_mixed_formats_and_junk() -> None:
    parsed = parse_dates(
        pd.Series(["December 31, 2017 ", "Dec 30, 2017", "https://example.com/story"])
    )
    assert parsed.iloc[0] == pd.Timestamp("2017-12-31")
    assert parsed.iloc[1] == pd.Timestamp("2017-12-30")
    assert pd.isna(parsed.iloc[2])


def frame(rows: list[tuple[str, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["title", "label", "date"])


def test_dedupe_removes_case_and_punctuation_variants() -> None:
    df, stats = clean_and_dedupe(
        frame(
            [
                ("Trump says X", 0, "2017-01-02"),
                ("TRUMP says X!", 0, "2017-01-01"),
                ("Other story", 1, "2017-01-03"),
            ]
        )
    )
    assert len(df) == 2
    assert stats.rows_removed == 1
    # the earliest copy is kept
    assert df.loc[df["key"] == "trump says x", "title"].item() == "TRUMP says X!"


def test_dedupe_drops_titles_with_conflicting_labels() -> None:
    df, stats = clean_and_dedupe(
        frame(
            [
                ("Same headline", 0, "2017-01-01"),
                ("same headline", 1, "2017-01-02"),
                ("Fine headline", 1, "2017-01-03"),
            ]
        )
    )
    assert df["title"].tolist() == ["Fine headline"]
    assert stats.conflicting_keys == 1


def test_dedupe_drops_empty_titles_and_counts_exact_duplicates() -> None:
    df, stats = clean_and_dedupe(
        frame([("   ", 0, "2017-01-01"), ("A", 0, "2017-01-01"), ("A", 0, "2017-01-02")])
    )
    assert stats.empty_titles == 1
    assert stats.exact_duplicates == 1
    assert stats.rows_after == len(df) == 1
