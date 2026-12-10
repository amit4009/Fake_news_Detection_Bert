from fakenews.monitoring.features import text_features, text_hash, tokenize


def test_text_features() -> None:
    f = text_features("  BREAKING:  Senate   votes ")
    assert f.n_chars == len("BREAKING: Senate votes")
    assert f.n_words == 3
    # 8 + 1 uppercase letters out of 8 + 6 + 5 letters
    assert f.upper_share == 9 / 19


def test_no_letters() -> None:
    assert text_features("2024 - 25").upper_share == 0.0


def test_hash_ignores_whitespace_but_not_case() -> None:
    assert text_hash("Senate  votes") == text_hash(" Senate votes ")
    assert text_hash("Senate votes") != text_hash("senate votes")
    assert len(text_hash("x")) == 64


def test_tokenize() -> None:
    assert tokenize("Trump's U.S. visit, 2017!") == ["trump", "s", "u", "s", "visit", "2017"]
