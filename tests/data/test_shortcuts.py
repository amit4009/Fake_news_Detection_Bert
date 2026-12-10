import pandas as pd
import pytest

from fakenews.data.shortcuts import neutralize, probe_rates


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("WATCH: Trump SLAMS Media [Video]", "trump slams media"),
        ("BREAKING Senate votes (VIDEO)", "senate votes"),
        ("He said \u201cno\u201d \u2014 it\u2019s over\u2026", 'he said "no" - it\'s over...'),
        ("Plain title", "plain title"),
    ],
)
def test_neutralize_removes_style_cues(title: str, expected: str) -> None:
    assert neutralize(title) == expected


def test_neutralize_keeps_watch_inside_a_title() -> None:
    assert neutralize("Investors watch the Fed") == "investors watch the fed"


def test_probe_rates_per_class() -> None:
    df = pd.DataFrame(
        {
            "title": ["calm news today", "quiet report", "HUGE scandal", "WATCH: it [Video]"],
            "label": [0, 0, 1, 1],
        }
    )
    rates = probe_rates(df)
    assert rates.loc["ALL-CAPS word (4+ letters)", "true %"] == 0.0
    assert rates.loc["ALL-CAPS word (4+ letters)", "fake %"] == 100.0
    assert rates.loc["[Video]-style tag", "fake %"] == 50.0
