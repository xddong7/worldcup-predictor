import pandas as pd
import pytest
from wcp.data.schema import (
    MATCH_COLUMNS,
    TOURNAMENT_CATEGORIES,
    UnknownTeamError,
    canonical_matches,
)


def _raw_row(**overrides):
    base = {
        "match_id": "m1",
        "date": "2010-06-11",
        "home_team": "South Africa",
        "away_team": "Mexico",
        "home_goals": 1,
        "away_goals": 1,
        "tournament": "FIFA World Cup",
        "neutral": False,
        "is_finished": True,
    }
    base.update(overrides)
    return base


def test_columns_order_and_types():
    df = canonical_matches(pd.DataFrame([_raw_row()]))
    assert list(df.columns) == MATCH_COLUMNS
    assert str(df["date"].dtype).startswith("datetime64")
    assert df["home_goals"].dtype.name == "Int32"
    assert df["tournament"].dtype.name == "category"


def test_tournament_mapping():
    rows = [
        _raw_row(match_id=f"m{i}", tournament=raw)
        for i, raw in enumerate([
            "FIFA World Cup",
            "FIFA World Cup qualification",
            "UEFA Euro",
            "Friendly",
            "Copa America",
        ])
    ]
    df = canonical_matches(pd.DataFrame(rows))
    assert list(df["tournament"]) == [
        "WorldCup", "WCQualifier", "Euro", "Friendly", "Other"
    ]
    assert set(TOURNAMENT_CATEGORIES) == {
        "WorldCup", "WCQualifier", "Euro", "Friendly", "Other"
    }


def test_pre_1994_dropped():
    rows = [
        _raw_row(match_id="old", date="1993-12-31"),
        _raw_row(match_id="new", date="1994-01-01"),
    ]
    df = canonical_matches(pd.DataFrame(rows))
    assert list(df["match_id"]) == ["new"]


def test_empty_team_raises():
    row = _raw_row(home_team="")
    with pytest.raises(UnknownTeamError):
        canonical_matches(pd.DataFrame([row]))


def test_unfinished_allows_null_goals():
    row = _raw_row(home_goals=None, away_goals=None, is_finished=False)
    df = canonical_matches(pd.DataFrame([row]))
    assert df["is_finished"].iloc[0] == False
    assert pd.isna(df["home_goals"].iloc[0])
