from pathlib import Path

import pandas as pd

from wcp.data.merge import load_aliases, merge_sources, normalize_teams


ALIASES_PATH = Path("team_aliases.yml")


def _kaggle_row(match_id, home, away, date="2020-01-01"):
    return {
        "match_id": match_id, "date": date,
        "home_team": home, "away_team": away,
        "home_goals": 1, "away_goals": 0,
        "tournament": "Friendly",
        "neutral": False, "is_finished": True,
    }


def _fd_row(match_id, home, away, date="2026-06-11", finished=True):
    return {
        "match_id": match_id, "date": date,
        "home_team": home, "away_team": away,
        "home_goals": 2 if finished else None,
        "away_goals": 1 if finished else None,
        "tournament": "FIFA World Cup",
        "neutral": True, "is_finished": finished,
    }


def test_alias_flattening():
    aliases = load_aliases(ALIASES_PATH)
    assert aliases["Korea Republic"] == "South Korea"
    assert aliases["USA"] == "United States"


def test_normalize_leaves_unknowns_alone():
    aliases = {"Korea Republic": "South Korea"}
    df = pd.DataFrame([
        _kaggle_row("m1", "Korea Republic", "Japan"),
        _kaggle_row("m2", "Brazil", "Argentina"),
    ])
    out = normalize_teams(df, aliases)
    assert list(out["home_team"]) == ["South Korea", "Brazil"]
    assert list(out["away_team"]) == ["Japan", "Argentina"]


def test_merge_dedup_prefers_footballdata():
    kaggle = pd.DataFrame([
        _kaggle_row("dup", "France", "Portugal", date="2026-07-04"),
    ])
    fd = pd.DataFrame([
        _fd_row("dup", "France", "Portugal", date="2026-07-04", finished=False),
    ])
    merged = merge_sources(kaggle, fd, {})
    assert len(merged) == 1
    assert merged.iloc[0]["is_finished"] == False


def test_merge_runs_canonical():
    kaggle = pd.DataFrame([
        _kaggle_row("m_old", "Brazil", "USSR", date="1990-06-01"),
        _kaggle_row("m_new", "Brazil", "Argentina", date="2020-06-01"),
    ])
    fd = pd.DataFrame([])
    merged = merge_sources(kaggle, fd, {})
    assert list(merged["match_id"]) == ["m_new"]
    assert merged["tournament"].dtype.name == "category"
