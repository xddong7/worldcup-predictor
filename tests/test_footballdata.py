import json
from pathlib import Path

import pandas as pd

from wcp.data.footballdata import load_cached_wc_json, parse_wc_matches


FIXTURE = Path(__file__).parent / "fixtures" / "footballdata_wc2026.json"


def test_parse_matches_shape():
    raw = load_cached_wc_json(FIXTURE)
    df = parse_wc_matches(raw)
    assert len(df) == 3
    assert set(["match_id", "date", "home_team", "away_team",
                "home_goals", "away_goals", "tournament",
                "neutral", "is_finished"]).issubset(df.columns)


def test_finished_flag_from_status():
    df = parse_wc_matches(load_cached_wc_json(FIXTURE))
    assert df.loc[df["home_team"] == "Mexico", "is_finished"].iloc[0] == True
    assert df.loc[df["home_team"] == "France", "is_finished"].iloc[0] == False


def test_finished_has_goals_unfinished_null():
    df = parse_wc_matches(load_cached_wc_json(FIXTURE))
    mex = df.loc[df["home_team"] == "Mexico"].iloc[0]
    assert mex["home_goals"] == 1
    fra = df.loc[df["home_team"] == "France"].iloc[0]
    assert pd.isna(fra["home_goals"])


def test_all_neutral_and_worldcup_tournament():
    df = parse_wc_matches(load_cached_wc_json(FIXTURE))
    assert df["neutral"].all()
    assert (df["tournament"] == "FIFA World Cup").all()


def test_stable_match_id():
    df = parse_wc_matches(load_cached_wc_json(FIXTURE))
    assert df["match_id"].is_unique
    assert df["match_id"].iloc[0].startswith("fd_")
