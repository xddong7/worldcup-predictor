from pathlib import Path

import pandas as pd

from wcp.data.kaggle_loader import load_kaggle_csv


FIXTURE = Path(__file__).parent / "fixtures" / "kaggle_sample.csv"


def test_columns_renamed_and_is_finished_true():
    df = load_kaggle_csv(FIXTURE)
    assert "home_goals" in df.columns
    assert "away_goals" in df.columns
    assert "home_score" not in df.columns
    assert df["is_finished"].all()


def test_match_id_stable_and_unique():
    df = load_kaggle_csv(FIXTURE)
    assert df["match_id"].is_unique
    df2 = load_kaggle_csv(FIXTURE)
    pd.testing.assert_series_equal(df["match_id"], df2["match_id"])


def test_neutral_bool():
    df = load_kaggle_csv(FIXTURE)
    assert df["neutral"].dtype == bool
