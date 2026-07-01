import numpy as np
import pandas as pd
import pytest

from wcp.model.elo import Elo


def _match(m_id, date, h, a, hg, ag, neutral=False):
    return {
        "match_id": m_id, "date": pd.Timestamp(date),
        "home_team": h, "away_team": a,
        "home_goals": hg, "away_goals": ag,
        "tournament": "Friendly", "neutral": neutral, "is_finished": True,
    }


def test_ratings_move_correctly():
    elo = Elo()
    df = pd.DataFrame([_match("m1", "2020-01-01", "A", "B", 2, 0)])
    elo.fit(df)
    assert elo.rating("A") > 1500
    assert elo.rating("B") < 1500
    assert elo.rating("A") + elo.rating("B") == pytest.approx(3000.0, abs=1e-6)


def test_new_team_gets_start_rating():
    elo = Elo(start=1500)
    assert elo.rating("Nowhere") == 1500


def test_one_x_two_sums_to_one():
    elo = Elo()
    p_h, p_d, p_a = elo.one_x_two("A", "B", neutral=True)
    assert p_h + p_d + p_a == pytest.approx(1.0, abs=1e-9)
    assert 0 <= p_h <= 1 and 0 <= p_d <= 1 and 0 <= p_a <= 1


def test_home_advantage_asymmetry():
    elo = Elo()
    p_h_home, _, _ = elo.one_x_two("A", "B", neutral=False)
    p_h_neutral, _, _ = elo.one_x_two("A", "B", neutral=True)
    assert p_h_home > p_h_neutral


def test_stronger_team_favored():
    elo = Elo()
    for _ in range(20):
        elo.fit(pd.DataFrame([_match("x", "2020-01-01", "A", "B", 3, 0)]))
    p_h, _, p_a = elo.one_x_two("A", "B", neutral=True)
    assert p_h > p_a
