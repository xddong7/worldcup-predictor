import numpy as np
import pytest

from wcp.predict.outputs import (
    expected_goals,
    knockout_advance,
    most_likely_score,
    one_x_two,
    top_scores,
    upset_probability,
)


def _mat(pairs: dict[tuple[int, int], float], size: int = 9) -> np.ndarray:
    """Build a valid 9x9 score matrix from sparse (h, a) -> prob."""
    m = np.zeros((size, size))
    for (h, a), p in pairs.items():
        m[h, a] = p
    total = m.sum()
    assert total > 0
    return m / total


def test_one_x_two_partitions():
    m = _mat({(1, 0): 0.4, (0, 0): 0.3, (0, 1): 0.3})
    out = one_x_two(m)
    assert out["home_win"] == pytest.approx(0.4, abs=1e-9)
    assert out["draw"] == pytest.approx(0.3, abs=1e-9)
    assert out["away_win"] == pytest.approx(0.3, abs=1e-9)
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-9)


def test_top_scores_sums_to_one_with_other():
    m = _mat({
        (1, 1): 0.2, (2, 1): 0.15, (1, 0): 0.12, (0, 0): 0.10, (2, 2): 0.08,
        (3, 1): 0.05, (0, 1): 0.05, (2, 0): 0.05, (1, 2): 0.04, (3, 2): 0.03,
        (0, 2): 0.03, (4, 1): 0.02, (2, 3): 0.02, (0, 3): 0.02, (5, 0): 0.04,
    })
    ts = top_scores(m, n=5)
    assert len(ts) == 6
    assert ts[-1]["score"] == "other"
    probs = [t["prob"] for t in ts]
    assert sum(probs) == pytest.approx(1.0, abs=1e-9)
    for i in range(4):
        assert ts[i]["prob"] >= ts[i + 1]["prob"] or ts[i + 1]["score"] == "other"


def test_expected_goals_and_most_likely():
    m = _mat({(2, 1): 0.6, (0, 0): 0.4})
    xg = expected_goals(m)
    assert xg["home"] == pytest.approx(1.2, abs=1e-9)
    assert xg["away"] == pytest.approx(0.6, abs=1e-9)
    assert most_likely_score(m) == "2-1"


def test_upset_none_when_evenly_matched():
    m = _mat({(1, 1): 1.0})
    result = upset_probability(m, elo_home=1600, elo_away=1590,
                               home_team="A", away_team="B")
    assert result is None


def test_upset_underdog_wins_prob():
    # home is underdog (elo 1400 vs 1700); prob home wins is 0.3
    m = _mat({(1, 0): 0.3, (0, 0): 0.2, (0, 1): 0.5})
    r = upset_probability(m, elo_home=1400, elo_away=1700,
                          home_team="Underdog", away_team="Fav")
    assert r["underdog"] == "Underdog"
    assert r["prob"] == pytest.approx(0.3, abs=1e-9)


def test_knockout_advance_sums_to_one():
    m = _mat({(1, 0): 0.4, (0, 0): 0.3, (0, 1): 0.3})
    r = knockout_advance(m, p_pens=0.5)
    assert r["home"] + r["away"] == pytest.approx(1.0, abs=1e-9)
    # home_wins_reg=0.4, draw=0.3, so home_adv = 0.4 + 0.3*0.5 = 0.55
    assert r["home"] == pytest.approx(0.55, abs=1e-9)
    assert r["away"] == pytest.approx(0.45, abs=1e-9)
