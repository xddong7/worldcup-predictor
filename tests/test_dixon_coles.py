import math

import numpy as np
import pandas as pd
import pytest

from wcp.data.schema import UnknownTeamError
from wcp.model.dixon_coles import DixonColes, KAPPA, XI


def _synthetic_matches(n_per_pair: int = 200) -> pd.DataFrame:
    """Two teams; team A stronger attack, team B stronger defense."""
    rng = np.random.default_rng(42)
    # true params: alpha_A=+0.4, alpha_B=-0.4, beta_A=-0.2, beta_B=+0.2, gamma=0
    lam_ab_home_A = math.exp(0.4 - 0.2)     # A home vs B
    lam_ab_away_B = math.exp(-0.4 + 0.2)
    lam_ba_home_B = math.exp(-0.4 + 0.2)
    lam_ba_away_A = math.exp(0.4 - 0.2)

    rows = []
    date = pd.Timestamp("2024-01-01")
    for i in range(n_per_pair):
        gh = int(rng.poisson(lam_ab_home_A))
        ga = int(rng.poisson(lam_ab_away_B))
        rows.append({
            "match_id": f"AB{i}",
            "date": date, "home_team": "A", "away_team": "B",
            "home_goals": gh, "away_goals": ga,
            "tournament": "WorldCup", "neutral": True, "is_finished": True,
        })
        gh = int(rng.poisson(lam_ba_home_B))
        ga = int(rng.poisson(lam_ba_away_A))
        rows.append({
            "match_id": f"BA{i}",
            "date": date, "home_team": "B", "away_team": "A",
            "home_goals": gh, "away_goals": ga,
            "tournament": "WorldCup", "neutral": True, "is_finished": True,
        })
    return pd.DataFrame(rows)


def test_recovers_synthetic_strengths():
    dc = DixonColes()
    dc.fit(_synthetic_matches(n_per_pair=400))
    ts = dc.team_strengths().set_index("team")
    assert ts.loc["A", "attack"] > ts.loc["B", "attack"]
    assert ts.loc["A", "defense"] < ts.loc["B", "defense"]
    assert abs(ts.loc["A", "attack"] - 0.4) < 0.2
    assert abs(ts.loc["B", "attack"] - (-0.4)) < 0.2


def test_score_matrix_sums_to_one():
    dc = DixonColes()
    dc.fit(_synthetic_matches())
    sm = dc.score_matrix("A", "B", neutral=True)
    assert sm.shape == (9, 9)
    assert sm.sum() == pytest.approx(1.0, abs=1e-4)
    assert (sm >= 0).all()


def test_lambda_home_larger_when_home_stronger_attack():
    dc = DixonColes()
    dc.fit(_synthetic_matches())
    lam_h, lam_a = dc.match_lambdas("A", "B", neutral=True)
    assert lam_h > lam_a


def test_unknown_team_raises():
    dc = DixonColes()
    dc.fit(_synthetic_matches())
    with pytest.raises(UnknownTeamError):
        dc.match_lambdas("A", "Atlantis", neutral=True)


def test_constants_present():
    assert XI == pytest.approx(math.log(2) / 365, abs=1e-9)
    assert KAPPA["WorldCup"] == 1.0
    assert KAPPA["Friendly"] == 0.4
