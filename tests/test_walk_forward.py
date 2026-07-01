import numpy as np
import pandas as pd
import pytest

from wcp.backtest.walk_forward import (
    actual_1x2,
    summarize,
    walk_forward,
)


def _tiny_history():
    """Enough training data for 2 teams to run walk-forward on 2 matches."""
    rng = np.random.default_rng(0)
    rows = []
    date = pd.Timestamp("2020-01-01")
    for i in range(50):
        rows.append({
            "match_id": f"h{i}",
            "date": date + pd.Timedelta(days=i),
            "home_team": "A", "away_team": "B",
            "home_goals": int(rng.poisson(1.8)),
            "away_goals": int(rng.poisson(0.9)),
            "tournament": "Friendly",
            "neutral": True, "is_finished": True,
        })
    rows.append({
        "match_id": "test1",
        "date": pd.Timestamp("2022-11-20"),
        "home_team": "A", "away_team": "B",
        "home_goals": 2, "away_goals": 1,
        "tournament": "WorldCup",
        "neutral": True, "is_finished": True,
    })
    rows.append({
        "match_id": "test2",
        "date": pd.Timestamp("2022-11-21"),
        "home_team": "A", "away_team": "B",
        "home_goals": 0, "away_goals": 0,
        "tournament": "WorldCup",
        "neutral": True, "is_finished": True,
    })
    return pd.DataFrame(rows)


def test_actual_1x2():
    assert actual_1x2(2, 1) == "H"
    assert actual_1x2(1, 1) == "D"
    assert actual_1x2(0, 3) == "A"


def test_walk_forward_uniform_baseline_shape():
    df = _tiny_history()
    preds = walk_forward(
        df,
        start_date=pd.Timestamp("2022-11-20"),
        end_date=pd.Timestamp("2022-11-21"),
        model_kind="uniform",
    )
    assert len(preds) == 2
    for p in preds:
        assert sum(p["pred"]) == pytest.approx(1.0, abs=1e-9)
        assert p["actual"] in ("H", "D", "A")
        assert p["pred"] == pytest.approx((1 / 3, 1 / 3, 1 / 3), abs=1e-9)


def test_walk_forward_dc_produces_predictions():
    df = _tiny_history()
    preds = walk_forward(
        df,
        start_date=pd.Timestamp("2022-11-20"),
        end_date=pd.Timestamp("2022-11-21"),
        model_kind="dc",
    )
    assert len(preds) == 2
    for p in preds:
        assert sum(p["pred"]) == pytest.approx(1.0, abs=1e-3)
        assert "most_likely_score" in p


def test_walk_forward_elo_baseline():
    df = _tiny_history()
    preds = walk_forward(
        df,
        start_date=pd.Timestamp("2022-11-20"),
        end_date=pd.Timestamp("2022-11-21"),
        model_kind="elo",
    )
    assert len(preds) == 2
    for p in preds:
        assert sum(p["pred"]) == pytest.approx(1.0, abs=1e-9)


def test_summarize_keys():
    df = _tiny_history()
    preds = walk_forward(
        df,
        start_date=pd.Timestamp("2022-11-20"),
        end_date=pd.Timestamp("2022-11-21"),
        model_kind="uniform",
    )
    s = summarize(preds)
    assert set(s.keys()) >= {"n", "log_loss", "rps", "brier", "top_score_hit_rate"}
    assert s["n"] == 2
