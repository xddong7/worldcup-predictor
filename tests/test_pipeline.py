import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wcp.pipeline.daily_refit import (
    build_predictions_payload,
    write_predictions,
)


def _training_matches(rng, n=80):
    rows = []
    date = pd.Timestamp("2024-01-01")
    for i in range(n):
        rows.append({
            "match_id": f"tr{i}",
            "date": date + pd.Timedelta(days=i),
            "home_team": "A", "away_team": "B",
            "home_goals": int(rng.poisson(1.6)),
            "away_goals": int(rng.poisson(1.1)),
            "tournament": "WCQualifier",
            "neutral": True, "is_finished": True,
        })
    return rows


def _future_matches():
    return [{
        "match_id": "wc-final",
        "date": pd.Timestamp("2026-07-19"),
        "home_team": "A", "away_team": "B",
        "home_goals": None, "away_goals": None,
        "tournament": "WorldCup",
        "neutral": True, "is_finished": False,
    }]


def test_payload_schema_and_probs():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(_training_matches(rng) + _future_matches())
    df["home_goals"] = df["home_goals"].astype("Int32")
    df["away_goals"] = df["away_goals"].astype("Int32")
    df["tournament"] = df["tournament"].astype("category")
    payload = build_predictions_payload(df)

    assert "generated_at" in payload
    assert payload["model"]["name"] == "dixon_coles"
    assert len(payload["fixtures"]) == 1
    fix = payload["fixtures"][0]

    for key in ["match_id", "date", "home", "away", "neutral", "outcome",
                "top_scores", "expected_goals", "most_likely_score",
                "knockout_advance"]:
        assert key in fix

    o = fix["outcome"]
    assert o["home_win"] + o["draw"] + o["away_win"] == pytest.approx(1.0, abs=1e-3)

    probs = [t["prob"] for t in fix["top_scores"]]
    assert sum(probs) == pytest.approx(1.0, abs=1e-3)
    assert fix["top_scores"][-1]["score"] == "other"

    adv = fix["knockout_advance"]
    assert adv["home"] + adv["away"] == pytest.approx(1.0, abs=1e-9)


def test_write_predictions_creates_file(tmp_path):
    payload = {
        "generated_at": "2026-07-01T00:00:00+00:00",
        "model": {"name": "dixon_coles", "half_life_days": 365, "n_train_matches": 100},
        "fixtures": [],
    }
    out = write_predictions(payload, tmp_path)
    assert out.exists()
    reread = json.loads(out.read_text(encoding="utf-8"))
    assert reread["model"]["name"] == "dixon_coles"


def test_no_future_fixtures_yields_empty_list():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(_training_matches(rng))
    df["home_goals"] = df["home_goals"].astype("Int32")
    df["away_goals"] = df["away_goals"].astype("Int32")
    df["tournament"] = df["tournament"].astype("category")
    payload = build_predictions_payload(df)
    assert payload["fixtures"] == []
