"""End-to-end smoke: synthetic data → merge → fit → predict → payload → write."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wcp.data.schema import canonical_matches
from wcp.pipeline.daily_refit import build_predictions_payload, write_predictions


def _synthetic(rng, n=120):
    rows = []
    start = pd.Timestamp("2024-01-01")
    teams = ["A", "B", "C", "D"]
    for i in range(n):
        h = teams[i % 4]
        a = teams[(i + 1) % 4]
        rows.append({
            "match_id": f"e{i}",
            "date": start + pd.Timedelta(days=i),
            "home_team": h, "away_team": a,
            "home_goals": int(rng.poisson(1.5)),
            "away_goals": int(rng.poisson(1.1)),
            "tournament": "WCQualifier",
            "neutral": False, "is_finished": True,
        })
    rows.append({
        "match_id": "final",
        "date": pd.Timestamp("2026-07-19"),
        "home_team": "A", "away_team": "B",
        "home_goals": None, "away_goals": None,
        "tournament": "FIFA World Cup",
        "neutral": True, "is_finished": False,
    })
    return pd.DataFrame(rows)


def test_end_to_end_synthetic(tmp_path):
    rng = np.random.default_rng(7)
    df = canonical_matches(_synthetic(rng))
    payload = build_predictions_payload(df)
    out = write_predictions(payload, tmp_path)

    reread = json.loads(out.read_text(encoding="utf-8"))
    assert reread["fixtures"], "expected at least one fixture prediction"
    fix = reread["fixtures"][0]
    assert fix["match_id"] == "final"
    o = fix["outcome"]
    assert abs(o["home_win"] + o["draw"] + o["away_win"] - 1.0) < 0.01
