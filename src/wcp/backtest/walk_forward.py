from __future__ import annotations

import pandas as pd

from wcp.backtest.metrics import brier_1x2, log_loss, rps
from wcp.model.dixon_coles import DixonColes
from wcp.model.elo import Elo
from wcp.predict.outputs import most_likely_score, one_x_two


def actual_1x2(hg: int, ag: int) -> str:
    if hg > ag:
        return "H"
    if hg < ag:
        return "A"
    return "D"


def _predict_dc(dc: DixonColes, row) -> tuple[tuple[float, float, float], str]:
    sm = dc.score_matrix(row["home_team"], row["away_team"], bool(row["neutral"]))
    p = one_x_two(sm)
    return (p["home_win"], p["draw"], p["away_win"]), most_likely_score(sm)


def _predict_elo(elo: Elo, row) -> tuple[float, float, float]:
    return elo.one_x_two(row["home_team"], row["away_team"], bool(row["neutral"]))


def walk_forward(
    matches: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    model_kind: str = "dc",
) -> list[dict]:
    if model_kind not in {"dc", "elo", "uniform"}:
        raise ValueError(f"unknown model_kind: {model_kind}")

    df = matches.sort_values("date").reset_index(drop=True)
    known = df[df["date"] < start_date].copy()
    tourney = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
    day_groups = tourney.groupby(tourney["date"].dt.date, sort=True)

    predictions: list[dict] = []
    for _day, day_df in day_groups:
        if model_kind == "dc":
            model = DixonColes()
            model.fit(known, as_of=pd.Timestamp(_day))
        elif model_kind == "elo":
            model = Elo()
            model.fit(known)

        for _, row in day_df.iterrows():
            if pd.isna(row["home_goals"]) or pd.isna(row["away_goals"]):
                continue
            actual = actual_1x2(int(row["home_goals"]), int(row["away_goals"]))
            actual_score = f"{int(row['home_goals'])}-{int(row['away_goals'])}"

            if model_kind == "uniform":
                pred = (1 / 3, 1 / 3, 1 / 3)
                mls = None
            elif model_kind == "dc":
                pred, mls = _predict_dc(model, row)
            else:
                pred = _predict_elo(model, row)
                mls = None

            predictions.append({
                "match_id": row["match_id"],
                "date": row["date"],
                "home": row["home_team"],
                "away": row["away_team"],
                "pred": pred,
                "actual": actual,
                "most_likely_score": mls,
                "actual_score": actual_score,
            })

        known = pd.concat([known, day_df], ignore_index=True)

    return predictions


def summarize(predictions: list[dict]) -> dict:
    if not predictions:
        return {"n": 0, "log_loss": None, "rps": None,
                "brier": None, "top_score_hit_rate": None}

    p_true = []
    for p in predictions:
        idx = {"H": 0, "D": 1, "A": 2}[p["actual"]]
        p_true.append(p["pred"][idx])

    preds_1x2 = [p["pred"] for p in predictions]
    outcomes = [p["actual"] for p in predictions]

    hits = [
        p["most_likely_score"] == p["actual_score"]
        for p in predictions
        if p["most_likely_score"] is not None
    ]
    hit_rate = (sum(hits) / len(hits)) if hits else None

    return {
        "n": len(predictions),
        "log_loss": log_loss(p_true),
        "rps": rps(preds_1x2, outcomes),
        "brier": brier_1x2(preds_1x2, outcomes),
        "top_score_hit_rate": hit_rate,
    }
