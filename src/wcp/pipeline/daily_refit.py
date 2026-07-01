from __future__ import annotations

import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from wcp.data.footballdata import fetch_wc_matches, parse_wc_matches
from wcp.data.merge import load_aliases, merge_sources
from wcp.model.dixon_coles import DixonColes
from wcp.model.elo import Elo
from wcp.predict.outputs import (
    expected_goals,
    knockout_advance,
    most_likely_score,
    one_x_two,
    top_scores,
    upset_probability,
)


def _fixture_payload(row, dc: DixonColes, elo: Elo) -> dict:
    home = row["home_team"]
    away = row["away_team"]
    neutral = bool(row["neutral"])
    sm = dc.score_matrix(home, away, neutral)

    o = one_x_two(sm)
    xg = expected_goals(sm)
    upset = upset_probability(
        sm,
        elo_home=elo.rating(home),
        elo_away=elo.rating(away),
        home_team=home,
        away_team=away,
    )

    return {
        "match_id": row["match_id"],
        "date": pd.Timestamp(row["date"]).date().isoformat(),
        "home": home,
        "away": away,
        "neutral": neutral,
        "outcome": {
            "home_win": round(o["home_win"], 4),
            "draw": round(o["draw"], 4),
            "away_win": round(o["away_win"], 4),
        },
        "top_scores": [
            {"score": t["score"], "prob": round(t["prob"], 4)}
            for t in top_scores(sm, n=5)
        ],
        "expected_goals": {
            "home": round(xg["home"], 3),
            "away": round(xg["away"], 3),
        },
        "most_likely_score": most_likely_score(sm),
        "upset": (
            None if upset is None
            else {"underdog": upset["underdog"], "prob": round(upset["prob"], 4)}
        ),
        "knockout_advance": {
            "home": round(knockout_advance(sm)["home"], 4),
            "away": round(knockout_advance(sm)["away"], 4),
        },
    }


def build_predictions_payload(
    matches: pd.DataFrame,
    as_of: pd.Timestamp | None = None,
) -> dict:
    trained = matches.dropna(subset=["home_goals", "away_goals"])
    if as_of is None:
        as_of = pd.Timestamp.now("UTC").normalize().tz_localize(None)

    dc = DixonColes()
    dc.fit(trained, as_of=as_of)
    elo = Elo()
    elo.fit(trained)

    future = matches[~matches["is_finished"]].copy()
    fixtures = []
    for _, row in future.iterrows():
        try:
            fixtures.append(_fixture_payload(row, dc, elo))
        except Exception as e:
            fixtures.append({
                "match_id": row["match_id"],
                "date": pd.Timestamp(row["date"]).date().isoformat(),
                "home": row["home_team"],
                "away": row["away_team"],
                "error": str(e),
            })

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": "dixon_coles",
            "half_life_days": 365,
            "n_train_matches": int(len(trained)),
        },
        "fixtures": fixtures,
    }


def write_predictions(payload: dict, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date = payload["generated_at"][:10]
    out = out_dir / f"{date}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run(root: Path) -> Path:
    load_dotenv(Path(root) / ".env")
    parquet_path = Path(root) / "data" / "processed" / "matches.parquet"
    matches = pd.read_parquet(parquet_path)

    token = os.environ.get("FOOTBALL_DATA_TOKEN")
    if token:
        try:
            raw_wc = fetch_wc_matches(token)
            (Path(root) / "data" / "raw" / "wc2026.json").write_text(
                json.dumps(raw_wc, ensure_ascii=False), encoding="utf-8"
            )
            fd_df = parse_wc_matches(raw_wc)
            kaggle_only = matches[matches["match_id"].str.startswith("k_")].copy()
            aliases = load_aliases(Path(root) / "team_aliases.yml")
            matches = merge_sources(kaggle_only, fd_df, aliases)
            matches.to_parquet(parquet_path, index=False)
        except Exception as e:
            warnings.warn(f"football-data refresh failed, using cached parquet: {e}")
    else:
        warnings.warn("FOOTBALL_DATA_TOKEN not set; skipping football-data refresh")

    payload = build_predictions_payload(matches)
    return write_predictions(payload, Path(root) / "predictions")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    print(run(root))
