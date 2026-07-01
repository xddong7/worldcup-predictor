from __future__ import annotations

import pandas as pd

MATCH_COLUMNS: list[str] = [
    "match_id",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "tournament",
    "neutral",
    "is_finished",
]

TOURNAMENT_CATEGORIES: list[str] = [
    "WorldCup",
    "WCQualifier",
    "Euro",
    "Friendly",
    "Other",
]

_MIN_DATE = pd.Timestamp("1994-01-01")


class UnknownTeamError(Exception):
    """Raised when a team name is missing or unmapped."""


def _map_tournament(raw: str) -> str:
    if not isinstance(raw, str):
        return "Other"
    low = raw.lower()
    if "world cup qualif" in low:
        return "WCQualifier"
    if "world cup" in low:
        return "WorldCup"
    if "euro" in low and "qualif" not in low:
        return "Euro"
    if low == "friendly":
        return "Friendly"
    return "Other"


def canonical_matches(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in ("home_team", "away_team"):
        empties = out[col].isna() | (out[col].astype(str).str.strip() == "")
        if empties.any():
            bad_rows = out.loc[empties, ["match_id"]].to_dict(orient="records")
            raise UnknownTeamError(
                f"Empty {col} in rows: {bad_rows}"
            )

    out["date"] = pd.to_datetime(out["date"], utc=False, errors="raise")
    out = out.loc[out["date"] >= _MIN_DATE].copy()

    out["home_goals"] = out["home_goals"].astype("Int32")
    out["away_goals"] = out["away_goals"].astype("Int32")

    out["tournament"] = (
        out["tournament"].map(_map_tournament).astype(
            pd.CategoricalDtype(categories=TOURNAMENT_CATEGORIES)
        )
    )
    out["neutral"] = out["neutral"].astype(bool)
    out["is_finished"] = out["is_finished"].astype(bool)

    return out[MATCH_COLUMNS].reset_index(drop=True)
