from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd


def fetch_wc_matches(
    token: str,
    base_url: str = "https://api.football-data.org",
    timeout: float = 15.0,
) -> dict[str, Any]:
    url = f"{base_url}/v4/competitions/WC/matches"
    headers = {"X-Auth-Token": token}
    resp = httpx.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def load_cached_wc_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_wc_matches(raw: dict[str, Any]) -> pd.DataFrame:
    records = []
    for m in raw.get("matches", []):
        finished = m.get("status") == "FINISHED"
        full = (m.get("score") or {}).get("fullTime") or {}
        records.append({
            "match_id": f"fd_{m['id']}",
            "date": m["utcDate"][:10],
            "home_team": (m.get("homeTeam") or {}).get("name") or "TBD",
            "away_team": (m.get("awayTeam") or {}).get("name") or "TBD",
            "home_goals": full.get("home"),
            "away_goals": full.get("away"),
            "tournament": "FIFA World Cup",
            "neutral": True,
            "is_finished": finished,
        })
    return pd.DataFrame.from_records(records)
