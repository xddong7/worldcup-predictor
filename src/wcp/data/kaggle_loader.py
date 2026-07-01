from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

_KAGGLE_DATASET = "martj42/international-football-results-from-1872-to-2017"


def _make_id(row: pd.Series) -> str:
    key = f"{row['date']}|{row['home_team']}|{row['away_team']}"
    return "k_" + hashlib.md5(key.encode("utf-8")).hexdigest()[:12]


def load_kaggle_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"home_score": "home_goals", "away_score": "away_goals"})
    df["neutral"] = df["neutral"].astype(str).str.lower().map(
        {"true": True, "false": False}
    ).fillna(False).astype(bool)
    df["is_finished"] = True
    df["match_id"] = df.apply(_make_id, axis=1)
    return df


def download_kaggle(cache_dir: Path) -> Path:
    import kagglehub

    cache_dir.mkdir(parents=True, exist_ok=True)
    ds_dir = Path(kagglehub.dataset_download(_KAGGLE_DATASET))
    csvs = list(ds_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV in Kaggle dataset dir {ds_dir}")
    target = cache_dir / "kaggle_matches.csv"
    target.write_bytes(csvs[0].read_bytes())
    return target
