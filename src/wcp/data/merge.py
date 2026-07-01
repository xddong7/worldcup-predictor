from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from wcp.data.schema import canonical_matches


def load_aliases(path: Path) -> dict[str, str]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    flat: dict[str, str] = {}
    for canonical, variants in raw.items():
        for v in variants or []:
            flat[v] = canonical
    return flat


def normalize_teams(df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    for col in ("home_team", "away_team"):
        out[col] = out[col].map(lambda x: aliases.get(x, x))
    return out


def merge_sources(
    kaggle_df: pd.DataFrame,
    fd_df: pd.DataFrame,
    aliases: dict[str, str],
) -> pd.DataFrame:
    kn = normalize_teams(kaggle_df, aliases) if len(kaggle_df) else kaggle_df
    fn = normalize_teams(fd_df, aliases) if len(fd_df) else fd_df

    if len(fn):
        kn = kn[~kn["match_id"].isin(fn["match_id"])]

    combined = pd.concat([kn, fn], ignore_index=True)
    return canonical_matches(combined)
