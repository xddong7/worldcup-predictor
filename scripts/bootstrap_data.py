"""One-shot bootstrap: download Kaggle CSV, fetch WC fixtures, write matches.parquet."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from wcp.data.footballdata import fetch_wc_matches, parse_wc_matches
from wcp.data.kaggle_loader import download_kaggle, load_kaggle_csv
from wcp.data.merge import load_aliases, merge_sources

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ.get("FOOTBALL_DATA_TOKEN")
    if not token:
        raise SystemExit("FOOTBALL_DATA_TOKEN missing; copy .env.example to .env")

    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    print("[1/4] downloading Kaggle history...")
    csv_path = download_kaggle(RAW)
    kaggle_df = load_kaggle_csv(csv_path)

    print("[2/4] fetching 2026 WC fixtures...")
    raw_wc = fetch_wc_matches(token)
    (RAW / "wc2026.json").write_text(__import__("json").dumps(raw_wc, ensure_ascii=False))
    fd_df = parse_wc_matches(raw_wc)

    print("[3/4] merging + normalizing...")
    aliases = load_aliases(ROOT / "team_aliases.yml")
    matches = merge_sources(kaggle_df, fd_df, aliases)

    print("[4/4] writing parquet...")
    out = PROCESSED / "matches.parquet"
    matches.to_parquet(out, index=False)

    print(f"OK: {len(matches)} matches, "
          f"{matches['home_team'].nunique()} home teams, "
          f"latest={matches['date'].max().date()}, "
          f"file={out}")


if __name__ == "__main__":
    main()
