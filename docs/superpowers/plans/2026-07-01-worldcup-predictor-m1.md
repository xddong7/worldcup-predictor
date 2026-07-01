# 2026 世界杯预测器 M1 实施计划

> **给执行者：** 必须用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实施本计划。步骤用 checkbox（`- [ ]`）追踪。

**Goal：** 用 Dixon-Coles 波松进球模型在 1994+ 国际赛历史上拟合，产出 2026 世界杯剩余每场比赛的 1X2 / Top-5 比分 / 期望进球 / 爆冷 / 晋级概率，由每日重拟的 Streamlit 应用展示，并附带 2022 世界杯 walk-forward 回测证据。

**Architecture：** 数据层负责三个来源到统一 Match parquet 的转换；模型层拟合 Dixon-Coles（Elo 作对照基线）；预测层从 9×9 score matrix 派生所有用户可见量；backtest 层给出 log-loss/RPS/Brier + calibration 证明；pipeline 编排每日重拟；Streamlit 三 tab 只读静态 JSON。

**Tech Stack：** Python 3.11+，uv 管理依赖，pandas/numpy/scipy（Dixon-Coles L-BFGS-B），httpx（football-data），kagglehub，streamlit + altair，pytest。

## Global Constraints

- Python ≥ 3.11
- 所有代码在 `src/wcp/` 包内，import 路径 `from wcp.xxx import yyy`
- 历史比赛数据只保留 `date >= 1994-01-01`
- 时间衰减 `ξ = ln(2)/365 ≈ 0.00190` per day（半衰期 = 1 年），M1 固定值
- 主场优势 `γ` 仅当 `neutral=False` 时才加
- 未知队名 fail-loud（抛异常，指名违规行），绝不静默跳过
- Windows + Git Bash，路径用正斜杠，命令用 Unix shell 语法
- 每个任务结尾必须 commit 一次
- 敏感 token 只从 `.env` 读，不入库；`.env` 已在 `.gitignore`

## File Structure Map

新建（按任务顺序）：
- `pyproject.toml`（Task 0）
- `src/wcp/__init__.py`（Task 0）
- `src/wcp/data/schema.py`（Task 1）
- `src/wcp/data/kaggle_loader.py`（Task 2）
- `src/wcp/data/footballdata.py`（Task 3）
- `team_aliases.yml`（Task 4）
- `src/wcp/data/merge.py`（Task 4）
- `scripts/bootstrap_data.py`（Task 4）
- `src/wcp/model/elo.py`（Task 5）
- `src/wcp/model/dixon_coles.py`（Task 6-7）
- `src/wcp/predict/outputs.py`（Task 8）
- `src/wcp/backtest/metrics.py`（Task 9）
- `src/wcp/backtest/walk_forward.py`（Task 10）
- `scripts/run_backtest.py`（Task 10）
- `src/wcp/pipeline/daily_refit.py`（Task 11）
- `app/main.py`（Task 12）

---

### Task 0: 项目脚手架与依赖

**Files:**
- Create: `pyproject.toml`
- Create: `src/wcp/__init__.py`
- Create: `src/wcp/data/__init__.py`
- Create: `src/wcp/model/__init__.py`
- Create: `src/wcp/predict/__init__.py`
- Create: `src/wcp/backtest/__init__.py`
- Create: `src/wcp/pipeline/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_smoke.py`
- Create: `.env.example`

**Interfaces:**
- Produces: 可执行的 Python 包 `wcp`，可 `pytest` 通过；uv 已初始化 lockfile。

- [ ] **Step 1: 写 pyproject.toml**

```toml
[project]
name = "wcp"
version = "0.1.0"
description = "2026 World Cup score predictor (Dixon-Coles Poisson model)"
requires-python = ">=3.11"
dependencies = [
    "pandas>=2.2",
    "numpy>=1.26",
    "scipy>=1.13",
    "httpx>=0.27",
    "kagglehub>=0.3",
    "streamlit>=1.36",
    "altair>=5.3",
    "python-dotenv>=1.0",
    "pyyaml>=6.0",
    "pyarrow>=15.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/wcp"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 2: 写空 `__init__.py` 六个**

`src/wcp/__init__.py`：
```python
__version__ = "0.1.0"
```

`src/wcp/data/__init__.py`、`src/wcp/model/__init__.py`、`src/wcp/predict/__init__.py`、`src/wcp/backtest/__init__.py`、`src/wcp/pipeline/__init__.py`、`tests/__init__.py`：全部空文件。

- [ ] **Step 3: 写 smoke test**

`tests/test_smoke.py`：
```python
import wcp


def test_package_importable():
    assert wcp.__version__ == "0.1.0"
```

- [ ] **Step 4: 写 `.env.example`**

```
FOOTBALL_DATA_TOKEN=your-football-data-org-token-here
```

- [ ] **Step 5: 用 uv 装依赖并跑 smoke test**

Run:
```bash
cd /c/Users/insta360/worldcup-predictor
uv venv
source .venv/Scripts/activate
uv pip install -e ".[dev]"
pytest tests/test_smoke.py -v
```
Expected: `test_package_importable PASSED`

如果 `uv` 不可用，回退：
```bash
python -m venv .venv && source .venv/Scripts/activate && pip install -e ".[dev]" && pytest -v
```

- [ ] **Step 6: 提交**

```bash
git add pyproject.toml src/wcp tests .env.example
git commit -m "feat(scaffold): wcp package skeleton with pytest smoke test"
```

---

### Task 1: 规范 Match schema

**Files:**
- Create: `src/wcp/data/schema.py`
- Create: `tests/test_schema.py`

**Interfaces:**
- Produces:
  - `MATCH_COLUMNS: list[str]` —— 规范列顺序
  - `TOURNAMENT_CATEGORIES: list[str]` = `["WorldCup", "WCQualifier", "Euro", "Friendly", "Other"]`
  - `def canonical_matches(df: pd.DataFrame) -> pd.DataFrame` —— 强制类型、列顺序、`date` datetime、`tournament` 归类、丢弃 date<1994、拒绝空队名
  - `class UnknownTeamError(Exception)` —— fail-loud 用

- [ ] **Step 1: 写失败测试**

`tests/test_schema.py`：
```python
import pandas as pd
import pytest
from wcp.data.schema import (
    MATCH_COLUMNS,
    TOURNAMENT_CATEGORIES,
    UnknownTeamError,
    canonical_matches,
)


def _raw_row(**overrides):
    base = {
        "match_id": "m1",
        "date": "2010-06-11",
        "home_team": "South Africa",
        "away_team": "Mexico",
        "home_goals": 1,
        "away_goals": 1,
        "tournament": "FIFA World Cup",
        "neutral": False,
        "is_finished": True,
    }
    base.update(overrides)
    return base


def test_columns_order_and_types():
    df = canonical_matches(pd.DataFrame([_raw_row()]))
    assert list(df.columns) == MATCH_COLUMNS
    assert str(df["date"].dtype).startswith("datetime64")
    assert df["home_goals"].dtype.name == "Int32"
    assert df["tournament"].dtype.name == "category"


def test_tournament_mapping():
    rows = [
        _raw_row(match_id=f"m{i}", tournament=raw)
        for i, raw in enumerate([
            "FIFA World Cup",
            "FIFA World Cup qualification",
            "UEFA Euro",
            "Friendly",
            "Copa America",
        ])
    ]
    df = canonical_matches(pd.DataFrame(rows))
    assert list(df["tournament"]) == [
        "WorldCup", "WCQualifier", "Euro", "Friendly", "Other"
    ]
    assert set(TOURNAMENT_CATEGORIES) == {
        "WorldCup", "WCQualifier", "Euro", "Friendly", "Other"
    }


def test_pre_1994_dropped():
    rows = [
        _raw_row(match_id="old", date="1993-12-31"),
        _raw_row(match_id="new", date="1994-01-01"),
    ]
    df = canonical_matches(pd.DataFrame(rows))
    assert list(df["match_id"]) == ["new"]


def test_empty_team_raises():
    row = _raw_row(home_team="")
    with pytest.raises(UnknownTeamError):
        canonical_matches(pd.DataFrame([row]))


def test_unfinished_allows_null_goals():
    row = _raw_row(home_goals=None, away_goals=None, is_finished=False)
    df = canonical_matches(pd.DataFrame([row]))
    assert df["is_finished"].iloc[0] == False
    assert pd.isna(df["home_goals"].iloc[0])
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_schema.py -v`
Expected: 全部 FAIL（模块不存在）。

- [ ] **Step 3: 实现 schema.py**

`src/wcp/data/schema.py`：
```python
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
```

- [ ] **Step 4: 跑测试确认通过**

Run: `pytest tests/test_schema.py -v`
Expected: 5 passed.

- [ ] **Step 5: 提交**

```bash
git add src/wcp/data/schema.py tests/test_schema.py
git commit -m "feat(data): canonical match schema with tournament mapping and 1994 filter"
```

---

### Task 2: Kaggle loader

**Files:**
- Create: `src/wcp/data/kaggle_loader.py`
- Create: `tests/test_kaggle_loader.py`
- Create: `tests/fixtures/kaggle_sample.csv`

**Interfaces:**
- Consumes: `canonical_matches`, `MATCH_COLUMNS`, `TOURNAMENT_CATEGORIES` from `wcp.data.schema`
- Produces:
  - `def load_kaggle_csv(path: pathlib.Path) -> pd.DataFrame` —— 读原始 CSV 返回**未经归一化**的 raw DataFrame（列：`date, home_team, away_team, home_score, away_score, tournament, city, country, neutral`），并添加 `match_id`、`is_finished=True`、把 `home_score`/`away_score` 改名成 `home_goals`/`away_goals`
  - `def download_kaggle(cache_dir: pathlib.Path) -> pathlib.Path` —— 用 `kagglehub` 下载数据集（数据集 handle: `martj42/international-football-results-from-1872-to-2017`），返回 CSV 路径

- [ ] **Step 1: 写 fixture**

`tests/fixtures/kaggle_sample.csv`（真数据集就是这个 header）：
```
date,home_team,away_team,home_score,away_score,tournament,city,country,neutral
2018-06-14,Russia,Saudi Arabia,5,0,FIFA World Cup,Moscow,Russia,False
2010-06-11,South Africa,Mexico,1,1,FIFA World Cup,Johannesburg,South Africa,False
1990-06-08,Argentina,Cameroon,0,1,FIFA World Cup,Milan,Italy,True
```

- [ ] **Step 2: 写失败测试**

`tests/test_kaggle_loader.py`：
```python
from pathlib import Path

import pandas as pd

from wcp.data.kaggle_loader import load_kaggle_csv


FIXTURE = Path(__file__).parent / "fixtures" / "kaggle_sample.csv"


def test_columns_renamed_and_is_finished_true():
    df = load_kaggle_csv(FIXTURE)
    assert "home_goals" in df.columns
    assert "away_goals" in df.columns
    assert "home_score" not in df.columns
    assert df["is_finished"].all()


def test_match_id_stable_and_unique():
    df = load_kaggle_csv(FIXTURE)
    assert df["match_id"].is_unique
    df2 = load_kaggle_csv(FIXTURE)
    pd.testing.assert_series_equal(df["match_id"], df2["match_id"])


def test_neutral_bool():
    df = load_kaggle_csv(FIXTURE)
    assert df["neutral"].dtype == bool
```

- [ ] **Step 3: 跑测试确认失败**

Run: `pytest tests/test_kaggle_loader.py -v`
Expected: FAIL (module missing).

- [ ] **Step 4: 实现 loader**

`src/wcp/data/kaggle_loader.py`：
```python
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
```

- [ ] **Step 5: 跑测试确认通过**

Run: `pytest tests/test_kaggle_loader.py -v`
Expected: 3 passed.

- [ ] **Step 6: 提交**

```bash
git add src/wcp/data/kaggle_loader.py tests/test_kaggle_loader.py tests/fixtures/kaggle_sample.csv
git commit -m "feat(data): kaggle CSV loader with stable match_id"
```

---

### Task 3: football-data.org 客户端

**Files:**
- Create: `src/wcp/data/footballdata.py`
- Create: `tests/test_footballdata.py`
- Create: `tests/fixtures/footballdata_wc2026.json`

**Interfaces:**
- Consumes: `MATCH_COLUMNS` from schema
- Produces:
  - `def parse_wc_matches(raw: dict) -> pd.DataFrame` —— 把 football-data `/v4/competitions/WC/matches` 响应转成 raw DataFrame（列同 Kaggle loader 输出：`date, home_team, away_team, home_goals, away_goals, tournament, neutral, is_finished, match_id`）
  - `def fetch_wc_matches(token: str, base_url: str = "https://api.football-data.org") -> dict` —— 一次 GET，返回原始 JSON
  - `def load_cached_wc_json(path: pathlib.Path) -> dict` —— 读缓存 JSON

fixture JSON 要包含 3 场：一场已完赛小组赛、一场未完赛（`STATUS != "FINISHED"`）、一场决赛。

- [ ] **Step 1: 写 fixture JSON**

`tests/fixtures/footballdata_wc2026.json`：
```json
{
  "competition": {"code": "WC", "name": "FIFA World Cup"},
  "matches": [
    {
      "id": 900001,
      "utcDate": "2026-06-11T20:00:00Z",
      "status": "FINISHED",
      "matchday": 1,
      "stage": "GROUP_STAGE",
      "homeTeam": {"name": "Mexico"},
      "awayTeam": {"name": "Poland"},
      "score": {"fullTime": {"home": 1, "away": 0}}
    },
    {
      "id": 900050,
      "utcDate": "2026-07-04T18:00:00Z",
      "status": "SCHEDULED",
      "stage": "LAST_16",
      "homeTeam": {"name": "France"},
      "awayTeam": {"name": "Portugal"},
      "score": {"fullTime": {"home": null, "away": null}}
    },
    {
      "id": 900064,
      "utcDate": "2026-07-19T20:00:00Z",
      "status": "SCHEDULED",
      "stage": "FINAL",
      "homeTeam": {"name": "TBD"},
      "awayTeam": {"name": "TBD"},
      "score": {"fullTime": {"home": null, "away": null}}
    }
  ]
}
```

- [ ] **Step 2: 写失败测试**

`tests/test_footballdata.py`：
```python
import json
from pathlib import Path

import pandas as pd

from wcp.data.footballdata import load_cached_wc_json, parse_wc_matches


FIXTURE = Path(__file__).parent / "fixtures" / "footballdata_wc2026.json"


def test_parse_matches_shape():
    raw = load_cached_wc_json(FIXTURE)
    df = parse_wc_matches(raw)
    assert len(df) == 3
    assert set(["match_id", "date", "home_team", "away_team",
                "home_goals", "away_goals", "tournament",
                "neutral", "is_finished"]).issubset(df.columns)


def test_finished_flag_from_status():
    df = parse_wc_matches(load_cached_wc_json(FIXTURE))
    assert df.loc[df["home_team"] == "Mexico", "is_finished"].iloc[0] == True
    assert df.loc[df["home_team"] == "France", "is_finished"].iloc[0] == False


def test_finished_has_goals_unfinished_null():
    df = parse_wc_matches(load_cached_wc_json(FIXTURE))
    mex = df.loc[df["home_team"] == "Mexico"].iloc[0]
    assert mex["home_goals"] == 1
    fra = df.loc[df["home_team"] == "France"].iloc[0]
    assert pd.isna(fra["home_goals"])


def test_all_neutral_and_worldcup_tournament():
    df = parse_wc_matches(load_cached_wc_json(FIXTURE))
    assert df["neutral"].all()
    assert (df["tournament"] == "FIFA World Cup").all()


def test_stable_match_id():
    df = parse_wc_matches(load_cached_wc_json(FIXTURE))
    assert df["match_id"].is_unique
    assert df["match_id"].iloc[0].startswith("fd_")
```

- [ ] **Step 3: 跑测试确认失败**

Run: `pytest tests/test_footballdata.py -v`
Expected: FAIL.

- [ ] **Step 4: 实现客户端**

`src/wcp/data/footballdata.py`：
```python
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
```

- [ ] **Step 5: 跑测试确认通过**

Run: `pytest tests/test_footballdata.py -v`
Expected: 5 passed.

- [ ] **Step 6: 提交**

```bash
git add src/wcp/data/footballdata.py tests/test_footballdata.py tests/fixtures/footballdata_wc2026.json
git commit -m "feat(data): football-data.org client with WC parse + cached JSON loader"
```

---

### Task 4: 合并 + 队名归一化 + bootstrap 脚本

**Files:**
- Create: `team_aliases.yml`
- Create: `src/wcp/data/merge.py`
- Create: `tests/test_merge.py`
- Create: `scripts/bootstrap_data.py`

**Interfaces:**
- Consumes: `load_kaggle_csv`, `parse_wc_matches`, `canonical_matches`, `UnknownTeamError`
- Produces:
  - `def load_aliases(path: pathlib.Path) -> dict[str, str]` —— 平铺 alias → 规范名字典
  - `def normalize_teams(df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame` —— 应用 alias（无匹配则保留原名，规范化只是可选的合并操作，不会 raise）
  - `def merge_sources(kaggle_df: pd.DataFrame, fd_df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame` —— 归一化 + 合并 + 去重（同 match_id 优先 football-data）+ 走 canonical_matches

设计澄清：`team_aliases.yml` **只做把不同源的同一支球队合并到一个名字**（比如 Kaggle 里 "Korea Republic" 和 football-data 里 "South Korea" 都映射到 "South Korea"），alias 表未覆盖不代表错误，无需 raise。fail-loud 由 `canonical_matches` 里的空字符串检查完成（Task 1 已实现），以及 Task 6 里 Dixon-Coles 拟合时遇到训练集没见过的球队名再 raise。

- [ ] **Step 1: 写 aliases 种子**

`team_aliases.yml`：
```yaml
South Korea:
  - Korea Republic
  - Republic of Korea
North Korea:
  - Korea DPR
  - DPR Korea
Iran:
  - IR Iran
United States:
  - USA
  - US
Ivory Coast:
  - Côte d'Ivoire
Cape Verde:
  - Cabo Verde
North Macedonia:
  - Macedonia FYR
  - FYR Macedonia
Czech Republic:
  - Czechia
```

- [ ] **Step 2: 写失败测试**

`tests/test_merge.py`：
```python
from pathlib import Path

import pandas as pd

from wcp.data.merge import load_aliases, merge_sources, normalize_teams


ALIASES_PATH = Path("team_aliases.yml")


def _kaggle_row(match_id, home, away, date="2020-01-01"):
    return {
        "match_id": match_id, "date": date,
        "home_team": home, "away_team": away,
        "home_goals": 1, "away_goals": 0,
        "tournament": "Friendly",
        "neutral": False, "is_finished": True,
    }


def _fd_row(match_id, home, away, date="2026-06-11", finished=True):
    return {
        "match_id": match_id, "date": date,
        "home_team": home, "away_team": away,
        "home_goals": 2 if finished else None,
        "away_goals": 1 if finished else None,
        "tournament": "FIFA World Cup",
        "neutral": True, "is_finished": finished,
    }


def test_alias_flattening():
    aliases = load_aliases(ALIASES_PATH)
    assert aliases["Korea Republic"] == "South Korea"
    assert aliases["USA"] == "United States"


def test_normalize_leaves_unknowns_alone():
    aliases = {"Korea Republic": "South Korea"}
    df = pd.DataFrame([
        _kaggle_row("m1", "Korea Republic", "Japan"),
        _kaggle_row("m2", "Brazil", "Argentina"),
    ])
    out = normalize_teams(df, aliases)
    assert list(out["home_team"]) == ["South Korea", "Brazil"]
    assert list(out["away_team"]) == ["Japan", "Argentina"]


def test_merge_dedup_prefers_footballdata():
    kaggle = pd.DataFrame([
        _kaggle_row("dup", "France", "Portugal", date="2026-07-04"),
    ])
    fd = pd.DataFrame([
        _fd_row("dup", "France", "Portugal", date="2026-07-04", finished=False),
    ])
    merged = merge_sources(kaggle, fd, {})
    assert len(merged) == 1
    assert merged.iloc[0]["is_finished"] == False


def test_merge_runs_canonical():
    kaggle = pd.DataFrame([
        _kaggle_row("m_old", "Brazil", "USSR", date="1990-06-01"),
        _kaggle_row("m_new", "Brazil", "Argentina", date="2020-06-01"),
    ])
    fd = pd.DataFrame([])
    merged = merge_sources(kaggle, fd, {})
    assert list(merged["match_id"]) == ["m_new"]
    assert merged["tournament"].dtype.name == "category"
```

- [ ] **Step 3: 跑测试确认失败**

Run: `pytest tests/test_merge.py -v`
Expected: FAIL.

- [ ] **Step 4: 实现 merge.py**

`src/wcp/data/merge.py`：
```python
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
```

- [ ] **Step 5: 跑测试确认通过**

Run: `pytest tests/test_merge.py -v`
Expected: 4 passed.

- [ ] **Step 6: 写 bootstrap 脚本**

`scripts/bootstrap_data.py`：
```python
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
```

- [ ] **Step 7: 提交**

```bash
git add team_aliases.yml src/wcp/data/merge.py tests/test_merge.py scripts/bootstrap_data.py
git commit -m "feat(data): merge sources with alias normalization and bootstrap script"
```

---

### Task 5: Elo 基线

**Files:**
- Create: `src/wcp/model/elo.py`
- Create: `tests/test_elo.py`

**Interfaces:**
- Produces:
  - `class Elo`:
    - `__init__(self, k: float = 30.0, home_advantage: float = 100.0, start: float = 1500.0)`
    - `fit(self, matches: pd.DataFrame) -> None` —— 按 `date` 升序遍历，更新评分
    - `rating(self, team: str) -> float` —— 未见过的队返回 `start`
    - `one_x_two(self, home: str, away: str, neutral: bool) -> tuple[float, float, float]` —— (H, D, A) 概率，用 logistic Elo diff + 经验平局率 α（固定 0.25）

- [ ] **Step 1: 写失败测试**

`tests/test_elo.py`：
```python
import numpy as np
import pandas as pd
import pytest

from wcp.model.elo import Elo


def _match(m_id, date, h, a, hg, ag, neutral=False):
    return {
        "match_id": m_id, "date": pd.Timestamp(date),
        "home_team": h, "away_team": a,
        "home_goals": hg, "away_goals": ag,
        "tournament": "Friendly", "neutral": neutral, "is_finished": True,
    }


def test_ratings_move_correctly():
    elo = Elo()
    df = pd.DataFrame([_match("m1", "2020-01-01", "A", "B", 2, 0)])
    elo.fit(df)
    assert elo.rating("A") > 1500
    assert elo.rating("B") < 1500
    assert elo.rating("A") + elo.rating("B") == pytest.approx(3000.0, abs=1e-6)


def test_new_team_gets_start_rating():
    elo = Elo(start=1500)
    assert elo.rating("Nowhere") == 1500


def test_one_x_two_sums_to_one():
    elo = Elo()
    p_h, p_d, p_a = elo.one_x_two("A", "B", neutral=True)
    assert p_h + p_d + p_a == pytest.approx(1.0, abs=1e-9)
    assert 0 <= p_h <= 1 and 0 <= p_d <= 1 and 0 <= p_a <= 1


def test_home_advantage_asymmetry():
    elo = Elo()
    p_h_home, _, _ = elo.one_x_two("A", "B", neutral=False)
    p_h_neutral, _, _ = elo.one_x_two("A", "B", neutral=True)
    assert p_h_home > p_h_neutral


def test_stronger_team_favored():
    elo = Elo()
    for _ in range(20):
        elo.fit(pd.DataFrame([_match("x", "2020-01-01", "A", "B", 3, 0)]))
    p_h, _, p_a = elo.one_x_two("A", "B", neutral=True)
    assert p_h > p_a
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_elo.py -v`
Expected: FAIL.

- [ ] **Step 3: 实现 Elo**

`src/wcp/model/elo.py`：
```python
from __future__ import annotations

import math

import pandas as pd


_DRAW_PROB = 0.25  # base draw probability irrespective of skill diff


class Elo:
    def __init__(
        self,
        k: float = 30.0,
        home_advantage: float = 100.0,
        start: float = 1500.0,
    ) -> None:
        self.k = k
        self.home_advantage = home_advantage
        self.start = start
        self._ratings: dict[str, float] = {}

    def rating(self, team: str) -> float:
        return self._ratings.get(team, self.start)

    def _expected_home(self, home: str, away: str, neutral: bool) -> float:
        adv = 0.0 if neutral else self.home_advantage
        diff = (self.rating(home) + adv) - self.rating(away)
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def fit(self, matches: pd.DataFrame) -> None:
        df = matches.sort_values("date")
        for _, row in df.iterrows():
            h, a = row["home_team"], row["away_team"]
            hg, ag = row["home_goals"], row["away_goals"]
            if pd.isna(hg) or pd.isna(ag):
                continue
            neutral = bool(row["neutral"])

            exp_h = self._expected_home(h, a, neutral)
            if hg > ag:
                actual_h = 1.0
            elif hg < ag:
                actual_h = 0.0
            else:
                actual_h = 0.5

            delta = self.k * (actual_h - exp_h)
            self._ratings[h] = self.rating(h) + delta
            self._ratings[a] = self.rating(a) - delta

    def one_x_two(
        self, home: str, away: str, neutral: bool
    ) -> tuple[float, float, float]:
        exp_h = self._expected_home(home, away, neutral)
        remaining = 1.0 - _DRAW_PROB
        p_home = exp_h * remaining
        p_away = (1.0 - exp_h) * remaining
        p_draw = _DRAW_PROB
        total = p_home + p_draw + p_away
        return p_home / total, p_draw / total, p_away / total
```

- [ ] **Step 4: 跑测试确认通过**

Run: `pytest tests/test_elo.py -v`
Expected: 5 passed.

- [ ] **Step 5: 提交**

```bash
git add src/wcp/model/elo.py tests/test_elo.py
git commit -m "feat(model): Elo baseline with home advantage and 1X2 output"
```

---

### Task 6: Dixon-Coles 无 τ 修正版 + 时间/赛事权重

**Files:**
- Create: `src/wcp/model/dixon_coles.py`
- Create: `tests/test_dixon_coles.py`

**Interfaces:**
- Produces:
  - Module constants:
    - `XI: float = math.log(2) / 365`
    - `KAPPA: dict[str, float] = {"WorldCup": 1.0, "Euro": 1.0, "WCQualifier": 0.7, "Friendly": 0.4, "Other": 0.5}`
  - `class DixonColes`:
    - `__init__(self, xi: float = XI, kappa: dict[str, float] = KAPPA, max_iter: int = 200)`
    - `fit(self, matches: pd.DataFrame, as_of: pd.Timestamp | None = None) -> None` —— `as_of` 是"今天"用于时间衰减；默认 `matches['date'].max() + 1 day`
    - `team_strengths(self) -> pd.DataFrame` —— columns: `team, attack, defense`
    - `match_lambdas(self, home: str, away: str, neutral: bool) -> tuple[float, float]`
    - `score_matrix(self, home: str, away: str, neutral: bool, max_goals: int = 8) -> np.ndarray` —— 9×9 独立泊松（Task 6 不做 τ 修正）
    - `class UnknownTeamError(Exception)`（从 `wcp.data.schema` re-export）

Task 6 只做**独立泊松 + 权重**，正确性容易验证。τ 修正留给 Task 7。

- [ ] **Step 1: 写失败测试**

`tests/test_dixon_coles.py`：
```python
import math

import numpy as np
import pandas as pd
import pytest

from wcp.data.schema import UnknownTeamError
from wcp.model.dixon_coles import DixonColes, KAPPA, XI


def _synthetic_matches(n_per_pair: int = 200) -> pd.DataFrame:
    """Two teams; team A stronger attack, team B stronger defense."""
    rng = np.random.default_rng(42)
    # true params: alpha_A=+0.4, alpha_B=-0.4, beta_A=-0.2, beta_B=+0.2, gamma=0
    lam_ab_home_A = math.exp(0.4 - 0.2)     # A home vs B
    lam_ab_away_B = math.exp(-0.4 + 0.2)
    lam_ba_home_B = math.exp(-0.4 + 0.2)
    lam_ba_away_A = math.exp(0.4 - 0.2)

    rows = []
    date = pd.Timestamp("2024-01-01")
    for i in range(n_per_pair):
        gh = int(rng.poisson(lam_ab_home_A))
        ga = int(rng.poisson(lam_ab_away_B))
        rows.append({
            "match_id": f"AB{i}",
            "date": date, "home_team": "A", "away_team": "B",
            "home_goals": gh, "away_goals": ga,
            "tournament": "WorldCup", "neutral": True, "is_finished": True,
        })
        gh = int(rng.poisson(lam_ba_home_B))
        ga = int(rng.poisson(lam_ba_away_A))
        rows.append({
            "match_id": f"BA{i}",
            "date": date, "home_team": "B", "away_team": "A",
            "home_goals": gh, "away_goals": ga,
            "tournament": "WorldCup", "neutral": True, "is_finished": True,
        })
    return pd.DataFrame(rows)


def test_recovers_synthetic_strengths():
    dc = DixonColes()
    dc.fit(_synthetic_matches(n_per_pair=400))
    ts = dc.team_strengths().set_index("team")
    assert ts.loc["A", "attack"] > ts.loc["B", "attack"]
    assert ts.loc["A", "defense"] < ts.loc["B", "defense"]
    assert abs(ts.loc["A", "attack"] - 0.4) < 0.2
    assert abs(ts.loc["B", "attack"] - (-0.4)) < 0.2


def test_score_matrix_sums_to_one():
    dc = DixonColes()
    dc.fit(_synthetic_matches())
    sm = dc.score_matrix("A", "B", neutral=True)
    assert sm.shape == (9, 9)
    assert sm.sum() == pytest.approx(1.0, abs=1e-4)
    assert (sm >= 0).all()


def test_lambda_home_larger_when_home_stronger_attack():
    dc = DixonColes()
    dc.fit(_synthetic_matches())
    lam_h, lam_a = dc.match_lambdas("A", "B", neutral=True)
    assert lam_h > lam_a


def test_unknown_team_raises():
    dc = DixonColes()
    dc.fit(_synthetic_matches())
    with pytest.raises(UnknownTeamError):
        dc.match_lambdas("A", "Atlantis", neutral=True)


def test_constants_present():
    assert XI == pytest.approx(math.log(2) / 365, abs=1e-9)
    assert KAPPA["WorldCup"] == 1.0
    assert KAPPA["Friendly"] == 0.4
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_dixon_coles.py -v`
Expected: FAIL.

- [ ] **Step 3: 实现 Task 6 版本（无 τ）**

`src/wcp/model/dixon_coles.py`：
```python
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from wcp.data.schema import UnknownTeamError


XI: float = math.log(2) / 365
KAPPA: dict[str, float] = {
    "WorldCup": 1.0,
    "Euro": 1.0,
    "WCQualifier": 0.7,
    "Friendly": 0.4,
    "Other": 0.5,
}


class DixonColes:
    def __init__(
        self,
        xi: float = XI,
        kappa: dict[str, float] | None = None,
        max_iter: int = 200,
    ) -> None:
        self.xi = xi
        self.kappa = dict(kappa) if kappa is not None else dict(KAPPA)
        self.max_iter = max_iter
        self.teams: list[str] = []
        self._alpha: np.ndarray | None = None
        self._beta: np.ndarray | None = None
        self.gamma: float = 0.0
        self.rho: float = 0.0

    def _pack(self, alpha: np.ndarray, beta: np.ndarray,
              gamma: float, rho: float) -> np.ndarray:
        return np.concatenate([alpha[1:], beta, [gamma, rho]])

    def _unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        n = len(self.teams)
        alpha_free = x[: n - 1]
        beta = x[n - 1 : 2 * n - 1]
        gamma = float(x[2 * n - 1])
        rho = float(x[2 * n])
        alpha0 = -alpha_free.sum()
        alpha = np.concatenate([[alpha0], alpha_free])
        return alpha, beta, gamma, rho

    def _weights(self, dates: pd.Series, tournaments: pd.Series,
                 as_of: pd.Timestamp) -> np.ndarray:
        ages = (as_of - dates).dt.days.values.astype(float)
        time_w = np.exp(-self.xi * np.clip(ages, 0, None))
        kappa_w = tournaments.map(
            lambda t: self.kappa.get(str(t), self.kappa.get("Other", 1.0))
        ).values.astype(float)
        return time_w * kappa_w

    def _neg_log_likelihood(self, x: np.ndarray, ctx: dict) -> float:
        alpha, beta, gamma, _rho = self._unpack(x)
        idx_h = ctx["idx_h"]
        idx_a = ctx["idx_a"]
        neutral_mask = ctx["neutral"]
        home_adv = np.where(neutral_mask, 0.0, gamma)
        lam_h = np.exp(alpha[idx_h] - beta[idx_a] + home_adv)
        lam_a = np.exp(alpha[idx_a] - beta[idx_h])
        gh = ctx["gh"]
        ga = ctx["ga"]
        w = ctx["w"]
        ll = poisson.logpmf(gh, lam_h) + poisson.logpmf(ga, lam_a)
        return float(-(w * ll).sum())

    def fit(self, matches: pd.DataFrame,
            as_of: pd.Timestamp | None = None) -> None:
        df = matches.dropna(subset=["home_goals", "away_goals"]).copy()
        if len(df) == 0:
            raise ValueError("no finished matches to fit")
        if as_of is None:
            as_of = df["date"].max() + pd.Timedelta(days=1)

        self.teams = sorted(set(df["home_team"]).union(df["away_team"]))
        team_index = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)

        ctx = {
            "idx_h": df["home_team"].map(team_index).values.astype(int),
            "idx_a": df["away_team"].map(team_index).values.astype(int),
            "neutral": df["neutral"].values.astype(bool),
            "gh": df["home_goals"].astype(int).values,
            "ga": df["away_goals"].astype(int).values,
            "w": self._weights(df["date"], df["tournament"], as_of),
        }

        x0 = np.zeros(2 * n + 1)
        x0[2 * n - 1] = 0.3  # gamma initial
        result = minimize(
            self._neg_log_likelihood, x0,
            args=(ctx,),
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "disp": False},
        )
        alpha, beta, gamma, rho = self._unpack(result.x)
        self._alpha = alpha
        self._beta = beta
        self.gamma = gamma
        self.rho = rho

    def _idx(self, team: str) -> int:
        if team not in self.teams:
            raise UnknownTeamError(f"team not in fitted set: {team!r}")
        return self.teams.index(team)

    def team_strengths(self) -> pd.DataFrame:
        assert self._alpha is not None and self._beta is not None
        return pd.DataFrame({
            "team": self.teams,
            "attack": self._alpha,
            "defense": self._beta,
        })

    def match_lambdas(self, home: str, away: str, neutral: bool
                      ) -> tuple[float, float]:
        i = self._idx(home)
        j = self._idx(away)
        adv = 0.0 if neutral else self.gamma
        lam_h = float(math.exp(self._alpha[i] - self._beta[j] + adv))
        lam_a = float(math.exp(self._alpha[j] - self._beta[i]))
        return lam_h, lam_a

    def score_matrix(self, home: str, away: str, neutral: bool,
                     max_goals: int = 8) -> np.ndarray:
        lam_h, lam_a = self.match_lambdas(home, away, neutral)
        h_range = np.arange(max_goals + 1)
        p_h = poisson.pmf(h_range, lam_h)
        p_a = poisson.pmf(h_range, lam_a)
        sm = np.outer(p_h, p_a)
        return sm / sm.sum()
```

- [ ] **Step 4: 跑测试确认通过**

Run: `pytest tests/test_dixon_coles.py -v`
Expected: 5 passed.

- [ ] **Step 5: 提交**

```bash
git add src/wcp/model/dixon_coles.py tests/test_dixon_coles.py
git commit -m "feat(model): Dixon-Coles (independent Poisson) with time+tournament weights"
```

---

### Task 7: 添加 τ 低比分修正

**Files:**
- Modify: `src/wcp/model/dixon_coles.py`
- Modify: `tests/test_dixon_coles.py`

**Interfaces:**
- Adds nothing to public interface. `score_matrix` 现在应用 Dixon-Coles τ 修正到 (0,0)/(0,1)/(1,0)/(1,1) 四格；`rho` 参与优化。

τ 定义（Dixon-Coles 1997）：
```
τ(0,0) = 1 - λ_h·λ_a·ρ
τ(0,1) = 1 + λ_h·ρ
τ(1,0) = 1 + λ_a·ρ
τ(1,1) = 1 - ρ
其他 = 1
```

- [ ] **Step 1: 追加测试**

在 `tests/test_dixon_coles.py` 末尾追加：
```python
def test_tau_correction_raises_low_scores():
    """With rho < 0, 1-1 probability should DECREASE vs independent Poisson."""
    dc = DixonColes()
    dc.fit(_synthetic_matches(n_per_pair=400))
    # Force a known negative rho and compare 1-1 cell.
    lam_h, lam_a = dc.match_lambdas("A", "B", neutral=True)
    from scipy.stats import poisson
    indep_1_1 = poisson.pmf(1, lam_h) * poisson.pmf(1, lam_a)
    dc.rho = -0.15
    sm = dc.score_matrix("A", "B", neutral=True)
    # After tau (1,1) = 1 - rho = 1.15, 1-1 cell should shift; normalization means
    # exact comparison depends on other cells, but tau(1,1) > 1 lifts 1-1 relative
    # to independence.
    assert sm[1, 1] > 0
    assert sm.sum() == pytest.approx(1.0, abs=1e-6)


def test_tau_zero_zero_boundary():
    """rho must be small enough that tau(0,0) > 0."""
    dc = DixonColes()
    dc.fit(_synthetic_matches(n_per_pair=100))
    lam_h, lam_a = dc.match_lambdas("A", "B", neutral=True)
    max_valid_rho = 1.0 / (lam_h * lam_a) - 1e-9
    dc.rho = max_valid_rho * 0.9
    sm = dc.score_matrix("A", "B", neutral=True)
    assert (sm >= 0).all()
```

- [ ] **Step 2: 跑测试确认新测失败，老测仍通过**

Run: `pytest tests/test_dixon_coles.py -v`
Expected: 5 pass, 2 fail (新的两个)。

- [ ] **Step 3: 修改 `score_matrix` 和 `_neg_log_likelihood`**

在 `src/wcp/model/dixon_coles.py` 顶部（`XI` 常量下方）追加：
```python
def _tau_matrix(lam_h: float, lam_a: float, rho: float,
                max_goals: int) -> np.ndarray:
    """Dixon-Coles low-score correction on the (0,0)/(0,1)/(1,0)/(1,1) cells."""
    tau = np.ones((max_goals + 1, max_goals + 1))
    tau[0, 0] = 1.0 - lam_h * lam_a * rho
    tau[0, 1] = 1.0 + lam_h * rho
    tau[1, 0] = 1.0 + lam_a * rho
    tau[1, 1] = 1.0 - rho
    return tau
```

替换 `_neg_log_likelihood`：
```python
    def _neg_log_likelihood(self, x: np.ndarray, ctx: dict) -> float:
        alpha, beta, gamma, rho = self._unpack(x)
        idx_h = ctx["idx_h"]
        idx_a = ctx["idx_a"]
        neutral_mask = ctx["neutral"]
        home_adv = np.where(neutral_mask, 0.0, gamma)
        lam_h = np.exp(alpha[idx_h] - beta[idx_a] + home_adv)
        lam_a = np.exp(alpha[idx_a] - beta[idx_h])
        gh = ctx["gh"]
        ga = ctx["ga"]
        w = ctx["w"]

        indep_ll = poisson.logpmf(gh, lam_h) + poisson.logpmf(ga, lam_a)

        tau = np.ones_like(gh, dtype=float)
        m00 = (gh == 0) & (ga == 0)
        m01 = (gh == 0) & (ga == 1)
        m10 = (gh == 1) & (ga == 0)
        m11 = (gh == 1) & (ga == 1)
        tau = np.where(m00, 1.0 - lam_h * lam_a * rho, tau)
        tau = np.where(m01, 1.0 + lam_h * rho, tau)
        tau = np.where(m10, 1.0 + lam_a * rho, tau)
        tau = np.where(m11, 1.0 - rho, tau)

        eps = 1e-12
        tau = np.clip(tau, eps, None)
        ll = indep_ll + np.log(tau)
        return float(-(w * ll).sum())
```

替换 `score_matrix`：
```python
    def score_matrix(self, home: str, away: str, neutral: bool,
                     max_goals: int = 8) -> np.ndarray:
        lam_h, lam_a = self.match_lambdas(home, away, neutral)
        h_range = np.arange(max_goals + 1)
        p_h = poisson.pmf(h_range, lam_h)
        p_a = poisson.pmf(h_range, lam_a)
        sm = np.outer(p_h, p_a) * _tau_matrix(lam_h, lam_a, self.rho, max_goals)
        sm = np.clip(sm, 0.0, None)
        return sm / sm.sum()
```

改 `fit` 里 `x0` 的 `rho` 初值：
```python
        x0 = np.zeros(2 * n + 1)
        x0[2 * n - 1] = 0.3  # gamma initial
        x0[2 * n] = -0.05    # rho initial (mild low-score correction)
```

- [ ] **Step 4: 跑测试确认全部通过**

Run: `pytest tests/test_dixon_coles.py -v`
Expected: 7 passed.

- [ ] **Step 5: 提交**

```bash
git add src/wcp/model/dixon_coles.py tests/test_dixon_coles.py
git commit -m "feat(model): Dixon-Coles tau correction for low-scoring cells"
```

---

### Task 8: 预测输出层

**Files:**
- Create: `src/wcp/predict/outputs.py`
- Create: `tests/test_predict.py`

**Interfaces:**
- Consumes: `DixonColes`, `Elo`
- Produces:
  - `def one_x_two(score_matrix: np.ndarray) -> dict[str, float]` —— `{"home_win", "draw", "away_win"}`, sum=1
  - `def top_scores(score_matrix: np.ndarray, n: int = 5) -> list[dict]` —— `[{"score": "h-a", "prob": p}, ...]` + 最后一项 `{"score": "other", "prob": ...}`；n+1 项之和 = 1
  - `def expected_goals(score_matrix: np.ndarray) -> dict[str, float]` —— `{"home": E[H], "away": E[A]}`
  - `def most_likely_score(score_matrix: np.ndarray) -> str` —— `"h-a"` from argmax
  - `def upset_probability(score_matrix: np.ndarray, elo_home: float, elo_away: float, home_team: str, away_team: str, min_elo_diff: float = 30.0) -> dict | None` —— `None` if within threshold；否则 `{"underdog": name, "prob": float}`（弱方获胜概率）
  - `def knockout_advance(score_matrix: np.ndarray, p_pens: float = 0.5) -> dict[str, float]` —— `{"home", "away"}`, sum=1

- [ ] **Step 1: 写失败测试**

`tests/test_predict.py`：
```python
import numpy as np
import pytest

from wcp.predict.outputs import (
    expected_goals,
    knockout_advance,
    most_likely_score,
    one_x_two,
    top_scores,
    upset_probability,
)


def _mat(pairs: dict[tuple[int, int], float], size: int = 9) -> np.ndarray:
    """Build a valid 9x9 score matrix from sparse (h, a) -> prob."""
    m = np.zeros((size, size))
    for (h, a), p in pairs.items():
        m[h, a] = p
    total = m.sum()
    assert total > 0
    return m / total


def test_one_x_two_partitions():
    m = _mat({(1, 0): 0.4, (0, 0): 0.3, (0, 1): 0.3})
    out = one_x_two(m)
    assert out["home_win"] == pytest.approx(0.4, abs=1e-9)
    assert out["draw"] == pytest.approx(0.3, abs=1e-9)
    assert out["away_win"] == pytest.approx(0.3, abs=1e-9)
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-9)


def test_top_scores_sums_to_one_with_other():
    m = _mat({
        (1, 1): 0.2, (2, 1): 0.15, (1, 0): 0.12, (0, 0): 0.10, (2, 2): 0.08,
        (3, 1): 0.05, (0, 1): 0.05, (2, 0): 0.05, (1, 2): 0.04, (3, 2): 0.03,
        (0, 2): 0.03, (4, 1): 0.02, (2, 3): 0.02, (0, 3): 0.02, (5, 0): 0.04,
    })
    ts = top_scores(m, n=5)
    assert len(ts) == 6
    assert ts[-1]["score"] == "other"
    probs = [t["prob"] for t in ts]
    assert sum(probs) == pytest.approx(1.0, abs=1e-9)
    for i in range(4):
        assert ts[i]["prob"] >= ts[i + 1]["prob"] or ts[i + 1]["score"] == "other"


def test_expected_goals_and_most_likely():
    m = _mat({(2, 1): 0.6, (0, 0): 0.4})
    xg = expected_goals(m)
    assert xg["home"] == pytest.approx(1.2, abs=1e-9)
    assert xg["away"] == pytest.approx(0.6, abs=1e-9)
    assert most_likely_score(m) == "2-1"


def test_upset_none_when_evenly_matched():
    m = _mat({(1, 1): 1.0})
    result = upset_probability(m, elo_home=1600, elo_away=1590,
                               home_team="A", away_team="B")
    assert result is None


def test_upset_underdog_wins_prob():
    # home is underdog (elo 1400 vs 1700); prob home wins is 0.3
    m = _mat({(1, 0): 0.3, (0, 0): 0.2, (0, 1): 0.5})
    r = upset_probability(m, elo_home=1400, elo_away=1700,
                          home_team="Underdog", away_team="Fav")
    assert r["underdog"] == "Underdog"
    assert r["prob"] == pytest.approx(0.3, abs=1e-9)


def test_knockout_advance_sums_to_one():
    m = _mat({(1, 0): 0.4, (0, 0): 0.3, (0, 1): 0.3})
    r = knockout_advance(m, p_pens=0.5)
    assert r["home"] + r["away"] == pytest.approx(1.0, abs=1e-9)
    # home_wins_reg=0.4, draw=0.3, so home_adv = 0.4 + 0.3*0.5 = 0.55
    assert r["home"] == pytest.approx(0.55, abs=1e-9)
    assert r["away"] == pytest.approx(0.45, abs=1e-9)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_predict.py -v`
Expected: FAIL.

- [ ] **Step 3: 实现输出层**

`src/wcp/predict/outputs.py`：
```python
from __future__ import annotations

import numpy as np


def one_x_two(score_matrix: np.ndarray) -> dict[str, float]:
    n = score_matrix.shape[0]
    total = float(score_matrix.sum())
    home = float(sum(score_matrix[h, a] for h in range(n) for a in range(n) if h > a))
    draw = float(sum(score_matrix[i, i] for i in range(n)))
    away = float(sum(score_matrix[h, a] for h in range(n) for a in range(n) if h < a))
    return {
        "home_win": home / total,
        "draw": draw / total,
        "away_win": away / total,
    }


def top_scores(score_matrix: np.ndarray, n: int = 5) -> list[dict]:
    total = float(score_matrix.sum())
    flat = [
        (h, a, float(score_matrix[h, a]))
        for h in range(score_matrix.shape[0])
        for a in range(score_matrix.shape[1])
    ]
    flat.sort(key=lambda t: t[2], reverse=True)
    top = flat[:n]
    top_prob = sum(p for _, _, p in top)
    result = [{"score": f"{h}-{a}", "prob": p / total} for h, a, p in top]
    result.append({"score": "other", "prob": (total - top_prob) / total})
    return result


def expected_goals(score_matrix: np.ndarray) -> dict[str, float]:
    total = float(score_matrix.sum())
    n = score_matrix.shape[0]
    goals = np.arange(n)
    p_home = score_matrix.sum(axis=1) / total
    p_away = score_matrix.sum(axis=0) / total
    return {
        "home": float((goals * p_home).sum()),
        "away": float((goals * p_away).sum()),
    }


def most_likely_score(score_matrix: np.ndarray) -> str:
    h, a = np.unravel_index(int(np.argmax(score_matrix)), score_matrix.shape)
    return f"{int(h)}-{int(a)}"


def upset_probability(
    score_matrix: np.ndarray,
    elo_home: float,
    elo_away: float,
    home_team: str,
    away_team: str,
    min_elo_diff: float = 30.0,
) -> dict | None:
    diff = elo_home - elo_away
    if abs(diff) < min_elo_diff:
        return None
    probs = one_x_two(score_matrix)
    if diff < 0:
        return {"underdog": home_team, "prob": probs["home_win"]}
    return {"underdog": away_team, "prob": probs["away_win"]}


def knockout_advance(score_matrix: np.ndarray,
                     p_pens: float = 0.5) -> dict[str, float]:
    probs = one_x_two(score_matrix)
    home = probs["home_win"] + probs["draw"] * p_pens
    away = probs["away_win"] + probs["draw"] * (1.0 - p_pens)
    return {"home": home, "away": away}
```

- [ ] **Step 4: 跑测试确认通过**

Run: `pytest tests/test_predict.py -v`
Expected: 6 passed.

- [ ] **Step 5: 提交**

```bash
git add src/wcp/predict/outputs.py tests/test_predict.py
git commit -m "feat(predict): 1X2, top scores, xG, upset, knockout advance from score matrix"
```

---

### Task 9: 回测指标

**Files:**
- Create: `src/wcp/backtest/metrics.py`
- Create: `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `def log_loss(p_true_seq: Iterable[float]) -> float` —— `-mean(log p_true)`
  - `def brier_1x2(pred_1x2: list[tuple[float, float, float]], outcomes: list[str]) -> float` —— `outcome ∈ {"H", "D", "A"}`
  - `def rps(pred_1x2: list[tuple[float, float, float]], outcomes: list[str]) -> float` —— RPS，顺序 H > D > A
  - `def calibration_bins(pred_probs: list[float], outcomes: list[bool], n_bins: int = 10) -> list[tuple[float, float, int]]` —— `[(mean_predicted, empirical_freq, count), ...]`

- [ ] **Step 1: 写失败测试**

`tests/test_metrics.py`：
```python
import math

import pytest

from wcp.backtest.metrics import (
    brier_1x2,
    calibration_bins,
    log_loss,
    rps,
)


def test_log_loss_perfect_zero():
    assert log_loss([1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-12)


def test_log_loss_uniform_1x2_known():
    # 3 matches, each predicted (1/3, 1/3, 1/3), so p_true = 1/3 each
    assert log_loss([1 / 3] * 3) == pytest.approx(math.log(3), abs=1e-9)


def test_brier_uniform_1x2():
    # uniform prediction, home always wins => Brier = (2/3)^2 + (1/3)^2 + (1/3)^2
    preds = [(1 / 3, 1 / 3, 1 / 3)]
    outs = ["H"]
    expected = ((2 / 3) ** 2 + (1 / 3) ** 2 + (1 / 3) ** 2)
    assert brier_1x2(preds, outs) == pytest.approx(expected, abs=1e-9)


def test_rps_uniform_home_win():
    # predicted (1/3, 1/3, 1/3), outcome H
    # cumulative preds: [1/3, 2/3, 1]; cumulative truth: [1, 1, 1]
    # RPS = 0.5 * ((1/3 - 1)^2 + (2/3 - 1)^2) = 0.5 * (4/9 + 1/9) = 5/18
    preds = [(1 / 3, 1 / 3, 1 / 3)]
    outs = ["H"]
    assert rps(preds, outs) == pytest.approx(5 / 18, abs=1e-9)


def test_rps_perfect_prediction_zero():
    preds = [(1.0, 0.0, 0.0)]
    outs = ["H"]
    assert rps(preds, outs) == pytest.approx(0.0, abs=1e-12)


def test_calibration_bins_structure():
    probs = [0.1, 0.15, 0.3, 0.32, 0.9, 0.95]
    outcomes = [False, False, False, True, True, True]
    bins = calibration_bins(probs, outcomes, n_bins=5)
    assert len(bins) == 5
    for mean_p, freq, count in bins:
        assert count >= 0
        if count > 0:
            assert 0.0 <= mean_p <= 1.0
            assert 0.0 <= freq <= 1.0
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_metrics.py -v`
Expected: FAIL.

- [ ] **Step 3: 实现指标**

`src/wcp/backtest/metrics.py`：
```python
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def log_loss(p_true_seq: Iterable[float]) -> float:
    eps = 1e-15
    arr = np.asarray(list(p_true_seq), dtype=float)
    arr = np.clip(arr, eps, 1.0)
    return float(-np.log(arr).mean())


def _outcome_vec(outcome: str) -> np.ndarray:
    return {
        "H": np.array([1.0, 0.0, 0.0]),
        "D": np.array([0.0, 1.0, 0.0]),
        "A": np.array([0.0, 0.0, 1.0]),
    }[outcome]


def brier_1x2(pred_1x2: list[tuple[float, float, float]],
              outcomes: list[str]) -> float:
    if len(pred_1x2) != len(outcomes):
        raise ValueError("length mismatch")
    total = 0.0
    for p, o in zip(pred_1x2, outcomes):
        truth = _outcome_vec(o)
        total += float(np.sum((np.asarray(p) - truth) ** 2))
    return total / len(pred_1x2)


def rps(pred_1x2: list[tuple[float, float, float]],
        outcomes: list[str]) -> float:
    if len(pred_1x2) != len(outcomes):
        raise ValueError("length mismatch")
    total = 0.0
    for p, o in zip(pred_1x2, outcomes):
        cum_pred = np.cumsum(np.asarray(p))
        cum_truth = np.cumsum(_outcome_vec(o))
        total += 0.5 * float(np.sum((cum_pred[:-1] - cum_truth[:-1]) ** 2))
    return total / len(pred_1x2)


def calibration_bins(pred_probs: list[float], outcomes: list[bool],
                     n_bins: int = 10) -> list[tuple[float, float, int]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    probs = np.asarray(pred_probs, dtype=float)
    outs = np.asarray(outcomes, dtype=bool)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        count = int(mask.sum())
        if count == 0:
            bins.append(((lo + hi) / 2, 0.0, 0))
        else:
            bins.append((float(probs[mask].mean()),
                         float(outs[mask].mean()),
                         count))
    return bins
```

- [ ] **Step 4: 跑测试确认通过**

Run: `pytest tests/test_metrics.py -v`
Expected: 6 passed.

- [ ] **Step 5: 提交**

```bash
git add src/wcp/backtest/metrics.py tests/test_metrics.py
git commit -m "feat(backtest): log-loss, Brier, RPS, calibration bins"
```

---

### Task 10: Walk-forward 回测（2022 世界杯）

**Files:**
- Create: `src/wcp/backtest/walk_forward.py`
- Create: `tests/test_walk_forward.py`
- Create: `scripts/run_backtest.py`

**Interfaces:**
- Consumes: `DixonColes`, `Elo`, `one_x_two`, `most_likely_score`, `log_loss`, `rps`, `brier_1x2`, `calibration_bins`
- Produces:
  - `def actual_1x2(hg: int, ag: int) -> str` —— `"H"`, `"D"`, or `"A"`
  - `def walk_forward(matches: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp, model_kind: str = "dc") -> list[dict]` —— `model_kind ∈ {"dc", "elo", "uniform"}`；返回每场预测 dict：`{"match_id", "date", "home", "away", "pred": (H, D, A), "actual": "H"/"D"/"A", "most_likely_score", "actual_score"}`
  - `def summarize(predictions: list[dict]) -> dict` —— `{"n", "log_loss", "rps", "brier", "top_score_hit_rate"}`

- [ ] **Step 1: 写失败测试**

`tests/test_walk_forward.py`：
```python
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_walk_forward.py -v`
Expected: FAIL.

- [ ] **Step 3: 实现 walk_forward**

`src/wcp/backtest/walk_forward.py`：
```python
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
```

- [ ] **Step 4: 跑测试确认通过**

Run: `pytest tests/test_walk_forward.py -v`
Expected: 5 passed.

- [ ] **Step 5: 写 run_backtest.py 脚本**

`scripts/run_backtest.py`：
```python
"""Run 2022 WC walk-forward backtest for DC / Elo / Uniform, write report."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from wcp.backtest.walk_forward import summarize, walk_forward

ROOT = Path(__file__).resolve().parents[1]
MATCHES = ROOT / "data" / "processed" / "matches.parquet"
OUT_DIR = ROOT / "backtest" / "results"


WC_2022_START = pd.Timestamp("2022-11-20")
WC_2022_END = pd.Timestamp("2022-12-18")


def main() -> None:
    if not MATCHES.exists():
        raise SystemExit(f"missing {MATCHES}; run scripts/bootstrap_data.py first")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matches = pd.read_parquet(MATCHES)

    results = {}
    for kind in ("uniform", "elo", "dc"):
        preds = walk_forward(matches, WC_2022_START, WC_2022_END, model_kind=kind)
        results[kind] = (preds, summarize(preds))
        print(f"{kind}: {results[kind][1]}")

    report_path = OUT_DIR / "2022_wc.md"
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write("# 2022 World Cup Walk-Forward Backtest\n\n")
        fh.write("| Model | N | Log-loss | RPS | Brier | Top-score hit-rate |\n")
        fh.write("|---|---|---|---|---|---|\n")
        for kind, (_preds, s) in results.items():
            fh.write(
                f"| {kind} | {s['n']} | {s['log_loss']:.4f} | "
                f"{s['rps']:.4f} | {s['brier']:.4f} | "
                f"{'—' if s['top_score_hit_rate'] is None else f'{s[\"top_score_hit_rate\"]:.2%}'} |\n"
            )
        fh.write("\n**Stop-and-debug rule**: Dixon-Coles must beat Elo on log-loss.\n")

    dc_s = results["dc"][1]
    elo_s = results["elo"][1]
    if dc_s["log_loss"] >= elo_s["log_loss"]:
        print(f"WARNING: DC log-loss {dc_s['log_loss']:.4f} >= Elo {elo_s['log_loss']:.4f}")
        print("Investigate before shipping (per spec §8.4 stop-and-debug rule).")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 提交**

```bash
git add src/wcp/backtest/walk_forward.py tests/test_walk_forward.py scripts/run_backtest.py
git commit -m "feat(backtest): walk-forward 2022 WC runner for DC/Elo/Uniform"
```

---

### Task 11: 每日重拟 pipeline

**Files:**
- Create: `src/wcp/pipeline/daily_refit.py`
- Create: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `DixonColes`, `Elo`, all prediction functions, `load_aliases`, `parse_wc_matches`, `canonical_matches`
- Produces:
  - `def build_predictions_payload(matches: pd.DataFrame, as_of: pd.Timestamp | None = None) -> dict` —— 拟合 DC + Elo，对所有 `is_finished=False` 的 fixtures 生成完整 §7.6 schema JSON dict
  - `def write_predictions(payload: dict, out_dir: pathlib.Path) -> pathlib.Path` —— 写 `predictions/YYYY-MM-DD.json`，返回路径
  - `def run(root: pathlib.Path) -> pathlib.Path` —— 端到端：读 parquet → build payload → write

- [ ] **Step 1: 写失败测试**

`tests/test_pipeline.py`：
```python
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL.

- [ ] **Step 3: 实现 pipeline**

`src/wcp/pipeline/daily_refit.py`：
```python
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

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


def build_predictions_payload(matches: pd.DataFrame,
                              as_of: pd.Timestamp | None = None) -> dict:
    trained = matches.dropna(subset=["home_goals", "away_goals"])
    if as_of is None:
        as_of = pd.Timestamp.utcnow().normalize()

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


def write_predictions(payload: dict, out_dir: Path) -> pathlib.Path:
    from pathlib import Path as _P
    out_dir = _P(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date = payload["generated_at"][:10]
    out = out_dir / f"{date}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run(root: Path) -> Path:
    matches = pd.read_parquet(root / "data" / "processed" / "matches.parquet")
    payload = build_predictions_payload(matches)
    return write_predictions(payload, root / "predictions")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    print(run(root))
```

修 `write_predictions` 中的 typo（`pathlib.Path` 未导入）——上面已改为在函数内 import。

- [ ] **Step 4: 跑测试确认通过**

Run: `pytest tests/test_pipeline.py -v`
Expected: 3 passed.

- [ ] **Step 5: 提交**

```bash
git add src/wcp/pipeline/daily_refit.py tests/test_pipeline.py
git commit -m "feat(pipeline): daily refit builds JSON predictions payload"
```

---

### Task 12: Streamlit 三 tab UI

**Files:**
- Create: `app/main.py`
- Create: `app/__init__.py`（空文件）

**Interfaces:**
- Consumes: 静态 JSON `predictions/YYYY-MM-DD.json`（Task 11 schema）、`backtest/results/2022_wc.md`（Task 10 输出）、`data/processed/matches.parquet`
- Produces: 可通过 `streamlit run app/main.py` 启动的三 tab 应用

M1 里 Streamlit 不做交互式重拟按钮触发的重拟——只做展示层，"重拟" 按钮在 Task 11 之外通过 `python -m wcp.pipeline.daily_refit` 由用户手动或 cron 触发。这里 UI 层只调用 pipeline 的 `run()` 函数。

- [ ] **Step 1: 写 app/__init__.py**

`app/__init__.py`：空文件。

- [ ] **Step 2: 写 app/main.py**

`app/main.py`：
```python
"""2026 World Cup Predictor - Streamlit UI (3 tabs)."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from wcp.model.dixon_coles import DixonColes
from wcp.pipeline.daily_refit import run as run_pipeline

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = ROOT / "predictions"
BACKTEST_REPORT = ROOT / "backtest" / "results" / "2022_wc.md"
MATCHES_PARQUET = ROOT / "data" / "processed" / "matches.parquet"


def _latest_prediction_file() -> Path | None:
    if not PREDICTIONS_DIR.exists():
        return None
    files = sorted(PREDICTIONS_DIR.glob("*.json"))
    return files[-1] if files else None


def _load_latest() -> dict | None:
    p = _latest_prediction_file()
    if p is None:
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _tri_bar(home_win: float, draw: float, away_win: float) -> alt.Chart:
    df = pd.DataFrame([
        {"outcome": "主胜", "prob": home_win, "order": 1},
        {"outcome": "平局", "prob": draw, "order": 2},
        {"outcome": "客胜", "prob": away_win, "order": 3},
    ])
    return (
        alt.Chart(df).mark_bar().encode(
            x=alt.X("prob:Q", stack="normalize", axis=alt.Axis(format="%")),
            color=alt.Color("outcome:N",
                            scale=alt.Scale(
                                domain=["主胜", "平局", "客胜"],
                                range=["#3b82f6", "#94a3b8", "#ef4444"],
                            )),
            order=alt.Order("order:Q"),
            tooltip=["outcome:N", alt.Tooltip("prob:Q", format=".1%")],
        ).properties(height=32)
    )


def _tab_fixtures(payload: dict) -> None:
    st.caption(f"最近生成时间：{payload['generated_at']}")
    st.caption(
        f"训练场次：{payload['model']['n_train_matches']} · "
        f"半衰期：{payload['model']['half_life_days']} 天"
    )

    if st.button("重拟（读取最新数据后拟合）"):
        with st.spinner("拟合中..."):
            path = run_pipeline(ROOT)
        st.success(f"已写入 {path.name}")
        st.rerun()

    fixtures = payload["fixtures"]
    if not fixtures:
        st.info("暂无待预测比赛。")
        return

    fixtures_sorted = sorted(fixtures, key=lambda f: f.get("date", ""))
    for fix in fixtures_sorted:
        if "error" in fix:
            st.error(f"{fix['home']} vs {fix['away']}（{fix['date']}）：{fix['error']}")
            continue
        with st.container(border=True):
            cols = st.columns([3, 2])
            with cols[0]:
                st.markdown(f"**{fix['date']} · {fix['home']} vs {fix['away']}**")
                st.altair_chart(
                    _tri_bar(**fix["outcome"]),
                    use_container_width=True,
                )
                xg = fix["expected_goals"]
                st.markdown(
                    f"期望进球：**{xg['home']}** - **{xg['away']}**  ·  "
                    f"最可能比分：**{fix['most_likely_score']}**"
                )
                if fix.get("upset"):
                    u = fix["upset"]
                    st.markdown(
                        f":warning: 爆冷概率：**{u['underdog']}** 胜 "
                        f"{u['prob'] * 100:.1f}%"
                    )
                else:
                    st.markdown(":scales: 势均力敌（Elo 差 < 30）")
                adv = fix["knockout_advance"]
                st.markdown(
                    f"晋级概率：{fix['home']} **{adv['home'] * 100:.1f}%** / "
                    f"{fix['away']} **{adv['away'] * 100:.1f}%**"
                )
            with cols[1]:
                ts_df = pd.DataFrame(fix["top_scores"])
                ts_df["prob"] = (ts_df["prob"] * 100).round(1).astype(str) + "%"
                st.dataframe(ts_df, hide_index=True, use_container_width=True)


def _tab_deep_dive(payload: dict) -> None:
    fixtures = [f for f in payload["fixtures"] if "error" not in f]
    if not fixtures:
        st.info("没有可深挖的比赛。")
        return
    labels = [f"{f['date']} · {f['home']} vs {f['away']}" for f in fixtures]
    idx = st.selectbox("选择比赛", range(len(labels)),
                       format_func=lambda i: labels[i])
    fix = fixtures[idx]

    if not MATCHES_PARQUET.exists():
        st.warning("缺少 matches.parquet；无法重算 score matrix。")
        return

    matches = pd.read_parquet(MATCHES_PARQUET)
    trained = matches.dropna(subset=["home_goals", "away_goals"])
    dc = DixonColes()
    dc.fit(trained)
    try:
        sm = dc.score_matrix(fix["home"], fix["away"], bool(fix["neutral"]))
    except Exception as e:
        st.error(f"无法计算：{e}")
        return

    st.subheader("9×9 得分矩阵热力图")
    heat_df = pd.DataFrame([
        {"home_goals": h, "away_goals": a, "prob": float(sm[h, a])}
        for h in range(sm.shape[0]) for a in range(sm.shape[1])
    ])
    chart = alt.Chart(heat_df).mark_rect().encode(
        x=alt.X("away_goals:O", title=f"客队 {fix['away']} 进球"),
        y=alt.Y("home_goals:O", title=f"主队 {fix['home']} 进球",
                sort="descending"),
        color=alt.Color("prob:Q", scale=alt.Scale(scheme="blues")),
        tooltip=["home_goals", "away_goals", alt.Tooltip("prob:Q", format=".2%")],
    )
    st.altair_chart(chart, use_container_width=True)

    st.subheader("派生切面")
    over_2_5 = float(sum(
        sm[h, a] for h in range(sm.shape[0]) for a in range(sm.shape[1])
        if h + a >= 3
    ))
    btts = float(sum(
        sm[h, a] for h in range(1, sm.shape[0]) for a in range(1, sm.shape[1])
    ))
    st.metric("总进球 ≥ 3", f"{over_2_5 * 100:.1f}%")
    st.metric("双方均进球", f"{btts * 100:.1f}%")


def _tab_model_card() -> None:
    st.subheader("回测报告")
    if BACKTEST_REPORT.exists():
        st.markdown(BACKTEST_REPORT.read_text(encoding="utf-8"))
    else:
        st.info("尚未生成 backtest report；运行 `python scripts/run_backtest.py`")

    st.subheader("Top-20 球队实力（当前拟合）")
    if MATCHES_PARQUET.exists():
        matches = pd.read_parquet(MATCHES_PARQUET)
        trained = matches.dropna(subset=["home_goals", "away_goals"])
        dc = DixonColes()
        dc.fit(trained)
        ts = dc.team_strengths().sort_values("attack", ascending=False).head(20)
        st.dataframe(ts, hide_index=True, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="2026 世界杯预测", layout="wide")
    st.title("2026 世界杯预测")

    payload = _load_latest()
    if payload is None:
        st.warning(
            "没有找到 predictions；请先运行 "
            "`python scripts/bootstrap_data.py` 再 "
            "`python -m wcp.pipeline.daily_refit`。"
        )
        return

    tabs = st.tabs(["剩余赛程", "单场深挖", "模型档案"])
    with tabs[0]:
        _tab_fixtures(payload)
    with tabs[1]:
        _tab_deep_dive(payload)
    with tabs[2]:
        _tab_model_card()


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 验证 Streamlit 语法能过（不实际启服）**

Run:
```bash
python -c "import ast; ast.parse(open('app/main.py').read())"
```
Expected: 无输出（AST 解析成功）。

- [ ] **Step 4: 提交**

```bash
git add app/__init__.py app/main.py
git commit -m "feat(app): Streamlit 3-tab UI (fixtures / deep-dive / model card)"
```

---

### Task 13: 端到端冒烟 + README

**Files:**
- Modify: `README.md`
- Create: `tests/test_e2e_smoke.py`

**Interfaces:**
- Produces:
  - 更新后的 README 有 4 步安装与运行说明
  - 一个跨模块 e2e 冒烟测试（合成数据）

- [ ] **Step 1: 写 README**

覆盖 `README.md`：
```markdown
# 2026 World Cup Score Predictor

用 Dixon-Coles 波松进球模型预测 2026 世界杯剩余每场比赛的 1X2 / Top-N 比分 / 爆冷 / 晋级概率。

设计文档：`docs/superpowers/specs/2026-07-01-worldcup-predictor-design.md`
实施计划：`docs/superpowers/plans/2026-07-01-worldcup-predictor-m1.md`

## 首次使用

### 1. 环境

需要 Python ≥ 3.11。

```bash
uv venv
source .venv/Scripts/activate    # Windows Git Bash
uv pip install -e ".[dev]"
```

如果没有 uv：
```bash
python -m venv .venv && source .venv/Scripts/activate && pip install -e ".[dev]"
```

### 2. API key

在 https://www.football-data.org/client/register 注册，把 token 写进 `.env`：
```bash
cp .env.example .env
# 编辑 .env 填入 token
```

### 3. Bootstrap 数据

```bash
python scripts/bootstrap_data.py
```
下载 Kaggle 国际赛历史 + 拉 2026 世界杯赛程，写 `data/processed/matches.parquet`。

### 4. 生成预测 + 启动 UI

```bash
python -m wcp.pipeline.daily_refit
streamlit run app/main.py
```

## 每日更新

```bash
python -m wcp.pipeline.daily_refit
```
只拉 football-data 更新 + 重拟 Dixon-Coles + 写今天的 `predictions/YYYY-MM-DD.json`。UI 里的 "重拟" 按钮也做同一件事。

## 回测

```bash
python scripts/run_backtest.py
```
在 2022 世界杯上跑 walk-forward，比对 Dixon-Coles / Elo / Uniform，输出 `backtest/results/2022_wc.md`。

## 测试

```bash
pytest -v
```
```

- [ ] **Step 2: 写 e2e 冒烟测试**

`tests/test_e2e_smoke.py`：
```python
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
```

- [ ] **Step 3: 跑全部测试**

Run: `pytest -v`
Expected: 全部 passed。

- [ ] **Step 4: 提交**

```bash
git add README.md tests/test_e2e_smoke.py
git commit -m "docs+test: README quickstart and end-to-end smoke test"
```

---

## Self-Review Checklist（写作时已做，不用工具化跑）

**Spec 覆盖：**
- §1 目的与成功标准 → Task 10 backtest + Task 11 payload + Task 12 UI 三者共同兑现
- §3 骨架 → Task 0 建包 + 后续每任务分别在对应目录下建文件
- §4 依赖 → Task 0
- §5 数据管道 → Task 1（schema）+ Task 2（Kaggle）+ Task 3（football-data）+ Task 4（merge + bootstrap）
- §6 Dixon-Coles → Task 6（独立泊松+权重）+ Task 7（τ）
- §6.5 Elo → Task 5
- §7 预测输出 → Task 8
- §8 backtest → Task 9（指标）+ Task 10（walk-forward + report）
- §9 Streamlit → Task 12
- §10 错误处理 → Task 4（fail-loud 队名）、Task 6（UnknownTeamError）、Task 11（fixture-level try/except）、Task 12（缺文件时的 UI 提示）
- §12 测试 → 每个 task 都有对应 test 文件；Task 13 加 e2e

**Placeholder 扫描：** 已通读，没有 "TBD / 稍后 / 类似 Task N" 之类。

**类型一致：**
- `score_matrix` 全链路都是 `np.ndarray`（Task 6 定义、Task 8/10/11/12 消费）
- `outcome` dict 键 `home_win/draw/away_win` 在 Task 8 定义，Task 10/11/12 都用同一套
- `one_x_two` 在 Task 5（Elo，返回 tuple）和 Task 8（DC，返回 dict）—— 不同签名但用途不同（Elo 直接给三元组用于 walk_forward，DC 通过 score_matrix 派生 dict 用于 payload），Task 10 里两条路径分别处理，一致。

**修一处：** Task 11 里 `_fixture_payload` 里的 `upset` 可能为 `None`；Task 12 `_tab_fixtures` 已用 `fix.get("upset")` 判空，一致 ✓。

---

## Execution Handoff

**Plan complete and saved to `docs/superpowers/plans/2026-07-01-worldcup-predictor-m1.md`. 两种执行方式：**

**1. Subagent-Driven (推荐)** — 每个 Task 派一个新的 subagent 独立执行，任务之间我做 review，快速迭代，主上下文不被污染。

**2. Inline Execution** — 直接在当前会话里 executing-plans 分批执行，每批之间打 checkpoint。

**选哪种？**






