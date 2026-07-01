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
