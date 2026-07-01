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
