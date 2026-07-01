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
