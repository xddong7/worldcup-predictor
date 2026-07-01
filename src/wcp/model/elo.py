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
