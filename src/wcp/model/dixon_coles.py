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
        # free params: alpha[1:] (n-1), beta[1:] (n-1), gamma, rho  → 2*(n-1)+2
        return np.concatenate([alpha[1:], beta[1:], [gamma, rho]])

    def _unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        n = len(self.teams)
        alpha_free = x[: n - 1]
        beta_free = x[n - 1 : 2 * n - 2]
        gamma = float(x[2 * n - 2])
        rho = float(x[2 * n - 1])
        alpha0 = -alpha_free.sum()  # Σα = 0
        beta0 = -beta_free.sum()    # Σβ = 0
        alpha = np.concatenate([[alpha0], alpha_free])
        beta = np.concatenate([[beta0], beta_free])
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

        # Smart initialisation: alpha from goals scored, beta from goals conceded
        # (empirical log-rates relative to mean)
        goals_scored = np.zeros(n)
        goals_conceded = np.zeros(n)
        counts = np.zeros(n)
        for h, a, gh, ga in zip(ctx["idx_h"], ctx["idx_a"],
                                  ctx["gh"], ctx["ga"]):
            goals_scored[h] += gh
            goals_scored[a] += ga
            goals_conceded[h] += ga
            goals_conceded[a] += gh
            counts[h] += 1
            counts[a] += 1
        counts = np.maximum(counts, 1)
        mean_rate = (ctx["gh"].sum() + ctx["ga"].sum()) / (2 * len(ctx["gh"]))
        alpha_init = np.log(np.maximum(goals_scored / counts, 0.1)) - math.log(mean_rate)
        beta_init = np.log(np.maximum(goals_conceded / counts, 0.1)) - math.log(mean_rate)
        # Re-centre to satisfy sum-zero constraints
        alpha_init -= alpha_init.mean()
        beta_init -= beta_init.mean()

        # vector: alpha_free(n-1) + beta_free(n-1) + gamma + rho  → length 2*n
        x0 = np.zeros(2 * n)
        x0[: n - 1] = alpha_init[1:]
        x0[n - 1 : 2 * n - 2] = beta_init[1:]
        x0[2 * (n - 1)] = 0.3  # gamma initial
        result = minimize(
            self._neg_log_likelihood, x0,
            args=(ctx,),
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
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
