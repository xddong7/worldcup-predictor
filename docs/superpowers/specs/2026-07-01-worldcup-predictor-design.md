# 2026 World Cup Score Predictor — Design Spec

- **Author**: insta360
- **Date**: 2026-07-01
- **Status**: Draft, pending user review
- **Milestone in scope**: M1 (this week, ~12-14h target)

## 1. Purpose & Success Criteria

Build a **serious probabilistic predictor** for the remaining matches of the ongoing 2026 FIFA World Cup (tournament: 2026-06-11 → 2026-07-19; today is 2026-07-01, knockout stage active).

The predictor is not a toy demo. For every remaining fixture it must output:
- 1X2 probabilities (home win / draw / away win) that sum to 1
- Top-5 most likely exact scorelines, each with a probability, plus an "other" bucket
- Expected goals for each side and the single most-likely scoreline
- Upset probability (defined explicitly in §5)
- For knockout matches, the probability each side advances (accounting for penalty shootouts)

M1 is considered successful when:
1. The Streamlit app displays predictions for every remaining 2026 WC fixture, refreshed daily.
2. A rolling walk-forward backtest on the 2022 World Cup has been run and shows the Dixon-Coles model outperforming both a uniform baseline and an Elo baseline on log-loss and RPS.
3. All tests in `tests/` pass.

M2 (out of scope for M1, listed for context in §11):
- StatsBomb open xG features
- Bayesian hierarchical variant
- Automated GitHub Actions daily refit
- 2018 + 2022 combined backtest
- Odds-market comparison

## 2. Constraints & Tensions

- **Time budget**: 10–15h this week. Full multi-source + full backtest + Bayesian would blow this out; scope is deliberately reduced (see §11 M2).
- **Data quality > model complexity**: goal is to be honestly-accurate on 1X2 and top scoreline, not to invent new methods.
- **Small samples in international football**: each nation plays ~10-20 games/year. Model choices favor pooled team-strength estimation (Dixon-Coles) over per-team ML that would overfit.
- **Tournament is ongoing**: predictions must incorporate group-stage results daily.

## 3. Project Skeleton

Location: `C:\Users\insta360\worldcup-predictor` (independent repo).

```
worldcup-predictor/
├── pyproject.toml              # uv managed
├── README.md
├── .env.example                # FOOTBALL_DATA_TOKEN=...
├── data/
│   ├── raw/                    # kaggle_matches.csv, wc2026.json snapshots
│   └── processed/              # matches.parquet (unified schema)
├── src/wcp/
│   ├── data/
│   │   ├── kaggle_loader.py
│   │   ├── footballdata.py
│   │   └── merge.py            # produces matches.parquet
│   ├── model/
│   │   ├── dixon_coles.py
│   │   └── elo.py              # baseline only
│   ├── predict/
│   │   └── outputs.py          # from score_matrix → 1X2, top-N, upset, advance
│   ├── backtest/
│   │   ├── walk_forward.py
│   │   └── metrics.py          # log_loss, rps, brier, calibration
│   └── pipeline/
│       └── daily_refit.py      # fetch → fit → write predictions/YYYY-MM-DD.json
├── predictions/                # daily snapshots, version-controlled
├── backtest/
│   └── results/                # 2022_wc.md + PNG plots from §8.5
├── app/
│   └── main.py                 # Streamlit, 3 tabs
├── scripts/
│   └── bootstrap_data.py       # one-shot: download Kaggle + fetch WC fixtures
├── team_aliases.yml            # hand-maintained name normalization
└── tests/
    ├── test_dixon_coles.py
    ├── test_predict.py
    ├── test_pipeline.py
    └── test_backtest.py
```

Design principle: each module has one responsibility. `data` produces a canonical Match table, `model` does math on it, `predict` shapes math outputs into user-facing probabilities, `pipeline` orchestrates. Modules are testable in isolation.

## 4. Dependencies (M1)

Minimal on purpose (respecting user's pace preference):

- `pandas`, `numpy`, `scipy` — Dixon-Coles fit uses `scipy.optimize.minimize` (L-BFGS-B)
- `httpx` — football-data.org client (simple, easy to mock in tests)
- `kagglehub` — one-line Kaggle dataset download
- `streamlit` + `altair` — UI + charts
- `pytest` — tests
- `python-dotenv` — API key loading
- `pyyaml` — team_aliases.yml
- `pyarrow` — parquet backend

Not in M1: StatsBomb SDK, PyMC/Stan, scikit-learn, GitHub Actions CI, Docker.

## 5. Data Pipeline

### 5.1 Sources

| Source | Role | Fetch cadence |
|---|---|---|
| Kaggle `international-football-results-from-1872-to-*` | Training history (~45k international matches) | Once, at bootstrap |
| football-data.org `/v4/competitions/WC/matches` | 2026 WC fixtures + completed results | Once per daily refit |
| StatsBomb open data | *M2 only* | — |

### 5.2 Canonical Match Schema (`data/processed/matches.parquet`)

| Column | Type | Notes |
|---|---|---|
| `match_id` | string | Stable synthetic key |
| `date` | date | UTC |
| `home_team` | string | Post-alias-normalization |
| `away_team` | string | Post-alias-normalization |
| `home_goals` | Int32 (nullable) | Null if `is_finished=False` |
| `away_goals` | Int32 (nullable) | Same |
| `tournament` | category | `WorldCup`, `WCQualifier`, `Euro`, `Friendly`, `Other` |
| `neutral` | bool | If True, no home advantage applied |
| `is_finished` | bool | False = future fixture |

### 5.3 Historical Filtering

**Keep only matches with `date >= 1994-01-01`**. Reason: pre-1994 has fragmentation events (USSR → 15 states 1991, Yugoslavia dissolution 1992, unified Germany 1990) that make old team-strength ratings incomparable to modern ones. 1994+ gives ~30 years of stable roster of nations, which is enough for a weighted-recency model.

### 5.4 Team Name Normalization

Maintain `team_aliases.yml` mapping variant forms to a canonical name:

```yaml
United States: [USA, US, "USMNT"]
South Korea: [Korea Republic, "Republic of Korea"]
North Macedonia: [Macedonia, "FYR Macedonia"]
```

Loaders normalize before merging. Unknown team names during fit **fail loud** (raise + name the offending row) — never silently drop, since a missed alias means we lose predictions for that team.

### 5.5 Bootstrap (`scripts/bootstrap_data.py`, one-shot)

1. `kagglehub.dataset_download(...)` → `data/raw/kaggle_matches.csv`
2. GET football-data `/v4/competitions/WC/matches` → `data/raw/wc2026.json`
3. Merge, dedupe, filter ≥1994, normalize names → `data/processed/matches.parquet`
4. Print stats: row count, team count, latest date

### 5.6 Daily Refit (`src/wcp/pipeline/daily_refit.py`)

1. GET football-data updated 2026 WC matches, append newly-finished ones to parquet
2. Fit Dixon-Coles on full history
3. Generate predictions for all `is_finished=False` fixtures
4. Write `predictions/YYYY-MM-DD.json` (schema in §7)
5. Streamlit reads the newest predictions file at page load

### 5.7 API Key

`.env` holds `FOOTBALL_DATA_TOKEN`. `.env` is gitignored; `.env.example` is committed with a placeholder. README documents free-tier signup at football-data.org.

## 6. Model: Dixon-Coles

### 6.1 Math

For match with home team `i`, away team `j`:

```
λ_h = exp(α_i - β_j + γ · (1 - neutral))
λ_a = exp(α_j - β_i)
```

Goal-count joint distribution with low-score correction:

```
P(H=h, A=a) = τ(h, a, λ_h, λ_a, ρ) · Poisson(h; λ_h) · Poisson(a; λ_a)
```

where `τ` adjusts the four cells (0,0), (0,1), (1,0), (1,1) per the original Dixon-Coles 1997 formulation.

### 6.2 Parameters

- Per team: `α_i` (attack), `β_i` (defense) — ~200 teams × 2 ≈ 400 params
- Global: `γ` (home advantage), `ρ` (low-score correction)
- Identifiability constraint: `Σ_i α_i = 0`

Time decay `ξ` (see §6.4) is **fixed** in M1 at `ξ = ln(2) / 365 ≈ 0.00190` per day (half-life = 1 year); cross-validated tuning is M2.

### 6.3 Weighted Log-Likelihood

```
ℒ = Σ_matches w_final(t, tournament) · log P(H=h_obs, A=a_obs)
```

Fit via `scipy.optimize.minimize(method='L-BFGS-B')`.

### 6.4 Weights

**Time-weight** (Dixon 1997 core mechanism):
```
w_time(t) = exp(-ξ · age_in_days)
```

**Tournament-weight** (extension beyond original Dixon-Coles, since friendlies have B-team lineups):
```
κ(tournament) = {
  WorldCup:    1.0
  Euro:        1.0
  WCQualifier: 0.7
  Friendly:    0.4
  Other:       0.5
}
```

Combined: `w_final = w_time · κ`.

### 6.5 Elo Baseline

`src/wcp/model/elo.py` — starting rating 1500, K=30, home advantage +100 rating points. Used **only** for:
- Backtest 1X2 baseline comparison (§8)
- Upset probability definition (§7.4)

Not fused into Dixon-Coles in M1.

### 6.6 Class Interface

```python
class DixonColes:
    def fit(self, matches: pd.DataFrame) -> None: ...
    def team_strengths(self) -> pd.DataFrame: ...
    def match_lambdas(self, home: str, away: str, neutral: bool) -> tuple[float, float]: ...
    def score_matrix(self, home: str, away: str, neutral: bool, max_goals: int = 8) -> np.ndarray: ...
```

The 9×9 `score_matrix` is the raw output; all user-facing predictions in §7 derive from it.

## 7. Prediction Outputs

### 7.1 1X2 from score_matrix

```
P(home_win) = sum over cells where h > a
P(draw)     = sum over diagonal cells h = a
P(away_win) = sum over cells where h < a
```

### 7.2 Top-N Scorelines

Flatten 9×9 matrix, sort descending, take top 5. Add an "other" bucket with the remaining probability so `Σ top5 + other = 1`.

### 7.3 Expected Goals & Most-Likely Scoreline

```
E[H] = Σ_h h · P(H=h)     # marginal expectation
E[A] = Σ_a a · P(A=a)
most_likely_score = argmax over the 9×9 matrix   # NOT round(E[H]):round(E[A])
```

### 7.4 Upset Probability

**Definition**: `upset_prob = P(lower-Elo team wins outright in regulation)`.

- "Lower Elo" is determined by pre-match Elo of both teams (from `src/wcp/model/elo.py`).
- If `|Elo_home - Elo_away| < 30`: return `null` with label "势均力敌" (evenly matched) — an upset requires an underdog.

### 7.5 Knockout Advance Probability

All remaining 2026 WC matches are knockout. A side advances if it wins in regulation OR draws and wins the penalty shootout:

```
P(home_advances) = P(home_wins_reg) + P(draw) · P_pens
```

M1 simplification: `P_pens = 0.5` (coin-flip). M2 can incorporate team penalty history.

### 7.6 Output JSON

`predictions/2026-07-01.json`:

```json
{
  "generated_at": "2026-07-01T09:00:00+08:00",
  "model": {
    "name": "dixon_coles",
    "half_life_days": 365,
    "n_train_matches": 12483
  },
  "fixtures": [
    {
      "match_id": "wc2026-r16-01",
      "date": "2026-07-04",
      "home": "France",
      "away": "Portugal",
      "neutral": true,
      "outcome": {"home_win": 0.42, "draw": 0.28, "away_win": 0.30},
      "top_scores": [
        {"score": "1-1", "prob": 0.11},
        {"score": "2-1", "prob": 0.09},
        {"score": "1-0", "prob": 0.08},
        {"score": "2-0", "prob": 0.07},
        {"score": "0-1", "prob": 0.06},
        {"score": "other", "prob": 0.59}
      ],
      "expected_goals": {"home": 1.34, "away": 1.19},
      "most_likely_score": "1-1",
      "upset": {"underdog": "Portugal", "prob": 0.34},
      "knockout_advance": {"home": 0.55, "away": 0.45}
    }
  ]
}
```

**Why write to static JSON rather than compute in Streamlit**: (1) instant page loads, (2) daily snapshots build a time-series of the model's changing beliefs, (3) same JSON can feed alternative frontends (bot, RSS) without touching model code.

## 8. Backtest (2022 World Cup, walk-forward)

### 8.1 Scope

M1 backtest is a **single tournament** (2022 Qatar, 64 matches). Adding 2018 doubles the analysis cost with diminishing returns; 2022 alone gives sample size to distinguish models on log-loss.

### 8.2 Walk-Forward Procedure

```
1. Restrict training data to date < 2022-11-20 (2022 WC first day)
2. For each match_day in [2022-11-20 ... 2022-12-18]:
   a. Refit Dixon-Coles on current known-set
   b. Predict every match happening on this match_day
   c. Store predictions
   d. Add this match_day's true results to the known-set
3. Compute metrics over the 64 stored predictions
```

### 8.3 Metrics

- **Log-loss** (1X2): `-Σ log p_true`. Standard for probabilistic classification.
- **RPS** (Ranked Probability Score): ordered-outcome-aware; penalizes "predicted away-win, home won" more than "predicted draw, home won".
- **Brier score** (1X2): MSE against one-hot true outcome.

### 8.4 Baselines

1. **Uniform**: (1/3, 1/3, 1/3). Absolute floor, log-loss ≈ 1.098.
2. **Elo**: Elo-difference through logistic to 1X2. Mid-tier baseline the model must beat.
3. **Dixon-Coles**: our model. Must beat both.

**Stop-and-debug rule**: if Dixon-Coles fails to beat Elo baseline on log-loss for 2022 WC, halt implementation and investigate (data bug, weight misconfiguration, alias miss) before proceeding to Streamlit. Do not paper over.

### 8.5 Outputs

- `backtest/results/2022_wc.md`: metrics table (rows = models, cols = log-loss / RPS / Brier)
- `backtest/results/1x2_predictions.png`: stacked-bar of each match's predicted 1X2 next to true outcome
- `backtest/results/calibration.png`: predicted vs empirical frequency binned by predicted probability
- `backtest/results/top_scoreline_hitrate.png`: how often the model's most-likely scoreline matched reality

Streamlit Tab 3 embeds these.

## 9. Streamlit UI (`app/main.py`)

Single file, three tabs.

**Tab 1 — Remaining Fixtures** (default view):
- Header: last refit timestamp + "Refit now" button
- Ordered by kickoff date ascending
- Per fixture: flag+name pair, 1X2 tri-color bar (blue/gray/red = H/D/A, width = prob), top-5 scoreline table, expected goals, most-likely scoreline, upset badge (if applicable), advance-to-next-round probabilities

**Tab 2 — Match Deep-Dive**:
- Selectable from Tab 1
- Full 9×9 score matrix as heatmap
- Derived cuts: over/under 2.5 goals, both teams to score, exact-scoreline table extended to N=20

**Tab 3 — Model Card**:
- Backtest metrics table + calibration plot + hit-rate plot from §8.5
- Top-20 team strengths (α, β) sorted, so the user can sanity-check "does Brazil have the highest attack, Italy the strongest defense?"

## 10. Error Handling

Fail loudly on incorrect state; degrade gracefully on transient network issues. Only the failure modes below are explicitly handled — everything else is out of scope (YAGNI).

| Failure | Behavior |
|---|---|
| football-data API 429 / 5xx | Reuse most-recent successful cache; UI yellow banner: "Data last updated N hours ago" |
| `FOOTBALL_DATA_TOKEN` missing | Fail-fast on startup; README points to signup |
| Kaggle download fails | Bootstrap script fails; instructions to download manually |
| Dixon-Coles optimizer non-convergence | Log warning; fall back to previous fit if available; UI banner |
| Unknown team name during fit | Raise, name the offending row, halt. User adds alias to `team_aliases.yml` |

Explicitly **not** handled: concurrent refits, multi-user auth, distributed compute, backfill of pre-1994 team-splits.

## 11. Out of Scope for M1 (Future Milestones)

- **M2**: StatsBomb open xG features fed into Dixon-Coles as offense/defense priors
- **M2**: Cross-validated `ξ` (time-decay half-life)
- **M2**: 2018 WC added to backtest; Euro 2024 as additional out-of-sample check
- **M2**: GitHub Actions daily cron for automatic refit + JSON commit
- **M2**: Team-specific penalty shootout skill (replace 0.5 coin flip)
- **M3**: Bayesian hierarchical variant (PyMC); model ensembling with market odds
- **M3**: Explicit calibration layer (isotonic / Platt over 1X2 outputs)

## 12. Testing (M1)

Minimal but covers the parts that must be correct.

`tests/test_dixon_coles.py`:
- **Mathematical correctness**: fit on 100 synthetic matches with known (α, β) and verify recovered values within 0.2 tolerance
- **Probability normalization**: any `score_matrix` sums to 1.0 (±1e-6)
- **1X2 consistency**: `P(H) + P(D) + P(A) = 1`; `P(H) + P(D) = 1 - P(A)`

`tests/test_predict.py`:
- Top-5 scorelines + "other" bucket sums to 1
- Upset probability equals sum of score-matrix cells where the lower-Elo side wins

`tests/test_pipeline.py`:
- End-to-end `daily_refit.py` on a mini fixture dataset, asserting the emitted JSON conforms to the §7.6 schema

`tests/test_backtest.py`:
- `log_loss`, `rps`, `brier` boundary values (perfect prediction = 0; uniform-forecast has known analytic values)

**Not** in M1: CI, coverage reporting, hypothesis property-based tests, mutation testing.

## 13. Open Questions / Deferred Decisions

None blocking M1 start. The following are deliberately parked and revisited in M2:
- Should `ξ` differ for World Cup vs. other tournaments?
- Should home advantage `γ` be team-specific (some nations play better away than others)?
- Fold in bookmaker closing odds as a Bayesian prior?
