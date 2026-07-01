# 2026 世界杯比分预测器 —— 设计文档

- **作者**：insta360
- **日期**：2026-07-01
- **状态**：草稿，等待用户审阅
- **本次范围**：M1（本周内，目标 ~12-14h）

## 1. 目的与成功标准

为正在进行的 2026 FIFA 世界杯剩余比赛构建一个**严肃的概率预测器**（赛期：2026-06-11 → 2026-07-19；今天 2026-07-01，淘汰赛进行中）。

预测器不是玩具 demo。对每场剩余比赛必须输出：
- 1X2 概率（主胜 / 平 / 客胜），三者之和为 1
- Top-5 最可能确切比分，每个附概率，加一个 "其他" 桶
- 双方期望进球数，以及唯一的最可能比分
- 爆冷概率（§5 明确定义）
- 淘汰赛比赛还要输出每方晋级概率（考虑点球环节）

M1 达标条件：
1. Streamlit 应用能展示 2026 世界杯所有剩余比赛的预测，每日刷新一次
2. 在 2022 世界杯上的 rolling walk-forward 回测跑完，Dixon-Coles 模型在 log-loss 和 RPS 上打过 uniform 基线和 Elo 基线
3. `tests/` 下所有测试通过

M2 不在 M1 范围（§11 列出）：
- StatsBomb 开源 xG 特征
- 贝叶斯分层变体
- GitHub Actions 每日自动重拟
- 2018 + 2022 联合回测
- 与博彩赔率对照

## 2. 约束与张力

- **时间预算**：本周 10-15h。上全套多源 + 完整回测 + 贝叶斯会超支；范围主动做减法（M2 见 §11）
- **数据质量优先于模型复杂度**：目标是老实地准，不发明新方法
- **国际赛样本稀疏**：每国每年才 ~10-20 场。模型选型偏向池化的球队实力估计（Dixon-Coles），避免逐队 ML 过拟合
- **赛事进行中**：预测必须每日纳入新完赛的小组赛结果

## 3. 项目骨架

位置：`C:\Users\insta360\worldcup-predictor`（独立 repo）

```
worldcup-predictor/
├── pyproject.toml              # uv 管理
├── README.md
├── .env.example                # FOOTBALL_DATA_TOKEN=...
├── data/
│   ├── raw/                    # kaggle_matches.csv、wc2026.json 原始快照
│   └── processed/              # matches.parquet（统一 schema）
├── src/wcp/
│   ├── data/
│   │   ├── kaggle_loader.py
│   │   ├── footballdata.py
│   │   └── merge.py            # 生成 matches.parquet
│   ├── model/
│   │   ├── dixon_coles.py
│   │   └── elo.py              # 仅作基线
│   ├── predict/
│   │   └── outputs.py          # 从 score_matrix 派生 1X2 / top-N / 爆冷 / 晋级
│   ├── backtest/
│   │   ├── walk_forward.py
│   │   └── metrics.py          # log_loss、rps、brier、calibration
│   └── pipeline/
│       └── daily_refit.py      # 拉数据 → 拟合 → 写 predictions/YYYY-MM-DD.json
├── predictions/                # 每日快照，版本化
├── backtest/
│   └── results/                # §8.5 的 2022_wc.md + PNG 图
├── app/
│   └── main.py                 # Streamlit，三个 tab
├── scripts/
│   └── bootstrap_data.py       # 一次性：Kaggle 下载 + 拉世界杯赛程
├── team_aliases.yml            # 手工维护的队名归一化
└── tests/
    ├── test_dixon_coles.py
    ├── test_predict.py
    ├── test_pipeline.py
    └── test_backtest.py
```

设计原则：每个模块单一职责。`data` 只负责把外部数据变成规范 Match 表；`model` 只做数学；`predict` 只把数学输出整形成用户可见概率；`pipeline` 只做编排。各层可独立测试。

## 4. 依赖清单（M1）

刻意精简（尊重用户的节奏偏好）：

- `pandas`、`numpy`、`scipy` —— Dixon-Coles 拟合用 `scipy.optimize.minimize`（L-BFGS-B）
- `httpx` —— football-data.org 客户端（简单，易 mock）
- `kagglehub` —— 一行下载 Kaggle 数据集
- `streamlit` + `altair` —— UI 和图表
- `pytest` —— 测试
- `python-dotenv` —— 加载 API key
- `pyyaml` —— team_aliases.yml
- `pyarrow` —— parquet 后端

M1 不引入：StatsBomb SDK、PyMC/Stan、scikit-learn、GitHub Actions CI、Docker。

## 5. 数据管道

### 5.1 数据源

| 来源 | 作用 | 拉取时机 |
|---|---|---|
| Kaggle `international-football-results-from-1872-to-*` | 训练用历史数据（~4.5 万场国际赛） | 首次 bootstrap，只拉一次 |
| football-data.org `/v4/competitions/WC/matches` | 2026 世界杯赛程 + 已完赛结果 | 每日重拟前拉一次 |
| StatsBomb open data | *仅 M2 使用* | — |

### 5.2 统一 Match Schema（`data/processed/matches.parquet`）

| 列 | 类型 | 说明 |
|---|---|---|
| `match_id` | string | 稳定合成键 |
| `date` | date | UTC |
| `home_team` | string | 已经过 alias 归一化 |
| `away_team` | string | 已经过 alias 归一化 |
| `home_goals` | Int32（可空） | `is_finished=False` 时为空 |
| `away_goals` | Int32（可空） | 同上 |
| `tournament` | 分类 | `WorldCup`、`WCQualifier`、`Euro`、`Friendly`、`Other` |
| `neutral` | bool | 为 True 时不加主场优势 |
| `is_finished` | bool | False = 待预测 fixture |

### 5.3 历史数据过滤

**只保留 `date >= 1994-01-01` 的比赛**。原因：1994 年前有国家分裂/合并事件（1991 苏联解体成 15 国、1992 南斯拉夫解体、1990 两德统一），会让老的球队实力评分和现代不可比。1994+ 给出 ~30 年稳定国家阵营，配合时间加权模型足够。

### 5.4 队名归一化

维护 `team_aliases.yml`，把各种变体映射到规范名：

```yaml
United States: [USA, US, "USMNT"]
South Korea: [Korea Republic, "Republic of Korea"]
North Macedonia: [Macedonia, "FYR Macedonia"]
```

Loader 合并前先归一化。拟合时遇到未知队名 **fail loud**（抛异常并指名违规行）—— 绝不静默跳过，否则该队的预测会消失。

### 5.5 Bootstrap（`scripts/bootstrap_data.py`，一次性）

1. `kagglehub.dataset_download(...)` → `data/raw/kaggle_matches.csv`
2. GET football-data `/v4/competitions/WC/matches` → `data/raw/wc2026.json`
3. 合并、去重、过滤 ≥1994、归一化队名 → `data/processed/matches.parquet`
4. 打印统计：行数、球队数、最新日期

### 5.6 每日重拟（`src/wcp/pipeline/daily_refit.py`）

1. GET football-data 更新，把新完赛比赛 append 到 parquet
2. 用完整历史拟合 Dixon-Coles
3. 为所有 `is_finished=False` fixture 生成预测
4. 写 `predictions/YYYY-MM-DD.json`（§7.6 schema）
5. Streamlit 页面加载时读最新的 predictions 文件

### 5.7 API Key

`.env` 里放 `FOOTBALL_DATA_TOKEN`。`.env` 被 gitignore；`.env.example` 提交仓库并附占位符。README 记录 football-data.org 免费层注册步骤。

## 6. 模型：Dixon-Coles

### 6.1 数学形式

主队 `i` 对阵客队 `j`：

```
λ_h = exp(α_i - β_j + γ · (1 - neutral))
λ_a = exp(α_j - β_i)
```

进球数联合分布，带低比分修正：

```
P(H=h, A=a) = τ(h, a, λ_h, λ_a, ρ) · Poisson(h; λ_h) · Poisson(a; λ_a)
```

其中 `τ` 按 Dixon-Coles 1997 原始公式调整 (0,0)、(0,1)、(1,0)、(1,1) 这四格。

### 6.2 参数

- 每队：`α_i`（进攻）、`β_i`（防守）—— ~200 队 × 2 ≈ 400 个
- 全局：`γ`（主场优势）、`ρ`（低比分修正）
- 可识别性约束：`Σ_i α_i = 0`

时间衰减 `ξ`（见 §6.4）在 M1 **固定**为 `ξ = ln(2)/365 ≈ 0.00190` per day（半衰期 = 1 年）；交叉验证选参数是 M2。

### 6.3 加权对数似然

```
ℒ = Σ_matches w_final(t, tournament) · log P(H=h_obs, A=a_obs)
```

拟合用 `scipy.optimize.minimize(method='L-BFGS-B')`。

### 6.4 权重

**时间权重**（Dixon 1997 核心机制）：
```
w_time(t) = exp(-ξ · age_in_days)
```

**赛事权重**（原论文没有，因为友谊赛常派 B 队，信噪比低，我扩展的）：
```
κ(tournament) = {
  WorldCup:    1.0
  Euro:        1.0
  WCQualifier: 0.7
  Friendly:    0.4
  Other:       0.5
}
```

合并：`w_final = w_time · κ`。

### 6.5 Elo 基线

`src/wcp/model/elo.py` —— 起始 1500 分，K=30，主场 +100 rating 分。**仅**用于：
- 回测的 1X2 基线对照（§8）
- 爆冷概率定义（§7.4）

M1 不融合进 Dixon-Coles。

### 6.6 类接口

```python
class DixonColes:
    def fit(self, matches: pd.DataFrame) -> None: ...
    def team_strengths(self) -> pd.DataFrame: ...
    def match_lambdas(self, home: str, away: str, neutral: bool) -> tuple[float, float]: ...
    def score_matrix(self, home: str, away: str, neutral: bool, max_goals: int = 8) -> np.ndarray: ...
```

9×9 的 `score_matrix` 是原始输出；§7 里所有用户可见预测都从它派生。

## 7. 预测输出

### 7.1 从 score_matrix 到 1X2

```
P(home_win) = 所有 h > a 的格子求和
P(draw)     = 对角线 h = a 求和
P(away_win) = 所有 h < a 的格子求和
```

### 7.2 Top-N 比分

把 9×9 矩阵 flatten、降序、取前 5。附加一个 "other" 桶盛剩余概率，使 `Σ top5 + other = 1`。

### 7.3 期望进球 与 最可能比分

```
E[H] = Σ_h h · P(H=h)         # 边缘期望
E[A] = Σ_a a · P(A=a)
most_likely_score = argmax(9×9 矩阵)     # 不是 round(E[H]):round(E[A])
```

### 7.4 爆冷概率

**定义**：`upset_prob = P(Elo 较低方在常规时间内取胜)`

- "Elo 较低" 用赛前 Elo 判定（来自 `src/wcp/model/elo.py`）
- 如 `|Elo_home - Elo_away| < 30`：返回 `null` + 显示 "势均力敌"—— 没有 underdog 就没有 upset

### 7.5 淘汰赛晋级概率

2026 世界杯剩下的都是淘汰赛。一方晋级 = 90 分钟内取胜 或 平局后点球战胜出：

```
P(home_advances) = P(home_wins_reg) + P(draw) · P_pens
```

M1 简化：`P_pens = 0.5`（五五开）。M2 可以纳入球队点球历史。

### 7.6 输出 JSON

`predictions/2026-07-01.json`：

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

**为什么写静态 JSON 而不是让 Streamlit 现算**：(1) 每日一份，Streamlit 只读 → 页面秒开；(2) `predictions/` 里的所有历史快照留档 → 可看 "模型改口了没" 的时间序列；(3) 同一份 JSON 之后接微信推送/RSS/其他前端都不用改模型代码。

## 8. 回测（2022 世界杯，walk-forward）

### 8.1 范围

M1 回测**单届** 2022 卡塔尔世界杯（64 场）。加 2018 会翻倍分析成本但收益递减；单届 2022 的样本足以在 log-loss 上区分模型。

### 8.2 Walk-Forward 流程

```
1. 训练数据限制在 date < 2022-11-20（世界杯首日）
2. 对每个 match_day ∈ [2022-11-20 ... 2022-12-18]:
   a. 在当前 known-set 上重拟 Dixon-Coles
   b. 预测该 match_day 的每场比赛
   c. 存下预测
   d. 把该 match_day 的真实结果加入 known-set
3. 在存下的 64 场预测上算指标
```

### 8.3 指标

- **Log-loss**（1X2）：`-Σ log p_true`。概率分类标准指标
- **RPS**（Ranked Probability Score）：有序结果专用；"预测客胜但主胜" 惩罚重于 "预测平局但主胜"
- **Brier score**（1X2）：概率与 one-hot 真值的 MSE

### 8.4 基线

1. **Uniform**：(1/3, 1/3, 1/3)。绝对下限，log-loss ≈ 1.098
2. **Elo**：Elo 差经 logistic 映射到 1X2。模型必须打过的中等基线
3. **Dixon-Coles**：我们的模型。必须打过前两者

**Stop-and-debug 规则**：如 Dixon-Coles 在 2022 世界杯上 log-loss 打不过 Elo 基线，停下调查（数据 bug / 权重配错 / alias 漏了），不能装看不见继续做 Streamlit。

### 8.5 输出

- `backtest/results/2022_wc.md`：指标表（行=模型，列=log-loss / RPS / Brier）
- `backtest/results/1x2_predictions.png`：每场预测 1X2 分布与真实结果并列的堆叠柱状图
- `backtest/results/calibration.png`：按预测概率分箱后的 预测概率 vs 实际频率
- `backtest/results/top_scoreline_hitrate.png`：模型最可能比分猜中了几场

Streamlit 的 Tab 3 内嵌这些内容。

## 9. Streamlit UI（`app/main.py`）

单文件，三个 tab。

**Tab 1 — 剩余赛程**（默认页）：
- 顶部：最近一次拟合时间戳 + "立即重拟" 按钮
- 按比赛日期升序排列
- 每场展示：队旗+队名对、1X2 三色横条（蓝/灰/红=主/平/客，宽=概率）、Top-5 比分表、期望进球、最可能比分、爆冷徽章（如适用）、晋级概率

**Tab 2 — 单场深挖**：
- 从 Tab 1 选一场跳来
- 完整 9×9 score matrix 热力图
- 派生切面：大小 2.5 球、双方均进球、精确比分表扩到 N=20

**Tab 3 — 模型档案**：
- §8.5 的回测指标表 + calibration 图 + 命中率图
- 当前 Dixon-Coles 拟合的 top-20 队伍 α/β 排序，让用户能验证 "巴西进攻最强、意大利防守最强" 这种直觉

## 10. 错误处理

状态错误 fail loud；网络瞬断优雅降级。只处理下表列出的失败模式，其他 YAGNI。

| 失败情况 | 处理 |
|---|---|
| football-data API 429 / 5xx | 用最近一次成功的缓存；UI 顶部黄条 "数据最后更新 N 小时前" |
| `FOOTBALL_DATA_TOKEN` 缺失 | 启动脚本 fail-fast；README 引导注册 |
| Kaggle 下载失败 | Bootstrap 脚本 fail；引导手动下 |
| Dixon-Coles 优化不收敛 | log warning；如有上次拟合则兜底；UI 顶部提示 |
| 拟合时遇到未知队名 | 抛异常，指名违规行，停止。用户加 alias 到 `team_aliases.yml` |

**不处理**：并发拟合、多用户认证、分布式、pre-1994 分裂国家回填。

## 11. M1 范围之外（后续里程碑）

- **M2**：把 StatsBomb 开源 xG 作为进攻/防守先验灌进 Dixon-Coles
- **M2**：交叉验证选 `ξ`（时间衰减半衰期）
- **M2**：回测加入 2018 世界杯；Euro 2024 做额外样本外检验
- **M2**：GitHub Actions cron 每日自动重拟 + JSON 提交
- **M2**：队伍特异的点球胜率（替换 0.5 五五开）
- **M3**：贝叶斯分层变体（PyMC）；与市场赔率的模型集成
- **M3**：显式校准层（isotonic / Platt 加到 1X2 输出后）

## 12. 测试（M1）

最小但覆盖必须正确的部分。

`tests/test_dixon_coles.py`：
- **数学正确性**：在 100 场合成数据（已知 α, β）上拟合，恢复出的值应在 tolerance 0.2 内
- **概率归一**：任意 `score_matrix` 求和 = 1.0（±1e-6）
- **1X2 一致性**：`P(H) + P(D) + P(A) = 1`；`P(H) + P(D) = 1 - P(A)`

`tests/test_predict.py`：
- Top-5 比分 + "other" 桶求和 = 1
- 爆冷概率 = Elo 较低方获胜格子的概率之和

`tests/test_pipeline.py`：
- 在 mini fixture 数据集上端到端跑一次 `daily_refit.py`，断言输出 JSON 符合 §7.6 schema

`tests/test_backtest.py`：
- `log_loss` / `rps` / `brier` 的边界值（完美预测=0；uniform forecast 有已知解析值）

**M1 不做**：CI、覆盖率报告、hypothesis property-based 测试、mutation testing。

## 13. 悬而未决 / 有意推迟

M1 启动没有阻塞项。以下有意推迟到 M2 讨论：
- `ξ` 是否要按赛事类型不同？
- 主场优势 `γ` 是否要按队伍不同（有些国家客场比主场强）？
- 是否把博彩收盘赔率作为贝叶斯先验融入？
