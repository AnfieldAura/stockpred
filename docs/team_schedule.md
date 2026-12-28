# Team Schedule & Antigravity Task Prompts (`stockpred`)

A practical **4-phase schedule** for 4 members working simultaneously on Git branches to reproduce and improve upon **Lee et al. (2019)** (*IEEE Access*, Vol. 7, pp. 167260–167277).

---

## 0. One-Time Setup (Team Lead — 10 min)

```powershell
git remote add origin https://github.com/AnfieldAura/stockpred.git
git push -u origin main
```

In GitHub → **Settings → Branches**, protect `main` (require Pull Request + green `CI` check before merging).  
In Vercel → **`stockpred` → Settings → Git**, connect the GitHub repo for automatic deploys & PR previews.

Every member runs on their own laptop:

```powershell
git clone https://github.com/AnfieldAura/stockpred.git
cd stockpred
pip install -r requirements-dev.txt
git checkout -b <your-branch-name>
```

---

## 1. Timeline Overview (4-Day Sprint — adjust pacing as needed)

| Phase | When | Focus | Output |
| :--- | :--- | :--- | :--- |
| **Phase 1: Baseline & Design** | Day 1 | Clone, run tests (`11/11`), read assigned paper sections, agree on interfaces | Every branch created, `python -m unittest discover -v` green |
| **Phase 2: Parallel Build** | Day 2 | Each member builds their core task + **1 upgrade over 2019** using the Antigravity prompts below | Feature commits pushed to each branch (CI green) |
| **Phase 3: Ordered Merge & Training** | Day 3 | Merge PRs in order: **`M4` → `M1` → `M2` → `M3`**; **only M2** runs final training & exports `weights.npz` | Single unified `main` with baseline vs. upgraded results |
| **Phase 4: Compare, Deploy & Rehearse** | Day 4 | Apples-to-apples ablation table (`ζ = 0.0%, 0.1%, 0.2%`), Vercel prod deploy, final slides & viva dry run | Live URL + report + 4-part presentation |

---

## 2. Branch Ownership & No-Conflict Rules

| Member | Branch | Files You Own | Do NOT Edit |
| :--- | :--- | :--- | :--- |
| **M1** | `feat/m1-rl-reward-policy` | `agent/dqn_agent.py` *(policy, reward, epsilon)*, `train.py` *(action/reward loop)*, `tests/test_agent.py` *(reward tests)* | `models/*.pt`, `*.npz`, `api/`, `public/`, `data/`, `portfolio/` |
| **M2** | `feat/m2-dqn-training` | `agent/replay_buffer.py`, `agent/dqn_agent.py` *(`train_step`)*, `train.py` *(loop, logging, save)*, `tests/test_agent.py` *(training tests)*, **final `.pt` & `.npz` weights** | `api/`, `public/`, `data/`, `representation/`, `portfolio/` |
| **M3** | `feat/m3-portfolio-ui` | `portfolio/backtester.py`, `evaluate.py`, `api/index.py`, `public/index.html`, `tests/test_backtester.py`, `vercel.json`, `.github/workflows/ci.yml` | `agent/`, `train.py`, `data/`, `models/` *(wait for M2's weights)* |
| **M4** | `feat/m4-data-cnn` | `data/`, `representation/`, `models/cnn_dqn.py`, `models/numpy_cnn.py`, `models/export_weights.py`, `tests/test_chart_builder.py`, `tests/test_preprocessor.py`, `tests/test_model.py`, `tests/test_numpy_parity.py` | `agent/`, `train.py`, `api/`, `public/`, `portfolio/` |

> **Golden Rule:** Never push directly to `main`. Only **M2** commits updated `models/dqn_checkpoint.pt`, `models/weights.npz`, and `api/weights.npz` (using `python models/export_weights.py`).

---

## 3. Member-by-Member Schedule & Copy-Paste Antigravity Prompts

Each member opens this repo in Antigravity on their own branch and pastes the prompts **one step at a time**.

---

### Member 1 — RL Formulation, Reward Shaping & Exploration Policy
**Branch:** `feat/m1-rl-reward-policy`  
**Paper Sections:** Sec. I, II-B, III-D, Eq. (3), Alg. 1 (lines 4–20), Table 2

**Daily Checklist:**
- **Day 1:** Run tests; review `compute_reward`, `select_action_idx`, `get_action_value`, `decay_epsilon` in `agent/dqn_agent.py` and lines 90–115 of `train.py`.
- **Day 2:** Fix `epsilon_decay` mismatch (`0.99999` vs `0.999999`), add **optional risk-adjusted reward mode**, add unit tests for `P = 0, 0.05, 0.1` and risk-adjusted mode.
- **Day 3:** Open PR **after M4 merges**; hand off exact reward formula & config flags to M2.
- **Day 4:** Prepare slides covering Q-learning vs. supervised learning, Eq. (3), why $a^c_{t-1}$ is needed, and your `P` / reward-mode comparison.

**Prompt 1 (Day 1 — Understand & Audit):**
```text
I am Member 1 on branch feat/m1-rl-reward-policy in this stockpred repo.
Read agent/dqn_agent.py, train.py, and tests/test_agent.py.
Explain the reward formula Eq. (3), why previous action a_{t-1} is needed, how epsilon-greedy works, and spot the epsilon_decay mismatch between agent/dqn_agent.py (0.999999) and train.py (0.99999).
Do not edit any files yet.
```

**Prompt 2 (Day 2 — Implement & Test):**
```text
On branch feat/m1-rl-reward-policy, do NOT edit models/, api/, public/, data/, portfolio/, or train_step() in agent/dqn_agent.py (owned by Member 2).
Keep existing method signatures (select_action_idx, get_action_value, compute_reward, decay_epsilon) backward-compatible.
1. Make epsilon_decay configurable from train.py CLI (--epsilon-decay, default matching budget or 0.999999 for paper mode).
2. Add an optional risk-adjusted reward mode in compute_reward (e.g., --reward-mode paper|risk_adjusted, keeping paper Eq. 3 as the default) that penalizes downside volatility/large negative swings.
3. Add unit tests in tests/test_agent.py for P=0, P=0.05, P=0.1, epsilon decay bounds, and the risk-adjusted reward mode.
4. Run `python -m unittest discover -v` and confirm all tests pass.
```

**Prompt 3 (Day 4 — Presentation & Viva Prep):**
```text
Create docs/m1_reward_policy_notes.md summarizing our RL formulation, Eq. (3), epsilon-greedy schedule, paper vs. risk-adjusted reward trade-offs, and 3 likely viva questions with crisp answers.
```

---

### Member 2 — DQN Stability, Bellman Loss & Training Loop
**Branch:** `feat/m2-dqn-training`  
**Paper Sections:** Sec. II-C, III-D, Eq. (2), Alg. 1 (lines 21–37), Table 2

**Daily Checklist:**
- **Day 1:** Run tests; inspect `agent/replay_buffer.py`, `train_step()` in `agent/dqn_agent.py`, and checkpointing in `train.py`.
- **Day 2:** Add **Double DQN (`--double-dqn`)** and **Huber/SmoothL1 loss (`--loss mse|huber`)** options (keeping paper Vanilla DQN + MSE as default for fair comparison!) plus CSV/console logging of loss, epsilon, and mean Q-values.
- **Day 3:** Merge **after M1** (`git pull origin main` into your branch first, resolve any small conflict in `agent/dqn_agent.py` or `train.py`). Train **both** (a) Paper Baseline and (b) Upgraded Double DQN + Huber on the **exact same dataset & steps**. Export final weights with `python models/export_weights.py` (syncs `api/weights.npz`).
- **Day 4:** Prepare slides covering Bellman Eq. (2), modified experience replay (`M=1000`, `B=10`), target freezing (`B×C=10,000`), and loss/Q-value convergence plots.

**Prompt 1 (Day 1 — Understand & Audit):**
```text
I am Member 2 on branch feat/m2-dqn-training in this stockpred repo.
Read agent/replay_buffer.py, agent/dqn_agent.py, train.py, and tests/test_agent.py.
Explain how modified experience replay, update interval B=10, target sync B*C=10000, and Bellman MSE loss Eq. (2) prevent divergence in Lee et al. (2019).
Do not edit any files yet.
```

**Prompt 2 (Day 2 — Implement Double DQN + Huber + Logging):**
```text
On branch feat/m2-dqn-training, only edit agent/replay_buffer.py, train_step() in agent/dqn_agent.py, logging/CLI/save logic in train.py, and training tests in tests/test_agent.py. Do NOT touch api/, public/, data/, representation/, or portfolio/.
1. Keep paper defaults intact (vanilla DQN + MSE loss), and add flags/args: --double-dqn (Double DQN target: select argmax action with online_net, evaluate with target_net) and --loss mse|huber (SmoothL1Loss).
2. Add lightweight CSV logging (--log-path) recording step, avg_loss, epsilon, mean_q, and buffer_size every N steps.
3. Add unit tests verifying Double DQN target math, Huber loss mode, and replay buffer wrap-around capacity.
4. Run `python -m unittest discover -v` and confirm all tests pass.
```

**Prompt 3 (Day 3 — After M1 & M4 Merge: Train & Export):**
```text
First run `git pull origin main` and ensure all tests pass.
Run two apples-to-apples training runs on the exact same tickers, date range, seed, and step count:
1. Baseline: vanilla DQN + MSE + paper reward -> save to models/dqn_baseline.pt
2. Upgraded: --double-dqn --loss huber (+ M1's reward option if ready) -> save to models/dqn_checkpoint.pt
Log both training curves, run `python models/export_weights.py` to export models/weights.npz and sync api/weights.npz, and run `python -m unittest discover -v`.
```

---

### Member 3 — Portfolio Theory, Evaluation, API, UI & Deployment
**Branch:** `feat/m3-portfolio-ui`  
**Paper Sections:** Sec. IV-A–E, V, Alg. 2–3, Tables 3–8

**Daily Checklist:**
- **Day 1:** Run tests + `python run_local.py`; audit `portfolio/backtester.py`, `evaluate.py`, `api/index.py`, `public/index.html`, `vercel.json`, and `.github/workflows/ci.yml`.
- **Day 2:**
  - In `portfolio/backtester.py` / `evaluate.py`: add optional **risk-free rate** for Sharpe, **market correlation (`Cor`)**, **trades/stock/year (`TR#`)**, **`10,000`-sim random-portfolio Z-score test** (Table 6), and an optional **confidence threshold `τ`** (`|Q_L − Q_S| > τ`) to reduce turnover/fees.
  - In `public/index.html`: fix `"% Confidence"` → `"Signal Strength (Q_L − Q_S)"` (since Q-values are unbounded action values, not probabilities!), and add a clean educational disclaimer footer.
  - In `api/index.py`: add lightweight **in-memory TTL caching** (e.g., 5–15 min per ticker) so repeated searches don't spam Yahoo Finance.
- **Day 3:** Merge **last** (after M2's weights land on `main`); run side-by-side evaluation comparing **Baseline vs. Upgraded** at `ζ = 0.0%, 0.1%, 0.2%, 0.3%`.
- **Day 4:** Deploy final `main` to Vercel (`npx.cmd vercel@59.11.7 --prod`), verify `https://stockpred-khaki.vercel.app` on laptop + phone, and own the live demo + limitations slide (bid-ask spreads, fees, SEBI/SEC disclaimer).

**Prompt 1 (Day 1 — Understand & Audit):**
```text
I am Member 3 on branch feat/m3-portfolio-ui in this stockpred repo.
Read portfolio/backtester.py, evaluate.py, api/index.py, public/index.html (lines around Confidence/Q-values), vercel.json, and .github/workflows/ci.yml.
Audit how Algorithm 2 (Market Neutral), Algorithm 3 (Top/Bottom K), transaction cost zeta, API endpoints, and UI signal display compare to Lee et al. (2019).
Do not edit any files yet.
```

**Prompt 2 (Day 2 — Backtest, Stats & API/UI Upgrades):**
```text
On branch feat/m3-portfolio-ui, do NOT edit agent/, train.py, data/, representation/, or models/.
1. In portfolio/backtester.py and evaluate.py:
   - Add optional risk_free_rate_annual (default 0.0) to Sharpe calculation.
   - Compute average annual trades per stock (TR#) and correlation with average market return (Cor).
   - Add a Monte Carlo random-portfolio Z-score test (--zscore-sims, default 1000 for speed, configurable to 10000).
   - Add an optional turnover-reducing threshold filter (--min-signal-tau) for Top/Bottom K or Market Neutral weights.
   - Support evaluating multiple checkpoints side-by-side at zeta = 0.0, 0.1%, 0.2%, 0.3%.
2. In api/index.py: add a small thread-safe in-memory TTL cache (e.g. 10 minutes per ticker, capped at 100 entries) so repeated queries avoid Yahoo rate limits. Keep response schema backward-compatible.
3. In public/index.html: replace the misleading "% Confidence" label next to (Q_Long - Q_Short) with "Signal Strength" (e.g. Q_L - Q_S value), and add a compact footer noting results are for educational use only (not financial advice).
4. Update tests/test_backtester.py for the new metrics, validate public/index.html inline JS with `node --check`, and run `python -m unittest discover -v`.
```

**Prompt 3 (Day 3 — Final Evaluation & Deploy):**
```text
Pull latest main (with M2's baseline & upgraded checkpoints), run evaluate.py on BOTH checkpoints over the exact same out-of-sample period and zeta = 0.0, 0.001, 0.002, 0.003, and write a crisp comparison table to docs/results_comparison.md.
Also check that api/index.py and public/index.html work cleanly via `python run_local.py`.
```

---

### Member 4 — Data Pipeline, Chart Representation & CNN/NumPy Engine
**Branch:** `feat/m4-data-cnn`  
**Paper Sections:** Sec. I, II-A, III-A/B/C, IV-G, Eq. (1), Table 1, Table 10

**Daily Checklist:**
- **Day 1:** Run tests; review `data/fetcher.py`, `data/preprocessor.py`, `representation/chart_builder.py`, `models/cnn_dqn.py`, `models/numpy_cnn.py`, and `models/export_weights.py`.
- **Day 2:**
  - Add **80/20 train/validation split helper** and **Table 1-style dataset summary script** (`Com#`, `N`, `Data#`, `Avg`, `Std`, `ExcessRate`).
  - Add configurable **stock-universe presets** (e.g., `us15`, `us50`, `india_nifty50`) while keeping existing defaults intact so M1/M2 aren't broken.
  - Add optional **compact CNN ablation architectures** from paper Table 10 (`L6 8×16`, `L6 32×64`, `L4 16×32`) in `models/cnn_dqn.py` (keeping `L6 16×32` default!) + layer-by-layer parameter summary.
- **Day 3:** **Merge FIRST** into `main` so M1, M2, and M3 inherit your clean data utilities and model definitions. Coordinate immediately with M3 if you ever change chart input channels or `export_weights.py` keys.
- **Day 4:** Prepare slides covering EMH vs. technical analysis, Eq. (1), rolling `32×32` binary chart encoding, `L6 16×32` layer math (`111,219` params, BatchNorm before ReLU, no Softmax), Table 10 overfitting insight, and pure-NumPy `< 1e-5` parity (`413 KB`).

**Prompt 1 (Day 1 — Understand & Audit):**
```text
I am Member 4 on branch feat/m4-data-cnn in this stockpred repo.
Read data/fetcher.py, data/preprocessor.py, representation/chart_builder.py, models/cnn_dqn.py, models/numpy_cnn.py, models/export_weights.py, and their 4 unit test files.
Summarize the exact tensor shapes, layer parameter counts (total 111,219), how look-ahead bias is avoided in chart_builder.py, and how numpy_cnn.py matches PyTorch.
Do not edit any files yet.
```

**Prompt 2 (Day 2 — Data Stats, Universe Presets & Table 10 Variants):**
```text
On branch feat/m4-data-cnn, do NOT edit agent/, train.py, api/, public/, or portfolio/, and do NOT break existing default function signatures or commit .pt/.npz binaries.
1. In data/preprocessor.py (or a small helper in data/): add compute_dataset_stats(returns_raw, returns_neutralized) returning Table-1 metrics (num_stocks, num_rows, avg_return, std_return, excess_rate_over_20pct) and an 80/20 chronological train/val split helper.
2. In data/fetcher.py: add named ticker universe presets (US_15, US_TECH_EXTRA, INDIA_NIFTY_SAMPLE) without changing existing fetch_stock_data/filter_liquid_stocks signatures.
3. In models/cnn_dqn.py: keep CNNDQNAgent() default identically equal to L6 16x32 (111,219 params), and add an optional architecture param/factory supporting Table 10 ablation variants (L6_8x16, L6_16x32, L6_32x64, L4_16x32).
4. Add unit tests for dataset stats, 80/20 split, and forward-pass shapes of the new architecture variants.
5. Run `python -m unittest discover -v` and confirm all tests pass including PyTorch vs NumPy parity.
```

**Prompt 3 (Day 4 — Presentation Notes):**
```text
Create docs/m4_data_cnn_notes.md with the Table-1-style dataset summary, layer-by-layer shape & parameter table for L6 16x32 (and ablation sizes), why there is no Softmax, and 3 likely viva questions with crisp answers.
```

---

## 4. Final Merge Checklist (Day 3)

1. `feat/m4-data-cnn` → PR → CI green → **Merge 1st**
2. `feat/m1-rl-reward-policy` → PR → CI green → **Merge 2nd**
3. `feat/m2-dqn-training` → `git pull origin main` → resolve any conflict in `agent/dqn_agent.py` or `train.py` → train baseline + upgraded → `python models/export_weights.py` → PR → CI green → **Merge 3rd**
4. `feat/m3-portfolio-ui` → `git pull origin main` → run side-by-side `evaluate.py` → PR → CI green → **Merge 4th**
5. Everyone runs:
   ```powershell
   git checkout main
   git pull origin main
   python -m unittest discover -v
   ```
6. Deploy final `main` to Vercel (`npx.cmd vercel@59.11.7 --prod`) and test `https://stockpred-khaki.vercel.app` on both desktop and phone.
