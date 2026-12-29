# Member 2 Notes — DQN Stability, Bellman Loss & Training Loop

**Branch:** `feat/m2-dqn-training`  
**Paper Reference:** Lee et al. (2019), Sections II-C, III-D, Eq. (2), Algorithm 1 (lines 21–37), Table 2.

---

## 1. Paper Defaults Preserved (Exact Baseline Parity)

All upgrades are **opt-in**, so running `train.py` with no extra flags matches the Lee et al. (2019) baseline:
- **Vanilla DQN target (Eq. 2):** $Q_{\text{target}} = r + \gamma \max_{a'} Q(s', a'; \theta^*)$
- **Loss function:** MSE (`F.mse_loss`)
- **Replay buffer:** Uniform `ReplayBuffer` (`M = 1000`, `β = 32`, update every `B = 10` steps)
- **Target network sync:** Hard copy $\theta^* \leftarrow \theta$ every `B × C = 10,000` steps

---

## 2. Optional Member 2 Upgrades Added

| Flag | Module | What It Fixes vs. 2019 Paper |
| :--- | :--- | :--- |
| `--double-dqn` | `agent/dqn_agent.py` | **Reduces Q-value overestimation:** online net $\theta$ selects $\arg\max_{a'} Q(s', a'; \theta)$, frozen target net $\theta^*$ evaluates it. |
| `--loss huber` | `agent/dqn_agent.py` | **Handles outlier returns:** Smooth L1 loss grows linearly instead of quadratically on large TD errors. |
| `--soft-tau <0..1>` | `agent/dqn_agent.py` | **Smoother target updates:** Polyak averaging $\theta^* \leftarrow \tau \theta + (1-\tau)\theta^*$ every `B` steps instead of sudden jumps every `10,000` steps. |
| `--per` (`--per-alpha`, `--per-beta-start`) | `agent/replay_buffer.py` | **Prioritized Experience Replay:** samples transitions proportional to $|\text{TD error}|^\alpha$ with normalized importance-sampling weights to focus on surprising market moves. |
| `--log-path <csv>` | `train.py` | Logs `step,avg_loss,epsilon,mean_q,buffer_size` every `--log-interval` steps for plotting loss & Q-value convergence. |
| `--save-path` / `--seed` / `--start` / `--end` | `train.py` | Reproducible apples-to-apples baseline vs. upgraded runs saved with config metadata inside the checkpoint. |

---

## 3. Unit Tests Added (`tests/test_agent.py`)

- `test_replay_buffer_wrap_around` — oldest items evicted once buffer exceeds `capacity`.
- `test_per_wrap_around_and_priority_update` — circular overwrite, normalized importance-sampling weights, and priority boost for large TD errors.
- `test_double_dqn_target_math` — exact stub verification comparing Vanilla (`10.91`) vs. Double DQN (`2.99`).
- `test_huber_loss_and_invalid_loss_type` — confirms Huber < MSE on large outlier reward and rejects invalid `loss_type`.
- `test_soft_tau_polyak_update` — exact Polyak interpolation check and range validation.
- `test_per_training_step` — end-to-end `train_step()` with PER + Double DQN + Huber + soft target update.
- `test_csv_logger_format` — verifies CSV header and row formatting.

---

## 4. Pending Task 4 (Run *After* M4 & M1 Merge into `main`)

Do **not** commit final `.pt` / `.npz` weights until M4 and M1 are merged. Once both are in `main`:

```powershell
git checkout feat/m2-dqn-training
git pull origin main
python -m unittest discover -v

# 1. Baseline run (Lee et al. 2019 vanilla DQN + MSE + hard target)
python train.py --steps 50000 --seed 42 --save-path models/dqn_baseline.pt --log-path logs/baseline_metrics.csv

# 2. Upgraded run (EXACT same tickers, dates, seed, and steps)
python train.py --steps 50000 --seed 42 --double-dqn --loss huber --soft-tau 0.005 --per --save-path models/dqn_checkpoint.pt --log-path logs/upgraded_metrics.csv

# 3. Export models/weights.npz and auto-sync api/weights.npz
python models/export_weights.py
python -m unittest discover -v
```

Then record the loss / `mean_q` comparison below, commit, and push `feat/m2-dqn-training`!

---

## 5. Likely Viva Questions (Member 2)

1. **Why did Lee et al. modify standard Experience Replay and update every `B = 10` steps?**  
   In sequential stock data, filling a `1,000`-item buffer one company at a time leaves only 1–2 companies inside it for 1,000 steps. Random `(company, day)` sampling plus updating every `B = 10` steps decorrelates minibatches across the entire stock universe.
2. **Why does Double DQN improve over vanilla DQN?**  
   Vanilla DQN uses the same `max` operator to both pick and evaluate the next action, which systematically overestimates Q-values on noisy returns. Double DQN separates selection (online net) from evaluation (target net).
3. **Why is Huber loss useful for financial RL?**  
   Even after `±20%` return clipping, occasional sharp earnings/crash jumps create huge TD errors that make MSE gradients spike; Huber behaves like MSE near zero and L1 on outliers.
