# RL Trading Agent

A PPO agent that learns to trade a single stock, with a Streamlit dashboard for
training it and evaluating it on data it has never seen.

## Run it

```bash
./run.sh
```

First run creates the virtualenv and installs dependencies; after that it starts
immediately. The dashboard opens at **http://localhost:8501**.

Pass any streamlit flag through: `./run.sh --server.port 8600`.

## App flow

The dashboard does not reimplement anything — it calls the same functions the CLI
does. Three tabs, left to right, in the order you use them:

```
  Sidebar: ticker · date ranges · hyperparameters
      │
      ├─► [Data]      fetch_data()          → price + indicators, held-out window shaded
      │
      ├─► [Train]     train_agent()         → models/ppo_{TICKER}_final.zip
      │                                       models/ppo_{TICKER}_final_meta.json
      │                                       models/ppo_{TICKER}_best/best_model.zip
      │
      └─► [Evaluate]  PPO.load() + rollout  → equity curve, trade markers, metrics
                      compute_metrics()
```

**1. Data** — `fetch_data()` downloads OHLCV from yfinance and computes SMA/RSI/MACD/
Bollinger/ATR. The chart shades the reserved test window so the split is visible.

**2. Train** — "Start training" calls `train_agent()` from `train_agent.py`, the exact
function `main.py --mode train` uses. It splits the training range 80/20, builds a
`StockTradingEnv` for each half, and runs PPO. The 20% validation slice drives
`EvalCallback`, which saves the best-scoring checkpoint to `ppo_{TICKER}_best/`.
The dashboard passes a `ProgressCallback` in via `extra_callbacks`, which is what
drives the live progress bar and learning curve — training state is streamed from
inside PPO's loop, so you watch it happen rather than waiting on a blank page.

Two files are written per run: the model `.zip`, and a `_meta.json` recording the
ticker and date range it was allowed to see.

**3. Evaluate** — pick a checkpoint, and the app loads it with `PPO.load()` and rolls
it deterministically through a `StockTradingEnv` built on the **test** date range.
Results go through `compute_metrics()` from `evaluate_agent.py` (ROI, Sharpe, max
drawdown) and render as stat tiles plus three charts, with a table view and CSV export.

### How this differs from the CLI

Same training path, same metrics. Only the evaluation *loop* differs: the app uses a
local `run_episode()` rather than `evaluate_agent()`, because that function prints to
stdout and calls matplotlib's `plt.show()` — neither of which reaches a browser.
`run_episode()` is the same rollout with the output captured instead of printed.

### Streamlit's execution model

Worth knowing if you edit `app.py`: **the whole script re-runs top to bottom on every
interaction** — every slider drag, every button click. So:

- Results are stashed in `st.session_state` to survive re-runs.
- `load_data()` is wrapped in `@st.cache_data` so changing an unrelated widget does
  not re-download from yfinance.
- A button is `True` only on the run where it was clicked.

## Train/test discipline

`TEST_START` in `train_agent.py` (default `2024-01-01`) splits the timeline. Everything
from that date on is reserved for evaluation and never fetched during training. This
is enforced in three places rather than left to convention:

- `train_agent()` raises if `end_date` reaches into the test window.
- Evaluation reads `_meta.json` and warns when the eval range overlaps what the model
  trained on.
- The sidebar errors if you drag the test start date back into the training window.

The model picker also warns when the selected checkpoint was trained on a different
ticker than the one you are evaluating.

## CLI

```bash
# Train, then evaluate out-of-sample
venv/bin/python main.py --mode train --ticker LMT --timesteps 100000

# Evaluate an existing model
venv/bin/python main.py --mode evaluate --ticker LMT --model models/ppo_LMT_final

# Training curves
venv/bin/tensorboard --logdir models/tensorboard_LMT
```

## Files

| File | Role |
|---|---|
| `app.py` | Streamlit dashboard |
| `run.sh` | Launcher — venv, deps, server |
| `train_agent.py` | PPO training + `TEST_START` split enforcement |
| `evaluate_agent.py` | CLI evaluation + `compute_metrics()` |
| `stock_env.py` | Gymnasium trading environment |
| `data_fetcher.py` | yfinance download + technical indicators |
| `main.py` | CLI entry point |

## Known limitations

- **The agent does not beat buy-and-hold out-of-sample.** On LMT 2024-25 it returned
  11.03% against 12.29% for buy-and-hold (Sharpe 0.37, max drawdown −33.18%). The
  best-on-validation checkpoint did substantially worse (−9.50%), which suggests it
  fits the validation split rather than generalizing.
- **`trade_count` overcounts.** It counts any nonzero action, and with a continuous
  action space the policy essentially never emits exactly 0.0 — so it reports one
  trade per step. It should count steps where `shares_held` actually changed.
- Single ticker, long-only, no position sizing beyond `max_shares`, no slippage model.
- Not investment advice.
