import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from data_fetcher import fetch_data
from stock_env import StockTradingEnv
from train_agent import TEST_START
import argparse


def compute_metrics(history, initial_capital, trading_days=252):
    """
    Risk-adjusted performance from an episode history.

    ROI on its own can't tell a good strategy from a lucky leveraged one, so this
    also reports volatility-scaled return and worst peak-to-trough loss.
    """
    net_worth = pd.Series([h['net_worth'] for h in history], dtype=float)
    returns = net_worth.pct_change().dropna()

    roi = (net_worth.iloc[-1] - initial_capital) / initial_capital * 100

    # Annualized Sharpe, risk-free rate assumed 0
    if len(returns) > 1 and returns.std() > 0:
        sharpe = returns.mean() / returns.std() * np.sqrt(trading_days)
    else:
        sharpe = 0.0

    running_max = net_worth.cummax()
    max_drawdown = ((net_worth - running_max) / running_max).min() * 100

    # Count executed trades, not requested ones. The action is continuous, so it is
    # almost never exactly 0.0 - counting nonzero actions reports one trade per step
    # even when no shares moved.
    traded = [h.get('shares_traded', 0) for h in history]
    buys = sum(1 for s in traded if s > 0)
    sells = sum(1 for s in traded if s < 0)
    shares_turnover = sum(abs(s) for s in traded)

    return {
        'final_net_worth': float(net_worth.iloc[-1]),
        'roi': float(roi),
        'sharpe': float(sharpe),
        'max_drawdown': float(max_drawdown),
        'trade_count': int(buys + sells),
        'buys': int(buys),
        'sells': int(sells),
        'shares_turnover': int(shares_turnover),
        'steps': len(history),
    }


def _check_leakage(model_path, start_date):
    """Warn if the evaluation window overlaps the range the model was trained on."""
    meta_path = f"{model_path}_meta.json"
    if not os.path.exists(meta_path):
        if start_date < TEST_START:
            print(f"WARNING: evaluating from {start_date}, which is before the reserved "
                  f"test window ({TEST_START}). Results may be in-sample.\n")
        return
    with open(meta_path) as f:
        meta = json.load(f)
    if start_date <= meta['train_end']:
        print(f"WARNING: this model trained on {meta['ticker']} through {meta['train_end']}, "
              f"but evaluation starts {start_date}. The overlap makes these results "
              f"in-sample and optimistic.\n")


def evaluate_agent(model_path, ticker='LMT', start_date=TEST_START, end_date='2025-12-31'):
    """
    Evaluate a trained agent on out-of-sample test data
    """
    _check_leakage(model_path, start_date)

    # Load test data
    print(f"Fetching test data for {ticker} from {start_date} to {end_date}...")
    test_data = fetch_data(ticker, start=start_date, end=end_date)

    # Create environment
    env = StockTradingEnv(test_data)

    # Load the trained model
    print(f"Loading model from {model_path}...")
    model = PPO.load(model_path)

    # Run evaluation with debugging
    print("Evaluating agent...\n")
    obs, _ = env.reset()
    done = False

    total_reward = 0
    step_count = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)

        step_count += 1
        total_reward += reward
        if step_count % 20 == 0:
            print(f"[Step {step_count:>4}] | Action: {action[0]:>6.3f} | Reward: {reward:>8.5f} | Total: {total_reward:>9.5f}")

        env.render()

        if done or truncated:
            break

    # Baseline comparison: Buy and Hold strategy
    initial_price = float(test_data.iloc[0]['Close'])
    final_price = float(test_data.iloc[-1]['Close'])
    initial_capital = env.initial_balance
    shares_bought = initial_capital / initial_price
    buy_hold_value = shares_bought * final_price

    metrics = compute_metrics(env.history, initial_capital)
    roi_buy_hold = (buy_hold_value - initial_capital) / initial_capital * 100

    print("\n" + "=" * 40)
    print("           PERFORMANCE SUMMARY")
    print("=" * 40)
    print(f"Period                   : {start_date} to {end_date}")
    print(f"Initial Capital          : ${initial_capital:,.2f}")
    print(f"Agent Final Net Worth    : ${metrics['final_net_worth']:,.2f}")
    print(f"Agent ROI                : {metrics['roi']:6.2f}%")
    print(f"Agent Sharpe (annualized): {metrics['sharpe']:6.2f}")
    print(f"Agent Max Drawdown       : {metrics['max_drawdown']:6.2f}%")
    print(f"Trades Executed          : {metrics['trade_count']} over {metrics['steps']} steps "
          f"({metrics['buys']} buys / {metrics['sells']} sells)")
    print(f"Buy & Hold Final Value   : ${buy_hold_value:,.2f}")
    print(f"Buy & Hold ROI           : {roi_buy_hold:6.2f}%")
    print(f"Outperformance           : {metrics['roi'] - roi_buy_hold:6.2f}%")

    # Save evaluation history
    pd.DataFrame(env.history).to_csv('evaluation_results.csv', index=False)

    # Plot performance
    env.plot_performance()

    return env.history

def main():
    parser = argparse.ArgumentParser(description='Evaluate a trained trading agent')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--ticker', type=str, default='LMT', help='Stock ticker symbol')
    parser.add_argument('--start', type=str, default=TEST_START, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default='2025-12-31', help='End date (YYYY-MM-DD)')

    args = parser.parse_args()
    evaluate_agent(args.model, args.ticker, args.start, args.end)

if __name__ == "__main__":
    main()
