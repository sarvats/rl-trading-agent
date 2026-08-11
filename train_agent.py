import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import json
import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from data_fetcher import fetch_data
from stock_env import StockTradingEnv
import pandas as pd
import numpy as np

# Everything from TEST_START onwards is reserved as an out-of-sample test set and
# must never be fetched during training. evaluate_agent() defaults to this window.
TEST_START = '2024-01-01'

def train_agent(ticker='LMT', start_date='2018-01-01', end_date='2023-12-31',
                total_timesteps=100000, save_path="models"):
    """
    Train a trading agent

    start_date/end_date bound the data the model is allowed to see. The last 20% of
    that range is held out as a validation split for model selection (EvalCallback);
    it is still 'seen' in the sense that the best checkpoint is chosen on it, so the
    honest performance number comes from evaluate_agent() on a later date range.
    """
    if end_date >= TEST_START:
        raise ValueError(
            f"Training end_date ({end_date}) overlaps the reserved test window "
            f"starting {TEST_START}. Training on it would make evaluation in-sample. "
            f"Use an earlier end_date, or move TEST_START if you intend to re-partition."
        )

    os.makedirs(save_path, exist_ok=True)

    print(f"Fetching data for {ticker}...")
    data = fetch_data(ticker, start=start_date, end=end_date)

    # Split data: 80% train, 20% validation
    train_size = int(len(data) * 0.8)
    train_data = data.iloc[:train_size].copy()
    val_data = data.iloc[train_size:].copy()

    print(f"Train: {train_data.iloc[0]['Date'].date()} -> {train_data.iloc[-1]['Date'].date()} ({len(train_data)} days)")
    print(f"Val:   {val_data.iloc[0]['Date'].date()} -> {val_data.iloc[-1]['Date'].date()} ({len(val_data)} days)")

    # Create environments
    env = StockTradingEnv(train_data)
    # Create a separate monitor-wrapped environment for evaluation
    eval_env = Monitor(StockTradingEnv(val_data), filename=os.path.join(save_path, f"{ticker}_eval_log"))

    # Add debug logging to verify rewards
    print("Testing environments:")
    train_obs, _ = env.reset()
    eval_obs, _ = eval_env.reset()
    print(f"Training observation shape: {train_obs.shape}")
    print(f"Eval observation shape: {eval_obs.shape}")

    # Test a step in each environment
    train_action = [0.1]  # Small buy action
    eval_action = [0.1]   # Same action
    _, train_reward, _, _, _ = env.step(train_action)
    _, eval_reward, _, _, _ = eval_env.step(eval_action)
    print(f"Test step - Training reward: {train_reward}, Eval reward: {eval_reward}")

    # Reset environments
    env.reset()
    eval_env.reset()
    
    model_path = os.path.join(save_path, f"ppo_{ticker}")
    
    # Create evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{model_path}_best",
        log_path=f"{model_path}_logs",
        eval_freq=1000,
        deterministic=True,
        render=False
    )
    
    # ... [rest of the function]
    
    # Create and train the model
    print("Training agent...")
    model = PPO(
       "MlpPolicy", 
        env, 
        verbose=1,
        learning_rate=1e-4,  # Reduced learning rate for more stability
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log=f"{save_path}/tensorboard_{ticker}"  # Add tensorboard logging
)
    
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    
    # Save the final model
    final_model_path = f"{model_path}_final"
    model.save(final_model_path)

    # Record what this model was allowed to see, so evaluation can detect leakage
    # instead of relying on whoever runs it to remember the training window.
    with open(f"{final_model_path}_meta.json", "w") as f:
        json.dump({
            'ticker': ticker,
            'train_start': start_date,
            'train_end': end_date,
            'total_timesteps': total_timesteps,
        }, f, indent=2)

    print(f"Model saved to {final_model_path}")
    print(f"Model saw {ticker} data from {start_date} to {end_date}; "
          f"evaluate on {TEST_START} onwards for an out-of-sample result.")

    return model, final_model_path

if __name__ == "__main__":
    # Example usage
    train_agent(ticker='LMT', total_timesteps=100000)
