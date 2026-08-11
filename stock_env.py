import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class StockTradingEnv(gym.Env):
    """
    A stock trading environment for OpenAI gym
    """
    metadata = {'render_modes': ['human']}
    
    def __init__(self, df, initial_balance=10000, max_shares=100, transaction_fee_percent=0.001):
        super(StockTradingEnv, self).__init__()
        
        self.df = df.copy()
        self.initial_balance = initial_balance
        self.max_shares = max_shares
        self.transaction_fee_percent = transaction_fee_percent
        
        # Action space: percentage of max shares to buy/sell (-1.0 to 1.0)
        # -1.0 means sell all shares, 1.0 means buy max shares
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        # Precompute normalized market features and the raw close price series once,
        # so step() never has to touch pandas.
        self.features = self._build_features()
        self.prices = self.df['Close'].to_numpy(dtype=np.float64)
        self.dates = self.df['Date'].to_numpy() if 'Date' in self.df.columns else np.arange(len(self.df))

        account_features = 2  # Balance and shares held
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.features.shape[1] + account_features,),
            dtype=np.float32
        )

        # Trading history for visualization
        self.history = []

    def _build_features(self):
        """
        Build a scale-free feature matrix.

        Raw OHLCV is unusable as a network input: Volume sits around 1e6 while RSI
        sits around 70, so the large columns dominate the first layer. Everything
        here is expressed as a ratio, a return, or a bounded index, which also makes
        the features comparable across tickers and across price regimes.
        """
        df = self.df
        close = df['Close'].astype(float)
        feats = pd.DataFrame(index=df.index)

        # Levels -> distance from the current close (dimensionless)
        for col in ['Open', 'High', 'Low', 'SMA_20', 'SMA_50', 'BB_Middle', 'BB_High', 'BB_Low']:
            if col in df.columns:
                feats[col] = df[col].astype(float) / close - 1.0

        # Close itself carries no information relative to itself - use its return
        feats['Close_ret'] = close.pct_change().fillna(0.0)
        if 'Adj Close' in df.columns:
            feats['AdjClose_ret'] = df['Adj Close'].astype(float).pct_change().fillna(0.0)

        # Spreads / volatility -> fraction of price
        for col in ['MACD', 'MACD_Signal', 'BB_Std', 'ATR']:
            if col in df.columns:
                feats[col] = df[col].astype(float) / close

        # RSI is already bounded 0-100; center it on zero
        if 'RSI' in df.columns:
            feats['RSI'] = (df['RSI'].astype(float) - 50.0) / 50.0

        # Volume -> log ratio against its own 20-day average
        if 'Volume' in df.columns:
            vol = df['Volume'].astype(float)
            vol_avg = vol.rolling(20, min_periods=1).mean()
            feats['Volume'] = np.log((vol + 1.0) / (vol_avg + 1.0))

        feats = feats.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        return feats.to_numpy(dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.initial_balance
        self.history = []
        
        return self._get_observation(), {}  # Return observation and empty info dict
    
    def _get_observation(self):
        # Precomputed, already-normalized market features for this step
        features = self.features[self.current_step]

        # Add account information
        account_info = np.array([
            self.balance / self.initial_balance,  # Normalize balance
            self.shares_held / self.max_shares    # Normalize shares
        ], dtype=np.float32)

        return np.concatenate([features, account_info]).astype(np.float32)
        
    def step(self, action):
        # Price the trade executes at (step t)
        current_price = self.prices[self.current_step]
        previous_net_worth = self.balance + self.shares_held * current_price
        
        # Determine the number of shares to buy or sell
        action_value = action[0]  # Extract scalar from action array

        # Signed count of shares that actually changed hands this step. The action is
        # only an intent: it rounds to zero shares for small values, and a buy is
        # capped by the cash on hand. Everything downstream keys off this, not off
        # action_value, so a no-op intent is not mistaken for a trade.
        shares_traded = 0

        if action_value > 0:  # Buy
            # Calculate max shares we can buy
            max_affordable = int(self.balance // current_price)
            shares_to_buy = int(action_value * self.max_shares)
            shares_to_buy = min(shares_to_buy, max_affordable)

            if shares_to_buy > 0:
                # Transaction cost
                transaction_cost = shares_to_buy * current_price * self.transaction_fee_percent
                self.balance -= (shares_to_buy * current_price + transaction_cost)
                self.shares_held += shares_to_buy
                shares_traded = shares_to_buy

        elif action_value < 0:  # Sell
            shares_to_sell = int(-action_value * self.shares_held)

            if shares_to_sell > 0:
                # Transaction cost
                transaction_cost = shares_to_sell * current_price * self.transaction_fee_percent
                self.balance += (shares_to_sell * current_price - transaction_cost)
                self.shares_held -= shares_to_sell
                shares_traded = -shares_to_sell

        # Move to next step, then mark the portfolio to the NEW price. Marking it to
        # current_price would cancel previous_net_worth exactly and leave only fees,
        # so the reward could never be positive and the agent could only learn to sit still.
        self.current_step += 1
        new_price = self.prices[self.current_step]

        # Calculate reward - Enhance with multiple components
        current_net_worth = self.balance + self.shares_held * new_price
        self.net_worth = current_net_worth

        # Primary reward: change in portfolio value over the step just taken
        portfolio_change = (current_net_worth - previous_net_worth) / self.initial_balance

        # Add reward for holding profitable positions
        profit_holding_reward = 0
        if self.shares_held > 0 and action_value >= 0:  # We're holding or buying more
            price_change = new_price / current_price - 1
            if price_change > 0:
                profit_holding_reward = price_change * 0.1 * (self.shares_held / self.max_shares)

        # Penalize excessive trading (transaction costs). Keyed off shares actually
        # exchanged: with a continuous action space action_value is essentially never
        # exactly 0.0, so testing it charged the agent on every single step - including
        # steps where nothing executed - which is a fee for doing nothing.
        trading_penalty = 0
        if shares_traded != 0:
            trading_penalty = -0.001

        # Combine rewards
        reward = portfolio_change + profit_holding_reward + trading_penalty
        
        # Record history for visualization
        self.history.append({
            'step': self.current_step,
            'date': self.dates[self.current_step - 1],
            'price': current_price,
            'balance': self.balance,
            'shares_held': self.shares_held,
            'net_worth': current_net_worth,
            'action': action_value,
            'shares_traded': shares_traded
        })

        # Check if we're done
        done = self.current_step >= len(self.df) - 1

        # For gymnasium compatibility
        truncated = False
        info = {
            'net_worth': current_net_worth,
            'trade_count': sum(1 for h in self.history if h['shares_traded'] != 0)
        }
        
        return self._get_observation(), reward, done, truncated, info
    
    def render(self, mode='human'):
        """
        Print information about the current state
        """
        if self.current_step > 0:
            entry = self.history[-1]
            print(f"Date: {entry['date']}, Price: ${entry['price']:.2f}, Balance: ${entry['balance']:.2f}, "
                  f"Shares: {entry['shares_held']}, Net Worth: ${entry['net_worth']:.2f}")
    
    def plot_performance(self):
        """
        Plot performance after episode ends
        """
        if not self.history:
            print("No trading history to plot")
            return
            
        # Convert history to DataFrame
        history_df = pd.DataFrame(self.history)

        history_df['date'] = pd.to_datetime(history_df['date'], errors='coerce')

        # Set style
        sns.set_style('darkgrid')
        plt.figure(figsize=(15, 10))
        
        # Plot net worth
        plt.subplot(3, 1, 1)
        plt.plot(history_df['date'], history_df['net_worth'], label='Net Worth', color='green')
        plt.title('Portfolio Performance')
        plt.ylabel('Value ($)')
        plt.legend()
        
        # Plot price and buy/sell actions
        plt.subplot(3, 1, 2)
        plt.plot(history_df['date'], history_df['price'], label='Stock Price', color='blue')
        
        # Plot buy signals
        buys = history_df[history_df['action'] > 0]
        sells = history_df[history_df['action'] < 0]
        
        if not buys.empty:
            plt.scatter(buys['date'], buys['price'], marker='^', color='green', label='Buy')
        if not sells.empty:
            plt.scatter(sells['date'], sells['price'], marker='v', color='red', label='Sell')
            
        plt.title('Stock Price and Trading Actions')
        plt.ylabel('Price ($)')
        plt.legend()
        
        # Plot shares held
        plt.subplot(3, 1, 3)
        plt.plot(history_df['date'], history_df['shares_held'], label='Shares Held', color='orange')
        plt.title('Position Size')
        plt.ylabel('Shares')
        plt.legend()
        
        plt.tight_layout()
        plt.show()