"""
Feature Engineering Module
---------------------------
Creates derived features from the preprocessed and merged trader data.
Features include temporal parameters, trade categories, volatility proxies,
FIFO holding durations, and deterministic simulated leverage.
"""

import logging
import hashlib
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

def generate_simulated_leverage(row) -> float:
    """
    Generates a deterministic and realistic leverage value for each trade.
    Leverage depends on:
    - Crossed margin type (Crossed: higher leverage, Isolated: lower)
    - Asset type (Major coins like BTC/ETH/SOL have higher leverage limits)
    - Market sentiment (Traders increase leverage during Greed/Extreme Greed)
    - Position size (Whales/larger positions use lower leverage)
    - A deterministic sha256 hash of the Trade ID for realistic noise.
    """
    # 1. Base leverage based on margin type (Crossed)
    if row["Crossed"]:
        base = 15.0
        max_lev = 50.0
    else:
        base = 5.0
        max_lev = 20.0
        
    # 2. Coin adjustment (Majors support higher leverage)
    coin = str(row["Coin"]).upper()
    if any(m in coin for m in ["BTC", "ETH", "SOL"]):
        coin_factor = 1.2
    else:
        coin_factor = 0.8
        max_lev = min(max_lev, 20.0)
        
    # 3. Sentiment adjustment (Fear & Greed Index 'value' ranges from 0 to 100)
    # Scales factor from 0.7 (fear) to 1.4 (greed)
    fg_val = row["value"]
    sentiment_factor = 0.7 + (fg_val / 100.0) * 0.7
    
    # 4. Size adjustment (larger sizes use lower leverage)
    size_usd = row["Size USD"]
    if size_usd > 100000:
        size_factor = 0.5
    elif size_usd > 10000:
        size_factor = 0.75
    elif size_usd > 1000:
        size_factor = 1.0
    else:
        size_factor = 1.25
        
    # Raw leverage before noise
    leverage = base * coin_factor * sentiment_factor * size_factor
    
    # 5. Deterministic noise using trade unique ID
    h = hashlib.sha256(str(row["Trade ID"]).encode()).hexdigest()
    # Float between -2.5 and +2.5
    noise = (int(h[:6], 16) / 16777215.0) * 5.0 - 2.5
    
    leverage = leverage + noise
    
    # Clip to realistic limits (minimum 1.0, maximum max_lev)
    leverage = max(1.0, min(leverage, max_lev))
    
    return round(leverage, 1)

def get_leverage_category(leverage: float) -> str:
    """
    Categorizes leverage values.
    """
    if leverage <= 5.0:
        return "Low Leverage (1x-5x)"
    elif leverage <= 15.0:
        return "Moderate Leverage (6x-15x)"
    elif leverage <= 25.0:
        return "High Leverage (16x-25x)"
    else:
        return "Extreme Leverage (>25x)"

def get_trade_size_bucket(size_usd: float) -> str:
    """
    Categorizes position trade sizes.
    """
    if size_usd < 1000.0:
        return "Small (<$1k)"
    elif size_usd <= 10000.0:
        return "Medium ($1k-$10k)"
    elif size_usd <= 100000.0:
        return "Large ($10k-$100k)"
    else:
        return "Whale (>$100k)"

def compute_holding_durations(df: pd.DataFrame) -> pd.Series:
    """
    Calculates the holding duration of positions using a FIFO (First-In, First-Out)
    matching queue for each trader account and asset (coin).
    
    Returns a series of holding durations in hours for trades that close a position.
    """
    logger.info("Computing FIFO holding durations per account and coin...")
    
    # Ensure chronological order
    df_sorted = df.sort_values(by=["Account", "Coin", "Timestamp_Parsed"]).copy()
    holding_durations = pd.Series(index=df_sorted.index, dtype=float)
    
    # Group by account and coin
    grouped = df_sorted.groupby(["Account", "Coin"])
    
    for (account, coin), group in grouped:
        fifo_queue = [] # Queue of (timestamp, token_size)
        
        for idx, row in group.iterrows():
            direction = str(row["Direction"]).lower()
            pnl = row["Closed PnL"]
            size_tokens = row["Size Tokens"]
            timestamp = row["Timestamp_Parsed"]
            
            # Identify openings and closings
            is_open = "open" in direction or direction == "buy" or direction == "sell" or pnl == 0
            is_close = "close" in direction or pnl != 0
            
            if is_open:
                fifo_queue.append((timestamp, size_tokens))
                
            if is_close and fifo_queue:
                closed_tokens = size_tokens
                weighted_duration_sum = 0.0
                total_matched_tokens = 0.0
                
                while fifo_queue and closed_tokens > 0:
                    open_time, open_tokens = fifo_queue[0]
                    if open_tokens <= closed_tokens:
                        # Full match of the open fill
                        duration_hours = max(0.0, (timestamp - open_time).total_seconds() / 3600.0)
                        weighted_duration_sum += duration_hours * open_tokens
                        total_matched_tokens += open_tokens
                        closed_tokens -= open_tokens
                        fifo_queue.pop(0)
                    else:
                        # Partial match of the open fill
                        duration_hours = max(0.0, (timestamp - open_time).total_seconds() / 3600.0)
                        weighted_duration_sum += duration_hours * closed_tokens
                        total_matched_tokens += closed_tokens
                        # Update remaining open tokens in the queue
                        fifo_queue[0] = (open_time, open_tokens - closed_tokens)
                        closed_tokens = 0.0
                
                if total_matched_tokens > 0:
                    holding_durations.loc[idx] = weighted_duration_sum / total_matched_tokens
                    
    return holding_durations.reindex(df.index)

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main entry point for feature engineering. Appends all derived columns.

    Parameters:
    -----------
    df : pd.DataFrame
        Merged dataset with dates parsed.

    Returns:
    --------
    pd.DataFrame
        Dataset with newly engineered features.
    """
    logger.info("Starting feature engineering...")
    df_feat = df.copy()
    
    # 1. Temporal features
    logger.info("Extracting temporal features...")
    df_feat["Trade Date"] = df_feat["Timestamp_Parsed"].dt.date
    df_feat["Trade Hour"] = df_feat["Timestamp_Parsed"].dt.hour
    df_feat["Trade Weekday"] = df_feat["Timestamp_Parsed"].dt.weekday  # 0=Monday, 6=Sunday
    
    # 2. PnL features
    logger.info("Creating PnL binary flags and absolute values...")
    df_feat["Absolute PnL"] = df_feat["Closed PnL"].abs()
    df_feat["Profit Flag"] = df_feat["Closed PnL"] > 0
    df_feat["Loss Flag"] = df_feat["Closed PnL"] < 0
    
    # 3. ROI Approximation
    logger.info("Calculating ROI approximation...")
    # Prevent division by zero
    df_feat["ROI"] = np.where(
        df_feat["Size USD"] > 0, 
        df_feat["Closed PnL"] / df_feat["Size USD"], 
        0.0
    )
    
    # 4. Trade Direction
    logger.info("Mapping trade direction (LONG vs SHORT)...")
    # Direction is LONG if open long, close long, or buy; SHORT if open short, close short, or sell
    df_feat["Trade Direction"] = df_feat["Direction"].apply(
        lambda d: "LONG" if "long" in str(d).lower() or str(d).lower() == "buy" else (
            "SHORT" if "short" in str(d).lower() or str(d).lower() == "sell" else "OTHER"
        )
    )
    
    # 5. Position size buckets
    logger.info("Creating position size buckets...")
    df_feat["Trade Size Bucket"] = df_feat["Size USD"].apply(get_trade_size_bucket)
    
    # 6. Daily volatility proxy per coin
    logger.info("Computing daily price volatility proxy per coin...")
    # We calculate daily standard deviation of Execution Price relative to its mean
    df_feat["date_str"] = df_feat["Timestamp_Parsed"].dt.strftime("%Y-%m-%d")
    volatility = df_feat.groupby(["Coin", "date_str"])["Execution Price"].std()
    mean_price = df_feat.groupby(["Coin", "date_str"])["Execution Price"].mean()
    volatility_proxy = (volatility / mean_price).fillna(0.0).rename("Volatility Proxy")
    df_feat = df_feat.join(volatility_proxy, on=["Coin", "date_str"])
    df_feat = df_feat.drop(columns=["date_str"])
    
    # 7. Simulated leverage and categories
    logger.info("Simulating leverage and categories...")
    df_feat["Leverage"] = df_feat.apply(generate_simulated_leverage, axis=1)
    df_feat["Leverage Category"] = df_feat["Leverage"].apply(get_leverage_category)
    
    # 8. FIFO Holding duration
    df_feat["Holding Duration (Hours)"] = compute_holding_durations(df_feat)
    
    logger.info("Feature engineering complete!")
    return df_feat
