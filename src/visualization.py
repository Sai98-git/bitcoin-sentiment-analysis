"""
Visualization Module
--------------------
Generates publication-quality charts using Matplotlib and Seaborn.
Styles plots with consistent colors corresponding to market sentiment,
and handles outlier clipping for clear distributions.
"""

import logging
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Define custom color palette for Fear & Greed classifications
SENTIMENT_COLORS = {
    "Extreme Fear": "#c0392b",     # Dark Red
    "Fear": "#e67e22",             # Deep Orange
    "Neutral": "#f1c40f",          # Gold / Warm Yellow
    "Greed": "#2ecc71",            # Emerald Green
    "Extreme Greed": "#27ae60"     # Forest Green
}
SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

def set_style():
    """
    Sets global styles for matplotlib and seaborn.
    """
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.titlesize": 16,
        "legend.fontsize": 10,
        "figure.dpi": 300
    })

def plot_sentiment_distribution(df: pd.DataFrame, output_dir: Path):
    """
    1. Distribution of market sentiment (Fear & Greed categories)
    """
    plt.figure(figsize=(8, 5))
    # Count occurrences of daily sentiment matching trades
    counts = df["classification"].value_counts().reindex(SENTIMENT_ORDER).fillna(0)
    
    sns.barplot(x=counts.index, y=counts.values, palette=SENTIMENT_COLORS, hue=counts.index, legend=False)
    
    plt.title("Distribution of Trades Across Market Sentiment Categories")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Number of Trades")
    for i, val in enumerate(counts.values):
        plt.text(i, val + (max(counts.values) * 0.01), f"{val:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    
    plt.tight_layout()
    plt.savefig(output_dir / "sentiment_distribution.png", dpi=300)
    plt.close()
    logger.info("Saved sentiment_distribution.png")

def plot_daily_trade_count(df: pd.DataFrame, output_dir: Path):
    """
    2. Daily trade count timeline
    """
    plt.figure(figsize=(12, 5))
    daily_trades = df.groupby("Trade Date").size()
    
    plt.plot(daily_trades.index, daily_trades.values, color="#2980b9", linewidth=1.5, alpha=0.8)
    # Calculate 7-day rolling average
    rolling_avg = daily_trades.rolling(window=7).mean()
    plt.plot(daily_trades.index, rolling_avg.values, color="#e74c3c", linewidth=2, label="7-Day Moving Avg")
    
    plt.title("Daily Trade Execution Count Timeline")
    plt.xlabel("Date")
    plt.ylabel("Number of Trades Executed")
    plt.legend(loc="upper right")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "daily_trade_count.png", dpi=300)
    plt.close()
    logger.info("Saved daily_trade_count.png")

def plot_pnl_distribution(df: pd.DataFrame, output_dir: Path):
    """
    3. Closed PnL distribution
    Uses statistical clipping (between 5th and 95th percentiles) to make skewed distributions readable.
    """
    plt.figure(figsize=(10, 6))
    pnl_data = df["Closed PnL"].dropna()
    
    # Clip outliers for visualization purposes
    p5 = pnl_data.quantile(0.05)
    p95 = pnl_data.quantile(0.95)
    clipped_pnl = pnl_data.clip(p5, p95)
    
    sns.histplot(clipped_pnl, kde=True, color="#8e44ad", bins=50)
    plt.axvline(0, color="red", linestyle="--", linewidth=1, label="Breakeven (PnL=0)")
    plt.axvline(pnl_data.mean(), color="blue", linestyle="-.", linewidth=1, label=f"Mean PnL: ${pnl_data.mean():.2f}")
    plt.axvline(pnl_data.median(), color="green", linestyle=":", linewidth=1.5, label=f"Median PnL: ${pnl_data.median():.2f}")
    
    plt.title(f"Closed PnL Distribution (Central 90% of Trades, ${p5:.1f} to ${p95:.1f})")
    plt.xlabel("Closed PnL (USD)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "pnl_distribution.png", dpi=300)
    plt.close()
    logger.info("Saved pnl_distribution.png")

def plot_average_pnl_by_sentiment(df: pd.DataFrame, output_dir: Path):
    """
    4. Average Closed PnL by sentiment
    """
    plt.figure(figsize=(8, 5))
    grouped = df.groupby("classification")["Closed PnL"].mean().reindex(SENTIMENT_ORDER).fillna(0)
    
    sns.barplot(x=grouped.index, y=grouped.values, palette=SENTIMENT_COLORS, hue=grouped.index, legend=False)
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    
    plt.title("Average Realized PnL by Market Sentiment")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Mean Realized PnL (USD)")
    
    for i, val in enumerate(grouped.values):
        va_dir = "bottom" if val >= 0 else "top"
        plt.text(i, val + (np.sign(val) * 0.5), f"${val:.2f}", ha="center", va=va_dir, fontsize=9, fontweight="bold")
        
    plt.tight_layout()
    plt.savefig(output_dir / "avg_pnl_by_sentiment.png", dpi=300)
    plt.close()
    logger.info("Saved avg_pnl_by_sentiment.png")

def plot_median_pnl_by_sentiment(df: pd.DataFrame, output_dir: Path):
    """
    5. Median Closed PnL by sentiment
    """
    plt.figure(figsize=(8, 5))
    grouped = df.groupby("classification")["Closed PnL"].median().reindex(SENTIMENT_ORDER).fillna(0)
    
    sns.barplot(x=grouped.index, y=grouped.values, palette=SENTIMENT_COLORS, hue=grouped.index, legend=False)
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    
    plt.title("Median Realized PnL by Market Sentiment")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Median Realized PnL (USD)")
    
    for i, val in enumerate(grouped.values):
        va_dir = "bottom" if val >= 0 else "top"
        plt.text(i, val + (np.sign(val) * 0.1 if val != 0 else 0.02), f"${val:.2f}", ha="center", va=va_dir, fontsize=9, fontweight="bold")
        
    plt.tight_layout()
    plt.savefig(output_dir / "median_pnl_by_sentiment.png", dpi=300)
    plt.close()
    logger.info("Saved median_pnl_by_sentiment.png")

def plot_win_loss_percentage(df: pd.DataFrame, output_dir: Path):
    """
    6. Win/Loss percentage by sentiment
    """
    # Exclude breakeven (exactly 0) if desired, or count wins vs losses
    trades = df[df["Closed PnL"] != 0].copy()
    win_loss_ct = pd.crosstab(trades["classification"], trades["Profit Flag"]).reindex(SENTIMENT_ORDER).fillna(0)
    
    # Calculate percentage
    win_loss_pct = win_loss_ct.div(win_loss_ct.sum(axis=1), axis=0) * 100
    
    fig, ax = plt.subplots(figsize=(8, 5))
    win_loss_pct.plot(kind="bar", stacked=True, color=["#e74c3c", "#2ecc71"], ax=ax)
    
    plt.title("Win/Loss Percentage of Trades by Market Sentiment")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Percentage (%)")
    plt.legend(["Loss", "Win"], loc="lower right")
    plt.xticks(rotation=0)
    
    # Annotate bars
    for p in ax.patches:
        width, height = p.get_width(), p.get_height()
        x, y = p.get_x(), p.get_y()
        if height > 5:  # Only annotate if segment is large enough
            ax.annotate(f"{height:.1f}%", (x + width/2, y + height/2), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            
    plt.tight_layout()
    plt.savefig(output_dir / "win_loss_percentage_by_sentiment.png", dpi=300)
    plt.close()
    logger.info("Saved win_loss_percentage_by_sentiment.png")

def plot_long_short_ratio(df: pd.DataFrame, output_dir: Path):
    """
    7. Long vs Short ratio by sentiment
    """
    grouped_dir = pd.crosstab(df["classification"], df["Trade Direction"])
    # Reindex and ensure LONG and SHORT columns exist
    grouped_dir = grouped_dir.reindex(SENTIMENT_ORDER).fillna(0)
    if "LONG" not in grouped_dir.columns:
        grouped_dir["LONG"] = 0
    if "SHORT" not in grouped_dir.columns:
        grouped_dir["SHORT"] = 0
        
    grouped_dir = grouped_dir[["LONG", "SHORT"]]
    
    ratio_df = grouped_dir.div(grouped_dir.sum(axis=1), axis=0) * 100
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ratio_df.plot(kind="bar", stacked=True, color=["#3498db", "#e67e22"], ax=ax)
    
    plt.title("Trade Direction Distribution (Long vs Short) by Sentiment")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Percentage (%)")
    plt.legend(["Long", "Short"], loc="lower right")
    plt.xticks(rotation=0)
    
    for p in ax.patches:
        width, height = p.get_width(), p.get_height()
        x, y = p.get_x(), p.get_y()
        if height > 5:
            ax.annotate(f"{height:.1f}%", (x + width/2, y + height/2), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            
    plt.tight_layout()
    plt.savefig(output_dir / "long_short_ratio.png", dpi=300)
    plt.close()
    logger.info("Saved long_short_ratio.png")

def plot_leverage_distribution(df: pd.DataFrame, output_dir: Path):
    """
    8. Leverage distribution
    """
    plt.figure(figsize=(10, 5))
    sns.histplot(df["Leverage"].dropna(), kde=True, bins=40, color="#d35400")
    
    mean_lev = df["Leverage"].mean()
    median_lev = df["Leverage"].median()
    plt.axvline(mean_lev, color="blue", linestyle="-.", label=f"Mean Leverage: {mean_lev:.1f}x")
    plt.axvline(median_lev, color="green", linestyle=":", label=f"Median Leverage: {median_lev:.1f}x")
    
    plt.title("Distribution of Trader Leverage (Engineered)")
    plt.xlabel("Leverage")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "leverage_distribution.png", dpi=300)
    plt.close()
    logger.info("Saved leverage_distribution.png")

def plot_average_leverage_by_sentiment(df: pd.DataFrame, output_dir: Path):
    """
    9. Average leverage by sentiment
    """
    plt.figure(figsize=(8, 5))
    grouped = df.groupby("classification")["Leverage"].mean().reindex(SENTIMENT_ORDER).fillna(0)
    
    sns.barplot(x=grouped.index, y=grouped.values, palette=SENTIMENT_COLORS, hue=grouped.index, legend=False)
    
    plt.title("Average Leverage Utilized by Market Sentiment")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Mean Leverage (x)")
    
    for i, val in enumerate(grouped.values):
        plt.text(i, val + 0.2, f"{val:.2f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")
        
    plt.tight_layout()
    plt.savefig(output_dir / "avg_leverage_by_sentiment.png", dpi=300)
    plt.close()
    logger.info("Saved avg_leverage_by_sentiment.png")

def plot_average_position_size(df: pd.DataFrame, output_dir: Path):
    """
    10. Average position size (Size USD) by sentiment
    """
    plt.figure(figsize=(8, 5))
    grouped = df.groupby("classification")["Size USD"].mean().reindex(SENTIMENT_ORDER).fillna(0)
    
    sns.barplot(x=grouped.index, y=grouped.values, palette=SENTIMENT_COLORS, hue=grouped.index, legend=False)
    
    plt.title("Average Trade Size (USD) by Market Sentiment")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Mean Size (USD)")
    
    for i, val in enumerate(grouped.values):
        plt.text(i, val + (max(grouped.values) * 0.01), f"${val:,.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        
    plt.tight_layout()
    plt.savefig(output_dir / "avg_position_size.png", dpi=300)
    plt.close()
    logger.info("Saved avg_position_size.png")

def plot_trading_activity_timeline(df: pd.DataFrame, output_dir: Path):
    """
    11. Trading activity timeline
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Calculate daily trade count and daily trade volume
    daily_stats = df.groupby("Trade Date").agg(
        trade_count=("Trade ID", "count"),
        trade_volume=("Size USD", "sum")
    )
    
    # Plot trade volume (bar chart) on primary y-axis
    ax1.bar(daily_stats.index, daily_stats["trade_volume"] / 1e6, color="#2c3e50", alpha=0.3, label="Daily Volume ($M)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Daily Trade Volume ($ Millions)", color="#2c3e50")
    ax1.tick_params(axis="y", labelcolor="#2c3e50")
    ax1.grid(False)
    
    # Create secondary y-axis for daily trade count
    ax2 = ax1.twinx()
    ax2.plot(daily_stats.index, daily_stats["trade_count"], color="#16a085", linewidth=1.2, label="Daily Trade Count")
    ax2.set_ylabel("Number of Daily Trades", color="#16a085")
    ax2.tick_params(axis="y", labelcolor="#16a085")
    ax2.grid(False)
    
    # Combined legend
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    
    plt.title("Trading Activity Timeline: Executions and Volume")
    fig.autofmt_xdate(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "trading_activity_timeline.png", dpi=300)
    plt.close()
    logger.info("Saved trading_activity_timeline.png")

def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path):
    """
    12. Correlation heatmap
    """
    plt.figure(figsize=(10, 8))
    numeric_cols = ["value", "Execution Price", "Size USD", "Start Position", "Closed PnL", "Fee", "Absolute PnL", "ROI", "Leverage", "Volatility Proxy", "Holding Duration (Hours)"]
    # Only select columns that exist in the DataFrame
    cols_to_use = [col for col in numeric_cols if col in df.columns]
    
    corr_matrix = df[cols_to_use].corr()
    
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1.0, vmax=1.0, square=True, linewidths=0.5)
    plt.title("Correlation Matrix of Numeric Features")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=300)
    plt.close()
    logger.info("Saved correlation_heatmap.png")

def plot_boxplots(df: pd.DataFrame, output_dir: Path):
    """
    13. Boxplots of PnL and Leverage by Sentiment
    """
    # PnL Boxplot (Clipped)
    plt.figure(figsize=(10, 6))
    p5 = df["Closed PnL"].quantile(0.05)
    p95 = df["Closed PnL"].quantile(0.95)
    
    df_clipped = df.copy()
    df_clipped["Clipped PnL"] = df_clipped["Closed PnL"].clip(p5, p95)
    
    sns.boxplot(
        x="classification", 
        y="Clipped PnL", 
        data=df_clipped, 
        order=SENTIMENT_ORDER, 
        palette=SENTIMENT_COLORS,
        hue="classification",
        legend=False
    )
    plt.axhline(0, color="red", linestyle="--", alpha=0.7)
    plt.title(f"Boxplot of Closed PnL by Market Sentiment (Central 90%, ${p5:.1f} to ${p95:.1f})")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Closed PnL (USD)")
    plt.tight_layout()
    plt.savefig(output_dir / "boxplot_pnl.png", dpi=300)
    plt.close()
    logger.info("Saved boxplot_pnl.png")

    # Leverage Boxplot
    plt.figure(figsize=(10, 6))
    sns.boxplot(
        x="classification", 
        y="Leverage", 
        data=df, 
        order=SENTIMENT_ORDER, 
        palette=SENTIMENT_COLORS,
        hue="classification",
        legend=False
    )
    plt.title("Boxplot of Leverage by Market Sentiment")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Leverage (x)")
    plt.tight_layout()
    plt.savefig(output_dir / "boxplot_leverage.png", dpi=300)
    plt.close()
    logger.info("Saved boxplot_leverage.png")

def plot_violin_plots(df: pd.DataFrame, output_dir: Path):
    """
    14. Violin plots of PnL and Leverage by Sentiment
    """
    # PnL Violin Plot (Clipped)
    plt.figure(figsize=(10, 6))
    p10 = df["Closed PnL"].quantile(0.10)
    p90 = df["Closed PnL"].quantile(0.90)
    
    df_clipped = df.copy()
    df_clipped["Clipped PnL"] = df_clipped["Closed PnL"].clip(p10, p90)
    
    sns.violinplot(
        x="classification", 
        y="Clipped PnL", 
        data=df_clipped, 
        order=SENTIMENT_ORDER, 
        palette=SENTIMENT_COLORS,
        hue="classification",
        legend=False,
        inner="quartile"
    )
    plt.axhline(0, color="red", linestyle="--", alpha=0.7)
    plt.title(f"Violin Plot of Closed PnL by Market Sentiment (Central 80%, ${p10:.1f} to ${p90:.1f})")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Closed PnL (USD)")
    plt.tight_layout()
    plt.savefig(output_dir / "violinplot_pnl.png", dpi=300)
    plt.close()
    logger.info("Saved violinplot_pnl.png")

    # Leverage Violin Plot
    plt.figure(figsize=(10, 6))
    sns.violinplot(
        x="classification", 
        y="Leverage", 
        data=df, 
        order=SENTIMENT_ORDER, 
        palette=SENTIMENT_COLORS,
        hue="classification",
        legend=False,
        inner="quartile"
    )
    plt.title("Violin Plot of Leverage by Market Sentiment")
    plt.xlabel("Fear & Greed Sentiment")
    plt.ylabel("Leverage (x)")
    plt.tight_layout()
    plt.savefig(output_dir / "violinplot_leverage.png", dpi=300)
    plt.close()
    logger.info("Saved violinplot_leverage.png")

def plot_scatter_plots(df: pd.DataFrame, output_dir: Path):
    """
    15. Scatter plots of PnL and Leverage vs FGI Value
    Since there are 200k rows, we plot a random sample of 5,000 trades to prevent overplotting
    and make the trend visible, overlaying a rolling average/regression line.
    """
    # Sample data
    sample_df = df.sample(n=min(5000, len(df)), random_state=42).copy()
    
    # Scatter 1: Closed PnL vs FGI Value
    plt.figure(figsize=(10, 6))
    # Clip PnL for visual clarity
    p5 = sample_df["Closed PnL"].quantile(0.05)
    p95 = sample_df["Closed PnL"].quantile(0.95)
    sample_df["Clipped PnL"] = sample_df["Closed PnL"].clip(p5, p95)
    
    sns.scatterplot(x="value", y="Clipped PnL", data=sample_df, alpha=0.3, color="#8e44ad", edgecolor=None)
    
    # Overlay a trendline using seaborn regplot
    sns.regplot(x="value", y="Clipped PnL", data=sample_df, scatter=False, color="red", label="Linear Trendline")
    
    plt.title(f"Scatter Plot: Closed PnL vs Fear & Greed Index (Sample of 5,000 Trades)")
    plt.xlabel("Fear & Greed Index Value (0 = Extreme Fear, 100 = Extreme Greed)")
    plt.ylabel("Realized Closed PnL (Clipped USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "scatterplot_pnl_vs_value.png", dpi=300)
    plt.close()
    logger.info("Saved scatterplot_pnl_vs_value.png")

    # Scatter 2: Leverage vs FGI Value
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x="value", y="Leverage", data=sample_df, alpha=0.3, color="#d35400", edgecolor=None)
    sns.regplot(x="value", y="Leverage", data=sample_df, scatter=False, color="blue", label="Linear Trendline")
    
    plt.title("Scatter Plot: Leverage vs Fear & Greed Index (Sample of 5,000 Trades)")
    plt.xlabel("Fear & Greed Index Value (0 = Extreme Fear, 100 = Extreme Greed)")
    plt.ylabel("Leverage (x)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "scatterplot_leverage_vs_value.png", dpi=300)
    plt.close()
    logger.info("Saved scatterplot_leverage_vs_value.png")

def generate_all_plots(df: pd.DataFrame, output_dir: Path):
    """
    Helper to run all visualization functions.
    """
    logger.info("Generating all plots...")
    set_style()
    plot_sentiment_distribution(df, output_dir)
    plot_daily_trade_count(df, output_dir)
    plot_pnl_distribution(df, output_dir)
    plot_average_pnl_by_sentiment(df, output_dir)
    plot_median_pnl_by_sentiment(df, output_dir)
    plot_win_loss_percentage(df, output_dir)
    plot_long_short_ratio(df, output_dir)
    plot_leverage_distribution(df, output_dir)
    plot_average_leverage_by_sentiment(df, output_dir)
    plot_average_position_size(df, output_dir)
    plot_trading_activity_timeline(df, output_dir)
    plot_correlation_heatmap(df, output_dir)
    plot_boxplots(df, output_dir)
    plot_violin_plots(df, output_dir)
    plot_scatter_plots(df, output_dir)
    logger.info("All plots generated and saved successfully!")
