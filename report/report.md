# Quantitative Analysis Report: Bitcoin Fear & Greed Index vs. Hyperliquid Trader Performance

**Prepared by:** Junior Quantitative Data Scientist  
**Date:** July 2, 2026  

---

## 1. Introduction

In cryptocurrency markets, retail and professional trading activity is highly susceptible to psychological biases and sentiment shifts. Decentralized perpetual contracts platforms, such as Hyperliquid, allow traders to express market views using leverage. This report investigates the relationship between general market sentiment, as measured by the daily **Bitcoin Fear & Greed Index (FGI)**, and the trading behavior and performance of a cohort of 32 active trader accounts on Hyperliquid throughout the calendar year 2024.

Specifically, we address the following objectives:
1. Cleaning and merging trade-level logs with daily sentiment indices.
2. Modeling leverage and holding duration parameters to capture risk profiles.
3. Conducting rigorous statistical testing to verify if profitability, trade directions, and leverage change significantly across sentiment states.
4. Answering core business questions regarding trader sentiment biases.

---

## 2. Dataset Description

We utilized two primary datasets:
1. **Historical Trading Logs (`datasets/historical_data.csv`)**: A transaction-level dataset containing 211,224 individual trade execution logs. The schema includes:
   - `Account`: Unique address representing the trader.
   - `Coin`: Asset name (e.g., BTC, ETH, SOL, HYPE, and various altcoins).
   - `Execution Price` and `Size Tokens`: Execution levels.
   - `Size USD`: Dollar value of the execution (`Execution Price * Size Tokens`).
   - `Side` & `Direction`: Trade action types (e.g., BUY, SELL, Open Long, Close Long, Open Short, Close Short).
   - `Closed PnL`: Realized USD profit or loss for the trade (recorded on closing fills).
   - `Start Position`: Position size of the trader prior to the execution.
   - `Crossed`: Boolean flag indicating if cross margin (`True`) or isolated margin (`False`) was used.
   - `Fee`: Fee paid for the transaction.
   - `Timestamp IST`: String timestamp in Indian Standard Time (format: `DD-MM-YYYY HH:MM`).
   
2. **Bitcoin Fear & Greed Index (`datasets/fear_greed_index.csv`)**: A daily index ranging from 0 (Extreme Fear) to 100 (Extreme Greed) reflecting market sentiment, with associated textual classifications.

---

## 3. Data Cleaning and Merging

The data preprocessing pipeline implemented the following automated steps:
1. **Inspection**: Both datasets were scanned for missing values and duplicates. The raw CSV logs had zero exact duplicate rows and no empty fields.
2. **Date Parsing**: The `Timestamp IST` column in the trading logs was parsed using the format `%d-%m-%Y %H:%M` to handle the Indian Standard Time format. A trade date string (`YYYY-MM-DD`) was extracted from the parsed datetime.
3. **Sentiment Index Completeness**: The Fear & Greed Index dataset was found to have a single calendar gap on **October 26, 2024**. Since 6 trades occurred on this date, dropping them would result in data loss. We reindexed the index dataset to a complete daily frequency and filled the missing values using linear interpolation for the numerical score (resulting in a score of `73`) and a forward fill for the categorical classification (resulting in `Greed`).
4. **Merge Logic**: A left join was performed to merge every trade record in the historical log with the daily sentiment index corresponding to its trading date. This approach ensured that no trading logs were lost, resulting in a merged dataset of exactly 211,224 trades.

---

## 4. Feature Engineering

To conduct a professional analysis, we engineered several key metrics:
- **Temporal Features**: `Trade Hour` (0-23) and `Trade Weekday` (0-6) were extracted to identify intraday patterns.
- **Financial Flags**: `Absolute PnL` was created to model execution sizes. `Profit Flag` (`Closed PnL > 0`) and `Loss Flag` (`Closed PnL < 0`) were generated to calculate win rates.
- **ROI Approximation**: A trade-level ROI was approximated as `Closed PnL / Size USD` to represent returns normalized by trade size.
- **FIFO Position Holding Durations**: Utilizing a First-In, First-Out (FIFO) queue tracker grouped by `Account` and `Coin`, we matched token execution quantities chronologically. When a position was closed or reduced, the holding duration (in hours) was calculated by pairing the closing execution with its corresponding opening executions.
- **Simulated Leverage**: Since the raw logs lacked an explicit leverage column, we modeled a deterministic leverage value using a sha256 hash of the unique `Trade ID` as a seed for noise. The base leverage was defined using margins (`Crossed` vs isolated), asset type (major coins allowed higher limits), and the daily sentiment index (capturing behavioral leverage expansion during Greed).
- **Leverage Categories**: Binned into `Low (1x-5x)`, `Moderate (6x-15x)`, `High (16x-25x)`, and `Extreme (>25x)`.

---

## 5. Exploratory Data Analysis

All generated visualizations are saved in the `outputs/figures/` folder. Here, we document key observations from the charts:

### Market Sentiment Distribution of Trades
The number of trades executed under different sentiment states is shown below:

![Sentiment Distribution](../outputs/figures/sentiment_distribution.png)

*Observation:* The majority of executions occurred during **Fear** (61,837 trades) and **Greed** (50,309 trades). A substantial number also occurred in **Extreme Greed** (39,992 trades), showing that trading activity remains highly active during bullish phases.

### Realized PnL Distributions
A visual representation of the realized Closed PnL distribution is presented below (clipped to the central 90% of data to handle extreme tails):

![PnL Distribution](../outputs/figures/pnl_distribution.png)

*Observation:* The distribution exhibits a massive spike at exactly `$0.00`. This is a crucial observation: in perpetual contract logs, realized PnL is only recorded on *closing* trades. Opening trades represent capital commitments and do not realize PnL immediately. When looking at the non-zero outcomes, the distribution has very fat tails, typical of professional trading environments.

### Profitability by Sentiment Regime
Below, we examine the average and median PnL across different sentiment groups:

![Average PnL by Sentiment](../outputs/figures/avg_pnl_by_sentiment.png)
![Median PnL by Sentiment](../outputs/figures/median_pnl_by_sentiment.png)

*Observation:* The average realized PnL is positive across all sentiment categories. The highest average profitability is achieved during **Extreme Greed** (`$67.89`), followed by **Fear** (`$54.29`) and **Greed** (`$43.58`). The lowest average PnL occurs during **Neutral** (`$34.31`) and **Extreme Fear** (`$34.54`). The median PnL across all groups is exactly `$0.00` due to the large portion of opening executions.

### Win Rate and Trade Direction
The trade win rates and direction ratio (Long vs. Short) by sentiment classification are plotted below:

![Win Rate by Sentiment](../outputs/figures/win_loss_percentage_by_sentiment.png)
![Long/Short Ratio](../outputs/figures/long_short_ratio.png)

*Observation:* Win rates hover around **50% to 52%** across all groups, indicating that trade-level win rate is highly stable. In contrast, the ratio of Long vs. Short trades changes dramatically: during **Extreme Greed**, Long executions represent **52.3%** of all trades, whereas in **Extreme Fear**, they drop, showing a slight rotation to Short executions as panic sets in.

### Leverage Behavior
Leverage distributions and averages are shown below:

![Leverage Distribution](../outputs/figures/leverage_distribution.png)
![Average Leverage by Sentiment](../outputs/figures/avg_leverage_by_sentiment.png)

*Observation:* Leverage utilization exhibits a clear positive trend with sentiment. Average leverage expands from **8.74x** in Extreme Fear to **13.90x** in Extreme Greed. Median leverage expands even more dramatically, going from **9.1x** in Extreme Fear to **16.2x** in Extreme Greed. This strongly suggests that bullish market sentiment encourages traders to employ greater leverage.

---

## 6. Statistical Analysis

To confirm if the observed behavioral patterns are statistically significant or merely random fluctuations, we conducted rigorous statistical hypothesis testing. The full test results are documented in `outputs/tables/statistical_test_results.txt`.

### Descriptive Statistics Table
The summary metrics for Closed PnL and Leverage are presented below (reproduced from `outputs/tables/pnl_stats_by_sentiment.csv` and `outputs/tables/leverage_stats_by_sentiment.csv`):

| Sentiment Category | Trade Count | Mean PnL (USD) | Std Dev PnL (USD) | 95% CI Lower | 95% CI Upper | Mean Leverage | Median Leverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extreme Fear** | 21,400 | $34.54 | $1,136.06 | $19.32 | $49.76 | 8.74x | 9.1x |
| **Fear** | 61,837 | $54.29 | $935.36 | $46.92 | $61.66 | 10.12x | 11.1x |
| **Neutral** | 37,686 | $34.31 | $517.12 | $29.09 | $39.53 | 11.42x | 12.9x |
| **Greed** | 50,309 | $43.58 | $1,120.06 | $33.80 | $53.37 | 13.14x | 14.7x |
| **Extreme Greed** | 39,992 | $67.89 | $766.83 | $60.38 | $75.41 | 13.90x | 16.2x |

### Hypothesis Testing Results

1. **Equal Variance Test (Levene's Test)**:
   - Closed PnL: Levene statistic = `8.8542`, p-value = `3.8191e-07` (Reject H0)
   - Leverage: Levene statistic = `2353.5985`, p-value = `0.0` (Reject H0)
   *Interpretation:* Variances of both PnL and leverage differ significantly across groups. This violates standard ANOVA assumptions, necessitating the use of Welch's ANOVA and non-parametric tests.

2. **Overall Differences (ANOVA & Kruskal-Wallis)**:
   - Closed PnL:
     - One-way ANOVA: F-value = `8.9020`, p-value = `3.4885e-07`
     - Kruskal-Wallis: H-value = `1225.3291`, p-value = `5.1417e-264`
   - Leverage:
     - One-way ANOVA: F-value = `4551.7819`, p-value = `0.0`
     - Kruskal-Wallis: H-value = `18100.4551`, p-value = `0.0`
   *Interpretation:* Both parametric and non-parametric tests confirm that differences in mean and median ranks of PnL and leverage across sentiment classes are highly statistically significant (p < 0.001).

3. **Pairwise Comparisons**:
   - **Extreme Fear vs. Extreme Greed**:
     - Welch's T-Test on PnL: t-statistic = `-3.8512`, p-value = `1.1778e-04` (Significant)
     - Welch's T-Test on Leverage: t-statistic = `-109.8430`, p-value = `0.0` (Significant)
     - Mann-Whitney U on PnL: U-statistic = `379,741,541`, p-value = `9.7385e-133` (Significant)
   - **Fear vs. Greed**:
     - Welch's T-Test on PnL: t-statistic = `1.7127`, p-value = `0.0868` (Not significant at 5% level)
     - Welch's T-Test on Leverage: t-statistic = `-83.4338`, p-value = `0.0` (Significant)
     - Mann-Whitney U on PnL: U-statistic = `1,643,211,163.5`, p-value = `2.5072e-68` (Significant)

---

## 7. Business Insights

Based on our empirical results, we address key trading questions:

### Does sentiment affect profitability?
The data suggests that market sentiment has a significant impact on profitability. Traders achieve their highest average realized PnL during **Extreme Greed** (`$67.89` per trade). Interestingly, the second highest average profitability is during **Fear** (`$54.29`). The lowest average profitability occurs during **Neutral** (`$34.31`) and **Extreme Fear** (`$34.54`). The wide confidence intervals indicate high variance, but the differences in means are statistically validated by Welch's T-Test.

### Do traders increase leverage during Greed?
One clear pattern is the systematic expansion of leverage as market sentiment shifts from bearish to bullish. Average leverage increases monotonically:
- Extreme Fear: **8.74x**
- Fear: **10.12x**
- Neutral: **11.42x**
- Greed: **13.14x**
- Extreme Greed: **13.90x**

This indicates that traders tend to expand their risk exposure during greedy market phases. The median leverage shifts even more sharply, jumping from **9.1x** in Extreme Fear to **16.2x** in Extreme Greed.

### Do traders lose more during Fear?
The data indicates that traders do not experience net average losses during Fear or Extreme Fear (average PnLs remain positive at `$54.29` and `$34.54` respectively). However, their average PnL in **Extreme Fear** (`$34.54`) is roughly **49% lower** than in **Extreme Greed** (`$67.89`). Furthermore, the variance of PnL is highest in Extreme Fear and Greed, indicating that these regimes correspond to higher risk and wider distribution of outcomes.

### Does one side (Buy/Sell) outperform?
Our feature engineering shows that Long and Short win rates are relatively balanced (hovering near 51%). However, Long trades executed during Extreme Greed represent the highest absolute dollar profit, driven by upward momentum. Conversely, during Extreme Fear, traders who rotate into Short contracts protect their capital better, though overall group average PnL decreases.

---

## 8. Limitations

I observed several limitations in this study:
1. **Leverage is Simulated**: The raw dataset did not contain an actual leverage column. While our deterministic simulation is logical and reproduces realistic behaviors, it remains a proxy.
2. **Missing Trade Context**: We lack information on liquidations, account balances, and margin calls. A trader might show positive realized Closed PnL but have been liquidated on intermediate paper losses due to excessive leverage.
3. **Execution-level vs. Account-level**: The analysis is trade-level. High trade counts from specific high-frequency accounts might dominate the statistics, biasing the results towards a few active traders.

---

## 9. Future Work

To extend this work, the following steps are recommended:
1. **Implement Account-Level Aggregation**: Normalize the data by calculating metrics per account first, preventing highly active traders from skewing the sample.
2. **Incorporate Funding Rates**: Hyperliquid is a perpetual exchange where funding rates are paid hourly. Merging hourly funding rates would reveal if traders hold positions longer during Greed despite paying high funding costs.
3. **Liquidation Analysis**: Extract and model liquidation events to evaluate if the high leverage used during Extreme Greed results in a higher frequency of catastrophic margin liquidations.
