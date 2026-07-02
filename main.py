"""
Main Pipeline Runner
--------------------
Orchestrates the entire end-to-end data analysis workflow.
Running this script will execute data loading, inspection, cleaning,
merging, feature engineering, statistical testing, and visualization,
saving all outputs to their respective directories.
"""

import logging
from pathlib import Path
import pandas as pd
import json

from src.utils import verify_and_create_dirs
from src.data_loader import load_historical_data, load_fear_greed_data
from src.preprocessing import inspect_dataset, clean_historical_data, clean_fear_greed_data, merge_datasets
from src.feature_engineering import add_features
from src.analysis import compute_group_statistics, run_significance_tests
from src.visualization import generate_all_plots

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("pipeline.log", mode="w")
    ]
)
logger = logging.getLogger("main_pipeline")

def main():
    logger.info("Initializing data analysis pipeline...")
    
    # 1. Resolve paths
    project_root = Path(__file__).parent.resolve()
    logger.info(f"Project root resolved to: {project_root}")
    
    # Verify and create directories
    dirs = verify_and_create_dirs(project_root)
    
    # 2. Load raw datasets
    hist_raw_path = dirs["datasets"] / "historical_data.csv"
    fg_raw_path = dirs["datasets"] / "fear_greed_index.csv"
    
    df_hist_raw = load_historical_data(hist_raw_path)
    df_fg_raw = load_fear_greed_data(fg_raw_path)
    
    # 3. Automated Inspection
    logger.info("Performing automated inspections of raw datasets...")
    hist_inspection = inspect_dataset(df_hist_raw, "Historical Trader Data")
    fg_inspection = inspect_dataset(df_fg_raw, "Fear & Greed Index")
    
    # Save inspections to tables directory
    inspections_summary_path = dirs["tables"] / "dataset_inspections.json"
    with open(inspections_summary_path, "w") as f:
        json.dump({
            "historical_data": hist_inspection,
            "fear_greed_index": fg_inspection
        }, f, indent=4)
    logger.info(f"Saved dataset inspections summary to {inspections_summary_path}")
    
    # 4. Data Preprocessing
    logger.info("Starting data cleaning and preprocessing...")
    df_hist_cleaned = clean_historical_data(df_hist_raw)
    df_fg_cleaned = clean_fear_greed_data(df_fg_raw)
    
    # Merge datasets
    df_merged = merge_datasets(df_hist_cleaned, df_fg_cleaned)
    
    # 5. Feature Engineering
    logger.info("Starting feature engineering...")
    df_featured = add_features(df_merged)
    
    # Save cleaned and engineered dataset
    cleaned_csv_path = dirs["cleaned_data"] / "cleaned_trader_data.csv"
    df_featured.to_csv(cleaned_csv_path, index=False)
    logger.info(f"Saved final cleaned and featured dataset to: {cleaned_csv_path}")
    
    # 6. Statistical Analysis
    logger.info("Performing statistical grouping and summarization...")
    # Compute stats for Closed PnL by Sentiment
    pnl_stats = compute_group_statistics(df_featured, "Closed PnL", "classification")
    pnl_stats_path = dirs["tables"] / "pnl_stats_by_sentiment.csv"
    pnl_stats.to_csv(pnl_stats_path, index=False)
    logger.info(f"Saved PnL statistics to {pnl_stats_path}")
    
    # Compute stats for Leverage by Sentiment
    leverage_stats = compute_group_statistics(df_featured, "Leverage", "classification")
    leverage_stats_path = dirs["tables"] / "leverage_stats_by_sentiment.csv"
    leverage_stats.to_csv(leverage_stats_path, index=False)
    logger.info(f"Saved leverage statistics to {leverage_stats_path}")
    
    # Run hypothesis testing
    test_results = run_significance_tests(df_featured, dirs["tables"])
    logger.info("Hypothesis testing complete.")
    
    # 7. Visualization
    logger.info("Generating publication-quality figures...")
    generate_all_plots(df_featured, dirs["figures"])
    
    logger.info("Pipeline execution completed successfully!")

if __name__ == "__main__":
    main()
