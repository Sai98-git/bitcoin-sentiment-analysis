"""
Preprocessing Module
--------------------
Handles the data cleaning, date parsing, missing date imputation for
the Fear & Greed Index, and merging of the datasets.
"""

import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

def inspect_dataset(df: pd.DataFrame, name: str) -> dict:
    """
    Automatically inspects a dataset and returns its metadata.

    Parameters:
    -----------
    df : pd.DataFrame
        The DataFrame to inspect.
    name : str
        The name of the dataset for logging.

    Returns:
    --------
    dict
        A dictionary containing dataset statistics.
    """
    logger.info(f"--- Automated Inspection of {name} ---")
    info_dict = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "dtypes": df.dtypes.apply(lambda x: str(x)).to_dict()
    }
    
    # Identify numeric vs categorical
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=[object, "category"]).columns.tolist()
    info_dict["numeric_columns"] = numeric_cols
    info_dict["categorical_columns"] = categorical_cols

    logger.info(f"Shape: {info_dict['shape']}")
    logger.info(f"Duplicates: {info_dict['duplicates']}")
    logger.info(f"Numeric Columns: {numeric_cols}")
    logger.info(f"Categorical Columns: {categorical_cols}")
    logger.info("Missing values per column:")
    for col, nulls in info_dict["missing_values"].items():
        if nulls > 0:
            logger.warning(f"  {col}: {nulls} missing values")
        else:
            logger.info(f"  {col}: {nulls} missing values")
            
    return info_dict

def clean_historical_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the historical trader data: parses timestamps and drops unnecessary columns.

    Parameters:
    -----------
    df : pd.DataFrame
        The raw historical data.

    Returns:
    --------
    pd.DataFrame
        Cleaned historical data.
    """
    df_clean = df.copy()
    
    # Parse Timestamp IST (Format: DD-MM-YYYY HH:MM)
    logger.info("Parsing Timestamp IST...")
    df_clean["Timestamp_Parsed"] = pd.to_datetime(df_clean["Timestamp IST"], format="%d-%m-%Y %H:%M")
    
    # Extract trading date as string for merging
    df_clean["trade_date"] = df_clean["Timestamp_Parsed"].dt.strftime("%Y-%m-%d")
    
    return df_clean

def clean_fear_greed_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the Fear & Greed Index data and fills in missing dates.
    This ensures that daily sentiment is available for all trading dates (e.g., 2024-10-26).

    Parameters:
    -----------
    df : pd.DataFrame
        The raw Fear & Greed Index.

    Returns:
    --------
    pd.DataFrame
        Cleaned Fear & Greed index with complete date sequence and imputed values.
    """
    df_clean = df.copy()
    
    # Ensure date is parsed
    df_clean["date_parsed"] = pd.to_datetime(df_clean["date"])
    
    # Set as index and reindex to complete date sequence
    df_clean = df_clean.set_index("date_parsed")
    min_date = df_clean.index.min()
    max_date = df_clean.index.max()
    
    logger.info(f"Reindexing Fear & Greed Index to daily frequency from {min_date.date()} to {max_date.date()}")
    full_date_range = pd.date_range(start=min_date, end=max_date, freq="D")
    df_clean = df_clean.reindex(full_date_range)
    
    # Restore the date string column
    df_clean["date"] = df_clean.index.strftime("%Y-%m-%d")
    
    # Interpolate missing numeric values (like 'value' and 'timestamp')
    df_clean["value"] = df_clean["value"].interpolate(method="linear").round().astype(int)
    # Re-impute timestamp
    df_clean["timestamp"] = df_clean["timestamp"].interpolate(method="linear").astype(np.int64)
    
    # Forward and backward fill classification (categorical)
    df_clean["classification"] = df_clean["classification"].ffill().bfill()
    
    df_clean = df_clean.reset_index(drop=True)
    logger.info("Imputation complete for Fear & Greed Index.")
    return df_clean

def merge_datasets(df_hist: pd.DataFrame, df_fg: pd.DataFrame) -> pd.DataFrame:
    """
    Merges historical trader performance data with Fear & Greed index.
    Performs a left merge on the trading date.

    Parameters:
    -----------
    df_hist : pd.DataFrame
        Cleaned historical trades.
    df_fg : pd.DataFrame
        Cleaned Fear & Greed Index.

    Returns:
    --------
    pd.DataFrame
        Merged dataset.
    """
    logger.info("Merging historical trades with daily sentiment data...")
    # Perform left join on the trade date string
    df_merged = pd.merge(
        df_hist, 
        df_fg[["date", "value", "classification"]], 
        left_on="trade_date", 
        right_on="date", 
        how="left"
    )
    
    # Check if there are any remaining null values in the merged Fear & Greed columns
    missing_fg_values = df_merged["value"].isna().sum()
    if missing_fg_values > 0:
        logger.warning(f"There are {missing_fg_values} trades with missing Fear & Greed values after merging. Filling...")
        df_merged["value"] = df_merged["value"].ffill().bfill()
        df_merged["classification"] = df_merged["classification"].ffill().bfill()
    
    # Drop redundant merge columns if needed
    if "date" in df_merged.columns:
        df_merged = df_merged.drop(columns=["date"])
        
    logger.info(f"Merge complete. Merged shape: {df_merged.shape}")
    return df_merged
