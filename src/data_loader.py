"""
Data Loader Module
------------------
Handles path resolution and loading of CSV files into pandas DataFrames.
"""

import logging
from pathlib import Path
import pandas as pd

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_historical_data(filepath: Path) -> pd.DataFrame:
    """
    Loads the historical trader performance dataset from a CSV file.

    Parameters:
    -----------
    filepath : Path
        The absolute or relative path to the CSV file.

    Returns:
    --------
    pd.DataFrame
        Loaded trader data.
    """
    logger.info(f"Loading historical data from {filepath}")
    if not filepath.exists():
        raise FileNotFoundError(f"Historical data file not found at: {filepath}")
    
    df = pd.read_csv(filepath)
    logger.info(f"Successfully loaded historical data. Shape: {df.shape}")
    return df

def load_fear_greed_data(filepath: Path) -> pd.DataFrame:
    """
    Loads the Bitcoin Fear & Greed Index dataset from a CSV file.

    Parameters:
    -----------
    filepath : Path
        The absolute or relative path to the CSV file.

    Returns:
    --------
    pd.DataFrame
        Loaded Fear & Greed data.
    """
    logger.info(f"Loading Fear & Greed Index from {filepath}")
    if not filepath.exists():
        raise FileNotFoundError(f"Fear & Greed Index file not found at: {filepath}")
    
    df = pd.read_csv(filepath)
    logger.info(f"Successfully loaded Fear & Greed Index. Shape: {df.shape}")
    return df
