import sys
import pandas as pd
from src.logger import logging
from src.exception import CustomException


def load_raw_data(path: str) -> pd.DataFrame:
    try:
        logging.info("Starting data ingestion for Mobile Price Range Classification")

        df = pd.read_csv(path)

        logging.info(f"Successfully loaded dataset: {path}")
        logging.info(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns")

        return df

    except Exception as e:
        logging.exception("Error occurred during data ingestion")
        raise CustomException(e, sys) from e
