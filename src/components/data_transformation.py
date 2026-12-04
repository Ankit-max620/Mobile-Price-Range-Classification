import joblib

import os
import sys
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.logger import logging
from src.exception import CustomException


class DataTransformation:

    def __init__(self):
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )

    def get_data_transformer_object(self):

        try:
            numerical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("numerical", numerical_pipeline, slice(0, None))
                ]
            )

            return preprocessor

        except Exception as e:
            logging.exception("Error creating data transformer")
            raise CustomException(e, sys) from e

    def initiate_data_transformation(self):

        try:
            logging.info("Starting data transformation")

            train_df = pd.read_csv("artifacts/train.csv")
            test_df = pd.read_csv("artifacts/test.csv")

            target_column = "price_range"

            X_train = train_df.drop(columns=[target_column])
            y_train = train_df[target_column]

            X_test = test_df.drop(columns=[target_column])
            y_test = test_df[target_column]

            preprocessor = self.get_data_transformer_object()

            X_train_transformed = preprocessor.fit_transform(X_train)
            X_test_transformed = preprocessor.transform(X_test)


            os.makedirs("artifacts", exist_ok=True)

            joblib.dump(preprocessor, self.preprocessor_path)

            logging.info("Preprocessor saved successfully")
            logging.info("Data transformation completed")

            return (
                X_train_transformed,
                X_test_transformed,
                y_train,
                y_test,
                preprocessor
            )

        except Exception as e:
            logging.exception("Error during data transformation")
            raise CustomException(e, sys) from e
