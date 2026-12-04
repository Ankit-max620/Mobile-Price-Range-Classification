
import sys

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.components.data_transformation import DataTransformation
from src.logger import logging
from src.exception import CustomException


class ModelTrainer:

    def __init__(self):
        self.models = {
            "LogisticRegression": LogisticRegression(
                max_iter=2000,
                random_state=42
            ),
            "RandomForest": RandomForestClassifier(
                random_state=42
            ),
            "XGBoost": XGBClassifier(
                eval_metric="mlogloss",
                random_state=42
            )
        }

    def evaluate_models(self, X_train, y_train):

        try:
            scores = {}

            for name, model in self.models.items():

                pipeline = Pipeline(
                    steps=[
                        (
                            "preprocessor",
                            DataTransformation().get_data_transformer_object()
                        ),
                        ("classifier", model)
                    ]
                )

                cv_scores = cross_val_score(
                    pipeline,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="roc_auc_ovr",
                    n_jobs=-1
                )

                scores[name] = cv_scores.mean()

                print(f"{name}: Mean CV AUC = {cv_scores.mean():.4f}")

            return scores

        except Exception as e:
            logging.exception("Error during model evaluation")
            raise CustomException(e, sys) from e

    def tune_best_model(self, X_train, y_train):

        try:
            logging.info("Starting Logistic Regression hyperparameter tuning")

            pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        DataTransformation().get_data_transformer_object()
                    ),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=2000,
                            random_state=42
                        )
                    )
                ]
            )

            param_grid = {
                "classifier__C": [0.01, 0.1, 1, 10, 100]
            }

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv=5,
                scoring="roc_auc_ovr",
                n_jobs=-1,
                verbose=1
            )

            search.fit(X_train, y_train)

            print("BEST PARAMETERS:", search.best_params_)
            print("BEST CV AUC:", search.best_score_)

            return search.best_estimator_, search.best_score_

        except Exception as e:
            logging.exception("Error during hyperparameter tuning")
            raise CustomException(e, sys) from e
