#%%
"""
Horizon Hotels Group: Random Forest cancellation analysis worker.

Receives data from the Pipeline Manager, trains and evaluates
the approved Random Forest configuration, and returns results.
Does not independently load, print, or export datasets.

"""


from typing import Dict, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class RandomForestCancellationAnalysis:
    """Load, validate, split, train, and evaluate cancellation data."""

    TARGET = "is_canceled"
    TRAIN_FRACTION = 0.80
    DATE_COLUMNS = (
        "arrival_date_year",
        "arrival_date_month",
        "arrival_date_day_of_month",
    )
    NUMERIC_FEATURES = ("lead_time", "adr", "adults", "children")
    CATEGORICAL_FEATURES = ("market_segment", "deposit_type", "customer_type")
    FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    MONTH_NUMBERS = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }
    MODEL_PARAMETERS = {
        "n_estimators": 400,
        "max_depth": 30,
        "min_samples_split": 10,
        "min_samples_leaf": 2,
        "max_features": 0.5,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }

    def __init__(self):
        self.data = None
        self.train_data = None
        self.test_data = None
        self.model = None

    @staticmethod
    def validate_columns(data: pd.DataFrame, required_columns: Tuple[str, ...]) -> None:
        """Raise a clear error when required fields are absent."""
        missing = sorted(set(required_columns) - set(data.columns))
        if missing:
            raise ValueError(f"Required columns missing: {missing}")

    @classmethod
    def add_arrival_date(cls, data: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with arrival_date derived in memory."""
        cls.validate_columns(data, cls.DATE_COLUMNS)
        result = data.copy()
        month = result["arrival_date_month"].map(cls.MONTH_NUMBERS)
        if month.isna().any():
            raise ValueError("Unknown or missing arrival month detected.")
        result["arrival_date"] = pd.to_datetime(
            {
                "year": result["arrival_date_year"],
                "month": month,
                "day": result["arrival_date_day_of_month"],
            },
            errors="raise",
        )
        return result

    def load_data(self, data: pd.DataFrame) -> pd.DataFrame:
        required = self.DATE_COLUMNS + (self.TARGET,) + self.FEATURES
        self.validate_columns(data, required)

        if data[self.TARGET].isna().any():
            raise ValueError("Cancellation target contains missing values.")

        if not set(data[self.TARGET].unique()).issubset({0, 1}):
            raise ValueError("Cancellation target must contain only 0 and 1.")

        self.data = self.add_arrival_date(data)
        return self.data

    def split_by_arrival_date(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split chronologically, keeping every date wholly in one partition."""
        if not 0 < self.TRAIN_FRACTION < 1:
            raise ValueError("train_fraction must be between 0 and 1.")
        ordered = data.sort_values("arrival_date", kind="stable").reset_index(drop=True)
        split_index = int(len(ordered) * self.TRAIN_FRACTION)
        if split_index <= 0 or split_index >= len(ordered):
            raise ValueError("Not enough rows to create train and test partitions.")
        split_date = ordered.loc[split_index, "arrival_date"]
        train_data = ordered.loc[ordered["arrival_date"] < split_date].copy()
        test_data = ordered.loc[ordered["arrival_date"] >= split_date].copy()
        if train_data.empty or test_data.empty:
            raise ValueError("Chronological split produced an empty partition.")
        if train_data["arrival_date"].max() >= test_data["arrival_date"].min():
            raise AssertionError("Arrival dates overlap between train and test.")
        return train_data, test_data

    @classmethod
    def build_pipeline(cls) -> Pipeline:
        """Build preprocessing and the selected Random Forest in one pipeline."""
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, list(cls.NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(cls.CATEGORICAL_FEATURES)),
        ])
        classifier = RandomForestClassifier(**cls.MODEL_PARAMETERS)
        return Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ])

    @staticmethod
    def calculate_metrics(y_true: pd.Series, predictions, probabilities) -> Dict[str, float]:
        """Return the main evaluation metrics as a simple data structure."""
        return {
            "accuracy": accuracy_score(y_true, predictions),
            "roc_auc": roc_auc_score(y_true, probabilities),
            "pr_auc": average_precision_score(y_true, probabilities),
        }

    
    def fit_and_evaluate(self, train_data, test_data):
        self.model = self.build_pipeline()
        self.model.fit(train_data[list(self.FEATURES)], train_data[self.TARGET])

        predictions = self.model.predict(test_data[list(self.FEATURES)])
        probabilities = self.model.predict_proba(test_data[list(self.FEATURES)])[:, 1]

        metrics = self.calculate_metrics(
            test_data[self.TARGET], predictions, probabilities
    )

        report = classification_report(
            test_data[self.TARGET], predictions,
            labels=[0, 1], target_names=["Not canceled", "Canceled"],
            zero_division=0, output_dict=True
    )

        matrix = confusion_matrix(
            test_data[self.TARGET], predictions, labels=[0, 1]
    )

        return {
            "model": self.model,
            "metrics": metrics,
            "predictions": predictions,
            "probabilities": probabilities,
            "classification_report": report,
            "confusion_matrix": matrix,
            "test_data": test_data
    }
    def run(self, data: pd.DataFrame) -> dict:
        data = self.load_data(data)
        self.train_data, self.test_data = self.split_by_arrival_date(data)
        return self.fit_and_evaluate(self.train_data, self.test_data)
    




# %%
