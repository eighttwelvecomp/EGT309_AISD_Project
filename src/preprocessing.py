"""Data cleaning, feature engineering, feature selection and train/test split."""
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.leakage import LeakageDetector

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Turns the raw readings into model-ready train and test sets.

    Only cleaning steps that learn nothing from the data are done here (fixing
    signs, flags, thresholds). Imputation and scaling learn statistics, so they
    live inside each model's sklearn Pipeline (e.g. random_forest.py) and are fitted on the training
    split only, which prevents data leakage.
    """

    VALID_VIBRATION_STRATEGIES = ("abs", "median")

    def __init__(self, config: Dict[str, Any]):
        self.columns = config["columns"]
        self.cleaning = config["cleaning"]
        self.features = config["features"]
        self.model_columns = list(self.features["model_columns"])
        self.split_cfg = config["split"]
        self.db_path = Path(config["paths"]["sqlite_db"])
        self.target = self.columns["target"]
        self.leakage = LeakageDetector(config)
        self._validate()

    def _validate(self) -> None:
        """Fail early with a clear message if the config has an unsupported option."""
        strategy = self.cleaning["negative_vibration_strategy"]
        if strategy not in self.VALID_VIBRATION_STRATEGIES:
            raise ValueError(f"negative_vibration_strategy must be one of "
                             f"{self.VALID_VIBRATION_STRATEGIES}, got {strategy!r}")
        if not self.model_columns or len(set(self.model_columns)) != len(self.model_columns):
            raise ValueError("features.model_columns must not be empty or contain duplicates")

    # ------------------------------------------------------------------ cleaning
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicates, fix negative vibration and flag missing temperature."""
        df = df.copy()

        if self.cleaning["drop_duplicates"]:
            before = len(df)
            df = df.drop_duplicates()
            logger.info("Dropped %d duplicate rows", before - len(df))

        negative = df["vibration"] < 0
        if self.cleaning["negative_vibration_strategy"] == "abs":
            # Negative readings are sign-flipped real values (EDA §3.4)
            df["vibration"] = df["vibration"].abs()
            logger.info("Took abs() of %d negative vibration readings", negative.sum())
        else:
            # Alternative: treat as missing; the pipeline imputer fills them in
            df.loc[negative, "vibration"] = np.nan
            logger.info("Set %d negative vibration readings to NaN", negative.sum())

        if self.cleaning["add_missing_indicator"]:
            # Temperature is MCAR, but the flag keeps the "was imputed" info (EDA §3.5)
            df["temperature_missing"] = df["temperature"].isna().astype(int)
            logger.info("Flagged %d rows with missing temperature",
                        df["temperature_missing"].sum())
        return df

    # ------------------------------------------------------- feature engineering
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add threshold features based on the plant's anomaly rule (EDA §10).

        Missing temperature gives temp_over_90 = 0 and a NaN distance; the NaN is
        imputed later in the model pipeline.
        """
        df = df.copy()
        flags = self.features["threshold_flags"]
        temp_limit, vib_limit = flags["temperature"], flags["vibration"]

        if flags["enabled"]:
            df["temp_over_90"] = (df["temperature"] > temp_limit).astype(int)
            df["vib_over_80"] = (df["vibration"] > vib_limit).astype(int)
        if self.features["threshold_distance"]:
            df["temp_dist_to_limit"] = df["temperature"] - temp_limit
            df["vib_dist_to_limit"] = df["vibration"] - vib_limit
        return df

    def save_cleaned(self, df: pd.DataFrame) -> None:
        """Write the cleaned, feature-engineered data to a SQLite table."""
        if not self.cleaning["save_cleaned"]:
            return
        table = self.cleaning["cleaned_table"]
        if not table.isidentifier():
            raise ValueError(f"Invalid SQLite table name in config: {table!r}")
        with closing(sqlite3.connect(self.db_path)) as conn:
            df.to_sql(table, conn, if_exists="replace", index=False)
        logger.info("Saved cleaned data (%d rows) to SQLite table '%s'", len(df), table)

    # ---------------------------------------------------------- feature selection
    def candidate_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Split the frame into every candidate column (no ids, no target) and the target.

        The leakage check scores all of these, including columns the models do not use.
        """
        excluded = set(self.columns["id_cols"]) | {self.target}
        cols = [c for c in df.columns if c not in excluded]
        logger.info("Candidate features (%d): %s", len(cols), cols)
        return df[cols], df[self.target]

    def select_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Keep only the model inputs listed in config.features.model_columns."""
        missing = [c for c in self.model_columns if c not in X.columns]
        if missing:
            raise ValueError(f"features.model_columns lists columns that are not available: "
                             f"{missing}. Available: {list(X.columns)}")
        return X[self.model_columns].copy()

    def split(self, X: pd.DataFrame, y: pd.Series):
        """Stratified train/test split so both sets keep the ~80/20 class ratio."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.split_cfg["test_size"],
            stratify=y if self.split_cfg["stratify"] else None,
            random_state=self.split_cfg["random_state"],
        )
        logger.info("Train: %d rows (%.1f%% positive) | Test: %d rows (%.1f%% positive)",
                    len(X_train), 100 * y_train.mean(), len(X_test), 100 * y_test.mean())
        return X_train, X_test, y_train, y_test

    def check_leakage(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Score every candidate column for leakage (report only, nothing is dropped)."""
        if not self.leakage.enabled:
            logger.info("Leakage check disabled - leakage_report.csv is not updated")
            return
        self.leakage.check(X_train, y_train, self.model_columns)

    @staticmethod
    def encode_categoricals(X_train: pd.DataFrame,
                            X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """One-hot encode text columns, using the categories seen in training only."""
        text_cols = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
        for col in text_cols:
            categories = sorted(X_train[col].dropna().unique())
            X_train = X_train.assign(**{col: pd.Categorical(X_train[col], categories=categories)})
            X_test = X_test.assign(**{col: pd.Categorical(X_test[col], categories=categories)})
            X_train = pd.get_dummies(X_train, columns=[col], dtype=int)
            X_test = pd.get_dummies(X_test, columns=[col], dtype=int)
        return X_train, X_test

    # ------------------------------------------------------------------ run all
    def run(self, df: pd.DataFrame):
        """Clean, engineer, save, split, check leakage, select features and encode.

        The leakage check runs before the selection so that it can score every
        column, and after the split so that it only sees training rows.
        """
        df = self.engineer_features(self.clean(df))
        self.save_cleaned(df)
        X, y = self.candidate_features(df)
        X_train, X_test, y_train, y_test = self.split(X, y)
        self.check_leakage(X_train, y_train)
        X_train, X_test = self.select_features(X_train), self.select_features(X_test)
        X_train, X_test = self.encode_categoricals(X_train, X_test)
        logger.info("Final features (%d): %s", X_train.shape[1], list(X_train.columns))
        return X_train, X_test, y_train, y_test
