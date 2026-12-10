"""Logistic Regression model: build, tune with GridSearchCV and save."""
import json
import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class LogisticRegressionTrainer:
    """Trains a Logistic Regression classifier for predicting maintenance_required.

    Why Logistic Regression: a simple, fast and interpretable baseline. It is linear,
    so it cannot find thresholds by itself, but temp_over_90 and vib_over_80 give it
    the plant's anomaly limits directly (EDA §10).

    The Pipeline is median imputer -> StandardScaler -> Logistic Regression. Scaling
    matters because regularisation penalises all coefficients equally. Both steps are
    re-fitted on the training part of every CV fold, avoiding leakage.
    """

    NAME = "logistic_regression"

    def __init__(self, config: Dict[str, Any]):
        self.model_cfg = config["models"][self.NAME]
        self.cv_cfg = config["cv"]
        self.impute_strategy = config["cleaning"]["temperature_impute_strategy"]
        self.model_path = Path(config["paths"]["model_dir"]) / f"{self.NAME}.joblib"
        self.results_dir = Path(config["paths"]["results_dir"]) / self.NAME
        self.search: GridSearchCV | None = None

    def build_pipeline(self) -> Pipeline:
        """Create the imputer + scaler + model pipeline using the fixed params from config."""
        return Pipeline([
            ("imputer", SimpleImputer(strategy=self.impute_strategy)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(**self.model_cfg.get("params", {}))),
        ])

    def tune(self, X: pd.DataFrame, y: pd.Series) -> Pipeline:
        """Search the param_grid from config with stratified K-fold CV; return the best pipeline."""
        param_grid = self.model_cfg.get("param_grid", {})
        cv = StratifiedKFold(n_splits=self.cv_cfg["n_splits"],
                             shuffle=self.cv_cfg["shuffle"],
                             random_state=self.cv_cfg["random_state"])
        self.search = GridSearchCV(
            estimator=self.build_pipeline(),
            param_grid=param_grid,
            scoring=self.cv_cfg["scoring"],
            cv=cv,
            n_jobs=self.cv_cfg["n_jobs"],
        )
        logger.info("Tuning Logistic Regression (%d parameter combinations x %d folds)...",
                    len(ParameterGrid(param_grid)), self.cv_cfg["n_splits"])
        self.search.fit(X, y)
        logger.info("Best CV %s = %.4f with %s", self.cv_cfg["scoring"],
                    self.search.best_score_, self.search.best_params_)
        return self.search.best_estimator_

    def save(self, model: Pipeline) -> None:
        """Save the fitted pipeline to saved_model/logistic_regression.joblib."""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, self.model_path)
        logger.info("Saved Logistic Regression to %s", self.model_path)

    def save_tuning_results(self) -> None:
        """Save the best hyperparameters found by the grid search to best_params.json."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "best_params.json").write_text(json.dumps(self.search.best_params_, indent=2),
                                                           encoding="utf-8")
        logger.info("Saved best parameters to %s", self.results_dir / "best_params.json")

    def run(self, X: pd.DataFrame, y: pd.Series) -> Pipeline:
        """Tune, save and return the best Logistic Regression pipeline."""
        model = self.tune(X, y)
        self.save(model)
        self.save_tuning_results()
        return model
