"""Gradient Boosting model: build, tune with GridSearchCV and save."""
import json
import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class GradientBoostTrainer:
    """Trains a HistGradientBoostingClassifier for predicting maintenance_required.

    Why Gradient Boosting: trees are added one at a time, each correcting the errors
    of the previous ones. It learns the plant's thresholds and non-linear effects,
    and the histogram version is fast on 80,000 training rows.

    Unlike the other models there is no imputer or scaler: this algorithm handles
    missing temperature natively (it learns which branch missing values follow), and
    trees do not need scaling.
    """

    NAME = "gradient_boost"

    def __init__(self, config: Dict[str, Any]):
        self.model_cfg = config["models"][self.NAME]
        self.cv_cfg = config["cv"]
        self.model_path = Path(config["paths"]["model_dir"]) / f"{self.NAME}.joblib"
        self.results_dir = Path(config["paths"]["results_dir"]) / self.NAME
        self.search: GridSearchCV | None = None

    def build_pipeline(self) -> Pipeline:
        """Create the model pipeline using the fixed params from config."""
        return Pipeline([
            ("model", HistGradientBoostingClassifier(**self.model_cfg.get("params", {}))),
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
        logger.info("Tuning Gradient Boosting (%d parameter combinations x %d folds)...",
                    len(ParameterGrid(param_grid)), self.cv_cfg["n_splits"])
        self.search.fit(X, y)
        logger.info("Best CV %s = %.4f with %s", self.cv_cfg["scoring"],
                    self.search.best_score_, self.search.best_params_)
        return self.search.best_estimator_

    def save(self, model: Pipeline) -> None:
        """Save the fitted pipeline to saved_model/gradient_boost.joblib."""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, self.model_path)
        logger.info("Saved Gradient Boosting to %s", self.model_path)

    def save_tuning_results(self) -> None:
        """Save the best hyperparameters found by the grid search to best_params.json."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "best_params.json").write_text(json.dumps(self.search.best_params_, indent=2),
                                                           encoding="utf-8")
        logger.info("Saved best parameters to %s", self.results_dir / "best_params.json")

    def run(self, X: pd.DataFrame, y: pd.Series) -> Pipeline:
        """Tune, save and return the best Gradient Boosting pipeline."""
        model = self.tune(X, y)
        self.save(model)
        self.save_tuning_results()
        return model
