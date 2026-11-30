"""Data-driven leakage check: scores how much each feature gives away the target.

Report only: the model inputs are chosen in config.features.model_columns. The check
runs on the TRAINING split only.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)


class LeakageDetector:
    """Flags a feature as leaky when it passes two tests (EDA §11). Drops nothing.

    1. Purity test: is there a region of the feature (e.g. machine_status == 2)
       holding at least `min_region_share` of the rows where at least
       `purity_threshold` of the rows need maintenance? A shallow decision tree
       finds these regions. Passing makes the feature a *suspect*.
    2. Lift test: does adding the suspect to the raw sensor readings raise the
       cross-validated score by more than `max_lift`?

    The purity test alone is not enough. Temperature > 90 also means 100%
    maintenance, because that is how the plant defines an anomaly, and it is real
    sensor signal. The lift test separates the two cases. A feature that only
    re-expresses the sensors (temp_over_90) adds nothing. A feature that pins down
    the label with information the sensors don't have (machine_status) adds a lot.

    The raw sensor columns are the reference, so they are never flagged.

    Limitation: lift measures new information, so a genuinely useful feature could
    also be flagged. Confirm flagged columns with domain knowledge. Here the target
    rule (EDA §10) confirms them: machine_status, anomaly_flag and
    predicted_remaining_life define the target, downtime_risk mirrors anomaly_flag,
    and failure_type records a failure.
    """

    def __init__(self, config: Dict[str, Any]):
        cfg = config["leakage_check"]
        self.enabled = cfg["enabled"]
        self.purity_threshold = cfg["purity_threshold"]
        self.min_region_share = cfg["min_region_share"]
        self.max_lift = cfg["max_lift"]
        self.cv_folds = cfg["cv_folds"]
        self.scoring = config["cv"]["scoring"]
        self.random_state = config["split"]["random_state"]
        self.baseline_cols = list(config["columns"]["sensor_cols"])
        self.report_path = Path(config["paths"]["results_dir"]) / "leakage_report.csv"
        self.report: pd.DataFrame | None = None

    @staticmethod
    def _to_numeric(X: pd.DataFrame) -> pd.DataFrame:
        """Turn text columns (e.g. failure_type) into integer codes for the tests."""
        X = X.copy()
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].astype("category").cat.codes
        return X

    def _max_purity(self, x: pd.DataFrame, y: pd.Series) -> float:
        """Highest share of positives in any region that holds enough rows."""
        tree = DecisionTreeClassifier(max_depth=3, random_state=self.random_state,
                                      min_samples_leaf=max(1, int(self.min_region_share * len(x))))
        leaves = tree.fit(x, y).apply(x)
        return float(y.groupby(leaves).mean().max())

    def _cv_score(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Mean cross-validated score of a fast boosting model on the given columns."""
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        model = HistGradientBoostingClassifier(random_state=self.random_state)
        return float(cross_val_score(model, X, y, cv=cv, scoring=self.scoring).mean())

    @staticmethod
    def _status(leaky: bool, used: bool) -> str:
        """Describe a column: is it used by the models, and should someone look at it?"""
        if leaky:
            return "WARNING" if used else "excluded"
        return "ok" if used else "unused"

    def check(self, X: pd.DataFrame, y: pd.Series, model_columns: List[str]) -> pd.DataFrame:
        """Score every column of X, save the report and warn if a model input looks leaky."""
        X = self._to_numeric(X)
        y = y.reset_index(drop=True)
        X = X.reset_index(drop=True)
        baseline = [c for c in self.baseline_cols if c in X.columns]
        base_score = self._cv_score(X[baseline], y)
        logger.info("Leakage check: raw-sensor baseline CV %s = %.4f", self.scoring, base_score)

        rows = []
        for col in X.columns:
            purity = self._max_purity(X[[col]], y)
            suspect = purity >= self.purity_threshold and col not in baseline
            lift = self._cv_score(X[baseline + [col]], y) - base_score if suspect else float("nan")
            rows.append({"feature": col, "max_purity": purity, "suspect": suspect,
                         f"lift_{self.scoring}": lift, "leaky": suspect and lift > self.max_lift})
        self.report = pd.DataFrame(rows).sort_values(f"lift_{self.scoring}", ascending=False)

        self.report["used_by_model"] = self.report["feature"].isin(model_columns)
        self.report["status"] = [self._status(leaky, used) for leaky, used
                                 in zip(self.report["leaky"], self.report["used_by_model"])]

        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report.to_csv(self.report_path, index=False)
        logger.info("Leakage report (saved to %s):\n%s", self.report_path,
                    self.report.to_string(index=False, float_format="%.3f"))
        flagged = self.report.loc[self.report["status"] == "WARNING", "feature"].tolist()
        if flagged:
            logger.warning("Possible leakage: the models use %s. Review "
                           "features.model_columns in config.yaml.", flagged)
        else:
            logger.info("Leakage check passed: no model input was flagged")
        return self.report
