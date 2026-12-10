"""Model evaluation: test-set metrics, confusion matrices and feature importance."""
import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")  # save plots to files; no display needed (works in Docker)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             classification_report, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

# Metrics computed from hard predictions vs from predicted probabilities
LABEL_METRICS = {"recall": recall_score, "precision": precision_score,
                 "f1": f1_score, "accuracy": accuracy_score}
PROBA_METRICS = {"roc_auc": roc_auc_score, "average_precision": average_precision_score}


class ModelEvaluator:
    """Scores fitted models on the held-out test set and saves the results.

    Each model's files go to <results_dir>/<model name>/. The table comparing the
    models is saved in <results_dir> itself.
    """

    def __init__(self, config: Dict[str, Any]):
        self.cfg = config["evaluation"]
        self.random_state = config["split"]["random_state"]
        self.results_dir = Path(config["paths"]["results_dir"])
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def model_dir(self, name: str) -> Path:
        """Return (and create) the results subfolder of one model."""
        path = self.results_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def predict(self, model: Pipeline, X: pd.DataFrame) -> pd.Series:
        """Predict class 1 when its probability reaches the configured threshold."""
        proba = model.predict_proba(X)[:, 1]
        return (proba >= self.cfg["decision_threshold"]).astype(int)

    def compute_metrics(self, model: Pipeline, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Return every metric listed in config.evaluation.metrics."""
        y_pred = self.predict(model, X)
        y_proba = model.predict_proba(X)[:, 1]
        scores = {}
        for metric in self.cfg["metrics"]:
            if metric in LABEL_METRICS:
                scores[metric] = LABEL_METRICS[metric](y, y_pred)
            elif metric in PROBA_METRICS:
                scores[metric] = PROBA_METRICS[metric](y, y_proba)
            else:
                raise KeyError(f"Unknown metric '{metric}' in config.evaluation.metrics")
        return scores

    def save_confusion_matrix(self, name: str, model: Pipeline,
                              X: pd.DataFrame, y: pd.Series) -> None:
        """Plot and save the confusion matrix for one model."""
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y, self.predict(model, X), display_labels=["No maint.", "Maint."],
            cmap="Blues", values_format="d", ax=ax)
        ax.set_title(f"Confusion matrix - {name}")
        fig.tight_layout()
        fig.savefig(self.model_dir(name) / "confusion_matrix.png", dpi=120)
        plt.close(fig)

    def feature_importance(self, name: str, model: Pipeline,
                           X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Permutation importance: how much the score drops when one feature is shuffled.

        Works the same way for every model type, so the models can be compared fairly.
        Note: features carrying the same information (e.g. temperature and
        temp_over_90) partly cover for each other, so each one's importance is
        understated.
        """
        metric = self.cfg["importance_metric"]
        result = permutation_importance(
            model, X, y, scoring=metric,
            n_repeats=self.cfg["permutation_repeats"],
            random_state=self.random_state, n_jobs=-1)
        importance = (pd.DataFrame({"feature": X.columns,
                                    "importance_mean": result.importances_mean,
                                    "importance_std": result.importances_std})
                      .sort_values("importance_mean", ascending=False))
        importance.to_csv(self.model_dir(name) / "feature_importance.csv", index=False)

        top = importance.head(self.cfg["top_n_features"]).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"],
                color="#55A868")
        ax.set_title(f"Permutation importance ({metric}) - {name}")
        ax.set_xlabel(f"drop in {metric} when shuffled")
        fig.tight_layout()
        fig.savefig(self.model_dir(name) / "feature_importance.png", dpi=120)
        plt.close(fig)
        return importance

    def save_precision_recall_curve(self, models: Dict[str, Pipeline],
                                    X: pd.DataFrame, y: pd.Series) -> None:
        """Plot the precision-recall curve of every model on one chart.

        Each point on a curve is one decision threshold. The dot marks the threshold
        actually used (evaluation.decision_threshold), i.e. the values in metrics.csv.
        The dashed line is the share of maintenance rows: a model that guesses at
        random scores this precision at every recall.
        """
        threshold = self.cfg["decision_threshold"]
        fig, ax = plt.subplots(figsize=(7, 5))
        for name, model in models.items():
            proba = model.predict_proba(X)[:, 1]
            precision, recall, _ = precision_recall_curve(y, proba)
            ap = average_precision_score(y, proba)
            line, = ax.plot(recall, precision, lw=2, label=f"{name} (AP = {ap:.3f})")
            y_pred = (proba >= threshold).astype(int)
            ax.scatter(recall_score(y, y_pred), precision_score(y, y_pred, zero_division=0),
                       color=line.get_color(), s=60, zorder=3, edgecolor="black")
        ax.axhline(y.mean(), color="grey", ls="--", lw=1,
                   label=f"random guess (precision = {y.mean():.2f})")
        ax.set_xlabel("Recall (share of maintenance cases caught)")
        ax.set_ylabel("Precision (share of alerts that are correct)")
        ax.set_title(f"Precision-recall curves (dot = threshold {threshold})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.results_dir / "precision_recall_curve.png", dpi=120)
        plt.close(fig)

    def evaluate_all(self, models: Dict[str, Pipeline],
                     X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Evaluate every model, save plots and a comparison table, and return the table."""
        rows = {}
        for name, model in models.items():
            rows[name] = self.compute_metrics(model, X, y)
            report = classification_report(y, self.predict(model, X), zero_division=0,
                                           target_names=["No maint.", "Maint."], digits=3)
            logger.info("%s test-set report:\n%s", name, report)
            pd.DataFrame([rows[name]]).round(4).to_csv(self.model_dir(name) / "metrics.csv", index=False)
            if self.cfg["save_confusion_matrix"]:
                self.save_confusion_matrix(name, model, X, y)
            if self.cfg["save_feature_importance"]:
                top = self.feature_importance(name, model, X, y).head(self.cfg["top_n_features"])
                logger.info("%s top features:\n%s", name, top.to_string(index=False))

        results = (pd.DataFrame(rows).T
                   .sort_values(self.cfg["primary_metric"], ascending=False)
                   .round(4))
        results.to_csv(self.results_dir / "model_comparison.csv")
        if self.cfg.get("save_precision_recall_curve", True):
            self.save_precision_recall_curve(models, X, y)
        logger.info("Results saved to %s", self.results_dir)
        return results
