"""Entry point: runs ingestion -> preprocessing -> training -> evaluation.

Usage (from the project root):
    python -m src.main --config config.yaml
"""
import argparse
import logging
import time

from src.evaluate import ModelEvaluator
from src.gradient_boost import GradientBoostTrainer
from src.ingestion import DataIngestor
from src.logistic_regression import LogisticRegressionTrainer
from src.preprocessing import DataPreprocessor
from src.random_forest import RandomForestTrainer
from src.utils import load_config, setup_logging

logger = logging.getLogger("pipeline")


def parse_args() -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(description="Predictive maintenance ML pipeline")
    parser.add_argument("--config", default="config.yaml", help="path to the YAML config file")
    return parser.parse_args()


def main() -> None:
    """Run every pipeline stage in order, using settings from the config file."""
    args = parse_args()
    config = load_config(args.config)
    setup_logging(config["logging"]["level"])
    start = time.time()

    logger.info("=== 1/4 Ingestion ===")
    df = DataIngestor(config).load()

    logger.info("=== 2/4 Preprocessing ===")
    X_train, X_test, y_train, y_test = DataPreprocessor(config).run(df)

    logger.info("=== 3/4 Training ===")
    # Each model has its own trainer file; add the others here as they are written.
    models = {}
    if config["models"]["random_forest"]["enabled"]:
        models["random_forest"] = RandomForestTrainer(config).run(X_train, y_train)
    if config["models"]["logistic_regression"]["enabled"]:
        models["logistic_regression"] = LogisticRegressionTrainer(config).run(X_train, y_train)
    if config["models"]["gradient_boost"]["enabled"]:
        models["gradient_boost"] = GradientBoostTrainer(config).run(X_train, y_train)
    if not models:
        raise ValueError("No models enabled in config.yaml (set models.<name>.enabled: true)")

    logger.info("=== 4/4 Evaluation ===")
    results = ModelEvaluator(config).evaluate_all(models, X_test, y_test)

    logger.info("Model comparison on the test set:\n%s", results.to_string())
    logger.info("Best model by %s: %s", config["evaluation"]["primary_metric"], results.index[0])
    logger.info("Pipeline finished in %.1f s", time.time() - start)


if __name__ == "__main__":
    main()
