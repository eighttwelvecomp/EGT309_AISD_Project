#!/usr/bin/env bash
# Runs the end-to-end ML pipeline: ingestion -> preprocessing -> training -> evaluation.
# Usage: bash run.sh [path/to/config.yaml]
set -euo pipefail

CONFIG_PATH="${1:-config.yaml}"

echo "Running ML pipeline with config: ${CONFIG_PATH}"
python -m src.main --config "${CONFIG_PATH}"
