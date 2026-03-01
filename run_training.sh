#!/usr/bin/env bash
set -euo pipefail

echo "=== Data preprocessing ==="
python -m src.data_processing

echo "=== Feature engineering ==="
python -m src.feature_engineering

echo "=== Training model ==="
python -m src.model

echo "=== Done! Artifacts are in the 'artifacts/' folder. ==="
