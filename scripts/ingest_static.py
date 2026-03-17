"""
Static dataset ingestion entry point for the GMV Forecaster.

Loads a Kaggle influencer ROI CSV into PostgreSQL creators and campaigns tables,
then rebuilds the feature_vectors table and saves niche_medians.json artifact.

Usage:
    python scripts/ingest_static.py [csv_path]

    csv_path: Path to the Kaggle ROI CSV file.
              Defaults to data/raw/influencer_roi.csv if not provided.

Prerequisites:
    1. PostgreSQL running with the gmv_forecaster database created.
    2. Alembic migrations applied: `alembic upgrade head`
    3. CSV placed in data/raw/ (or path provided as argument).
"""
import sys
import os

# Ensure src/ is importable when running as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.kaggle_loader import load_roi_dataset

# Import rebuild from scripts/rebuild_features.py using sys.path
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)
from rebuild_features import rebuild


if __name__ == "__main__":
    # Default CSV path if not provided as argument
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/influencer_roi.csv"

    print(f"Loading dataset from: {csv_path}")
    count = load_roi_dataset(csv_path)
    print(f"Ingested {count} campaigns from {csv_path}")

    print("Rebuilding feature vectors...")
    fv_count = rebuild()
    print(f"Feature vectors rebuilt ({fv_count} rows). Niche medians saved to artifacts/niche_medians.json")
