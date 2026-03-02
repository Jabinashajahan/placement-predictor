import pandas as pd
from pathlib import Path
from typing import Tuple


DATA_PATH = Path(__file__).parent / "placementdata.csv"


def load_raw_data() -> pd.DataFrame:
    """Load the original placement dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def build_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build the ML-ready dataset.

    - Select useful features.
    - Encode the target label as 0/1.
    """
    df = load_raw_data()

    # Basic cleaning: strip column names and standardize values for binary columns
    df.columns = [c.strip() for c in df.columns]

    # Map target to numeric
    if "PlacementStatus" not in df.columns:
        raise KeyError("Expected 'PlacementStatus' column in dataset.")

    target = df["PlacementStatus"].map({"NotPlaced": 0, "Placed": 1})

    feature_cols = [
        "CGPA",
        "Internships",
        "Projects",
        "Workshops/Certifications",
        "AptitudeTestScore",
        "SoftSkillsRating",
        "ExtracurricularActivities",
        "PlacementTraining",
        "SSC_Marks",
        "HSC_Marks",
    ]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected feature columns: {missing}")

    X = df[feature_cols].copy()

    # Normalize simple Yes/No text to consistent form
    for col in ["ExtracurricularActivities", "PlacementTraining"]:
        X[col] = X[col].astype(str).str.strip().str.title()

    return X, target


if __name__ == "__main__":
    X, y = build_dataset()
    print("Dataset built.")
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts(normalize=True).rename('proportion')}")

