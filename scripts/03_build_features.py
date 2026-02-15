import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from smart_workout.features import build_feature_dataset
from smart_workout.paths import INTERIM_DIR


def main() -> None:
    in_path = INTERIM_DIR / "02_outliers_removed_chauvenets.pkl"
    out_path = INTERIM_DIR / "03_data_features.pkl"

    df = pd.read_pickle(in_path)
    features = build_feature_dataset(df)
    features.to_pickle(out_path)

    print(f"Saved: {out_path}")
    print(f"Shape: {features.shape}")


if __name__ == "__main__":
    main()

