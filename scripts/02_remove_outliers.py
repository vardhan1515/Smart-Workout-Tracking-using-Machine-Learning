import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from smart_workout.outliers import remove_outliers_per_label
from smart_workout.paths import INTERIM_DIR


def main() -> None:
    in_path = INTERIM_DIR / "01_data_processed.pkl"
    out_path = INTERIM_DIR / "02_outliers_removed_chauvenets.pkl"

    df = pd.read_pickle(in_path)
    clean = remove_outliers_per_label(df)
    clean.to_pickle(out_path)

    print(f"Saved: {out_path}")
    print(f"Shape: {clean.shape}")


if __name__ == "__main__":
    main()

