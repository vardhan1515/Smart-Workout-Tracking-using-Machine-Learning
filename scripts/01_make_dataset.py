import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from smart_workout.ingest import make_processed_dataset
from smart_workout.paths import INTERIM_DIR, RAW_DIR


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df = make_processed_dataset(Path(RAW_DIR))
    out_path = INTERIM_DIR / "01_data_processed.pkl"
    df.to_pickle(out_path)
    print(f"Saved: {out_path}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
