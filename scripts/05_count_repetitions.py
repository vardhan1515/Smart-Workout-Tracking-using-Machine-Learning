import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from smart_workout.paths import INTERIM_DIR, REPORTS_DIR
from smart_workout.repetitions import evaluate_repetition_count, save_repetition_outputs


def main() -> None:
    in_path = INTERIM_DIR / "01_data_processed.pkl"
    df = pd.read_pickle(in_path)
    rep_df, mae, settings, tuning_df = evaluate_repetition_count(df, auto_tune=True)

    csv_path = REPORTS_DIR / "rep_count_report.csv"
    json_path = REPORTS_DIR / "rep_count_metrics.json"
    tuning_csv_path = REPORTS_DIR / "rep_tuning_results.csv"
    save_repetition_outputs(
        rep_df,
        mae,
        settings,
        csv_path,
        json_path,
        tuning_csv_path=tuning_csv_path,
        tuning_df=tuning_df,
    )

    print(f"Saved: {csv_path}")
    print(f"Saved: {tuning_csv_path}")
    print(f"MAE: {mae:.4f}")


if __name__ == "__main__":
    main()
