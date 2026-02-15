import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from smart_workout.features import build_feature_dataset
from smart_workout.ingest import make_processed_dataset
from smart_workout.outliers import remove_outliers_per_label
from smart_workout.paths import INTERIM_DIR, MODELS_DIR, RAW_DIR, REPORTS_DIR
from smart_workout.repetitions import evaluate_repetition_count, save_repetition_outputs
from smart_workout.train import save_training_outputs, train_and_select


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = make_processed_dataset(RAW_DIR)
    df.to_pickle(INTERIM_DIR / "01_data_processed.pkl")
    print("Step 1/5 complete: 01_data_processed.pkl")

    clean = remove_outliers_per_label(df)
    clean.to_pickle(INTERIM_DIR / "02_outliers_removed_chauvenets.pkl")
    print("Step 2/5 complete: 02_outliers_removed_chauvenets.pkl")

    features = build_feature_dataset(clean)
    features.to_pickle(INTERIM_DIR / "03_data_features.pkl")
    print("Step 3/5 complete: 03_data_features.pkl")

    result = train_and_select(features)
    save_training_outputs(
        result,
        MODELS_DIR / "exercise_classifier.joblib",
        REPORTS_DIR / "model_scores.csv",
        REPORTS_DIR / "model_metrics.json",
        REPORTS_DIR / "confusion_matrix.png",
    )
    print("Step 4/5 complete: model trained and artifacts saved")

    rep_df, mae, settings, tuning_df = evaluate_repetition_count(df, auto_tune=True)
    save_repetition_outputs(
        rep_df,
        mae,
        settings,
        REPORTS_DIR / "rep_count_report.csv",
        REPORTS_DIR / "rep_count_metrics.json",
        tuning_csv_path=REPORTS_DIR / "rep_tuning_results.csv",
        tuning_df=tuning_df,
    )
    print("Step 5/5 complete: repetition counting report saved")
    print(f"Repetition MAE: {mae:.4f}")


if __name__ == "__main__":
    main()
