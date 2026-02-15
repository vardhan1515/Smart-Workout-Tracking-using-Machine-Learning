import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from smart_workout.paths import INTERIM_DIR, MODELS_DIR, REPORTS_DIR
from smart_workout.train import save_training_outputs, train_and_select


def main() -> None:
    in_path = INTERIM_DIR / "03_data_features.pkl"
    df = pd.read_pickle(in_path)
    result = train_and_select(df)

    model_path = MODELS_DIR / "exercise_classifier.joblib"
    scores_path = REPORTS_DIR / "model_scores.csv"
    metrics_path = REPORTS_DIR / "model_metrics.json"
    cm_plot_path = REPORTS_DIR / "confusion_matrix.png"

    save_training_outputs(result, model_path, scores_path, metrics_path, cm_plot_path)

    best = result["best"]
    print(f"Best model: {best['model_name']}")
    print(f"Best feature set: {best['feature_set_name']}")
    print(f"Accuracy: {best['accuracy']:.4f}")


if __name__ == "__main__":
    main()

