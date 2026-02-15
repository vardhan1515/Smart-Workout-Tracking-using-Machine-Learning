import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_feature_sets(columns: list[str]) -> dict[str, list[str]]:
    basic = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
    square = ["acc_r", "gyr_r"]
    pca = ["pca_1", "pca_2", "pca_3"]
    temporal = [c for c in columns if "_temp_" in c]
    frequency = [c for c in columns if ("_freq_" in c) or c.endswith("_max_freq") or c.endswith("_pse") or c.endswith("_freq_weighted")]
    cluster = ["cluster"] if "cluster" in columns else []

    set_1 = sorted(set(basic))
    set_2 = sorted(set(set_1 + square + pca))
    set_3 = sorted(set(set_2 + temporal))
    set_4 = sorted(set(set_3 + frequency + cluster))

    return {
        "feature_set_1": [c for c in set_1 if c in columns],
        "feature_set_2": [c for c in set_2 if c in columns],
        "feature_set_3": [c for c in set_3 if c in columns],
        "feature_set_4": [c for c in set_4 if c in columns],
    }


def model_zoo() -> dict[str, object]:
    return {
        "rf": RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced_subsample"
        ),
        "dt": DecisionTreeClassifier(random_state=42),
        "knn": Pipeline(
            [("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=7))]
        ),
        "nb": Pipeline([("scaler", StandardScaler()), ("model", GaussianNB())]),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", MLPClassifier(hidden_layer_sizes=(100,), max_iter=400, random_state=42)),
            ]
        ),
    }


def train_and_select(df: pd.DataFrame) -> dict:
    model_df = df.drop(columns=["participant", "category", "set", "set_name"], errors="ignore")
    X = model_df.drop(columns=["label"])
    y = model_df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    feature_sets = build_feature_sets(list(X.columns))
    models = model_zoo()
    rows = []
    best = {"accuracy": -1.0}

    for fs_name, fs_cols in feature_sets.items():
        if not fs_cols:
            continue
        for model_name, model in models.items():
            model.fit(X_train[fs_cols], y_train)
            pred = model.predict(X_test[fs_cols])
            acc = accuracy_score(y_test, pred)
            rows.append({"feature_set": fs_name, "model": model_name, "accuracy": acc})
            if acc > best["accuracy"]:
                best = {
                    "accuracy": acc,
                    "model_name": model_name,
                    "feature_set_name": fs_name,
                    "feature_columns": fs_cols,
                    "model": model,
                    "y_test": y_test,
                    "y_pred": pred,
                }

    scores = pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)
    best_report = classification_report(best["y_test"], best["y_pred"], output_dict=True)
    return {"scores": scores, "best": best, "report": best_report}


def save_training_outputs(
    result: dict,
    model_path: Path,
    scores_path: Path,
    metrics_path: Path,
    cm_plot_path: Path,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    cm_plot_path.parent.mkdir(parents=True, exist_ok=True)

    best = result["best"]
    payload = {
        "model": best["model"],
        "feature_columns": best["feature_columns"],
        "feature_set_name": best["feature_set_name"],
        "model_name": best["model_name"],
        "accuracy": best["accuracy"],
    }
    joblib.dump(payload, model_path)

    result["scores"].to_csv(scores_path, index=False)

    metrics = {
        "best_model": best["model_name"],
        "feature_set": best["feature_set_name"],
        "accuracy": float(best["accuracy"]),
        "classification_report": result["report"],
        "all_scores": result["scores"].to_dict(orient="records"),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(best["y_test"], best["y_pred"], ax=ax, xticks_rotation=45)
    plt.tight_layout()
    fig.savefig(cm_plot_path)
    plt.close(fig)

