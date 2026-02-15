import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from .features import low_pass_filter


def _add_magnitude_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["acc_r"] = np.sqrt(out["acc_x"] ** 2 + out["acc_y"] ** 2 + out["acc_z"] ** 2)
    out["gyr_r"] = np.sqrt(out["gyr_x"] ** 2 + out["gyr_y"] ** 2 + out["gyr_z"] ** 2)
    return out


def _count_reps_set(dataset: pd.DataFrame, column: str, cutoff: float, order: int = 10, fs: float = 5.0) -> int:
    filtered = low_pass_filter(dataset[column], sampling_frequency=fs, cutoff_frequency=cutoff, order=order)
    idx = argrelextrema(filtered.to_numpy(), np.greater, order=order)[0]
    return int(len(idx))


def _settings_for_label(label: str) -> tuple[str, float, int]:
    if label == "squat":
        return "acc_r", 0.35, 10
    if label == "row":
        return "gyr_x", 0.65, 10
    if label == "ohp":
        return "acc_r", 0.35, 10
    if label == "dead":
        return "acc_r", 0.40, 10
    return "acc_r", 0.40, 10


def _default_settings() -> dict[str, tuple[str, float, int]]:
    return {
        "bench": ("acc_r", 0.40, 10),
        "squat": ("acc_r", 0.35, 10),
        "row": ("gyr_x", 0.65, 10),
        "ohp": ("acc_r", 0.35, 10),
        "dead": ("acc_r", 0.40, 10),
    }


def _make_rep_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    rep_df = (
        df.groupby(["label", "category", "set"], as_index=False)
        .size()
        .drop(columns=["size"])
    )
    rep_df["reps_true"] = rep_df["category"].map({"heavy": 5, "medium": 10})
    rep_df["reps_pred"] = 0
    return rep_df


def _evaluate_for_settings(
    df: pd.DataFrame, settings: dict[str, tuple[str, float, int]]
) -> tuple[pd.DataFrame, float]:
    rep_df = _make_rep_benchmark(df)
    for set_id in df["set"].unique():
        subset = df[df["set"] == set_id]
        label = subset["label"].iloc[0]
        column, cutoff, order = settings.get(label, _settings_for_label(label))
        reps = _count_reps_set(subset, column=column, cutoff=cutoff, order=order, fs=5.0)
        rep_df.loc[rep_df["set"] == set_id, "reps_pred"] = reps

    valid = rep_df["reps_true"].notna()
    mae = float(np.abs(rep_df.loc[valid, "reps_true"] - rep_df.loc[valid, "reps_pred"]).mean())
    return rep_df, mae


def tune_repetition_settings(df: pd.DataFrame) -> tuple[dict[str, tuple[str, float, int]], pd.DataFrame]:
    candidate_columns = ["acc_r", "gyr_r", "acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
    candidate_cutoffs = [0.25, 0.30, 0.35, 0.40, 0.50, 0.65, 0.80, 1.0]
    candidate_orders = [4, 5, 6, 7, 8]

    best_settings: dict[str, tuple[str, float, int]] = {}
    rows = []

    labels = sorted([l for l in df["label"].unique() if l != "rest"])
    for label in labels:
        label_sets = df[df["label"] == label]["set"].unique()
        label_df = df[df["set"].isin(label_sets)]

        best_mae = np.inf
        best_triplet: tuple[str, float, int] | None = None

        for col in candidate_columns:
            for cutoff in candidate_cutoffs:
                for order in candidate_orders:
                    settings = {label: (col, cutoff, order)}
                    rep_df, mae = _evaluate_for_settings(label_df, settings)
                    rows.append(
                        {
                            "label": label,
                            "column": col,
                            "cutoff": cutoff,
                            "order": order,
                            "mae": mae,
                            "n_sets": int(rep_df["set"].nunique()),
                        }
                    )
                    if mae < best_mae:
                        best_mae = mae
                        best_triplet = (col, cutoff, order)

        if best_triplet is None:
            best_triplet = _settings_for_label(label)
        best_settings[label] = best_triplet

    tuning_df = pd.DataFrame(rows).sort_values(["label", "mae", "column", "cutoff", "order"]).reset_index(drop=True)
    return best_settings, tuning_df


def evaluate_repetition_count(
    df: pd.DataFrame,
    settings: dict[str, tuple[str, float, int]] | None = None,
    auto_tune: bool = True,
) -> tuple[pd.DataFrame, float, dict[str, tuple[str, float, int]], pd.DataFrame]:
    out = _add_magnitude_columns(df)
    out = out[out["label"] != "rest"].copy()

    tuning_results = pd.DataFrame()
    if settings is None:
        settings = _default_settings()

    if auto_tune:
        tuned, tuning_results = tune_repetition_settings(out)
        settings = {**settings, **tuned}

    rep_df, mae = _evaluate_for_settings(out, settings)
    return rep_df, mae, settings, tuning_results


def save_repetition_outputs(
    rep_df: pd.DataFrame,
    mae: float,
    settings: dict[str, tuple[str, float, int]],
    csv_path: Path,
    json_path: Path,
    tuning_csv_path: Path | None = None,
    tuning_df: pd.DataFrame | None = None,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    rep_df.to_csv(csv_path, index=False)
    payload = {
        "mae": mae,
        "n_sets": int(rep_df["set"].nunique()),
        "settings": {
            k: {"column": v[0], "cutoff": float(v[1]), "order": int(v[2])}
            for k, v in settings.items()
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if tuning_csv_path is not None and tuning_df is not None and not tuning_df.empty:
        tuning_csv_path.parent.mkdir(parents=True, exist_ok=True)
        tuning_df.to_csv(tuning_csv_path, index=False)
