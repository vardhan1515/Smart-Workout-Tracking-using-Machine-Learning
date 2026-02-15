import math

import numpy as np
import pandas as pd
from scipy.special import erfc


PREDICTOR_COLUMNS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]


def mark_outliers_chauvenet(dataset: pd.DataFrame, col: str, c: float = 2.0) -> pd.Series:
    x = dataset[col]
    mean = x.mean()
    std = x.std()
    n = len(x)
    if n == 0 or std == 0 or np.isnan(std):
        return pd.Series(False, index=dataset.index)

    criterion = 1.0 / (c * n)
    deviation = np.abs(x - mean) / std
    probs = erfc(deviation / math.sqrt(c))
    return probs < criterion


def remove_outliers_per_label(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    if cols is None:
        cols = PREDICTOR_COLUMNS

    out = df.copy()
    for label in out["label"].unique():
        label_mask = out["label"] == label
        label_df = out.loc[label_mask]
        for col in cols:
            outlier_mask = mark_outliers_chauvenet(label_df, col)
            out.loc[label_df.index[outlier_mask], col] = np.nan
    return out

