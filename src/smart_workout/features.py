import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


BASE_COLUMNS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]


def low_pass_filter(series: pd.Series, sampling_frequency: float, cutoff_frequency: float, order: int = 5) -> pd.Series:
    nyquist = 0.5 * sampling_frequency
    normal_cutoff = cutoff_frequency / nyquist
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    vals = series.to_numpy(dtype=float)
    mask = np.isnan(vals)
    if mask.any():
        vals = pd.Series(vals).interpolate(limit_direction="both").to_numpy()
    if len(vals) < (order * 3 + 1):
        return series.copy()
    filtered = filtfilt(b, a, vals)
    return pd.Series(filtered, index=series.index, name=series.name)


def add_lowpass_features(df: pd.DataFrame, cols: list[str], fs: float = 5.0, cutoff: float = 1.2, order: int = 5) -> pd.DataFrame:
    out = df.copy()
    for set_id in out["set"].unique():
        mask = out["set"] == set_id
        subset = out.loc[mask]
        for col in cols:
            out.loc[mask, col] = low_pass_filter(subset[col], fs, cutoff, order)
    return out


def add_pca_features(df: pd.DataFrame, cols: list[str], n_components: int = 3) -> pd.DataFrame:
    out = df.copy()
    filled = out[cols].interpolate(limit_direction="both")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(filled)
    pca = PCA(n_components=n_components, random_state=42)
    pcs = pca.fit_transform(x_scaled)
    for idx in range(n_components):
        out[f"pca_{idx + 1}"] = pcs[:, idx]
    return out


def add_magnitude_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["acc_r"] = np.sqrt(out["acc_x"] ** 2 + out["acc_y"] ** 2 + out["acc_z"] ** 2)
    out["gyr_r"] = np.sqrt(out["gyr_x"] ** 2 + out["gyr_y"] ** 2 + out["gyr_z"] ** 2)
    return out


def add_temporal_features(df: pd.DataFrame, cols: list[str], window_size: int = 5) -> pd.DataFrame:
    out = df.copy()
    for set_id in out["set"].unique():
        mask = out["set"] == set_id
        subset = out.loc[mask]
        for col in cols:
            out.loc[mask, f"{col}_temp_mean_ws_{window_size}"] = subset[col].rolling(window_size).mean().to_numpy()
            out.loc[mask, f"{col}_temp_std_ws_{window_size}"] = subset[col].rolling(window_size).std().to_numpy()
    return out


def _fourier_block(values: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    spectrum = np.fft.rfft(values)
    amplitudes = np.abs(spectrum)
    freqs = np.fft.rfftfreq(len(values), d=1.0 / fs)
    return freqs, amplitudes


def add_frequency_features(df: pd.DataFrame, cols: list[str], ws: int = 14, fs: float = 5.0) -> pd.DataFrame:
    out = df.copy()
    freq_template = np.fft.rfftfreq(ws, d=1.0 / fs)
    freq_col_names = [f"_freq_{f:.3f}_Hz_ws_{ws}" for f in freq_template]

    for set_id in out["set"].unique():
        mask = out["set"] == set_id
        subset = out.loc[mask].copy()
        n = len(subset)

        for col in cols:
            max_freq = np.full(n, np.nan)
            freq_weighted = np.full(n, np.nan)
            pse = np.full(n, np.nan)
            freq_vals = np.full((n, len(freq_template)), np.nan)

            series = subset[col].interpolate(limit_direction="both").to_numpy(dtype=float)

            for i in range(ws - 1, n):
                window = series[i - ws + 1 : i + 1]
                window = window - window.mean()
                freqs, amps = _fourier_block(window, fs=fs)
                power = amps ** 2
                power_sum = power.sum()
                amp_sum = amps.sum()

                max_freq[i] = freqs[int(np.argmax(amps))]
                freq_weighted[i] = np.sum(freqs * amps) / (amp_sum + 1e-12)
                prob = power / (power_sum + 1e-12)
                pse[i] = -np.sum(prob * np.log(prob + 1e-12))
                freq_vals[i, :] = amps

            out.loc[mask, f"{col}_max_freq"] = max_freq
            out.loc[mask, f"{col}_freq_weighted"] = freq_weighted
            out.loc[mask, f"{col}_pse"] = pse

            for idx, suffix in enumerate(freq_col_names):
                out.loc[mask, f"{col}{suffix}"] = freq_vals[:, idx]

    return out


def add_cluster_feature(df: pd.DataFrame, n_clusters: int = 5) -> pd.DataFrame:
    out = df.copy()
    subset = out[["acc_x", "acc_y", "acc_z"]].interpolate(limit_direction="both")
    model = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    out["cluster"] = model.fit_predict(subset)
    return out


def build_feature_dataset(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in BASE_COLUMNS:
        out[col] = out.groupby("set")[col].transform(lambda s: s.interpolate(limit_direction="both"))

    out = add_lowpass_features(out, BASE_COLUMNS, fs=5.0, cutoff=1.2, order=5)
    out = add_pca_features(out, BASE_COLUMNS, n_components=3)
    out = add_magnitude_features(out)

    temporal_cols = BASE_COLUMNS + ["acc_r", "gyr_r"]
    out = add_temporal_features(out, temporal_cols, window_size=5)
    out = add_frequency_features(out, temporal_cols, ws=14, fs=5.0)

    out = out.dropna()
    out = out.iloc[::2].copy()
    out = add_cluster_feature(out, n_clusters=5)
    return out

