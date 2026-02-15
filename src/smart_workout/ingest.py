import re
from pathlib import Path

import pandas as pd


META_PATTERN = re.compile(
    r"^(?P<participant>[A-Za-z])-(?P<label>[A-Za-z]+)-(?P<rest>.+)$"
)


def _sensor_key(path: Path) -> str:
    name = path.name
    if "_Accelerometer_" in name:
        return name.split("_Accelerometer_")[0]
    if "_Gyroscope_" in name:
        return name.split("_Gyroscope_")[0]
    return name


def _parse_metadata(path: Path) -> dict:
    prefix = path.name.split("_MetaWear_")[0]
    match = META_PATTERN.match(prefix)
    if not match:
        raise ValueError(f"Could not parse file metadata: {path.name}")

    participant = match.group("participant").upper()
    label = match.group("label").lower()
    rest = match.group("rest").lower()

    if "heavy" in rest:
        category = "heavy"
    elif "medium" in rest:
        category = "medium"
    elif "light" in rest:
        category = "light"
    elif label == "rest":
        category = "rest"
    else:
        category = "unknown"

    return {
        "participant": participant,
        "label": label,
        "category": category,
        "set_name": prefix,
    }


def _read_sensor_csv(path: Path, sensor_prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename_map = {
        "x-axis (g)": "x",
        "y-axis (g)": "y",
        "z-axis (g)": "z",
        "x-axis (deg/s)": "x",
        "y-axis (deg/s)": "y",
        "z-axis (deg/s)": "z",
    }
    df = df.rename(columns=rename_map)
    df["timestamp"] = pd.to_datetime(df["epoch (ms)"], unit="ms")
    df = df.set_index("timestamp").sort_index()
    keep = df[["x", "y", "z"]].copy()
    keep.columns = [f"{sensor_prefix}_{axis}" for axis in ["x", "y", "z"]]
    return keep


def _resample_set(acc: pd.DataFrame, gyr: pd.DataFrame, resample_rule: str) -> pd.DataFrame:
    acc_rs = acc.resample(resample_rule).mean()
    gyr_rs = gyr.resample(resample_rule).mean()
    merged = acc_rs.join(gyr_rs, how="outer").sort_index()
    return merged


def make_processed_dataset(raw_dir: Path, resample_rule: str = "200ms") -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    all_csv = sorted(raw_dir.glob("*.csv"))

    acc_files = { _sensor_key(p): p for p in all_csv if "_Accelerometer_" in p.name }
    gyr_files = { _sensor_key(p): p for p in all_csv if "_Gyroscope_" in p.name }

    common_keys = sorted(set(acc_files).intersection(gyr_files))
    if not common_keys:
        raise RuntimeError(f"No accelerometer/gyroscope pairs found in {raw_dir}")

    frames = []
    set_id = 1
    for key in common_keys:
        acc_path = acc_files[key]
        gyr_path = gyr_files[key]
        meta = _parse_metadata(acc_path)

        acc = _read_sensor_csv(acc_path, "acc")
        gyr = _read_sensor_csv(gyr_path, "gyr")
        merged = _resample_set(acc, gyr, resample_rule=resample_rule)

        merged["participant"] = meta["participant"]
        merged["label"] = meta["label"]
        merged["category"] = meta["category"]
        merged["set"] = set_id
        merged["set_name"] = meta["set_name"]
        frames.append(merged)
        set_id += 1

    data = pd.concat(frames).sort_index()
    return data
