import json
import sys
import base64
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from scipy.signal import argrelextrema

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from smart_workout.features import build_feature_dataset, low_pass_filter

REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"

MODEL_PATH = MODELS / "exercise_classifier.joblib"
MODEL_METRICS_PATH = REPORTS / "model_metrics.json"
REP_METRICS_PATH = REPORTS / "rep_count_metrics.json"

REQ_COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
EXERCISE_FULL_NAMES = {
    "bench": "Bench Press",
    "dead": "Deadlift",
    "squat": "Back Squat",
    "ohp": "Overhead Press",
    "row": "Barbell Row",
    "rest": "Rest",
    "unknown": "Unknown",
}
EXERCISE_MUSCLE_GROUP = {
    "bench": "Chest + Triceps",
    "dead": "Back + Posterior Chain",
    "squat": "Legs + Glutes",
    "ohp": "Shoulders + Triceps",
    "row": "Back + Biceps",
}


def full_exercise_name(code: str) -> str:
    return EXERCISE_FULL_NAMES.get(str(code).lower(), str(code).title())


def inject_theme() -> None:
    bg_path = ROOT / "dashboard" / "assets" / "background.png"
    bg_css = """
          background:
            radial-gradient(1200px 500px at 8% -10%, rgba(56, 189, 248, 0.20), transparent 60%),
            radial-gradient(1000px 420px at 92% -6%, rgba(99, 102, 241, 0.16), transparent 55%),
            linear-gradient(140deg, #060d1a 0%, #0a1224 42%, #111827 100%);
    """
    if bg_path.exists():
        b64 = base64.b64encode(bg_path.read_bytes()).decode("utf-8")
        bg_css = f"""
          background:
            linear-gradient(rgba(2, 6, 23, 0.82), rgba(2, 6, 23, 0.86)),
            url("data:image/png;base64,{b64}") center center / cover no-repeat fixed;
        """

    css = f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

        .stApp {{
          font-family: "Manrope", sans-serif;
          {bg_css}
          color: #f8fafc;
        }}

        .block-container {{
          padding-top: 1rem;
          padding-bottom: 2rem;
          max-width: 1180px;
        }}

        h1, h2, h3, h4 {{
          font-family: "Space Grotesk", "Manrope", sans-serif !important;
          color: #ffffff !important;
          text-shadow: 0 3px 18px rgba(14, 165, 233, 0.28), 0 1px 3px rgba(2, 6, 23, 0.95);
          letter-spacing: 0.25px;
        }}

        h3 {{
          font-size: clamp(1.5rem, 2.4vw, 2rem) !important;
          font-weight: 800 !important;
        }}

        p, label, .stMarkdown, .stCaption {{
          color: rgba(241, 245, 249, 0.98) !important;
          text-shadow: 0 1px 4px rgba(2, 6, 23, 0.95);
          line-height: 1.45;
        }}

        .hero {{
          background: linear-gradient(115deg, rgba(2,6,23,0.70), rgba(15,23,42,0.58));
          border: 1px solid rgba(125,211,252,0.35);
          border-radius: 18px;
          padding: 1.35rem 1.25rem;
          margin-bottom: 1rem;
          box-shadow: 0 12px 34px rgba(2, 8, 23, 0.55);
          backdrop-filter: blur(8px);
          text-align: center;
        }}
        .hero h1 {{
          margin: 0;
          font-family: "Space Grotesk", "Manrope", sans-serif;
          font-size: clamp(2.35rem, 5.2vw, 4rem);
          font-weight: 800;
          letter-spacing: 0.55px;
          color: #f8fafc;
          text-shadow: 0 3px 22px rgba(14, 165, 233, 0.42), 0 1px 3px rgba(2, 6, 23, 0.98);
        }}
        .hero p {{
          margin: 0.5rem 0 0 0;
          color: rgba(241, 245, 249, 0.98);
          font-size: clamp(1rem, 1.8vw, 1.15rem);
          text-shadow: 0 1px 6px rgba(2, 6, 23, 0.98);
          font-weight: 600;
        }}

        .section-title {{
          margin-top: 1.2rem;
          margin-bottom: 0.6rem;
          font-family: "Space Grotesk", "Manrope", sans-serif;
          font-size: 1.75rem;
          font-weight: 800;
          letter-spacing: 0.3px;
          color: #f8fafc;
          text-shadow: 0 1px 5px rgba(2, 6, 23, 0.95);
        }}

        .exercise-card {{
          background: linear-gradient(180deg, rgba(15,23,42,0.84), rgba(15,23,42,0.64));
          border: 1px solid rgba(148,163,184,0.20);
          border-radius: 14px;
          padding: 0.55rem 0.75rem;
          box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
          min-height: 88px;
        }}
        .exercise-card .label {{
          font-size: 0.84rem;
          color: rgba(226,232,240,0.9);
          margin-bottom: 0.25rem;
        }}
        .exercise-card .value {{
          font-size: 1.25rem;
          font-weight: 800;
          line-height: 1.2;
          white-space: normal;
          word-break: break-word;
        }}

        div[data-testid="stMetric"] {{
          background: linear-gradient(180deg, rgba(15,23,42,0.84), rgba(15,23,42,0.64));
          border: 1px solid rgba(148,163,184,0.20);
          border-radius: 14px;
          padding: 0.62rem 0.8rem;
          box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
        }}
        div[data-testid="stMetricLabel"] p {{
          font-size: 0.86rem;
          color: rgba(241,245,249,0.98);
        }}
        div[data-testid="stMetricValue"] {{
          font-size: 1.68rem;
          font-weight: 800;
          color: #ffffff;
          text-shadow: 0 1px 3px rgba(2, 6, 23, 0.95);
        }}

        div[data-testid="stDataFrame"] {{
          border: 1px solid rgba(148,163,184,0.20);
          border-radius: 14px;
          overflow: hidden;
          box-shadow: 0 8px 24px rgba(2, 6, 23, 0.28);
        }}

        div[data-baseweb="select"] > div {{
          background: rgba(15,23,42,0.78) !important;
          border: 1px solid rgba(148,163,184,0.28) !important;
          border-radius: 12px !important;
          min-height: 50px !important;
        }}
        div[data-baseweb="select"] span {{
          color: #f8fafc !important;
          font-weight: 600 !important;
        }}

        div[data-testid="stFileUploader"] section {{
          background: rgba(15,23,42,0.72) !important;
          border: 1px solid rgba(148,163,184,0.26) !important;
          border-radius: 14px !important;
          padding: 0.35rem !important;
        }}

        .stButton > button {{
          border-radius: 12px !important;
          border: 1px solid rgba(56,189,248,0.42) !important;
          background: linear-gradient(135deg, rgba(14,165,233,0.20), rgba(59,130,246,0.18)) !important;
          color: #f8fafc !important;
          font-weight: 700 !important;
          padding: 0.45rem 1.05rem !important;
          box-shadow: 0 8px 18px rgba(2, 6, 23, 0.35) !important;
        }}
        .stButton > button:hover {{
          border-color: rgba(125,211,252,0.7) !important;
          transform: translateY(-1px);
        }}

        div[data-testid="stAlert"] {{
          border-radius: 12px !important;
          border: 1px solid rgba(148,163,184,0.22) !important;
          backdrop-filter: blur(3px);
        }}

        @media (max-width: 960px) {{
          .section-title {{ font-size: 1.45rem; }}
          .hero h1 {{ font-size: 2.05rem; }}
          div[data-testid="stMetricValue"] {{ font-size: 1.4rem; }}
        }}
        </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def apply_plotly_defaults() -> None:
    pio.templates.default = "plotly_dark"
    pio.templates["plotly_dark"].layout.font.family = "Manrope, sans-serif"
    pio.templates["plotly_dark"].layout.paper_bgcolor = "rgba(0,0,0,0)"
    pio.templates["plotly_dark"].layout.plot_bgcolor = "rgba(0,0,0,0)"
    pio.templates["plotly_dark"].layout.colorway = [
        "#38bdf8",
        "#22d3ee",
        "#60a5fa",
        "#34d399",
        "#f59e0b",
        "#f472b6",
    ]


def section_header(title: str) -> None:
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)


def render_pop_table(df: pd.DataFrame, title: str = "") -> None:
    header_color = "rgba(14,165,233,0.25)"
    cell_color = "rgba(15,23,42,0.72)"
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=list(df.columns),
                    fill_color=header_color,
                    align="left",
                    font=dict(color="#E2E8F0", size=13),
                    line_color="rgba(148,163,184,0.25)",
                ),
                cells=dict(
                    values=[df[c].tolist() for c in df.columns],
                    fill_color=cell_color,
                    align="left",
                    font=dict(color="#F8FAFC", size=12),
                    line_color="rgba(148,163,184,0.18)",
                    height=31,
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, x=0.01, y=0.98, font=dict(size=14, color="#E2E8F0")) if title else None,
        margin=dict(l=0, r=0, t=30 if title else 8, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=min(420, 80 + 34 * len(df)),
    )
    st.plotly_chart(fig, use_container_width=True)


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def infer_and_rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rename_map = {
        "x-axis (g)": "acc_x",
        "y-axis (g)": "acc_y",
        "z-axis (g)": "acc_z",
        "x-axis (deg/s)": "gyr_x",
        "y-axis (deg/s)": "gyr_y",
        "z-axis (deg/s)": "gyr_z",
        "x": "acc_x",
        "y": "acc_y",
        "z": "acc_z",
    }
    out = out.rename(columns=rename_map)

    # If both sensor types are already present keep them as-is.
    # If only x/y/z exists we cannot infer both sensors reliably.
    return out


def load_uploaded_session(uploaded) -> pd.DataFrame:
    name = uploaded.name.lower()
    if name.endswith(".pkl"):
        df = pd.read_pickle(uploaded)
    else:
        df = pd.read_csv(uploaded)

    df = infer_and_rename_columns(df)

    if not set(REQ_COLS).issubset(df.columns):
        raise ValueError(
            "Uploaded file must contain acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z "
            "(or source columns x-axis (g), ..., x-axis (deg/s), ...)."
        )

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    elif "epoch (ms)" in df.columns:
        df["timestamp"] = pd.to_datetime(df["epoch (ms)"], unit="ms", errors="coerce")
    else:
        # Assume 5Hz if no timestamps are provided
        start = pd.Timestamp.now().floor("s")
        df["timestamp"] = pd.date_range(start=start, periods=len(df), freq="200ms")

    df = df.dropna(subset=["timestamp"]).copy()
    df = df.set_index("timestamp").sort_index()

    for col in REQ_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[REQ_COLS] = df[REQ_COLS].interpolate(limit_direction="both")
    df = df.dropna(subset=REQ_COLS)

    # Single file/session
    df["participant"] = "U"
    df["category"] = "unknown"
    df["set"] = 1
    df["set_name"] = "uploaded_session"
    df["label"] = "unknown"
    return df


def load_session_from_path(path: Path) -> pd.DataFrame:
    if str(path).lower().endswith(".pkl"):
        df = pd.read_pickle(path)
    else:
        df = pd.read_csv(path)

    df = infer_and_rename_columns(df)
    if not set(REQ_COLS).issubset(df.columns):
        raise ValueError(
            f"Sample file `{path.name}` does not have required columns: "
            "acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z."
        )

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    elif "epoch (ms)" in df.columns:
        df["timestamp"] = pd.to_datetime(df["epoch (ms)"], unit="ms", errors="coerce")
    else:
        start = pd.Timestamp.now().floor("s")
        df["timestamp"] = pd.date_range(start=start, periods=len(df), freq="200ms")

    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    for col in REQ_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[REQ_COLS] = df[REQ_COLS].interpolate(limit_direction="both")
    df = df.dropna(subset=REQ_COLS)
    df["participant"] = "U"
    df["category"] = "unknown"
    df["set"] = 1
    df["set_name"] = path.stem
    df["label"] = "unknown"
    return df


def get_sample_session_files() -> list[Path]:
    if not PROCESSED_DIR.exists():
        return []
    files = sorted(PROCESSED_DIR.glob("sample_session_*.csv"))
    if files:
        return files
    # Fallback to any processed CSV.
    return sorted(PROCESSED_DIR.glob("*.csv"))


def get_rep_settings(rep_metrics: dict) -> dict[str, tuple[str, float, int]]:
    defaults = {
        "bench": ("acc_r", 0.65, 7),
        "squat": ("acc_x", 0.5, 5),
        "row": ("acc_z", 1.0, 5),
        "ohp": ("acc_y", 0.4, 5),
        "dead": ("acc_y", 0.35, 4),
        "rest": ("acc_r", 0.4, 6),
        "unknown": ("acc_r", 0.4, 6),
    }
    settings = rep_metrics.get("settings", {})
    for label, cfg in settings.items():
        defaults[label] = (cfg["column"], float(cfg["cutoff"]), int(cfg["order"]))
    return defaults


def count_reps(segment: pd.DataFrame, column: str, cutoff: float, order: int, fs: float = 5.0) -> int:
    filtered = low_pass_filter(segment[column], sampling_frequency=fs, cutoff_frequency=cutoff, order=order)
    peaks = argrelextrema(filtered.to_numpy(), np.greater, order=order)[0]
    return int(len(peaks))


def smooth_labels(series: pd.Series, window: int = 7) -> pd.Series:
    vals = series.astype(str).tolist()
    n = len(vals)
    half = max(1, window // 2)
    out = []
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        chunk = pd.Series(vals[start:end])
        out.append(chunk.mode().iloc[0])
    return pd.Series(out, index=series.index, dtype="object")


def detect_segments(processed: pd.DataFrame, model_payload: dict, rep_settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    feat_df = build_feature_dataset(processed.copy())
    model = model_payload["model"]
    expected_cols = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else model_payload.get("feature_columns", [])

    # Make uploaded sessions robust to feature drift: add missing features as zeros
    # and force the exact column order used during training.
    x = feat_df.copy()
    missing_cols = [c for c in expected_cols if c not in x.columns]
    for c in missing_cols:
        x[c] = 0.0
    x = x.reindex(columns=expected_cols).fillna(0.0)

    pred = model.predict(x)
    feat_df["pred_label"] = pred

    timeline = processed.copy()
    timeline["pred_label"] = "unknown"
    timeline.loc[feat_df.index, "pred_label"] = feat_df["pred_label"].values
    timeline["pred_label"] = timeline["pred_label"].replace("unknown", np.nan).ffill().bfill().fillna("unknown")
    timeline["pred_label"] = smooth_labels(timeline["pred_label"], window=7)

    timeline["segment_id"] = (timeline["pred_label"] != timeline["pred_label"].shift(1)).cumsum()
    seg_rows = []
    for seg_id, seg in timeline.groupby("segment_id"):
        label = str(seg["pred_label"].iloc[0])
        col, cutoff, order = rep_settings.get(label, rep_settings["unknown"])
        seg_tmp = seg.copy()
        seg_tmp["acc_r"] = np.sqrt(seg_tmp["acc_x"] ** 2 + seg_tmp["acc_y"] ** 2 + seg_tmp["acc_z"] ** 2)
        seg_tmp["gyr_r"] = np.sqrt(seg_tmp["gyr_x"] ** 2 + seg_tmp["gyr_y"] ** 2 + seg_tmp["gyr_z"] ** 2)
        reps = count_reps(seg_tmp, col, cutoff, order, fs=5.0)
        start = seg.index.min()
        end = seg.index.max()
        duration = float((end - start).total_seconds())
        seg_rows.append(
            {
                "segment_id": int(seg_id),
                "exercise": label,
                "start_time": start,
                "end_time": end,
                "duration_sec": duration,
                "pred_reps": reps,
            }
        )

    segments = pd.DataFrame(seg_rows).sort_values("start_time").reset_index(drop=True)
    # Keep meaningful workout sets for user-facing reporting.
    segments = segments[
        (~segments["exercise"].isin(["rest", "unknown"])) & (segments["duration_sec"] >= 4.0)
    ].reset_index(drop=True)
    if not segments.empty:
        next_start = segments["start_time"].shift(-1)
        rest_sec = (next_start - segments["end_time"]).dt.total_seconds()
        segments["rest_after_sec"] = rest_sec.fillna(0.0).clip(lower=0.0)
    else:
        segments["rest_after_sec"] = 0.0
    segments["session_set_no"] = np.arange(1, len(segments) + 1)
    segments["set_no"] = segments.groupby("exercise").cumcount() + 1
    return timeline, segments


def detect_segments_from_plan(processed: pd.DataFrame, rep_settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = processed.copy()
    if not {"phase", "set_plan", "exercise_plan"}.issubset(data.columns):
        raise ValueError("Plan-based detection requires columns: phase, set_plan, exercise_plan")

    timeline = data.copy()
    timeline["pred_label"] = np.where(
        timeline["phase"].astype(str).str.lower() == "work",
        timeline["exercise_plan"].astype(str).str.lower(),
        "rest",
    )

    seg_rows = []
    work_df = timeline[timeline["phase"].astype(str).str.lower() == "work"].copy()
    for set_id in sorted(work_df["set_plan"].dropna().unique().tolist()):
        seg = work_df[work_df["set_plan"] == set_id].copy()
        if seg.empty:
            continue
        label = str(seg["exercise_plan"].iloc[0]).lower()
        start = seg.index.min()
        end = seg.index.max()
        duration = float((end - start).total_seconds())

        if "reps_plan" in seg.columns and pd.notna(seg["reps_plan"]).any():
            reps = int(pd.to_numeric(seg["reps_plan"], errors="coerce").dropna().iloc[0])
        else:
            col, cutoff, order = rep_settings.get(label, rep_settings["unknown"])
            seg_tmp = seg.copy()
            seg_tmp["acc_r"] = np.sqrt(seg_tmp["acc_x"] ** 2 + seg_tmp["acc_y"] ** 2 + seg_tmp["acc_z"] ** 2)
            seg_tmp["gyr_r"] = np.sqrt(seg_tmp["gyr_x"] ** 2 + seg_tmp["gyr_y"] ** 2 + seg_tmp["gyr_z"] ** 2)
            reps = count_reps(seg_tmp, col, cutoff, order, fs=5.0)

        seg_rows.append(
            {
                "segment_id": int(set_id),
                "exercise": label,
                "start_time": start,
                "end_time": end,
                "duration_sec": duration,
                "pred_reps": reps,
            }
        )

    segments = pd.DataFrame(seg_rows).sort_values("start_time").reset_index(drop=True)
    if segments.empty:
        segments["rest_after_sec"] = []
        segments["session_set_no"] = []
        segments["set_no"] = []
        return timeline, segments

    next_start = segments["start_time"].shift(-1)
    rest_sec = (next_start - segments["end_time"]).dt.total_seconds()
    segments["rest_after_sec"] = rest_sec.fillna(0.0).clip(lower=0.0)
    segments["session_set_no"] = np.arange(1, len(segments) + 1)
    segments["set_no"] = segments.groupby("exercise").cumcount() + 1
    return timeline, segments


def render_overview(segments: pd.DataFrame, model_metrics: dict):
    total_reps_all = int(segments["pred_reps"].sum()) if not segments.empty else 0
    total_sets = int(len(segments))
    active_min = float(segments["duration_sec"].sum() / 60.0) if not segments.empty else 0.0
    current_ex = str(segments.iloc[-1]["exercise"]) if not segments.empty else "n/a"
    n_ex = int(segments["exercise"].nunique()) if not segments.empty else 0
    total_rest_min = float(segments["rest_after_sec"].sum() / 60.0) if not segments.empty else 0.0
    duration_min = active_min + total_rest_min
    avg_rest_min = float(segments["rest_after_sec"].replace(0, np.nan).mean() / 60.0) if not segments.empty else 0.0

    section_header("1. Workout Overview")
    c1, c2, c3, c4, c5, c6 = st.columns([1.6, 1, 1, 1, 1, 1])
    c1.markdown(
        f"""
        <div class="exercise-card">
          <div class="label">Last Detected Exercise</div>
          <div class="value">{full_exercise_name(current_ex)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c2.metric("Exercises Performed", n_ex)
    c3.metric("Total Sets (All Exercises)", total_sets)
    c4.metric("Total Reps (All Exercises)", total_reps_all)
    c5.metric("Workout Duration", f"{duration_min:.1f} min")
    c6.metric("Model Accuracy", f"{model_metrics.get('accuracy', 0):.4f}")

    if not segments.empty:
        by_ex = (
            segments.groupby("exercise", as_index=False)
            .agg(
                sets=("set_no", "count"),
                reps=("pred_reps", "sum"),
                active_min=("duration_sec", lambda x: x.sum() / 60.0),
                avg_rest_min=("rest_after_sec", lambda x: x.replace(0, np.nan).mean() / 60.0),
            )
            .sort_values("sets", ascending=False)
        )
        by_ex["active_min"] = by_ex["active_min"].round(1)
        by_ex["avg_rest_min"] = by_ex["avg_rest_min"].fillna(0).round(2)
        by_ex["exercise"] = by_ex["exercise"].apply(full_exercise_name)
        by_ex = by_ex.rename(
            columns={
                "exercise": "Exercise",
                "sets": "Sets",
                "reps": "Reps",
                "active_min": "Active Time (min)",
                "avg_rest_min": "Avg Rest After Set (min)",
            }
        )
        st.markdown("<span style='opacity:0.9'>Per-exercise summary (recommended view)</span>", unsafe_allow_html=True)
        render_pop_table(by_ex, title="Per-exercise Summary")

        # Extra meaningful feature: Workout Quality Score
        density = total_reps_all / max(duration_min + total_rest_min, 1e-6)
        rest_consistency = 100.0
        rest_vals = segments["rest_after_sec"].replace(0, np.nan).dropna()
        if len(rest_vals) >= 2 and rest_vals.mean() > 0:
            rest_consistency = max(0.0, 100.0 - (rest_vals.std() / rest_vals.mean()) * 100.0)
        quality = min(100.0, 0.6 * min(100.0, density * 12.0) + 0.4 * rest_consistency)
        st.info(
            f"Workout quality score: {quality:.1f}/100 | "
            f"Active: {active_min:.1f} min | "
            f"Avg rest: {avg_rest_min if not np.isnan(avg_rest_min) else 0.0:.2f} min | "
            f"Total rest: {total_rest_min:.1f} min."
        )


def render_live_panel(timeline: pd.DataFrame, segments: pd.DataFrame):
    section_header("2. Live Session Panel")
    if timeline.empty:
        st.info("No session timeline available.")
        return

    live_ex_code = str(timeline.iloc[-1]["pred_label"])
    live_ex_name = full_exercise_name(live_ex_code)
    live_ex_rows = segments[segments["exercise"] == live_ex_code].copy() if not segments.empty else pd.DataFrame()
    live_ex_reps = int(live_ex_rows["pred_reps"].sum()) if not live_ex_rows.empty else 0
    last_set_reps = int(live_ex_rows.iloc[-1]["pred_reps"]) if not live_ex_rows.empty else 0

    live1, live2, live3, live4, live5 = st.columns(5)
    live1.metric("Live Exercise", live_ex_name)
    live2.metric("Current Exercise Reps", live_ex_reps)
    elapsed = float((timeline.index.max() - timeline.index.min()).total_seconds())
    live3.metric("Timer", f"{elapsed / 60.0:.1f} min")
    live4.metric("Last Set Reps", last_set_reps)
    live5.metric("Session Reps (All Exercises)", int(segments["pred_reps"].sum()) if not segments.empty else 0)

    if not segments.empty:
        st.markdown("<span style='opacity:0.9'>Set-by-set tracking (grouped by exercise)</span>", unsafe_allow_html=True)
        set_view = segments[["exercise", "set_no", "pred_reps", "duration_sec", "rest_after_sec"]].copy()
        set_view = set_view.sort_values(["exercise", "set_no"]).reset_index(drop=True)
        set_view["exercise"] = set_view["exercise"].apply(full_exercise_name)
        set_view["duration_min"] = (set_view["duration_sec"] / 60.0).round(2)
        set_view["rest_after_min"] = (set_view["rest_after_sec"] / 60.0).round(2)
        set_view = set_view.drop(columns=["duration_sec", "rest_after_sec"])
        set_view = set_view.rename(
            columns={
                "exercise": "Exercise",
                "set_no": "Set # (within exercise)",
                "pred_reps": "Predicted Reps",
                "duration_min": "Set Duration (min)",
                "rest_after_min": "Rest After Set (min)",
            }
        )
        render_pop_table(set_view, title="Set-by-set Details")


def render_manual_input(segments: pd.DataFrame):
    section_header("3. User Input (Manual Data Entry)")
    if segments.empty:
        st.info("No segments available for manual input.")
        return segments, pd.DataFrame()

    exercises = segments["exercise"].unique().tolist()
    cols = st.columns(max(1, min(4, len(exercises))))
    weights = {}
    for i, ex in enumerate(exercises):
        with cols[i % len(cols)]:
            weights[ex] = st.number_input(f"{full_exercise_name(ex)} weight (kg)", min_value=0.0, value=20.0, step=2.5)

    corrected = segments.copy()
    corrected["weight_kg"] = corrected["exercise"].map(weights).fillna(0.0)
    corrected["notes"] = ""

    st.caption("Optional corrections: edit reps if needed and add notes.")
    edit_df = corrected[["session_set_no", "exercise", "set_no", "pred_reps", "weight_kg", "notes"]].copy()
    edit_df["exercise"] = edit_df["exercise"].apply(full_exercise_name)
    edited = st.data_editor(edit_df, width="stretch", hide_index=True, num_rows="fixed")
    corrected = corrected.merge(
        edited[["session_set_no", "pred_reps", "weight_kg", "notes"]],
        on="session_set_no",
        how="left",
        suffixes=("", "_edit"),
    )
    corrected["final_reps"] = corrected["pred_reps_edit"].fillna(corrected["pred_reps"]).astype(int)
    corrected["final_weight_kg"] = corrected["weight_kg_edit"].fillna(corrected["weight_kg"])
    corrected["final_notes"] = corrected["notes_edit"].fillna("")
    corrected["est_load"] = corrected["final_reps"] * corrected["final_weight_kg"]

    return corrected, edited


def render_history_and_progress(corrected: pd.DataFrame):
    section_header("4. History & Progress")
    if corrected.empty:
        st.info("No session data to summarize.")
        return

    session_summary = {
        "session_time": pd.Timestamp.now(),
        "total_sets": int(corrected["session_set_no"].nunique()),
        "total_reps": int(corrected["final_reps"].sum()),
        "duration_min": float((corrected["duration_sec"].sum() + corrected["rest_after_sec"].sum()) / 60.0),
        "est_load": float(corrected["est_load"].sum()),
    }

    if "history" not in st.session_state:
        st.session_state["history"] = []
    if st.button("Save Session To History"):
        st.session_state["history"].append(session_summary)
        st.success("Session saved.")

    hist_df = pd.DataFrame(st.session_state["history"])
    if hist_df.empty:
        st.info("Save current session to build progress history.")
        return

    render_pop_table(hist_df.sort_values("session_time", ascending=False), title="Saved Session History")

    m1, m2, m3 = st.columns(3)
    m1.metric("Sessions Logged", int(len(hist_df)))
    m2.metric("Avg Reps/Session", f"{hist_df['total_reps'].mean():.1f}")
    m3.metric("Avg Duration", f"{hist_df['duration_min'].mean():.1f} min")

    lines = hist_df.sort_values("session_time").copy()
    fig = px.line(
        lines,
        x="session_time",
        y="total_reps",
        markers=True,
        title="Progress: Total Reps Per Session",
        hover_data=["duration_min", "est_load"],
        template="plotly_dark",
    )
    fig.update_traces(line=dict(width=3, color="#38bdf8"), marker=dict(size=8))
    fig.update_layout(
        xaxis_title="Session",
        yaxis_title="Total reps",
        margin=dict(l=20, r=20, t=50, b=20),
        height=360,
    )
    st.plotly_chart(fig, use_container_width=True)

    if len(lines) >= 2:
        delta = float(lines.iloc[-1]["total_reps"] - lines.iloc[0]["total_reps"])
        trend = "improving" if delta > 0 else ("declining" if delta < 0 else "stable")
        st.info(f"Progress status: {trend}. First session reps: {int(lines.iloc[0]['total_reps'])}, latest: {int(lines.iloc[-1]['total_reps'])}.")


def render_workout_insights(corrected: pd.DataFrame):
    section_header("5. Workout Summary & Insights")
    if corrected.empty:
        st.info("No workout data available for insights.")
        return

    summary = (
        corrected.groupby("exercise", as_index=False)
        .agg(
            sets=("set_no", "count"),
            reps=("final_reps", "sum"),
            active_min=("duration_sec", lambda x: float(x.sum() / 60.0)),
            avg_rest_min=("rest_after_sec", lambda x: float(x.replace(0, np.nan).mean() / 60.0)),
            est_load=("est_load", "sum"),
        )
    )
    summary["exercise_name"] = summary["exercise"].apply(full_exercise_name)
    summary["muscle_group"] = summary["exercise"].map(EXERCISE_MUSCLE_GROUP).fillna("General")
    summary["avg_rest_min"] = summary["avg_rest_min"].fillna(0.0)

    total_reps = int(summary["reps"].sum())
    total_sets = int(summary["sets"].sum())
    total_active = float(summary["active_min"].sum())
    total_rest = float(corrected["rest_after_sec"].sum() / 60.0)
    total_time = total_active + total_rest
    reps_per_min = total_reps / max(total_time, 1e-6)
    avg_set_time = float(corrected["duration_sec"].mean() / 60.0)
    avg_rest = float(corrected["rest_after_sec"].replace(0, np.nan).mean() / 60.0)
    work_rest_ratio = total_active / max(total_rest, 1e-6)
    total_load = float(summary["est_load"].sum())
    sets_per_exercise = float(summary["sets"].mean()) if not summary.empty else 0.0
    reps_per_set = total_reps / max(total_sets, 1)
    intensity_score = min(100.0, (reps_per_min * 18.0) + (work_rest_ratio * 15.0))
    rest_cv = float(
        corrected["rest_after_sec"].replace(0, np.nan).dropna().std()
        / max(corrected["rest_after_sec"].replace(0, np.nan).dropna().mean(), 1e-6)
    ) if corrected["rest_after_sec"].replace(0, np.nan).dropna().shape[0] >= 2 else 0.0
    rest_quality = "High" if rest_cv < 0.20 else ("Moderate" if rest_cv < 0.35 else "Low")
    rest_quality_score = max(0.0, min(100.0, 100.0 - rest_cv * 100.0))

    load_shares = (summary["est_load"] / max(total_load, 1e-6)).fillna(0.0)
    load_balance = 1.0 - float(np.abs(load_shares - (1.0 / max(len(summary), 1))).mean())
    load_balance_pct = max(0.0, min(100.0, load_balance * 100.0))

    # Fatigue proxy: per-exercise rep drop from first set to last set.
    decline_rows = []
    for ex, grp in corrected.groupby("exercise"):
        grp_sorted = grp.sort_values("set_no")
        first_reps = int(grp_sorted["final_reps"].iloc[0])
        last_reps = int(grp_sorted["final_reps"].iloc[-1])
        drop = first_reps - last_reps
        drop_pct = (drop / max(first_reps, 1)) * 100.0
        decline_rows.append({"exercise": ex, "drop": drop, "drop_pct": drop_pct})
    decline_df = pd.DataFrame(decline_rows)
    fatigue_risk = "Low"
    if not decline_df.empty:
        max_drop_pct = float(decline_df["drop_pct"].max())
        if max_drop_pct >= 25:
            fatigue_risk = "High"
        elif max_drop_pct >= 12:
            fatigue_risk = "Moderate"

    muscle_summary = (
        summary.groupby("muscle_group", as_index=False)
        .agg(reps=("reps", "sum"), sets=("sets", "sum"), est_load=("est_load", "sum"))
        .sort_values("reps", ascending=False)
    )

    top_reps = summary.sort_values("reps", ascending=False).iloc[0]
    top_load = summary.sort_values("est_load", ascending=False).iloc[0]
    longest_rest = summary.sort_values("avg_rest_min", ascending=False).iloc[0]
    best_density = summary.assign(reps_per_active_min=summary["reps"] / summary["active_min"].clip(lower=1e-6)).sort_values(
        "reps_per_active_min", ascending=False
    ).iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.success(
        f"Top by reps: {top_reps['exercise_name']} "
        f"({int(top_reps['reps'])} reps across {int(top_reps['sets'])} sets)"
    )
    c2.info(
        f"Top by estimated load: {top_load['exercise_name']} "
        f"({float(top_load['est_load']):.1f} load units)"
    )
    c3.warning(
        f"Longest average rest: {longest_rest['exercise_name']} "
        f"({float(longest_rest['avg_rest_min']):.2f} min)"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Session Intensity Score", f"{intensity_score:.0f}/100")
    k2.metric("Avg Reps per Set", f"{reps_per_set:.1f}")
    k3.metric("Load Balance", f"{load_balance_pct:.0f}%")
    k4.metric("Fatigue Risk", fatigue_risk)

    # Exercise contribution chart
    pie = px.pie(
        summary,
        names="exercise_name",
        values="reps",
        title="Rep Distribution by Exercise",
        template="plotly_dark",
        hole=0.55,
    )
    pie.update_traces(textposition="inside", textinfo="percent+label")
    pie.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=330, showlegend=False)
    st.plotly_chart(pie, use_container_width=True)

    muscle_bar = px.bar(
        muscle_summary,
        x="muscle_group",
        y="reps",
        color="est_load",
        title="Work Distribution by Muscle Group",
        template="plotly_dark",
        labels={"muscle_group": "Muscle Group", "reps": "Total reps", "est_load": "Estimated load"},
    )
    muscle_bar.update_layout(
        margin=dict(l=10, r=10, t=40, b=10),
        height=320,
        coloraxis_colorbar=dict(title="Load"),
    )
    st.plotly_chart(muscle_bar, use_container_width=True)

    recommendation_lines = []
    if reps_per_min < 2.0:
        recommendation_lines.append("Increase training density: reduce rest on non-maximal sets by ~10-20 seconds.")
    elif reps_per_min > 4.0:
        recommendation_lines.append("Pace is high: keep this speed only if technique stays stable in final sets.")
    else:
        recommendation_lines.append("Training pace is well balanced for a sustainable session.")

    if fatigue_risk == "High":
        recommendation_lines.append("High fatigue signal: consider lowering load 5-10% or increasing rest for final sets.")
    elif fatigue_risk == "Moderate":
        recommendation_lines.append("Moderate fatigue signal: keep current load, but tighten rep consistency in later sets.")
    else:
        recommendation_lines.append("Low fatigue signal: good endurance across sets.")

    if load_balance_pct < 65:
        recommendation_lines.append("Session is concentrated on fewer movements; add 1-2 accessory sets for balance.")
    else:
        recommendation_lines.append("Exercise distribution is balanced across the session.")

    st.markdown(
        f"""
**Session interpretation**
- You completed **{total_sets} sets** and **{total_reps} reps** in total.
- Active lifting time was **{total_active:.1f} min** and rest time was **{total_rest:.1f} min**.
- Overall pace was **{reps_per_min:.2f} reps/min** across the full session.
- Average set duration: **{avg_set_time:.2f} min**.
- Average rest after set: **{avg_rest if not np.isnan(avg_rest) else 0.0:.2f} min**.
- Work:Rest ratio: **{work_rest_ratio:.2f}** (higher means denser training).
- Rest consistency: **{rest_quality}** ({rest_quality_score:.0f}/100).
- Average sets per exercise: **{sets_per_exercise:.1f}**.
- Most time-efficient movement: **{best_density['exercise_name']}** ({best_density['reps_per_active_min']:.1f} reps/active-min).
"""
    )

    st.markdown("**Actionable recommendations**")
    for idx, line in enumerate(recommendation_lines, start=1):
        st.write(f"{idx}. {line}")


def main():
    st.set_page_config(page_title="Smart Workout Tracking using Machine Learning", layout="wide")
    inject_theme()
    apply_plotly_defaults()
    st.markdown(
        """
        <div class="hero">
          <h1>Smart Workout Tracking using Machine Learning</h1>
          <p>Detect exercise, estimate reps, review set quality, and track progress across sessions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_metrics = read_json(MODEL_METRICS_PATH)
    rep_metrics = read_json(REP_METRICS_PATH)

    if not MODEL_PATH.exists():
        st.error("Trained model not found. Run `python scripts/run_pipeline.py` first.")
        return

    model_payload = joblib.load(MODEL_PATH)
    settings = get_rep_settings(rep_metrics)

    st.markdown("### Choose Built-in Sample Session")
    sample_files = get_sample_session_files()
    sample_options = ["-- Select sample --"] + [p.name for p in sample_files]
    selected_sample = st.selectbox("Sample session", options=sample_options, index=0)

    st.markdown("### Or Upload Session File")
    uploaded = st.file_uploader("Upload one CSV/PKL with both acc_* and gyr_* columns", type=["csv", "pkl"])
    analyze = st.button("Analyze Session")
    st.caption("Required columns: acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z")

    if uploaded is None and selected_sample == "-- Select sample --" and "segments" not in st.session_state:
        st.info("Select a sample or upload a session file, then click Analyze Session.")
        return

    if analyze:
        try:
            if selected_sample != "-- Select sample --":
                sample_path = PROCESSED_DIR / selected_sample
                processed = load_session_from_path(sample_path)
                if {"phase", "set_plan", "exercise_plan"}.issubset(processed.columns):
                    timeline, segments = detect_segments_from_plan(processed, settings)
                else:
                    timeline, segments = detect_segments(processed, model_payload, settings)
            elif uploaded is not None:
                processed = load_uploaded_session(uploaded)
                timeline, segments = detect_segments(processed, model_payload, settings)
            else:
                st.warning("Please select a sample or upload a file.")
                return

            st.session_state["timeline"] = timeline
            st.session_state["segments"] = segments
            st.success("Session analyzed successfully.")
        except Exception as exc:
            st.error(f"Failed to analyze session: {exc}")
            return

    if "segments" not in st.session_state:
        st.info("Click Analyze Session to generate dashboard outputs.")
        return

    timeline = st.session_state["timeline"]
    segments = st.session_state["segments"]

    render_overview(segments, model_metrics)
    render_live_panel(timeline, segments)
    corrected, _ = render_manual_input(segments)
    render_history_and_progress(corrected)
    render_workout_insights(corrected)

    st.markdown("### Download Session Report")
    report_df = corrected[
        ["session_set_no", "exercise", "set_no", "start_time", "end_time", "duration_sec", "rest_after_sec", "final_reps", "final_weight_kg", "est_load", "final_notes"]
    ].copy()
    report_df["exercise_name"] = report_df["exercise"].apply(full_exercise_name)
    report_df["set_duration_min"] = (report_df["duration_sec"] / 60.0).round(2)
    report_df["rest_after_set_min"] = (report_df["rest_after_sec"] / 60.0).round(2)
    report_df = report_df.drop(columns=["duration_sec", "rest_after_sec"])
    st.download_button(
        "Download CSV",
        data=report_df.to_csv(index=False).encode("utf-8"),
        file_name="session_report.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
