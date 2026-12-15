"""NGSIM retrieval and trajectory-feature preparation.

Implements the operations used in the supplied notebook:
- retrieve up to 1,000 records from the US DOT Socrata endpoint
- convert NGSIM feet-based measures to SI units
- compute preceding-vehicle relative velocity, acceleration variation and jerk
- construct the seven HMM features in the notebook's stated order

The 1,000-record API sample is a development sample, not the complete NGSIM
dataset and not sufficient by itself to support cross-dataset claims.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
import requests

NGSIM_URL = "https://data.transportation.gov/resource/8ect-6jqj.json"
NUMERIC_COLUMNS = [
    "vehicle_id", "frame_id", "total_frames", "global_time", "local_x",
    "local_y", "global_x", "global_y", "v_length", "v_width", "v_class",
    "v_vel", "v_acc", "lane_id", "o_zone", "d_zone", "int_id",
    "section_id", "direction", "movement", "preceding", "following",
    "space_headway", "time_headway",
]
HMM_FEATURES = [
    "velocity_mps", "spacing_m", "relative_velocity_mps",
    "acceleration_mps2", "braking_intensity",
    "acceleration_variation", "jerk_magnitude",
]

def fetch_ngsim(limit: int = 1000, timeout: int = 120,
                url: str = NGSIM_URL) -> pd.DataFrame:
    """Retrieve a bounded sample from the public US DOT Socrata endpoint."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    response = requests.get(
        url, params={"$limit": int(limit), "$order": "global_time"},
        timeout=timeout
    )
    response.raise_for_status()
    frame = pd.DataFrame(response.json())
    if frame.empty:
        raise RuntimeError("NGSIM endpoint returned no records.")
    return frame

def clean_ngsim(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert the notebook's numeric columns and physical units."""
    missing = [c for c in NUMERIC_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"NGSIM data missing expected columns: {missing}")
    data = raw.copy()
    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["vehicle_id", "global_time"]).copy()
    data = data.sort_values(["vehicle_id", "global_time"]).reset_index(drop=True)
    ft_to_m = 0.3048
    data["position_x_m"] = data["local_x"] * ft_to_m
    data["position_y_m"] = data["local_y"] * ft_to_m
    data["velocity_mps"] = data["v_vel"] * ft_to_m
    data["acceleration_mps2"] = data["v_acc"] * ft_to_m
    data["vehicle_length_m"] = data["v_length"] * ft_to_m
    data["vehicle_width_m"] = data["v_width"] * ft_to_m
    data["spacing_m"] = data["space_headway"] * ft_to_m
    data["time_s"] = (
        data["global_time"] - data["global_time"].min()
    ) / 1000.0
    return data

def build_trajectory_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Recreate notebook trajectory features and seven HMM inputs."""
    data = cleaned.copy().sort_values(
        ["vehicle_id", "global_time"]
    ).reset_index(drop=True)

    leader = data[["global_time", "vehicle_id", "velocity_mps"]].copy()
    leader = leader.rename(columns={
        "vehicle_id": "preceding",
        "velocity_mps": "preceding_velocity_mps"
    })
    data = data.merge(
        leader, on=["global_time", "preceding"], how="left"
    )
    data["relative_velocity_mps"] = (
        data["preceding_velocity_mps"] - data["velocity_mps"]
    )
    data["acceleration_change"] = data.groupby(
        "vehicle_id"
    )["acceleration_mps2"].diff()
    data["time_difference"] = data.groupby(
        "vehicle_id"
    )["time_s"].diff()
    data["jerk_mps3"] = (
        data["acceleration_change"] / data["time_difference"]
    )
    data["acceleration_magnitude"] = data["acceleration_mps2"].abs()
    data["braking_intensity"] = (
        data["acceleration_mps2"].clip(upper=0).abs()
    )
    data["positive_acceleration"] = (
        data["acceleration_mps2"].clip(lower=0)
    )
    data["speed_variation"] = data.groupby(
        "vehicle_id"
    )["velocity_mps"].transform(
        lambda x: x.rolling(5, min_periods=2).std()
    )
    data["acceleration_variation"] = data.groupby(
        "vehicle_id"
    )["acceleration_mps2"].transform(
        lambda x: x.rolling(5, min_periods=2).std()
    )
    data["jerk_magnitude"] = data["jerk_mps3"].abs()
    data["time_headway_s"] = (
        data["time_headway"] * 0.3048 /
        data["velocity_mps"].replace(0, np.nan)
    )
    data = data.replace([np.inf, -np.inf], np.nan)
    return data

def prepare_hmm_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Select unscaled HMM inputs; scaling is fitted inside the HMM class."""
    required = ["vehicle_id", "global_time"] + HMM_FEATURES
    missing = [c for c in required if c not in features.columns]
    if missing:
        raise ValueError(f"Feature frame missing columns: {missing}")
    result = features[required].copy()
    result = result.replace([np.inf, -np.inf], np.nan)
    return result.dropna(subset=HMM_FEATURES).reset_index(drop=True)

def run_ngsim_pipeline(limit: int = 1000, save_dir: Optional[str] = None):
    """Fetch, clean and derive trajectory features; optionally save CSVs."""
    raw = fetch_ngsim(limit=limit)
    cleaned = clean_ngsim(raw)
    features = build_trajectory_features(cleaned)
    hmm_frame = prepare_hmm_frame(features)
    if save_dir:
        from pathlib import Path
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        raw.to_csv(out / "ngsim_raw_sample.csv", index=False)
        cleaned.to_csv(out / "ngsim_cleaned.csv", index=False)
        features.to_csv(out / "ngsim_trajectory_features.csv", index=False)
        hmm_frame.to_csv(out / "ngsim_hmm_features.csv", index=False)
    return raw, cleaned, features, hmm_frame
