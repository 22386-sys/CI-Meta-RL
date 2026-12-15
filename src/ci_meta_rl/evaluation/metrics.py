"""Transparent evaluation metrics for mixed-vehicle platooning."""
from __future__ import annotations
import numpy as np
import pandas as pd

def spacing_metrics(spacing_error):
    values = np.asarray(spacing_error, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("spacing_error has no finite observations.")
    return {
        "spacing_mae_m": float(np.mean(np.abs(values))),
        "spacing_rmse_m": float(np.sqrt(np.mean(values ** 2))),
        "spacing_bias_m": float(np.mean(values)),
    }

def acceleration_variance(accelerations):
    values = np.asarray(accelerations, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("No finite acceleration observations.")
    return float(np.var(values, ddof=0))

def empirical_disturbance_gain(input_disturbance, output_disturbance, eps=1e-12):
    """Ratio of output to input disturbance RMS; <1 attenuation, >1 amplification."""
    u = np.asarray(input_disturbance, dtype=float).reshape(-1)
    y = np.asarray(output_disturbance, dtype=float).reshape(-1)
    if u.shape != y.shape or not len(u):
        raise ValueError("Input and output disturbance arrays must be same non-empty shape.")
    u_rms = float(np.sqrt(np.mean(u ** 2)))
    y_rms = float(np.sqrt(np.mean(y ** 2)))
    if u_rms <= eps:
        raise ValueError("Input disturbance RMS is zero; gain undefined.")
    return y_rms / u_rms

def summarise_episode_results(records):
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("No episode records supplied.")
    numeric = frame.select_dtypes(include=[np.number])
    return numeric.agg(["mean", "std", "min", "max"]).T.reset_index(
        names="metric"
    )
