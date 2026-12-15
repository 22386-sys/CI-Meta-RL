"""
Example: train and save the HMM from a prepared feature DataFrame.

The DataFrame must contain:
vehicle_id, global_time, velocity_mps, spacing_m,
relative_velocity_mps, acceleration_mps2, braking_intensity,
acceleration_variation, jerk_magnitude.

Important: this reproduces the notebook's fitting procedure for development.
For an unbiased evaluation, split by vehicle before fitting the scaler/HMM.
"""
from pathlib import Path
import pandas as pd

from ci_meta_rl.intention_inference import DrivingIntentionHMM, HMM_FEATURES

# Replace this path with your prepared trajectory-feature CSV.
data = pd.read_csv("path/to/prepared_features.csv")

model = DrivingIntentionHMM(
    n_states=3,
    covariance_type="diag",
    n_iter=200,
    random_state=42,
    min_covar=1e-3,
)

summary = model.fit(
    data,
    sequence_column="vehicle_id",
    time_column="global_time",
)

print(summary)

model.save("models/driving_intention_hmm.joblib")

# Infer intention probabilities for one vehicle's recent history.
vehicle_history = (
    data[data["vehicle_id"] == data["vehicle_id"].iloc[0]]
    .sort_values("global_time")
    .tail(10)
)

probabilities = model.infer_latest(vehicle_history)
print("Anonymous HMM-state posterior:", probabilities)
