"""Source extraction from the original CI-Meta-RL Colab notebook.

IMPORTANT: This first-pass extraction preserves the notebook code and its
cell order. It is not yet a standalone importable implementation: some
cells depend on variables, classes, and trained objects created in earlier
cells. See docs/NOTEBOOK_EXECUTION_ORDER.md before running or refactoring.
"""


# ========================================================================
# ORIGINAL NOTEBOOK CELL 8
# ========================================================================

# ==========================================
# STEP 1G: HMM FEATURE PREPARATION
# ==========================================

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

if "features_df" not in globals():
    raise NameError("Run Step 1F before proceeding.")

hmm_features = [
    "velocity_mps",
    "spacing_m",
    "relative_velocity_mps",
    "acceleration_mps2",
    "braking_intensity",
    "acceleration_variation",
    "jerk_magnitude"
]

# Select available features
hmm_data = features_df[
    ["vehicle_id", "global_time"] + hmm_features
].copy()

# Remove invalid observations
hmm_data = hmm_data.replace(
    [np.inf, -np.inf], np.nan
)

hmm_data = hmm_data.dropna(
    subset=hmm_features
).reset_index(drop=True)

# Standardise numerical features
scaler = StandardScaler()

hmm_data[hmm_features] = scaler.fit_transform(
    hmm_data[hmm_features]
)

print("HMM FEATURE PREPARATION COMPLETED")
print("Valid observations:", len(hmm_data))
print("Vehicles:", hmm_data["vehicle_id"].nunique())

display(hmm_data.head())
display(hmm_data[hmm_features].describe().T)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 10
# ========================================================================



# ========================================================================
# ORIGINAL NOTEBOOK CELL 12
# ========================================================================

# ==========================================
# THREE-STATE GAUSSIAN HMM
# ==========================================

from hmmlearn.hmm import GaussianHMM

# Use chronological observations
hmm_data = hmm_data.sort_values(
    ["vehicle_id", "global_time"]
).reset_index(drop=True)

X = hmm_data[hmm_features].to_numpy()

# Sequence lengths preserve vehicle boundaries
sequence_lengths = (
    hmm_data.groupby("vehicle_id", sort=False)
    .size()
    .tolist()
)

# Train HMM
hmm_model = GaussianHMM(
    n_components=3,
    covariance_type="diag",
    n_iter=200,
    random_state=42,
    min_covar=1e-3
)

hmm_model.fit(X, lengths=sequence_lengths)

# Infer hidden states
hidden_states = hmm_model.predict(
    X, lengths=sequence_lengths
)

# Estimate posterior probabilities
posterior = hmm_model.predict_proba(
    X, lengths=sequence_lengths
)

hmm_data["hidden_state"] = hidden_states

for state in range(3):
    hmm_data[f"state_probability_{state}"] = (
        posterior[:, state]
    )

print("HMM TRAINING COMPLETED")
print("Converged:", hmm_model.monitor_.converged)
print("Iterations:", hmm_model.monitor_.iter)
print("Log likelihood:", hmm_model.score(X, lengths=sequence_lengths))

display(hmm_data.head(10))


# ========================================================================
# ORIGINAL NOTEBOOK CELL 14
# ========================================================================

# ==========================================
# HMM STATE INTERPRETATION
# ==========================================

state_summary = (
    hmm_data.groupby("hidden_state")[hmm_features]
    .mean()
)

state_summary["observation_count"] = (
    hmm_data["hidden_state"].value_counts()
)

print("INFERRED HIDDEN-STATE CHARACTERISTICS")

display(state_summary)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 16
# ========================================================================

import matplotlib.pyplot as plt

plt.figure(figsize=(11, 5))

for state in range(3):
    subset = hmm_data[
        hmm_data["hidden_state"] == state
    ]

    plt.scatter(
        subset["global_time"] / 1000,
        subset["velocity_mps"],
        s=10,
        label=f"Hidden State {state}",
        alpha=0.6
    )

plt.xlabel("Global time (s)")
plt.ylabel("Standardised velocity")
plt.title("HMM-Inferred Driving Behaviour States")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()


# ========================================================================
# ORIGINAL NOTEBOOK CELL 81
# ========================================================================

# ==========================================================
# STEP 2I.2: HMM-BASED ONLINE INTENTION INFERENCE
# ==========================================================

import numpy as np
import pandas as pd

# 1. Verify existing HMM components
required = ["hmm_model", "scaler", "features_df"]

for name in required:
    if name not in globals():
        raise NameError(
            f"{name} is missing. Run the original HMM training steps."
        )

# 2. Preserve the exact original feature order
HMM_FEATURES = [
    "velocity_mps",
    "spacing_m",
    "relative_velocity_mps",
    "acceleration_mps2",
    "braking_intensity",
    "acceleration_variation",
    "jerk_magnitude"
]

HMM_WINDOW = 10  # Initial pilot window; calibrate later.

# 3. Define the missing inference function
def infer_intention(vehicle_history):

    history = pd.DataFrame(
        vehicle_history,
        columns=HMM_FEATURES
    )

    history = history.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if len(history) == 0:
        return np.ones(3, dtype=np.float64) / 3

    raw_features = history[HMM_FEATURES].to_numpy()

    scaled_features = scaler.transform(raw_features)

    posterior = hmm_model.predict_proba(
        scaled_features
    )

    # Return the posterior for the latest observation
    probabilities = posterior[-1]

    probabilities = np.clip(
        probabilities, 0, 1
    )

    probabilities /= probabilities.sum()

    return probabilities


# 4. Test using an existing vehicle trajectory
test_vehicle = features_df["vehicle_id"].iloc[0]

test_history = (
    features_df[
        features_df["vehicle_id"] == test_vehicle
    ]
    .sort_values("global_time")
    .tail(HMM_WINDOW)[HMM_FEATURES]
)

intention_probabilities = infer_intention(
    test_history
)

# 5. Display the inferred probabilities
print("HMM ONLINE INTENTION INFERENCE")
print("--------------------------------")

for state, probability in enumerate(
    intention_probabilities
):
    print(
        f"Hidden state {state}: "
        f"{probability:.4f}"
    )

print(
    "\nProbability sum:",
    intention_probabilities.sum()
)

print("\nHMM inference function successfully created.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 83
# ========================================================================

# ==========================================================
# STEP 2I.3: HMM INFERENCE VALIDATION
# ==========================================================

assert intention_probabilities.shape == (3,)
assert np.all(np.isfinite(intention_probabilities))
assert np.all(intention_probabilities >= 0)
assert np.isclose(intention_probabilities.sum(), 1.0)

print("HMM VALIDATION PASSED")
print("Posterior dimensions:", intention_probabilities.shape)
print("Posterior probabilities:", intention_probabilities)
print("Sum:", intention_probabilities.sum())


# ========================================================================
# ORIGINAL NOTEBOOK CELL 85
# ========================================================================

# ==========================================================
# STEP 2I.5: HMM HIDDEN-STATE BEHAVIOURAL INTERPRETATION
# ==========================================================

import numpy as np
import pandas as pd

# 1. Verify existing components
assert "hmm_model" in globals()
assert "features_df" in globals()
assert "scaler" in globals()

HMM_FEATURES = [
    "velocity_mps",
    "spacing_m",
    "relative_velocity_mps",
    "acceleration_mps2",
    "braking_intensity",
    "acceleration_variation",
    "jerk_magnitude"
]

missing = [
    col for col in HMM_FEATURES
    if col not in features_df.columns
]

if missing:
    raise ValueError(
        f"Missing HMM features: {missing}"
    )

# 2. Prepare the original HMM input
hmm_data = (
    features_df[HMM_FEATURES]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
)

# 3. Apply the existing fitted scaler
scaled_data = scaler.transform(hmm_data)

# 4. Predict hidden states
hidden_states = hmm_model.predict(scaled_data)

# 5. Calculate behavioural characteristics
state_data = hmm_data.copy()
state_data["hidden_state"] = hidden_states

state_summary = (
    state_data
    .groupby("hidden_state")
    .agg({
        "velocity_mps": "mean",
        "spacing_m": "mean",
        "relative_velocity_mps": "mean",
        "acceleration_mps2": "mean",
        "braking_intensity": "mean",
        "acceleration_variation": "mean",
        "jerk_magnitude": "mean"
    })
    .round(4)
)

# 6. Calculate state frequencies
state_counts = (
    state_data["hidden_state"]
    .value_counts()
    .sort_index()
)

state_summary["observations"] = state_counts
state_summary["percentage"] = (
    state_counts / len(state_data) * 100
).round(2)

# 7. Display results
print("=" * 65)
print("HMM BEHAVIOURAL STATE ANALYSIS")
print("=" * 65)

print("\nNumber of observations:", len(state_data))
print("\nState distribution:")
print(state_counts)

print("\nBehavioural characteristics:")
display(state_summary)

print("\nHMM state interpretation analysis completed.")
