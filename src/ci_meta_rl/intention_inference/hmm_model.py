"""
Gaussian HMM-based driving-intention inference.

This module implements the feature preparation, three-state Gaussian HMM
training, posterior inference, and persistence used by the CI-Meta-RL
notebook. Hidden-state IDs are deliberately kept as HMM_State_0/1/2:
they must not be labelled aggressive/normal/cautious without independent
behavioural validation.

Expected input features (in this exact order):
    velocity_mps
    spacing_m
    relative_velocity_mps
    acceleration_mps2
    braking_intensity
    acceleration_variation
    jerk_magnitude

The model reproduces the notebook's StandardScaler + GaussianHMM
(diagonal covariance, 3 states, 200 iterations, random_state=42,
min_covar=1e-3) approach. For rigorous evaluation, fit the scaler/HMM
on training data only and evaluate on held-out vehicle sequences.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError as exc:  # pragma: no cover - environment-specific
    GaussianHMM = None
    _HMM_IMPORT_ERROR = exc
else:
    _HMM_IMPORT_ERROR = None


HMM_FEATURES: tuple[str, ...] = (
    "velocity_mps",
    "spacing_m",
    "relative_velocity_mps",
    "acceleration_mps2",
    "braking_intensity",
    "acceleration_variation",
    "jerk_magnitude",
)


@dataclass
class HMMTrainingSummary:
    observations: int
    sequences: int
    converged: bool
    iterations: int
    log_likelihood: float
    state_counts: dict[int, int]


class DrivingIntentionHMM:
    """Train and use a three-state Gaussian HMM for sequential behaviour inference."""

    def __init__(
        self,
        n_states: int = 3,
        covariance_type: str = "diag",
        n_iter: int = 200,
        random_state: int = 42,
        min_covar: float = 1e-3,
        feature_columns: Sequence[str] = HMM_FEATURES,
    ) -> None:
        if n_states < 2:
            raise ValueError("n_states must be at least 2.")
        self.n_states = int(n_states)
        self.covariance_type = covariance_type
        self.n_iter = int(n_iter)
        self.random_state = int(random_state)
        self.min_covar = float(min_covar)
        self.feature_columns = tuple(feature_columns)
        self.scaler: StandardScaler | None = None
        self.model = None
        self.training_summary: HMMTrainingSummary | None = None

    @staticmethod
    def _require_hmmlearn() -> None:
        if GaussianHMM is None:
            raise ImportError(
                "hmmlearn is required. Install it with `pip install hmmlearn`."
            ) from _HMM_IMPORT_ERROR

    def _validate_columns(self, frame: pd.DataFrame) -> None:
        missing = [c for c in self.feature_columns if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing required HMM feature columns: {missing}")

    def _clean_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        self._validate_columns(frame)
        clean = frame.copy()
        clean.loc[:, self.feature_columns] = (
            clean.loc[:, self.feature_columns]
            .replace([np.inf, -np.inf], np.nan)
        )
        clean = clean.dropna(subset=list(self.feature_columns)).copy()
        if clean.empty:
            raise ValueError("No valid observations remain after feature cleaning.")
        return clean

    def fit(
        self,
        frame: pd.DataFrame,
        sequence_column: str = "vehicle_id",
        time_column: str = "global_time",
    ) -> HMMTrainingSummary:
        """
        Fit scaler and HMM while preserving sequence boundaries.

        Each sequence is one vehicle. Rows are sorted by vehicle and time.
        """
        clean = self._clean_frame(frame)
        self._require_hmmlearn()

        if sequence_column in clean.columns:
            sort_cols = [sequence_column]
            if time_column in clean.columns:
                sort_cols.append(time_column)
            clean = clean.sort_values(sort_cols, kind="stable").reset_index(drop=True)
            lengths = (
                clean.groupby(sequence_column, sort=False)
                .size()
                .astype(int)
                .tolist()
            )
        else:
            lengths = [len(clean)]

        X_raw = clean.loc[:, self.feature_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(X_raw).all():
            raise ValueError("Feature matrix contains non-finite values.")

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_raw)

        self.model = GaussianHMM(
            n_components=self.n_states,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
            min_covar=self.min_covar,
        )
        self.model.fit(X_scaled, lengths=lengths)

        states = self.model.predict(X_scaled, lengths=lengths)
        score = float(self.model.score(X_scaled, lengths=lengths))
        counts = {
            int(state): int(count)
            for state, count in zip(*np.unique(states, return_counts=True))
        }
        monitor = self.model.monitor_

        self.training_summary = HMMTrainingSummary(
            observations=int(len(clean)),
            sequences=int(len(lengths)),
            converged=bool(monitor.converged),
            iterations=int(monitor.iter),
            log_likelihood=score,
            state_counts=counts,
        )
        return self.training_summary

    def predict_proba(self, observations: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return posterior probabilities for each observation."""
        self._require_fitted()
        if isinstance(observations, pd.DataFrame):
            self._validate_columns(observations)
            X = observations.loc[:, self.feature_columns].to_numpy(dtype=np.float64)
        else:
            X = np.asarray(observations, dtype=np.float64)

        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"Expected a 2D feature array with {len(self.feature_columns)} columns."
            )
        if len(X) == 0:
            raise ValueError("At least one observation is required.")
        if not np.isfinite(X).all():
            raise ValueError("Input observations contain NaN or infinite values.")

        X_scaled = self.scaler.transform(X)
        posterior = self.model.predict_proba(X_scaled)
        posterior = np.clip(posterior, 0.0, 1.0)
        row_sums = posterior.sum(axis=1, keepdims=True)
        return posterior / np.maximum(row_sums, 1e-12)

    def infer_latest(self, vehicle_history: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Infer the latest observation's state posterior from one vehicle history.

        A history window is treated as one sequence. Returned entries correspond
        to anonymous HMM states 0..n_states-1, not semantic driving labels.
        """
        posterior = self.predict_proba(vehicle_history)
        return posterior[-1].copy()

    def predict_states(
        self,
        observations: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """Return most likely anonymous HMM state for each observation."""
        posterior = self.predict_proba(observations)
        return np.argmax(posterior, axis=1)

    def _require_fitted(self) -> None:
        if self.model is None or self.scaler is None:
            raise RuntimeError("HMM is not fitted. Call fit() first.")

    def save(self, path: str | Path) -> Path:
        """Persist model, scaler, feature order and training summary."""
        self._require_fitted()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "DrivingIntentionHMM":
        """Load a previously saved DrivingIntentionHMM object."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, received {type(obj).__name__}.")
        obj._require_fitted()
        return obj


def infer_intention(
    vehicle_history: pd.DataFrame,
    trained_hmm: DrivingIntentionHMM,
) -> np.ndarray:
    """
    Convenience wrapper matching the notebook's online inference interface.

    `vehicle_history` must contain HMM_FEATURES in their original units.
    """
    return trained_hmm.infer_latest(vehicle_history)
