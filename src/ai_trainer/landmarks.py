"""MediaPipe landmark constants and feature extraction."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose

BICEP_IMPORTANT_LMS = (
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "RIGHT_ELBOW",
    "LEFT_ELBOW",
    "RIGHT_WRIST",
    "LEFT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
)
PLANK_IMPORTANT_LMS = (
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
)
SQUAT_IMPORTANT_LMS = (
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
)
LUNGE_IMPORTANT_LMS = (
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
)


def landmark_xy(landmarks: Sequence[Any], name: str) -> list[float]:
    lm = landmarks[mp_pose.PoseLandmark[name].value]
    return [float(lm.x), float(lm.y)]


def extract_landmark_row(results: Any, names: Iterable[str]) -> list[float]:
    """Return ``[x, y, z, visibility]`` for each requested landmark."""
    if results is None or results.pose_landmarks is None:
        raise ValueError("pose landmarks are not available")
    landmarks = results.pose_landmarks.landmark
    row: list[float] = []
    for name in names:
        lm = landmarks[mp_pose.PoseLandmark[name].value]
        row.extend([float(lm.x), float(lm.y), float(lm.z), float(lm.visibility)])
    return row


def extract_pose_sequence(results: Any) -> np.ndarray:
    """Return the 132-value action-model feature vector (33 landmarks x 4)."""
    if results is None or results.pose_landmarks is None:
        return np.zeros(33 * 4, dtype=float)
    return np.asarray(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark],
        dtype=float,
    ).flatten()


def scale_features(scaler: Any, row: Sequence[float]) -> np.ndarray:
    """Scale one feature row without hiding warnings globally.

    StandardScaler was fitted on a DataFrame, so sklearn emits a benign
    feature-name warning when it receives a NumPy array. Silence only that
    exact warning; version-mismatch warnings remain visible.
    """
    features = np.asarray(row, dtype=float).reshape(1, -1)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names",
        )
        return scaler.transform(features)
