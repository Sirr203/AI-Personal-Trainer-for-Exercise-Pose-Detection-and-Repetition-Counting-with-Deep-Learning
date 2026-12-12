"""Canonical AI Personal Trainer entry point (P0).

This is the merged Keras + MediaPipe pipeline. The YOLO variant that used to
live in ``local/run_model2.py`` is archived under ``archive/yolo`` and is not
part of the main installation.

P0 status notes
---------------
* Action class order is confirmed empirically from the project demo overlays:
  curl=0, lunge=1, plank=2, situp=3, squat=4.
* Plank status and squat stage mappings are legacy assumptions and remain
  *unverified*. They are used for counting but must be probed on known clips.
* The lunge knee-over-toe error model is disabled. Its numeric classes were
  never documented and the old string comparison could never match.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import warnings
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# ---------------------------------------------------------------------------
# Landmark feature orders (must match the order used to train each model)
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Label mappings
# ---------------------------------------------------------------------------

# Confirmed from ``test3 LSTM.mp4`` overlays (t=7s LUNGE, t=15s SQUAT,
# t=48s SITUP, t=74s CURL). Plank is the remaining index.
ACTION_LABELS = ("curl", "lunge", "plank", "situp", "squat")
ACTION_TO_EXERCISE = {
    "curl": "bicep_curl",
    "lunge": "lunge",
    "plank": "plank",
    "situp": "situp",
    "squat": "squat",
}
EXERCISE_DISPLAY = {
    "bicep_curl": "Bicep Curl",
    "plank": "Plank",
    "squat": "Squat",
    "lunge": "Lunge",
    "situp": "Situp",
}
EXERCISE_CHOICES = ("auto", *EXERCISE_DISPLAY.keys())

# Legacy mappings. UNVERIFIED: run ``scripts/probe_labels.py`` on known clips
# before trusting the form labels or the squat stage direction.
PLANK_STATUS = {0: "correct", 1: "high_back", 2: "low_back"}
SQUAT_STAGE = {0: "down", 1: "up"}
LUNGE_STAGE = {"I": "init", "M": "mid", "D": "down"}

MODEL_FILES = {
    "plank_model": "plank_LR_model.pkl",
    "plank_scaler": "plank_input_scaler.pkl",
    "squat_model": "squat_LR_model.pkl",
    "lunge_stage_model": "lunge_stage_SVC_model.pkl",
    "lunge_scaler": "lunge_input_scaler.pkl",
}
ACTION_MODEL_FILE = "best_model_2307.keras"

VISIBILITY_THRESHOLD = 0.6
FOOT_SHOULDER_RATIO_THRESHOLDS = (1.2, 2.8)
KNEE_FOOT_RATIO_THRESHOLDS = {"up": (0.5, 1.0), "down": (0.7, 1.1)}
ACTION_THRESHOLD = 0.4
ACTION_SEQUENCE_LENGTH = 30
ACTION_INFERENCE_INTERVAL = 5
MODE_SWITCH_CONFIDENCE = 3  # consecutive action-model votes before switching


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def calculate_angle(point1: Sequence[float], point2: Sequence[float],
                    point3: Sequence[float]) -> float:
    """Return the smaller angle at ``point2`` in degrees (0-180)."""
    p1 = np.asarray(point1, dtype=float)
    p2 = np.asarray(point2, dtype=float)
    p3 = np.asarray(point3, dtype=float)
    angle_rad = np.arctan2(p3[1] - p2[1], p3[0] - p2[0]) - np.arctan2(
        p1[1] - p2[1], p1[0] - p2[0]
    )
    angle_deg = abs(float(angle_rad) * 180.0 / math.pi)
    return angle_deg if angle_deg <= 180.0 else 360.0 - angle_deg


def calculate_distance(point1: Sequence[float], point2: Sequence[float]) -> float:
    """Euclidean distance between two 2-D points."""
    return float(math.hypot(point2[0] - point1[0], point2[1] - point1[1]))


def calculate_vector_angle(vector1: Sequence[float],
                           vector2: Sequence[float]) -> float:
    """Angle between two vectors in degrees.

    A zero-length vector has no direction, so the function returns ``0.0``
    instead of dividing by zero. Callers treat that as "no deviation".
    """
    v1 = np.asarray(vector1, dtype=float)
    v2 = np.asarray(vector2, dtype=float)
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 < 1e-9 or norm2 < 1e-9:
        return 0.0
    cosine = float(np.dot(v1, v2) / (norm1 * norm2))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def transform_frame(frame: np.ndarray, rotate: int = 0,
                    mirror: bool = False) -> np.ndarray:
    """Apply the user-facing orientation options to a BGR frame.

    Rotation is applied first, then a horizontal mirror of the final view.
    """
    if rotate == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotate == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate != 0:
        raise ValueError(f"rotate must be one of 0, 90, 180, 270; got {rotate}")
    if mirror:
        frame = cv2.flip(frame, 1)
    return frame


# ---------------------------------------------------------------------------
# MediaPipe feature extraction
# ---------------------------------------------------------------------------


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
        [
            [lm.x, lm.y, lm.z, lm.visibility]
            for lm in results.pose_landmarks.landmark
        ],
        dtype=float,
    ).flatten()


def scale_features(scaler: Any, row: Sequence[float]) -> np.ndarray:
    """Scale one feature row without hiding warnings globally."""
    features = np.asarray(row, dtype=float).reshape(1, -1)
    # StandardScaler was fitted on a DataFrame, so sklearn emits a benign
    # feature-name warning when it receives a NumPy array. Silence only that
    # exact warning; version-mismatch warnings remain visible.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="X does not have valid feature names"
        )
        return scaler.transform(features)


def _predict_proba(model: Any, features: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(features)
    return np.asarray(probabilities, dtype=float).reshape(-1)


# ---------------------------------------------------------------------------
# Exercise analyzers
# ---------------------------------------------------------------------------


class BicepPoseAnalysis:
    """Angle-based bicep curl counter for one arm."""

    def __init__(
        self,
        side: str,
        stage_down_threshold: float = 120,
        stage_up_threshold: float = 90,
        peak_contraction_threshold: float = 60,
        loose_upper_arm_angle_threshold: float = 45,
        visibility_threshold: float = 0.65,
    ) -> None:
        if side.lower() not in {"left", "right"}:
            raise ValueError("side must be 'left' or 'right'")
        self.side = side.lower()
        self.stage_down_threshold = stage_down_threshold
        self.stage_up_threshold = stage_up_threshold
        self.peak_contraction_threshold = peak_contraction_threshold
        self.loose_upper_arm_angle_threshold = loose_upper_arm_angle_threshold
        self.visibility_threshold = visibility_threshold
        self.reset()

    def reset(self) -> None:
        self.counter = 0
        self.stage = "down"
        self.peak_contraction_angle = 1000.0
        self.feedback = "GOOD"
        self.is_visible = False
        self.shoulder: list[float] | None = None
        self.elbow: list[float] | None = None
        self.wrist: list[float] | None = None

    def get_joints(self, landmarks: Sequence[Any]) -> bool:
        prefix = self.side.upper()
        shoulder_lm = landmarks[mp_pose.PoseLandmark[f"{prefix}_SHOULDER"].value]
        elbow_lm = landmarks[mp_pose.PoseLandmark[f"{prefix}_ELBOW"].value]
        wrist_lm = landmarks[mp_pose.PoseLandmark[f"{prefix}_WRIST"].value]
        self.is_visible = all(
            lm.visibility > self.visibility_threshold
            for lm in (shoulder_lm, elbow_lm, wrist_lm)
        )
        if self.is_visible:
            self.shoulder = [shoulder_lm.x, shoulder_lm.y]
            self.elbow = [elbow_lm.x, elbow_lm.y]
            self.wrist = [wrist_lm.x, wrist_lm.y]
        return self.is_visible

    def analyze_pose(self, results: Any) -> None:
        if results is None or results.pose_landmarks is None:
            self.feedback = "NO POSE"
            self.is_visible = False
            return
        if not self.get_joints(results.pose_landmarks.landmark):
            self.feedback = "NOT VISIBLE"
            return

        assert self.shoulder is not None
        assert self.elbow is not None
        assert self.wrist is not None
        self.feedback = "GOOD"
        curl_angle = calculate_angle(self.shoulder, self.elbow, self.wrist)
        shoulder_projection = [self.shoulder[0], 1.0]
        upper_arm_angle = calculate_angle(
            self.elbow, self.shoulder, shoulder_projection
        )

        if curl_angle > self.stage_down_threshold:
            if self.stage == "up":
                if self.peak_contraction_angle >= self.peak_contraction_threshold:
                    self.feedback = "Peak contraction"
                self.peak_contraction_angle = 1000.0
                self.counter += 1
            self.stage = "down"
        elif curl_angle < self.stage_up_threshold and self.stage == "down":
            self.stage = "up"

        if upper_arm_angle > self.loose_upper_arm_angle_threshold:
            self.feedback = "Fix elbow"
        if self.stage == "up" and curl_angle < self.peak_contraction_angle:
            self.peak_contraction_angle = curl_angle


class PlankPoseAnalysis:
    """Plank form classifier plus a timestamp-based correct-form timer."""

    def __init__(self, model: Any, scaler: Any,
                 status_names: Mapping[int, str] | None = None) -> None:
        self.model = model
        self.scaler = scaler
        self.status_names = dict(status_names or PLANK_STATUS)
        self.reset()

    def reset(self) -> None:
        self.current_status = "unknown"
        self.confidence = 0.0
        self.timer_running = False
        self.elapsed_time = 0.0
        self.total_correct_time = 0.0
        self.last_correct_timestamp: float | None = None

    def analyze_pose(self, results: Any, timestamp_s: float) -> dict[str, Any]:
        if self.model is None or self.scaler is None:
            return self._unknown("model missing")
        if results is None or results.pose_landmarks is None:
            return self._unknown("no pose")

        row = extract_landmark_row(results, PLANK_IMPORTANT_LMS)
        scaled = scale_features(self.scaler, row)
        predicted_class = int(np.asarray(self.model.predict(scaled)).reshape(-1)[0])
        probabilities = _predict_proba(self.model, scaled)
        self.current_status = self.status_names.get(
            predicted_class, f"unknown_{predicted_class}"
        )
        self.confidence = round(float(np.max(probabilities)), 2)

        if self.current_status == "correct":
            if self.last_correct_timestamp is not None:
                delta = float(timestamp_s) - self.last_correct_timestamp
                # Ignore non-monotonic timestamps and large gaps caused by a
                # paused stream rather than counting them as exercise time.
                if 0.0 < delta <= 1.0:
                    self.elapsed_time += delta
                    self.total_correct_time += delta
            self.last_correct_timestamp = float(timestamp_s)
            self.timer_running = True
        else:
            self.last_correct_timestamp = None
            self.timer_running = False
            self.elapsed_time = 0.0

        return {
            "status": "ok",
            "form": self.current_status,
            "confidence": self.confidence,
            "timer_running": self.timer_running,
            "elapsed_time": self.elapsed_time,
            "total_correct_time": self.total_correct_time,
        }

    def _unknown(self, reason: str) -> dict[str, Any]:
        self.current_status = "unknown"
        self.confidence = 0.0
        self.timer_running = False
        self.elapsed_time = 0.0
        self.last_correct_timestamp = None
        return {
            "status": "unknown",
            "reason": reason,
            "form": "unknown",
            "confidence": 0.0,
            "timer_running": False,
            "elapsed_time": 0.0,
            "total_correct_time": self.total_correct_time,
        }


class SquatPoseAnalysis:
    """Squat counter using the stage classifier plus placement heuristics."""

    def __init__(self, model: Any, stage_names: Mapping[int, str] | None = None,
                 prob_threshold_down: float = 0.5,
                 prob_threshold_up: float = 0.5) -> None:
        self.model = model
        self.stage_names = dict(stage_names or SQUAT_STAGE)
        self.prob_threshold_down = prob_threshold_down
        self.prob_threshold_up = prob_threshold_up
        self.reset()

    def reset(self) -> None:
        self.counter = 0
        self.stage = "up"
        self.stage_confidence = 0.0
        self.foot_placement = "unknown"
        self.knee_placement = "unknown"
        self._class_indices: dict[str, int] | None = None

    def _get_class_indices(self) -> dict[str, int] | None:
        if self._class_indices is not None:
            return self._class_indices
        if self.model is None:
            return None
        classes = [str(value) for value in self.model.classes_]
        indices: dict[str, int] = {}
        for raw_value, stage_name in self.stage_names.items():
            try:
                indices[stage_name] = classes.index(str(raw_value))
            except ValueError:
                continue
        if "down" not in indices or "up" not in indices:
            return None
        self._class_indices = indices
        return indices

    def _analyze_counting(self, results: Any) -> tuple[bool, str]:
        indices = self._get_class_indices()
        if indices is None or self.model is None:
            return False, "stage mapping unavailable"
        row = extract_landmark_row(results, SQUAT_IMPORTANT_LMS)
        probabilities = _predict_proba(self.model, np.asarray(row).reshape(1, -1))
        down_prob = probabilities[indices["down"]]
        up_prob = probabilities[indices["up"]]
        self.stage_confidence = round(float(max(down_prob, up_prob)), 2)
        if self.stage == "up" and down_prob > self.prob_threshold_down:
            self.stage = "down"
        elif self.stage == "down" and up_prob > self.prob_threshold_up:
            self.stage = "up"
            self.counter += 1
        return True, "ok"

    def _analyze_placement(
        self,
        results: Any,
        foot_thresholds: Sequence[float],
        knee_thresholds: Mapping[str, Sequence[float]],
        visibility_threshold: float,
    ) -> None:
        landmarks = results.pose_landmarks.landmark
        required = (
            mp_pose.PoseLandmark.LEFT_FOOT_INDEX,
            mp_pose.PoseLandmark.RIGHT_FOOT_INDEX,
            mp_pose.PoseLandmark.LEFT_KNEE,
            mp_pose.PoseLandmark.RIGHT_KNEE,
            mp_pose.PoseLandmark.LEFT_SHOULDER,
            mp_pose.PoseLandmark.RIGHT_SHOULDER,
        )
        if any(landmarks[lm.value].visibility < visibility_threshold for lm in required):
            self.foot_placement = "unknown"
            self.knee_placement = "unknown"
            return

        left_shoulder = landmark_xy(landmarks, "LEFT_SHOULDER")
        right_shoulder = landmark_xy(landmarks, "RIGHT_SHOULDER")
        left_foot = landmark_xy(landmarks, "LEFT_FOOT_INDEX")
        right_foot = landmark_xy(landmarks, "RIGHT_FOOT_INDEX")
        left_knee = landmark_xy(landmarks, "LEFT_KNEE")
        right_knee = landmark_xy(landmarks, "RIGHT_KNEE")

        shoulder_width = calculate_distance(left_shoulder, right_shoulder)
        foot_width = calculate_distance(left_foot, right_foot)
        knee_width = calculate_distance(left_knee, right_knee)

        if shoulder_width < 1e-6 or foot_width < 1e-6:
            self.foot_placement = "unknown"
            self.knee_placement = "unknown"
            return

        foot_ratio = foot_width / shoulder_width
        min_foot, max_foot = foot_thresholds
        if min_foot <= foot_ratio <= max_foot:
            self.foot_placement = "correct"
        elif foot_ratio < min_foot:
            self.foot_placement = "too_tight"
        else:
            self.foot_placement = "too_wide"

        knee_ratio = knee_width / foot_width
        stage_thresholds = knee_thresholds.get(self.stage, knee_thresholds["up"])
        min_knee, max_knee = stage_thresholds
        if min_knee <= knee_ratio <= max_knee:
            self.knee_placement = "correct"
        elif knee_ratio < min_knee:
            self.knee_placement = "too_tight"
        else:
            self.knee_placement = "too_wide"

    def analyze_pose(
        self,
        results: Any,
        foot_shoulder_thresholds: Sequence[float] = FOOT_SHOULDER_RATIO_THRESHOLDS,
        knee_foot_thresholds: Mapping[str, Sequence[float]] = KNEE_FOOT_RATIO_THRESHOLDS,
        visibility_threshold: float = VISIBILITY_THRESHOLD,
    ) -> dict[str, Any]:
        if self.model is None:
            return self._unknown("model missing")
        if results is None or results.pose_landmarks is None:
            return self._unknown("no pose")

        known, reason = self._analyze_counting(results)
        self._analyze_placement(
            results, foot_shoulder_thresholds, knee_foot_thresholds,
            visibility_threshold,
        )
        return {
            "status": "ok" if known else "unknown",
            "reason": reason,
            "counter": self.counter,
            "stage": self.stage,
            "stage_confidence": self.stage_confidence,
            "foot_placement": self.foot_placement,
            "knee_placement": self.knee_placement,
        }

    def _unknown(self, reason: str) -> dict[str, Any]:
        self.foot_placement = "unknown"
        self.knee_placement = "unknown"
        return {
            "status": "unknown",
            "reason": reason,
            "counter": self.counter,
            "stage": self.stage,
            "stage_confidence": 0.0,
            "foot_placement": "unknown",
            "knee_placement": "unknown",
        }


class LungePoseAnalysis:
    """Lunge stage counter and angle-based form checks.

    The knee-over-toe classifier is intentionally not used. Its classes are
    numeric and undocumented, and the legacy ``"Error"`` comparison never
    matched. The check is marked disabled until ``scripts/probe_labels.py``
    establishes the mapping.
    """

    def __init__(
        self,
        stage_model: Any,
        scaler: Any,
        angle_thresholds: Sequence[float] = (60, 135),
        back_angle_threshold: float = 15,
        prob_threshold: float = 0.8,
    ) -> None:
        self.stage_model = stage_model
        self.scaler = scaler
        self.angle_thresholds = tuple(angle_thresholds)
        self.back_angle_threshold = back_angle_threshold
        self.prob_threshold = prob_threshold
        self.knee_over_toe_enabled = False
        self.reset()

    def reset(self) -> None:
        self.counter = 0
        self.current_stage = ""
        self.stage_confidence = 0.0
        self.knee_angle_error = False
        self.knee_over_toe_error = False
        self.back_posture_error = False

    def analyze_pose(self, results: Any) -> dict[str, Any]:
        if self.stage_model is None or self.scaler is None:
            return self._unknown("model missing")
        if results is None or results.pose_landmarks is None:
            return self._unknown("no pose")

        row = extract_landmark_row(results, LUNGE_IMPORTANT_LMS)
        scaled = scale_features(self.scaler, row)
        predicted = np.asarray(self.stage_model.predict(scaled)).reshape(-1)[0]
        probabilities = _predict_proba(self.stage_model, scaled)
        self.stage_confidence = round(float(np.max(probabilities)), 2)

        mapped_stage = LUNGE_STAGE.get(str(predicted), "")
        if mapped_stage and self.stage_confidence >= self.prob_threshold:
            if mapped_stage == "down" and self.current_stage in {"init", "mid"}:
                self.counter += 1
            self.current_stage = mapped_stage

        self.knee_angle_error = False
        self.back_posture_error = False
        if self.current_stage == "down":
            self.knee_angle_error = self._check_knee_angles(results)
            self.back_posture_error = self._check_back_posture(results)

        return {
            "status": "ok",
            "counter": self.counter,
            "stage": self.current_stage,
            "stage_confidence": self.stage_confidence,
            "knee_angle_error": self.knee_angle_error,
            "back_posture_error": self.back_posture_error,
            "knee_over_toe_error": False,
            "knee_over_toe_enabled": False,
        }

    def _check_knee_angles(self, results: Any) -> bool:
        landmarks = results.pose_landmarks.landmark
        right_hip = landmark_xy(landmarks, "RIGHT_HIP")
        right_knee = landmark_xy(landmarks, "RIGHT_KNEE")
        right_ankle = landmark_xy(landmarks, "RIGHT_ANKLE")
        left_hip = landmark_xy(landmarks, "LEFT_HIP")
        left_knee = landmark_xy(landmarks, "LEFT_KNEE")
        left_ankle = landmark_xy(landmarks, "LEFT_ANKLE")
        right_angle = calculate_angle(right_hip, right_knee, right_ankle)
        left_angle = calculate_angle(left_hip, left_knee, left_ankle)
        low, high = self.angle_thresholds
        right_error = not (low <= right_angle <= high)
        left_error = not (low <= left_angle <= high)
        return bool(right_error or left_error)

    def _check_back_posture(self, results: Any) -> bool:
        landmarks = results.pose_landmarks.landmark
        left_shoulder = landmark_xy(landmarks, "LEFT_SHOULDER")
        right_shoulder = landmark_xy(landmarks, "RIGHT_SHOULDER")
        left_hip = landmark_xy(landmarks, "LEFT_HIP")
        right_hip = landmark_xy(landmarks, "RIGHT_HIP")
        shoulder_mid = [
            (left_shoulder[0] + right_shoulder[0]) / 2,
            (left_shoulder[1] + right_shoulder[1]) / 2,
        ]
        hip_mid = [
            (left_hip[0] + right_hip[0]) / 2,
            (left_hip[1] + right_hip[1]) / 2,
        ]
        back_vector = [
            shoulder_mid[0] - hip_mid[0],
            shoulder_mid[1] - hip_mid[1],
        ]
        deviation = calculate_vector_angle(back_vector, [0, -1])
        return deviation > self.back_angle_threshold

    def _unknown(self, reason: str) -> dict[str, Any]:
        return {
            "status": "unknown",
            "reason": reason,
            "counter": self.counter,
            "stage": self.current_stage,
            "stage_confidence": 0.0,
            "knee_angle_error": False,
            "back_posture_error": False,
            "knee_over_toe_error": False,
            "knee_over_toe_enabled": False,
        }


class SitupPoseAnalysis:
    """Situp counter with a short feedback window to prevent flicker."""

    def __init__(
        self,
        up_threshold: float = 90,
        down_threshold: float = 120,
        back_angle_max_on_up: float = 80,
        leg_movement_threshold: float = 0.05,
        visibility_threshold: float = 0.6,
        feedback_hold_frames: int = 15,
        knee_history_size: int = 10,
    ) -> None:
        self.up_threshold = up_threshold
        self.down_threshold = down_threshold
        self.back_angle_max_on_up = back_angle_max_on_up
        self.leg_movement_threshold = leg_movement_threshold
        self.visibility_threshold = visibility_threshold
        self.feedback_hold_frames = max(0, int(feedback_hold_frames))
        self.knee_history_size = max(2, int(knee_history_size))
        self.reset()

    def reset(self) -> None:
        self.counter = 0
        self.stage = "down"
        self.back_angle_error = False
        self.leg_stability_error = False
        self.is_visible = False
        self.body_angle = 0.0
        self.previous_knee_positions: list[list[float]] = []
        self._feedback_frames_left = 0
        self._feedback_message = "Body not fully visible"

    def _check_leg_stability_error(
        self, current_knee_pos: Sequence[float] | None
    ) -> bool:
        if current_knee_pos is None:
            return False
        self.previous_knee_positions.append(list(current_knee_pos))
        if len(self.previous_knee_positions) > self.knee_history_size:
            self.previous_knee_positions.pop(0)
        if len(self.previous_knee_positions) < 3:
            return False
        max_movement = max(
            calculate_distance(
                self.previous_knee_positions[i - 1],
                self.previous_knee_positions[i],
            )
            for i in range(1, len(self.previous_knee_positions))
        )
        return max_movement > self.leg_movement_threshold

    def _set_feedback(self, back_error: bool, leg_error: bool) -> None:
        if back_error or leg_error:
            self._feedback_frames_left = self.feedback_hold_frames
            if back_error and leg_error:
                self._feedback_message = "Sit up higher & keep legs stable"
            elif back_error:
                self._feedback_message = "Sit up higher"
            else:
                self._feedback_message = "Keep legs stable"
        elif self._feedback_frames_left > 0:
            self._feedback_frames_left -= 1
        elif self.is_visible:
            self._feedback_message = "Good form"
        else:
            self._feedback_message = "Body not fully visible"

    def analyze_pose(self, results: Any) -> dict[str, Any]:
        self.is_visible = False
        self.body_angle = 0.0
        self.back_angle_error = False
        self.leg_stability_error = False

        if results is not None and results.pose_landmarks is not None:
            landmarks = results.pose_landmarks.landmark
            left_score = float(
                np.mean(
                    [
                        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].visibility,
                        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].visibility,
                        landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].visibility,
                    ]
                )
            )
            right_score = float(
                np.mean(
                    [
                        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].visibility,
                        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].visibility,
                        landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].visibility,
                    ]
                )
            )
            side = None
            if left_score > self.visibility_threshold and left_score >= right_score:
                side = "LEFT"
            elif right_score > self.visibility_threshold:
                side = "RIGHT"

            if side is not None:
                self.is_visible = True
                shoulder = landmark_xy(landmarks, f"{side}_SHOULDER")
                hip = landmark_xy(landmarks, f"{side}_HIP")
                knee = landmark_xy(landmarks, f"{side}_KNEE")
                self.body_angle = calculate_angle(shoulder, hip, knee)

                if self.body_angle < self.up_threshold and self.stage == "down":
                    self.stage = "up"
                    self.counter += 1
                elif self.body_angle > self.down_threshold and self.stage == "up":
                    self.stage = "down"

                self.back_angle_error = (
                    self.stage == "up"
                    and self.body_angle > self.back_angle_max_on_up
                )
                self.leg_stability_error = self._check_leg_stability_error(knee)
            else:
                self.previous_knee_positions.clear()

        self._set_feedback(self.back_angle_error, self.leg_stability_error)
        return {
            "status": "ok" if self.is_visible else "unknown",
            "counter": self.counter,
            "stage": self.stage,
            "back_angle_error": self.back_angle_error,
            "leg_stability_error": self.leg_stability_error,
            "is_visible": self.is_visible,
            "body_angle": round(self.body_angle, 1),
            "feedback": self.get_feedback_message(),
        }

    def get_feedback_message(self) -> str:
        return self._feedback_message


# ---------------------------------------------------------------------------
# Model loading and routing
# ---------------------------------------------------------------------------


def resolve_model_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_value = os.environ.get("AI_TRAINER_MODEL_DIR")
    if env_value:
        return Path(env_value).expanduser().resolve()
    here = Path(__file__).resolve().parent
    candidates = [here / "models", here / "local" / "model"]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def load_pickle(path: Path) -> Any:
    if not path.exists():
        print(f"warning: model artifact not found: {path}", file=sys.stderr)
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_action_model(path: Path) -> Any:
    if not path.exists():
        return None
    # Imported lazily so geometry/analysis tests do not need TensorFlow.
    import tensorflow as tf

    return tf.keras.models.load_model(str(path))


class ActionClassifier:
    """Sliding-window action classifier over MediaPipe landmark sequences."""

    def __init__(
        self,
        model: Any,
        labels: Sequence[str] = ACTION_LABELS,
        threshold: float = ACTION_THRESHOLD,
        sequence_length: int = ACTION_SEQUENCE_LENGTH,
        inference_interval: int = ACTION_INFERENCE_INTERVAL,
    ) -> None:
        self.model = model
        self.labels = tuple(labels)
        self.threshold = threshold
        self.sequence_length = sequence_length
        self.inference_interval = max(1, int(inference_interval))
        self.sequence: deque[np.ndarray] = deque(maxlen=sequence_length)
        self.frame_counter = 0

    def reset(self) -> None:
        self.sequence.clear()
        self.frame_counter = 0

    def update(self, results: Any) -> ActionPrediction | None:
        if self.model is None or results is None or results.pose_landmarks is None:
            return None
        self.sequence.append(extract_pose_sequence(results))
        self.frame_counter += 1
        if len(self.sequence) < self.sequence_length:
            return None
        if self.frame_counter % self.inference_interval != 0:
            return None
        batch = np.expand_dims(np.asarray(self.sequence), axis=0)
        probabilities = np.asarray(
            self.model.predict(batch, verbose=0)
        ).reshape(-1)
        index = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities))
        if confidence < self.threshold:
            return ActionPrediction("unknown", confidence, probabilities)
        label = self.labels[index] if index < len(self.labels) else "unknown"
        return ActionPrediction(label, confidence, probabilities)


@dataclass(frozen=True)
class ActionPrediction:
    label: str
    confidence: float
    probabilities: np.ndarray | None = None


class ExerciseDetector:
    """Route MediaPipe results to the analyzer for the current exercise."""

    def __init__(
        self,
        models: Mapping[str, Any],
        plank_status_names: Mapping[int, str] | None = None,
        squat_stage_names: Mapping[int, str] | None = None,
    ) -> None:
        self.models = dict(models)
        self.current_exercise: str | None = None
        self.bicep_left = BicepPoseAnalysis("left")
        self.bicep_right = BicepPoseAnalysis("right")
        self.plank = PlankPoseAnalysis(
            self.models.get("plank_model"),
            self.models.get("plank_scaler"),
            status_names=plank_status_names,
        )
        self.squat = SquatPoseAnalysis(
            self.models.get("squat_model"),
            stage_names=squat_stage_names,
        )
        self.lunge = LungePoseAnalysis(
            self.models.get("lunge_stage_model"),
            self.models.get("lunge_scaler"),
        )
        self.situp = SitupPoseAnalysis()

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> ExerciseDetector:
        models = {
            key: load_pickle(model_dir / filename)
            for key, filename in MODEL_FILES.items()
        }
        return cls(models)

    @property
    def display_name(self) -> str:
        if self.current_exercise is None:
            return "Unknown"
        return EXERCISE_DISPLAY.get(self.current_exercise, self.current_exercise)

    def set_exercise_type(self, exercise: str | None) -> bool:
        """Switch mode and reset the state of both exercises involved."""
        if exercise == self.current_exercise:
            return False
        if self.current_exercise is not None:
            self._reset_exercise(self.current_exercise)
        self.current_exercise = exercise
        if exercise is not None:
            self._reset_exercise(exercise)
        return True

    def _reset_exercise(self, exercise: str) -> None:
        resetter = {
            "bicep_curl": self._reset_bicep,
            "plank": self.plank.reset,
            "squat": self.squat.reset,
            "lunge": self.lunge.reset,
            "situp": self.situp.reset,
        }.get(exercise)
        if resetter is not None:
            resetter()

    def _reset_bicep(self) -> None:
        self.bicep_left.reset()
        self.bicep_right.reset()

    def analyze_exercise(
        self,
        results: Any,
        timestamp_s: float,
        foot_shoulder_thresholds: Sequence[float] = FOOT_SHOULDER_RATIO_THRESHOLDS,
        knee_foot_thresholds: Mapping[str, Sequence[float]] = KNEE_FOOT_RATIO_THRESHOLDS,
        visibility_threshold: float = VISIBILITY_THRESHOLD,
    ) -> dict[str, Any]:
        if self.current_exercise is None:
            return {"status": "unknown", "reason": "no exercise selected"}
        if results is None or results.pose_landmarks is None:
            return {
                "status": "unknown",
                "reason": "no pose",
                "exercise": self.current_exercise,
            }

        if self.current_exercise == "bicep_curl":
            self.bicep_left.analyze_pose(results)
            self.bicep_right.analyze_pose(results)
            return {
                "status": "ok",
                "exercise": self.current_exercise,
                "left": self.bicep_left,
                "right": self.bicep_right,
            }
        if self.current_exercise == "plank":
            result = self.plank.analyze_pose(results, timestamp_s)
        elif self.current_exercise == "squat":
            result = self.squat.analyze_pose(
                results,
                foot_shoulder_thresholds=foot_shoulder_thresholds,
                knee_foot_thresholds=knee_foot_thresholds,
                visibility_threshold=visibility_threshold,
            )
        elif self.current_exercise == "lunge":
            result = self.lunge.analyze_pose(results)
        elif self.current_exercise == "situp":
            result = self.situp.analyze_pose(results)
        else:
            return {"status": "unknown", "reason": "unknown exercise"}
        result["exercise"] = self.current_exercise
        return result

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.current_exercise,
            "bicep": {
                "left_reps": self.bicep_left.counter,
                "right_reps": self.bicep_right.counter,
            },
            "plank": {
                "total_correct_time_s": round(self.plank.total_correct_time, 3),
                "last_status": self.plank.current_status,
            },
            "squat": {"reps": self.squat.counter, "stage": self.squat.stage},
            "lunge": {"reps": self.lunge.counter, "stage": self.lunge.current_stage},
            "situp": {"reps": self.situp.counter, "stage": self.situp.stage},
        }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def draw_overlay(
    frame: np.ndarray,
    detector: ExerciseDetector,
    action_label: str,
    action_confidence: float,
    analysis: Mapping[str, Any] | None,
    processing_fps: float,
    pose_detected: bool,
) -> None:
    panel_height = 170
    cv2.rectangle(frame, (0, 0), (760, panel_height), (32, 32, 32), -1)
    cv2.putText(
        frame,
        f"MODE: {detector.display_name}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    action_text = action_label.upper() if pose_detected else "NO POSE"
    cv2.putText(
        frame,
        f"ACTION: {action_text} ({action_confidence:.2f})",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if not pose_detected:
        cv2.putText(
            frame,
            "UNKNOWN — waiting for a full-body pose",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    elif detector.current_exercise == "bicep_curl" and analysis:
        left = analysis.get("left")
        right = analysis.get("right")
        if left and right:
            cv2.putText(
                frame,
                f"LEFT REPS: {left.counter}",
                (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"RIGHT REPS: {right.counter}",
                (300, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            left_color = (0, 255, 0) if left.feedback == "GOOD" else (0, 0, 255)
            right_color = (0, 255, 0) if right.feedback == "GOOD" else (0, 0, 255)
            cv2.putText(
                frame,
                f"L: {left.stage} / {left.feedback}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                left_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"R: {right.stage} / {right.feedback}",
                (300, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                right_color,
                2,
                cv2.LINE_AA,
            )
    elif detector.current_exercise == "plank" and analysis:
        form = str(analysis.get("form", "unknown"))
        confidence = float(analysis.get("confidence", 0.0))
        total_time = float(analysis.get("total_correct_time", 0.0))
        elapsed = float(analysis.get("elapsed_time", 0.0))
        color = (0, 255, 0) if form == "correct" else (0, 0, 255)
        cv2.putText(
            frame,
            f"FORM: {form} ({confidence:.2f})",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"TOTAL: {total_time:.1f}s  STREAK: {elapsed:.1f}s",
            (360, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    elif detector.current_exercise == "squat" and analysis:
        cv2.putText(
            frame,
            f"COUNT: {analysis.get('counter', 0)}",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"STAGE: {analysis.get('stage', 'unknown')}",
            (220, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        foot = str(analysis.get("foot_placement", "unknown"))
        knee = str(analysis.get("knee_placement", "unknown"))
        foot_color = (0, 255, 0) if foot == "correct" else (0, 0, 255)
        knee_color = (0, 255, 0) if knee == "correct" else (0, 0, 255)
        cv2.putText(
            frame,
            f"FOOT: {foot}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            foot_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"KNEE: {knee}",
            (250, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            knee_color,
            2,
            cv2.LINE_AA,
        )
    elif detector.current_exercise == "lunge" and analysis:
        cv2.putText(
            frame,
            f"COUNT: {analysis.get('counter', 0)}",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"STAGE: {analysis.get('stage', 'unknown')} "
            f"({float(analysis.get('stage_confidence', 0.0)):.2f})",
            (220, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        knee_ok = not bool(analysis.get("knee_angle_error", False))
        back_ok = not bool(analysis.get("back_posture_error", False))
        cv2.putText(
            frame,
            f"KNEE: {'GOOD' if knee_ok else 'ERROR'}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if knee_ok else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"BACK: {'GOOD' if back_ok else 'ERROR'}",
            (220, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if back_ok else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "KNEE-OVER-TOE: DISABLED (experimental)",
            (390, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )
    elif detector.current_exercise == "situp" and analysis:
        cv2.putText(
            frame,
            f"COUNT: {analysis.get('counter', 0)}",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"STAGE: {str(analysis.get('stage', 'unknown')).upper()}",
            (220, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"ANGLE: {analysis.get('body_angle', 0.0)}",
            (430, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        feedback = str(analysis.get("feedback", ""))
        color = (0, 255, 0) if feedback == "Good form" else (0, 215, 255)
        cv2.putText(
            frame,
            f"FEEDBACK: {feedback}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            frame,
            "Waiting for an exercise prediction...",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        f"FPS: {processing_fps:.1f}",
        (frame.shape[1] - 110, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Video pipeline
# ---------------------------------------------------------------------------


def parse_source(value: str) -> str | int:
    if value.isdigit():
        return int(value)
    return value


def process_video(
    source: str | int,
    model_dir: Path,
    output: str | None = None,
    display: bool = True,
    rotate: int = 0,
    mirror: bool = False,
    forced_exercise: str | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Process a video file or camera index and return a run summary."""
    action_model_path = model_dir / ACTION_MODEL_FILE
    action_model = load_action_model(action_model_path)
    if action_model is None and forced_exercise is None:
        raise FileNotFoundError(
            f"action model not found: {action_model_path}. "
            "Use --model-dir or pass --exercise to force a mode."
        )

    detector = ExerciseDetector.from_model_dir(model_dir)
    classifier = ActionClassifier(action_model)

    if forced_exercise is not None:
        detector.set_exercise_type(forced_exercise)

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"could not open video source: {source!r}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if source_fps <= 1e-6:
        source_fps = 30.0
    is_camera = isinstance(source, int)
    writer: cv2.VideoWriter | None = None
    output_path = Path(output).expanduser().resolve() if output else None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    last_action_label = "unknown"
    last_confidence = 0.0
    pending_exercise: str | None = None
    pending_votes = 0
    processing_fps = 0.0
    previous_frame_time = time.monotonic()
    frame_index = 0
    start_time = time.monotonic()

    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = transform_frame(frame, rotate=rotate, mirror=mirror)
            timestamp_s = (
                time.monotonic() - start_time
                if is_camera
                else frame_index / source_fps
            )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True
            pose_detected = results.pose_landmarks is not None

            if pose_detected:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(244, 117, 66), thickness=2, circle_radius=2
                    ),
                    mp_drawing.DrawingSpec(
                        color=(245, 66, 230), thickness=2, circle_radius=1
                    ),
                )
                prediction = classifier.update(results)
                if prediction is not None:
                    last_confidence = prediction.confidence
                    if prediction.label == "unknown":
                        last_action_label = "unknown"
                    else:
                        last_action_label = prediction.label
                        exercise = ACTION_TO_EXERCISE.get(prediction.label)
                        if (
                            forced_exercise is None
                            and exercise is not None
                            and exercise != detector.current_exercise
                        ):
                            if exercise == pending_exercise:
                                pending_votes += 1
                            else:
                                pending_exercise = exercise
                                pending_votes = 1
                            if pending_votes >= MODE_SWITCH_CONFIDENCE:
                                detector.set_exercise_type(exercise)
                                pending_votes = 0
                                pending_exercise = None
                        elif exercise == detector.current_exercise:
                            pending_votes = 0
                            pending_exercise = None
                analysis = detector.analyze_exercise(results, timestamp_s)
            else:
                last_action_label = "unknown"
                last_confidence = 0.0
                pending_votes = 0
                pending_exercise = None
                analysis = {"status": "unknown", "reason": "no pose"}

            now = time.monotonic()
            delta = now - previous_frame_time
            previous_frame_time = now
            if delta > 1e-6:
                instantaneous = 1.0 / delta
                processing_fps = (
                    instantaneous
                    if processing_fps <= 0
                    else 0.9 * processing_fps + 0.1 * instantaneous
                )

            if display or writer is not None:
                draw_overlay(
                    frame,
                    detector,
                    last_action_label,
                    last_confidence,
                    analysis,
                    processing_fps,
                    pose_detected,
                )

            if output_path is not None:
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        source_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            f"could not open video writer for {output_path}"
                        )
                writer.write(frame)

            if display:
                cv2.imshow("AI Exercise Coach", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1
            if max_frames is not None and frame_index >= max_frames:
                break
    finally:
        pose.close()
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    summary = detector.summary()
    summary.update(
        {
            "source": str(source),
            "frames": frame_index,
            "source_fps": round(source_fps, 3),
            "output": str(output_path) if output_path is not None else None,
            "forced_exercise": forced_exercise,
        }
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai_trainer",
        description=(
            "AI Personal Trainer: MediaPipe pose + Keras action model. "
            "Plank and squat label mappings are experimental; see README."
        ),
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Video file path or camera index (use 0 for the default webcam).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory containing best_model_2307.keras and the detail models.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the annotated video to this path (e.g. outputs/demo.mp4).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open a GUI window (useful on servers and CI).",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Rotate the source clockwise before inference (default: 0).",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror the final view horizontally (default: off).",
    )
    parser.add_argument(
        "--exercise",
        choices=EXERCISE_CHOICES,
        default="auto",
        help="Force one exercise instead of using the action model.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    model_dir = resolve_model_dir(args.model_dir)
    forced_exercise = None if args.exercise == "auto" else args.exercise
    try:
        summary = process_video(
            source=parse_source(args.source),
            model_dir=model_dir,
            output=args.output,
            display=not args.no_display,
            rotate=args.rotate,
            mirror=args.mirror,
            forced_exercise=forced_exercise,
            max_frames=args.max_frames,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
