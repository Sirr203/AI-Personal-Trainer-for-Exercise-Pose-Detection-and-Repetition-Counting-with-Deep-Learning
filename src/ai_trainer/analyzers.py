"""Per-exercise analyzers (state machines + MediaPipe helpers)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .geometry import calculate_angle, calculate_distance, calculate_vector_angle
from .labels import (
    FOOT_SHOULDER_RATIO_THRESHOLDS,
    KNEE_FOOT_RATIO_THRESHOLDS,
    LUNGE_STAGE,
    PLANK_STATUS,
    SQUAT_STAGE,
    VISIBILITY_THRESHOLD,
)
from .landmarks import (
    LUNGE_IMPORTANT_LMS,
    PLANK_IMPORTANT_LMS,
    SQUAT_IMPORTANT_LMS,
    extract_landmark_row,
    landmark_xy,
    mp_pose,
    scale_features,
)


def _predict_proba(model: Any, features: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(features)
    return np.asarray(probabilities, dtype=float).reshape(-1)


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

    def __init__(
        self,
        model: Any,
        scaler: Any,
        status_names: Mapping[int, str] | None = None,
    ) -> None:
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

    def __init__(
        self,
        model: Any,
        stage_names: Mapping[int, str] | None = None,
        prob_threshold_down: float = 0.5,
        prob_threshold_up: float = 0.5,
    ) -> None:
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
        if any(
            landmarks[lm.value].visibility < visibility_threshold for lm in required
        ):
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
            results,
            foot_shoulder_thresholds,
            knee_foot_thresholds,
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
        stage_names: Mapping[str, str] | None = None,
    ) -> None:
        self.stage_model = stage_model
        self.scaler = scaler
        self.angle_thresholds = tuple(angle_thresholds)
        self.back_angle_threshold = back_angle_threshold
        self.prob_threshold = prob_threshold
        self.stage_names = dict(stage_names or LUNGE_STAGE)
        # The error model is intentionally not wired into this release.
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

        mapped_stage = self.stage_names.get(str(predicted), "")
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
        self,
        current_knee_pos: Sequence[float] | None,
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
