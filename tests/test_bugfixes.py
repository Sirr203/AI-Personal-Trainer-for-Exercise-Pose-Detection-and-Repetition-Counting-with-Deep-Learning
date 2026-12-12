"""Regression tests for the P0 bug fixes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ai_trainer.analyzers import (
    PlankPoseAnalysis,
    SitupPoseAnalysis,
    SquatPoseAnalysis,
)
from ai_trainer.detector import ExerciseDetector
from ai_trainer.geometry import calculate_vector_angle, transform_frame


class IdentityScaler:
    def transform(self, features):
        return np.asarray(features)


class PlankModel:
    classes_ = np.array([0, 1, 2])

    def predict(self, features):
        return np.array([0])

    def predict_proba(self, features):
        return np.array([[0.9, 0.05, 0.05]])


class SquatModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, features):
        return np.array([[0.2, 0.8]])


def fake_results(visibility: float = 0.99):
    landmarks = [
        SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.0) for _ in range(33)
    ]
    for index in (11, 12, 13, 23, 24, 25, 27, 28, 31, 32):
        landmarks[index].visibility = visibility
    return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=landmarks))


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_plank_timer_uses_frame_timestamps(fps: int) -> None:
    plank = PlankPoseAnalysis(PlankModel(), IdentityScaler())
    results = fake_results()
    for frame_index in range(30):
        plank.analyze_pose(results, frame_index / fps)
    expected = 29 / fps
    assert plank.total_correct_time == pytest.approx(expected)
    assert plank.total_correct_time != pytest.approx(29 * 0.033)


def test_zero_length_vector_returns_zero_angle() -> None:
    assert calculate_vector_angle([0, 0], [1, 0]) == 0.0
    assert calculate_vector_angle([0, 0], [0, 0]) == 0.0


def test_mode_change_resets_exercise_state() -> None:
    detector = ExerciseDetector({})
    assert detector.set_exercise_type("bicep_curl") is True
    detector.bicep_left.counter = 7
    detector.bicep_right.counter = 7

    assert detector.set_exercise_type("squat") is True
    assert detector.bicep_left.counter == 0
    assert detector.bicep_right.counter == 0

    detector.squat.counter = 3
    assert detector.set_exercise_type("bicep_curl") is True
    assert detector.squat.counter == 0
    assert detector.set_exercise_type("bicep_curl") is False


def test_no_pose_returns_unknown() -> None:
    detector = ExerciseDetector({})
    detector.set_exercise_type("bicep_curl")
    analysis = detector.analyze_exercise(None, 0.0)
    assert analysis["status"] == "unknown"
    assert analysis["reason"] == "no pose"


def test_squat_zero_width_guard() -> None:
    squat = SquatPoseAnalysis(SquatModel())
    results = fake_results()
    landmarks = results.pose_landmarks.landmark
    # Collapse both shoulders and both feet onto the same x coordinate.
    for index in (11, 12, 31, 32):
        landmarks[index].x = 0.5
    analysis = squat.analyze_pose(results)
    assert analysis["foot_placement"] == "unknown"
    assert analysis["knee_placement"] == "unknown"


def test_situp_feedback_is_held_for_a_window() -> None:
    situp = SitupPoseAnalysis(back_angle_max_on_up=80, feedback_hold_frames=15)
    results = fake_results()
    landmarks = results.pose_landmarks.landmark

    # 85 degrees at the hip: "up" stage with a back-angle error.
    landmarks[11].x, landmarks[11].y = 0.7, 0.517
    landmarks[23].x, landmarks[23].y = 0.5, 0.5
    landmarks[25].x, landmarks[25].y = 0.5, 0.7
    first = situp.analyze_pose(results)
    assert first["back_angle_error"] is True
    assert first["feedback"] == "Sit up higher"

    # 30 degrees at the hip: good form, but the message must persist briefly.
    landmarks[11].x, landmarks[11].y = 0.6, 0.673
    messages = [situp.analyze_pose(results)["feedback"] for _ in range(20)]
    assert messages[14] == "Sit up higher"
    assert messages[15] == "Good form"
    assert messages[-1] == "Good form"


def test_rotate_and_mirror_order() -> None:
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    assert transform_frame(frame, rotate=90).shape == (20, 10, 3)
    assert transform_frame(frame, rotate=180).shape == (10, 20, 3)
    mirrored = frame.copy()
    mirrored[:, 0] = 255
    assert transform_frame(mirrored, mirror=True)[0, -1, 0] == 255
