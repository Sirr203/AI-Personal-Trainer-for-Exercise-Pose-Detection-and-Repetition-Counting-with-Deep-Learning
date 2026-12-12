"""Synthetic-sequence tests for every exercise state machine."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from ai_trainer.analyzers import (
    BicepPoseAnalysis,
    LungePoseAnalysis,
    PlankPoseAnalysis,
    SitupPoseAnalysis,
    SquatPoseAnalysis,
)

# MediaPipe pose landmark indices used below.
LEFT_SHOULDER = 11
LEFT_ELBOW = 13
LEFT_WRIST = 15
LEFT_HIP = 23
LEFT_KNEE = 25


class IdentityScaler:
    def transform(self, features):
        return np.asarray(features)


def fake_results() -> SimpleNamespace:
    landmarks = [
        SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.99) for _ in range(33)
    ]
    return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=landmarks))


def set_landmark(results: SimpleNamespace, index: int, x: float, y: float) -> None:
    landmark = results.pose_landmarks.landmark[index]
    landmark.x = x
    landmark.y = y


def set_bicep_arm(results: SimpleNamespace, wrist: tuple[float, float]) -> None:
    set_landmark(results, LEFT_SHOULDER, 0.5, 0.3)
    set_landmark(results, LEFT_ELBOW, 0.5, 0.5)
    set_landmark(results, LEFT_WRIST, *wrist)


def set_situp_angle(results: SimpleNamespace, degrees: float) -> None:
    hip = (0.5, 0.5)
    knee = (0.7, 0.5)
    radians = math.radians(degrees)
    shoulder = (
        hip[0] + 0.2 * math.cos(radians),
        hip[1] - 0.2 * math.sin(radians),
    )
    set_landmark(results, LEFT_HIP, *hip)
    set_landmark(results, LEFT_KNEE, *knee)
    set_landmark(results, LEFT_SHOULDER, *shoulder)


class NumericSequenceModel:
    """Return a queued numeric class index as a one-hot prediction."""

    def __init__(self, labels: list[int]) -> None:
        self.classes_ = np.array([0, 1])
        self.labels = list(labels)
        self.index = 0

    def _current(self) -> int:
        return self.labels[min(self.index, len(self.labels) - 1)]

    def predict_proba(self, features):
        label = self._current()
        self.index += 1
        probabilities = np.zeros((1, 2), dtype=float)
        probabilities[0, label] = 1.0
        return probabilities


class OpaqueClassModel:
    classes_ = np.array(["down", "up"])

    def predict_proba(self, features):  # pragma: no cover - must not be called
        raise AssertionError("the analyzer must not predict without a mapping")


def test_bicep_counts_a_full_curl_cycle() -> None:
    bicep = BicepPoseAnalysis("left")
    results = fake_results()

    set_bicep_arm(results, (0.5, 0.7))  # straight arm, ~180 degrees
    bicep.analyze_pose(results)
    assert bicep.stage == "down"
    assert bicep.counter == 0

    set_bicep_arm(results, (0.35, 0.42))  # curled, ~62 degrees
    bicep.analyze_pose(results)
    assert bicep.stage == "up"
    assert bicep.counter == 0

    set_bicep_arm(results, (0.5, 0.7))
    bicep.analyze_pose(results)
    assert bicep.stage == "down"
    assert bicep.counter == 1

    set_bicep_arm(results, (0.35, 0.42))
    bicep.analyze_pose(results)
    set_bicep_arm(results, (0.5, 0.7))
    bicep.analyze_pose(results)
    assert bicep.counter == 2


def test_bicep_hides_invisible_arm() -> None:
    bicep = BicepPoseAnalysis("left")
    results = fake_results()
    set_bicep_arm(results, (0.5, 0.7))
    results.pose_landmarks.landmark[LEFT_WRIST].visibility = 0.1
    bicep.analyze_pose(results)
    assert bicep.feedback == "NOT VISIBLE"
    assert bicep.counter == 0


def test_squat_counts_down_up_down_up() -> None:
    model = NumericSequenceModel([0, 0, 1, 0, 1])
    squat = SquatPoseAnalysis(model)
    results = fake_results()
    for _ in range(5):
        analysis = squat.analyze_pose(results)
    assert analysis["status"] == "ok"
    assert analysis["counter"] == 2
    assert analysis["stage"] == "up"


def test_squat_refuses_to_guess_opaque_classes() -> None:
    squat = SquatPoseAnalysis(OpaqueClassModel())
    analysis = squat.analyze_pose(fake_results())
    assert analysis["status"] == "unknown"
    assert analysis["reason"] == "stage mapping unavailable"


def test_squat_accepts_an_explicit_reversed_mapping() -> None:
    model = NumericSequenceModel([1, 0])
    squat = SquatPoseAnalysis(model, stage_names={0: "up", 1: "down"})
    results = fake_results()

    first = squat.analyze_pose(results)
    assert first["stage"] == "down"
    second = squat.analyze_pose(results)
    assert second["stage"] == "up"
    assert second["counter"] == 1


class LungeStageModel:
    classes_ = np.array(["D", "I", "M"])

    def __init__(self, labels: list[str], confidence: float = 1.0) -> None:
        self.labels = list(labels)
        self.index = 0
        self.confidence = confidence

    def _current(self) -> str:
        return self.labels[min(self.index, len(self.labels) - 1)]

    def predict(self, features):
        return np.array([self._current()])

    def predict_proba(self, features):
        label = self._current()
        index = list(self.classes_).index(label)
        probabilities = np.full((1, 3), (1.0 - self.confidence) / 2.0)
        probabilities[0, index] = self.confidence
        self.index += 1
        return probabilities


def test_lunge_counts_init_mid_down_cycles() -> None:
    model = LungeStageModel(["I", "M", "D", "M", "D"])
    lunge = LungePoseAnalysis(model, IdentityScaler())
    results = fake_results()

    for _ in range(5):
        analysis = lunge.analyze_pose(results)

    assert analysis["status"] == "ok"
    assert analysis["counter"] == 2
    assert analysis["stage"] == "down"
    assert analysis["knee_over_toe_enabled"] is False
    assert analysis["knee_over_toe_error"] is False


def test_lunge_requires_confidence_before_switching_stage() -> None:
    model = LungeStageModel(["D"], confidence=0.5)
    lunge = LungePoseAnalysis(model, IdentityScaler())
    analysis = lunge.analyze_pose(fake_results())
    assert analysis["counter"] == 0
    assert analysis["stage"] == ""
    assert analysis["stage_confidence"] == pytest.approx(0.5)


def test_situp_counts_angle_cycles() -> None:
    situp = SitupPoseAnalysis()
    results = fake_results()

    set_situp_angle(results, 170)
    assert situp.analyze_pose(results)["stage"] == "down"

    set_situp_angle(results, 60)
    analysis = situp.analyze_pose(results)
    assert analysis["stage"] == "up"
    assert analysis["counter"] == 1
    assert analysis["back_angle_error"] is False

    set_situp_angle(results, 170)
    assert situp.analyze_pose(results)["stage"] == "down"

    set_situp_angle(results, 60)
    analysis = situp.analyze_pose(results)
    assert analysis["counter"] == 2


def test_situp_returns_unknown_without_a_pose() -> None:
    situp = SitupPoseAnalysis()
    analysis = situp.analyze_pose(None)
    assert analysis["status"] == "unknown"
    assert analysis["feedback"] == "Body not fully visible"


class ControllablePlankModel:
    classes_ = np.array([0, 1, 2])

    def __init__(self) -> None:
        self.label = 0

    def predict(self, features):
        return np.array([self.label])

    def predict_proba(self, features):
        probabilities = np.zeros((1, 3), dtype=float)
        probabilities[0, self.label] = 1.0
        return probabilities


def test_plank_streak_resets_but_total_is_kept() -> None:
    model = ControllablePlankModel()
    plank = PlankPoseAnalysis(model, IdentityScaler())
    results = fake_results()

    for frame in range(31):  # 30 intervals at 30 FPS = 1.0 s
        plank.analyze_pose(results, frame / 30)
    assert plank.total_correct_time == pytest.approx(1.0)

    model.label = 1  # high_back
    analysis = plank.analyze_pose(results, 31 / 30)
    assert analysis["form"] == "high_back"
    assert analysis["timer_running"] is False
    assert plank.elapsed_time == 0.0
    assert plank.total_correct_time == pytest.approx(1.0)

    model.label = 0
    for frame in range(32, 42):  # 10 frames -> 9 intervals -> 0.3 s
        plank.analyze_pose(results, frame / 30)
    assert plank.total_correct_time == pytest.approx(1.3)
    assert plank.elapsed_time == pytest.approx(0.3)


def test_plank_ignores_large_timestamp_gaps() -> None:
    plank = PlankPoseAnalysis(ControllablePlankModel(), IdentityScaler())
    results = fake_results()
    plank.analyze_pose(results, 0.0)
    plank.analyze_pose(results, 5.0)  # pause: gap must not count as exercise
    assert plank.total_correct_time == 0.0
    plank.analyze_pose(results, 5.033)
    assert plank.total_correct_time == pytest.approx(0.033)


def test_plank_reports_unknown_without_models() -> None:
    plank = PlankPoseAnalysis(None, None)
    analysis = plank.analyze_pose(fake_results(), 0.0)
    assert analysis["status"] == "unknown"
    assert analysis["form"] == "unknown"
