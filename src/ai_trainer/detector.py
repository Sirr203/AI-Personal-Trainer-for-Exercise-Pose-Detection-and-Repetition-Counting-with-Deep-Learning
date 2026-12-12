"""Model loading, mode routing, and per-exercise state reset."""

from __future__ import annotations

import os
import pickle
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .analyzers import (
    BicepPoseAnalysis,
    LungePoseAnalysis,
    PlankPoseAnalysis,
    SitupPoseAnalysis,
    SquatPoseAnalysis,
)
from .labels import (
    EXERCISE_DISPLAY,
    FOOT_SHOULDER_RATIO_THRESHOLDS,
    KNEE_FOOT_RATIO_THRESHOLDS,
    MODEL_FILES,
    VISIBILITY_THRESHOLD,
    LabelConfig,
    load_label_config,
)


def load_pickle(path: Path) -> Any:
    if not path.exists():
        print(f"warning: model artifact not found: {path}", file=sys.stderr)
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def resolve_model_dir(explicit: str | None = None) -> Path:
    """Resolve the model directory without relying on the process cwd alone."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_value = os.environ.get("AI_TRAINER_MODEL_DIR")
    if env_value:
        return Path(env_value).expanduser().resolve()

    cwd_models = Path.cwd() / "models"
    if cwd_models.is_dir():
        return cwd_models

    # src/ai_trainer/detector.py -> repository root
    repo_root = Path(__file__).resolve().parents[2]
    repo_models = repo_root / "models"
    return repo_models if repo_models.is_dir() else repo_models


class ExerciseDetector:
    """Route MediaPipe results to the analyzer for the current exercise."""

    def __init__(
        self,
        models: Mapping[str, Any],
        label_config: LabelConfig | None = None,
    ) -> None:
        self.models = dict(models)
        self.label_config = label_config or load_label_config()
        self.current_exercise: str | None = None
        self.bicep_left = BicepPoseAnalysis("left")
        self.bicep_right = BicepPoseAnalysis("right")
        self.plank = PlankPoseAnalysis(
            self.models.get("plank_model"),
            self.models.get("plank_scaler"),
            status_names=self.label_config.plank_status,
        )
        self.squat = SquatPoseAnalysis(
            self.models.get("squat_model"),
            stage_names=self.label_config.squat_stage,
        )
        self.lunge = LungePoseAnalysis(
            self.models.get("lunge_stage_model"),
            self.models.get("lunge_scaler"),
            stage_names=self.label_config.lunge_stage,
        )
        self.situp = SitupPoseAnalysis()

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        label_config: LabelConfig | None = None,
    ) -> ExerciseDetector:
        models = {
            key: load_pickle(model_dir / filename)
            for key, filename in MODEL_FILES.items()
        }
        return cls(models, label_config=label_config)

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
