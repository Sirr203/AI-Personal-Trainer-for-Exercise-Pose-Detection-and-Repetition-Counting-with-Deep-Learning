"""Model-contract tests: shapes, feature counts, class sets.

These tests skip automatically when the weights are not present, so CI never
downloads them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_trainer.classifier import load_action_model
from ai_trainer.detector import load_pickle
from ai_trainer.labels import (
    ACTION_LABELS,
    MODEL_FILES,
    load_label_config,
)
from ai_trainer.landmarks import (
    LUNGE_IMPORTANT_LMS,
    PLANK_IMPORTANT_LMS,
    SQUAT_IMPORTANT_LMS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
LABELS_PATH = REPO_ROOT / "labels.json"

pytestmark = pytest.mark.model


def _missing(names: list[str]) -> list[str]:
    return [name for name in names if not (MODELS_DIR / name).is_file()]


def _skip_if_missing(names: list[str]) -> None:
    missing = _missing(names)
    if missing:
        pytest.skip(f"model weights not present: {', '.join(missing)}")


def test_landmark_feature_counts_match_contracts() -> None:
    assert len(PLANK_IMPORTANT_LMS) * 4 == 68
    assert len(SQUAT_IMPORTANT_LMS) * 4 == 36
    assert len(LUNGE_IMPORTANT_LMS) * 4 == 52
    assert 33 * 4 == 132


def test_labels_json_contract() -> None:
    config = load_label_config(LABELS_PATH)
    assert config.action_labels == ACTION_LABELS
    assert set(config.plank_status) == {0, 1, 2}
    assert set(config.squat_stage) == {0, 1}
    assert set(config.lunge_stage) == {"D", "I", "M"}
    assert config.knee_over_toe_enabled is False
    assert config.statuses["lunge_knee_over_toe"] == "disabled"


def test_action_model_contract() -> None:
    _skip_if_missing(["best_model_2307.keras"])
    model = load_action_model(MODELS_DIR / "best_model_2307.keras")
    assert model is not None
    assert tuple(model.input_shape) == (None, 30, 132)
    assert tuple(model.output_shape) == (None, 5)
    config = load_label_config(LABELS_PATH)
    assert len(config.action_labels) == model.output_shape[-1]


def test_detail_models_contract() -> None:
    required = [MODEL_FILES[key] for key in MODEL_FILES]
    _skip_if_missing(required)
    plank_model = load_pickle(MODELS_DIR / MODEL_FILES["plank_model"])
    plank_scaler = load_pickle(MODELS_DIR / MODEL_FILES["plank_scaler"])
    squat_model = load_pickle(MODELS_DIR / MODEL_FILES["squat_model"])
    lunge_model = load_pickle(MODELS_DIR / MODEL_FILES["lunge_stage_model"])
    lunge_scaler = load_pickle(MODELS_DIR / MODEL_FILES["lunge_scaler"])
    lunge_error = load_pickle(MODELS_DIR / "lunge_err_LR_model.pkl")

    assert [int(value) for value in plank_model.classes_] == [0, 1, 2]
    assert plank_model.n_features_in_ == 68
    assert plank_scaler.n_features_in_ == 68

    assert [int(value) for value in squat_model.classes_] == [0, 1]
    assert squat_model.n_features_in_ == 36

    assert set(lunge_model.classes_) == {"D", "I", "M"}
    assert lunge_model.n_features_in_ == 52
    assert lunge_scaler.n_features_in_ == 52

    # Kept for the probe script only; the pipeline does not use this model yet.
    assert [int(value) for value in lunge_error.classes_] == [0, 1]
    assert lunge_error.n_features_in_ == 52
