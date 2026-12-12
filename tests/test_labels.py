"""Tests for labels.json validation and status reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_trainer.labels import (
    ACTION_LABELS,
    experimental_warnings,
    load_label_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = REPO_ROOT / "labels.json"


def test_labels_file_is_valid_and_complete() -> None:
    config = load_label_config(LABELS_PATH)
    assert config.action_labels == ACTION_LABELS
    assert len(set(config.action_labels)) == 5
    assert config.statuses["action_classes"] == "confirmed_empirically"
    assert config.statuses["plank_status"] == "unverified"
    assert config.statuses["squat_stage"] == "unverified"
    assert config.statuses["lunge_stage"] == "confirmed_model_metadata"
    assert config.statuses["lunge_knee_over_toe"] == "disabled"


def test_experimental_warnings_are_explicit() -> None:
    config = load_label_config(LABELS_PATH)
    messages = experimental_warnings(config)
    assert any("plank" in message for message in messages)
    assert any("squat" in message for message in messages)
    assert any("knee-over-toe" in message for message in messages)


def test_missing_labels_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_label_config(REPO_ROOT / "does-not-exist.json")


def test_non_contiguous_action_classes_are_rejected(tmp_path: Path) -> None:
    raw = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    raw["action_classes"]["classes"] = {"0": "curl", "2": "squat"}
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous"):
        load_label_config(path)
