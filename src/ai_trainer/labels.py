"""Label configuration loaded from ``labels.json`` (with safe defaults).

The JSON file is deliberately explicit about which mappings are confirmed and
which are still experimental. The code never silently assumes a new mapping:
unverified mappings keep their legacy values only so the prototype can run,
and the CLI prints a warning for each one.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Confirmed empirically from the project demo overlays in ``test3 LSTM.mp4``:
# curl=0, lunge=1, plank=2, situp=3, squat=4.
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

# Legacy assumptions; marked unverified in labels.json on purpose.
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
MODE_SWITCH_VOTES = 3


@dataclass(frozen=True)
class LabelConfig:
    """Validated label mappings plus their provenance statuses."""

    action_labels: tuple[str, ...]
    plank_status: dict[int, str]
    squat_stage: dict[int, str]
    lunge_stage: dict[str, str]
    knee_over_toe_enabled: bool
    statuses: Mapping[str, str]
    source: str


def _default_config(source: str = "built-in defaults") -> LabelConfig:
    return LabelConfig(
        action_labels=ACTION_LABELS,
        plank_status=dict(PLANK_STATUS),
        squat_stage=dict(SQUAT_STAGE),
        lunge_stage=dict(LUNGE_STAGE),
        knee_over_toe_enabled=False,
        statuses={
            "action_classes": "confirmed_empirically",
            "plank_status": "unverified",
            "squat_stage": "unverified",
            "lunge_stage": "confirmed_model_metadata",
            "lunge_knee_over_toe": "disabled",
        },
        source=source,
    )


def resolve_labels_path(explicit: str | None = None) -> Path | None:
    """Find ``labels.json`` without depending on the process cwd alone."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_value = os.environ.get("AI_TRAINER_LABELS")
    if env_value:
        return Path(env_value).expanduser().resolve()
    cwd_labels = Path.cwd() / "labels.json"
    if cwd_labels.is_file():
        return cwd_labels
    repo_root = Path(__file__).resolve().parents[2]
    repo_labels = repo_root / "labels.json"
    return repo_labels if repo_labels.is_file() else None


def _parse_index_mapping(
    section: Mapping[str, Any],
    name: str,
) -> dict[int, str]:
    classes = section.get("classes")
    if not isinstance(classes, Mapping) or not classes:
        raise ValueError(f"labels.json: {name}.classes must be a non-empty object")
    parsed: dict[int, str] = {}
    for raw_key, value in classes.items():
        try:
            key = int(raw_key)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"labels.json: {name}.classes keys must be integers"
            ) from error
        parsed[key] = str(value)
    return dict(sorted(parsed.items()))


def _parse_string_mapping(
    section: Mapping[str, Any],
    name: str,
) -> dict[str, str]:
    classes = section.get("classes")
    if not isinstance(classes, Mapping) or not classes:
        raise ValueError(f"labels.json: {name}.classes must be a non-empty object")
    return {str(key): str(value) for key, value in classes.items()}


def load_label_config(path: str | Path | None = None) -> LabelConfig:
    """Load and validate ``labels.json``; fall back to documented defaults."""
    resolved = (
        resolve_labels_path()
        if path is None
        else Path(path).expanduser().resolve()
    )
    if resolved is None:
        return _default_config()
    if not resolved.is_file():
        raise FileNotFoundError(f"labels file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    action_section = raw.get("action_classes", {})
    action_mapping = _parse_index_mapping(action_section, "action_classes")
    expected_indices = list(range(len(action_mapping)))
    if sorted(action_mapping) != expected_indices:
        raise ValueError(
            "labels.json: action_classes keys must be contiguous from 0"
        )
    action_labels = tuple(action_mapping[index] for index in expected_indices)

    detail = raw.get("detail", {})
    plank_status = _parse_index_mapping(detail.get("plank_status", {}), "plank_status")
    squat_stage = _parse_index_mapping(detail.get("squat_stage", {}), "squat_stage")
    lunge_stage = _parse_string_mapping(detail.get("lunge_stage", {}), "lunge_stage")

    knee_section = detail.get("lunge_knee_over_toe", {})
    knee_status = str(knee_section.get("status", "disabled"))
    knee_enabled = bool(knee_section.get("enabled", False)) and knee_status != "disabled"

    statuses = {
        "action_classes": str(action_section.get("status", "unknown")),
        "plank_status": str(detail.get("plank_status", {}).get("status", "unknown")),
        "squat_stage": str(detail.get("squat_stage", {}).get("status", "unknown")),
        "lunge_stage": str(detail.get("lunge_stage", {}).get("status", "unknown")),
        "lunge_knee_over_toe": knee_status,
    }
    return LabelConfig(
        action_labels=action_labels,
        plank_status=plank_status,
        squat_stage=squat_stage,
        lunge_stage=lunge_stage,
        knee_over_toe_enabled=knee_enabled,
        statuses=statuses,
        source=str(resolved),
    )


def experimental_warnings(config: LabelConfig) -> list[str]:
    """Human-readable warnings for mappings that are not fully confirmed."""
    messages: list[str] = []
    if config.statuses.get("plank_status") != "confirmed":
        messages.append(
            "plank form mapping is unverified; treat plank feedback as experimental"
        )
    if config.statuses.get("squat_stage") != "confirmed":
        messages.append(
            "squat stage mapping is unverified; verify it with scripts/probe_labels.py"
        )
    if not config.knee_over_toe_enabled:
        messages.append("lunge knee-over-toe check is disabled (experimental)")
    return messages


def warn_experimental(config: LabelConfig) -> None:
    for message in experimental_warnings(config):
        print(f"warning: {message}", file=sys.stderr)


__all__ = [
    "ACTION_LABELS",
    "ACTION_MODEL_FILE",
    "ACTION_SEQUENCE_LENGTH",
    "ACTION_THRESHOLD",
    "ACTION_TO_EXERCISE",
    "EXERCISE_CHOICES",
    "EXERCISE_DISPLAY",
    "FOOT_SHOULDER_RATIO_THRESHOLDS",
    "KNEE_FOOT_RATIO_THRESHOLDS",
    "LUNGE_STAGE",
    "LabelConfig",
    "MODEL_FILES",
    "MODE_SWITCH_VOTES",
    "PLANK_STATUS",
    "SQUAT_STAGE",
    "VISIBILITY_THRESHOLD",
    "experimental_warnings",
    "load_label_config",
    "resolve_labels_path",
    "warn_experimental",
]
