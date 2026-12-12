"""CLI contract tests that do not need model weights."""

from __future__ import annotations

from ai_trainer.cli import build_parser
from ai_trainer.pipeline import parse_source


def test_source_parser_supports_camera_and_paths() -> None:
    assert parse_source("0") == 0
    assert parse_source("1") == 1
    assert parse_source("clip.mp4") == "clip.mp4"
    assert parse_source("assets/demo.mp4") == "assets/demo.mp4"


def test_cli_defaults() -> None:
    args = build_parser().parse_args(["--source", "clip.mp4"])
    assert args.source == "clip.mp4"
    assert args.model_dir is None
    assert args.output is None
    assert args.no_display is False
    assert args.rotate == 0
    assert args.mirror is False
    assert args.exercise == "auto"
    assert args.labels is None


def test_cli_accepts_required_flags() -> None:
    args = build_parser().parse_args(
        [
            "--source",
            "0",
            "--model-dir",
            "models",
            "--output",
            "outputs/demo.mp4",
            "--no-display",
            "--rotate",
            "180",
            "--mirror",
            "--exercise",
            "plank",
        ]
    )
    assert args.source == "0"
    assert args.rotate == 180
    assert args.mirror is True
    assert args.no_display is True
    assert args.exercise == "plank"
