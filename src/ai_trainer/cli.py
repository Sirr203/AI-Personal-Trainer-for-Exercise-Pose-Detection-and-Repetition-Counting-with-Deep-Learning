"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import __version__
from .detector import resolve_model_dir
from .labels import EXERCISE_CHOICES, load_label_config, warn_experimental
from .pipeline import parse_source, process_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-trainer",
        description=(
            "AI Personal Trainer: MediaPipe pose + Keras action model. "
            "Plank and squat label mappings are experimental; see README."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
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
        "--labels",
        default=None,
        help="Path to labels.json (default: repository root or current directory).",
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
        label_config = load_label_config(args.labels)
        warn_experimental(label_config)
        summary = process_video(
            source=parse_source(args.source),
            model_dir=model_dir,
            output=args.output,
            display=not args.no_display,
            rotate=args.rotate,
            mirror=args.mirror,
            forced_exercise=forced_exercise,
            max_frames=args.max_frames,
            label_config=label_config,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
