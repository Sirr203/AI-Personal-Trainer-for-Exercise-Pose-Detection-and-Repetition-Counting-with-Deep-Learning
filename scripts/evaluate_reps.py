"""Evaluate predicted rep counts against a ground-truth manifest.

Manifest format (UTF-8 CSV, header row required)::

    clip,exercise,true_reps
    clips/squat_01.mp4,squat,10
    clips/curl_01.mp4,bicep_curl,12

* Relative clip paths are resolved from the manifest's directory.
* Exercises: bicep_curl, squat, lunge, situp.
* Plank is a hold timer, not a rep counter, and is rejected.
* Bicep curl is scored on the larger of the left/right counts.
* ``--rotate`` and ``--mirror`` apply to every clip in the run. Evaluate clips
  with different orientations in separate runs or pre-rotate them.

The output is MAE and exact-match per exercise, plus an optional per-clip CSV.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ai_trainer.detector import resolve_model_dir
from ai_trainer.evaluation import (
    ClipResult,
    evaluate_manifest,
    format_metrics,
    load_manifest,
    manifest_warnings,
    summarize_results,
    write_results_csv,
)
from ai_trainer.labels import MODEL_FILES, load_label_config

MODEL_FILES_BY_EXERCISE = {
    "squat": (MODEL_FILES["squat_model"],),
    "lunge": (
        MODEL_FILES["lunge_stage_model"],
        MODEL_FILES["lunge_scaler"],
    ),
}


def _required_models(exercises: set[str]) -> list[str]:
    required: list[str] = []
    for exercise in sorted(exercises):
        required.extend(MODEL_FILES_BY_EXERCISE.get(exercise, ()))
    return required


def _check_models(model_dir: Path, exercises: set[str]) -> None:
    missing = [
        filename
        for filename in _required_models(exercises)
        if not (model_dir / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"missing model artifacts in {model_dir}: {', '.join(missing)}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run every clip in a rep-count manifest and report MAE and "
            "exact-match per exercise."
        )
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="CSV with columns clip,exercise,true_reps.",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory containing the model artifacts (default: models/).",
    )
    parser.add_argument(
        "--labels",
        default=None,
        help="Path to labels.json (default: repository root).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV with per-clip predictions and errors.",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Rotate every clip clockwise (default: 0).",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror every clip horizontally (default: off).",
    )
    return parser


def _progress(index: int, total: int, result: ClipResult) -> None:
    arms = ""
    if result.left_reps is not None and result.right_reps is not None:
        arms = f" [left={result.left_reps}, right={result.right_reps}]"
    print(
        f"[{index}/{total}] {result.clip} ({result.exercise}, "
        f"true={result.true_reps}) -> predicted={result.predicted_reps}{arms}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rows = load_manifest(args.manifest)
        exercises = {row.exercise for row in rows}
        model_dir = resolve_model_dir(args.model_dir)
        _check_models(model_dir, exercises)
        label_config = load_label_config(args.labels)
        for message in manifest_warnings(label_config, exercises):
            print(f"warning: {message}", file=sys.stderr)
        results = evaluate_manifest(
            rows,
            model_dir=model_dir,
            label_config=label_config,
            rotate=args.rotate,
            mirror=args.mirror,
            progress=_progress,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    per_exercise, pooled = summarize_results(results)
    print()
    print(format_metrics(per_exercise, pooled))
    if args.output:
        output_path = write_results_csv(args.output, results)
        print(f"\nwrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
