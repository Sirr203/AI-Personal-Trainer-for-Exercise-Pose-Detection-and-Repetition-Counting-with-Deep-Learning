"""Rep-count manifest loading, metrics, and evaluation runners.

The manifest is a CSV with three required columns: ``clip``, ``exercise``, and
``true_reps``. Relative clip paths are resolved from the manifest's directory.
Plank is rejected because it is a hold timer, not a rep counter.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .labels import experimental_warnings

REP_EXERCISES = ("bicep_curl", "squat", "lunge", "situp")
REQUIRED_COLUMNS = ("clip", "exercise", "true_reps")


class ManifestError(ValueError):
    """Raised when the evaluation manifest is malformed."""


@dataclass(frozen=True)
class ManifestRow:
    clip: str
    clip_path: Path
    exercise: str
    true_reps: int
    line: int


@dataclass(frozen=True)
class ClipResult:
    clip: str
    exercise: str
    true_reps: int
    predicted_reps: int
    left_reps: int | None = None
    right_reps: int | None = None

    @property
    def abs_error(self) -> int:
        return abs(self.predicted_reps - self.true_reps)

    @property
    def exact(self) -> bool:
        return self.predicted_reps == self.true_reps


@dataclass(frozen=True)
class ExerciseMetrics:
    exercise: str
    clips: int
    mae: float
    exact: int

    @property
    def exact_rate(self) -> float:
        return 100.0 * self.exact / self.clips if self.clips else 0.0


def load_manifest(path: str | Path) -> tuple[ManifestRow, ...]:
    """Load and validate a rep-count manifest."""
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise ManifestError(f"manifest not found: {manifest_path}")

    rows: list[ManifestRow] = []
    seen: set[tuple[str, str]] = set()
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
        if missing:
            raise ManifestError(
                "manifest must contain the columns clip,exercise,true_reps; "
                f"missing: {', '.join(missing)}"
            )

        for line, raw in enumerate(reader, start=2):
            if raw is None:
                continue
            clip = (raw.get("clip") or "").strip()
            exercise = (raw.get("exercise") or "").strip().lower()
            true_raw = (raw.get("true_reps") or "").strip()
            if not clip and not exercise and not true_raw:
                continue
            if not clip or not exercise or not true_raw:
                raise ManifestError(
                    f"line {line}: clip, exercise, and true_reps are required"
                )
            if exercise == "plank":
                raise ManifestError(
                    f"line {line}: plank is a hold timer, not a rep exercise; "
                    "evaluate correct-form seconds separately"
                )
            if exercise not in REP_EXERCISES:
                raise ManifestError(
                    f"line {line}: unsupported exercise {exercise!r}; "
                    f"choose from {', '.join(REP_EXERCISES)}"
                )
            try:
                true_reps = int(true_raw)
            except ValueError as error:
                raise ManifestError(
                    f"line {line}: true_reps must be an integer, got {true_raw!r}"
                ) from error
            if true_reps < 0:
                raise ManifestError(f"line {line}: true_reps must be >= 0")

            clip_path = Path(clip).expanduser()
            if not clip_path.is_absolute():
                clip_path = manifest_path.parent / clip_path
            clip_path = clip_path.resolve()
            if not clip_path.is_file():
                raise ManifestError(f"line {line}: clip not found: {clip_path}")

            key = (str(clip_path), exercise)
            if key in seen:
                raise ManifestError(
                    f"line {line}: duplicate clip/exercise pair: {clip} ({exercise})"
                )
            seen.add(key)
            rows.append(
                ManifestRow(
                    clip=clip,
                    clip_path=clip_path,
                    exercise=exercise,
                    true_reps=true_reps,
                    line=line,
                )
            )

    if not rows:
        raise ManifestError("manifest has no data rows")
    return tuple(rows)


def extract_predicted_reps(
    summary: dict[str, Any],
    exercise: str,
) -> tuple[int, int | None, int | None]:
    """Extract (predicted, left, right) reps from a pipeline summary.

    Bicep curl is scored on the larger arm count because one arm may be
    occluded. The other exercises expose a single rep counter.
    """
    if exercise == "bicep_curl":
        bicep = summary.get("bicep", {})
        left = int(bicep.get("left_reps", 0))
        right = int(bicep.get("right_reps", 0))
        return max(left, right), left, right
    if exercise == "squat":
        return int(summary["squat"]["reps"]), None, None
    if exercise == "lunge":
        return int(summary["lunge"]["reps"]), None, None
    if exercise == "situp":
        return int(summary["situp"]["reps"]), None, None
    raise ValueError(f"unsupported rep exercise: {exercise!r}")


def evaluate_manifest(
    rows: Sequence[ManifestRow],
    model_dir: Path,
    label_config: Any,
    rotate: int = 0,
    mirror: bool = False,
    progress: Callable[[int, int, ClipResult], None] | None = None,
) -> list[ClipResult]:
    """Run every manifest row through the pipeline and collect predictions."""
    # Imported lazily so manifest/metric tests do not need MediaPipe or OpenCV.
    from .pipeline import process_video

    results: list[ClipResult] = []
    for index, row in enumerate(rows, start=1):
        summary = process_video(
            source=str(row.clip_path),
            model_dir=model_dir,
            display=False,
            rotate=rotate,
            mirror=mirror,
            forced_exercise=row.exercise,
            label_config=label_config,
        )
        predicted, left, right = extract_predicted_reps(summary, row.exercise)
        result = ClipResult(
            clip=row.clip,
            exercise=row.exercise,
            true_reps=row.true_reps,
            predicted_reps=predicted,
            left_reps=left,
            right_reps=right,
        )
        results.append(result)
        if progress is not None:
            progress(index, len(rows), result)
    return results


def _metrics_from(label: str, results: Sequence[ClipResult]) -> ExerciseMetrics:
    total_error = sum(result.abs_error for result in results)
    exact = sum(1 for result in results if result.exact)
    return ExerciseMetrics(
        exercise=label,
        clips=len(results),
        mae=total_error / len(results),
        exact=exact,
    )


def _metrics_for(exercise: str, results: Sequence[ClipResult]) -> ExerciseMetrics | None:
    selected = [result for result in results if result.exercise == exercise]
    if not selected:
        return None
    return _metrics_from(exercise, selected)


def summarize_results(
    results: Sequence[ClipResult],
) -> tuple[list[ExerciseMetrics], ExerciseMetrics]:
    """Return per-exercise metrics and a pooled row for all clips."""
    if not results:
        raise ValueError("cannot summarize an empty result set")
    per_exercise = [
        metrics
        for exercise in REP_EXERCISES
        if (metrics := _metrics_for(exercise, results)) is not None
    ]
    pooled = _metrics_from("ALL (pooled)", results)
    return per_exercise, pooled


def format_metrics(
    per_exercise: Sequence[ExerciseMetrics],
    pooled: ExerciseMetrics,
) -> str:
    """Render a compact fixed-width metrics table."""
    lines = [
        f"{'exercise':<14} {'clips':>5} {'MAE':>7} "
        f"{'exact':>7} {'rate':>7}"
    ]
    for metrics in (*per_exercise, pooled):
        lines.append(
            f"{metrics.exercise:<14} {metrics.clips:>5} {metrics.mae:>7.2f} "
            f"{metrics.exact:>4}/{metrics.clips:<2} {metrics.exact_rate:>6.1f}%"
        )
    return "\n".join(lines)


def write_results_csv(path: str | Path, results: Sequence[ClipResult]) -> Path:
    """Write per-clip predictions; return the resolved path."""
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "clip",
                "exercise",
                "true_reps",
                "predicted_reps",
                "abs_error",
                "exact",
                "left_reps",
                "right_reps",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.clip,
                    result.exercise,
                    result.true_reps,
                    result.predicted_reps,
                    result.abs_error,
                    int(result.exact),
                    "" if result.left_reps is None else result.left_reps,
                    "" if result.right_reps is None else result.right_reps,
                ]
            )
    return output_path


def manifest_warnings(config: Any, exercises: set[str]) -> list[str]:
    """Return experimental warnings relevant to the manifest's exercises."""
    messages: list[str] = []
    for message in experimental_warnings(config):
        if "plank" in message:
            continue
        if "squat" in message and "squat" not in exercises:
            continue
        if "knee-over-toe" in message and "lunge" not in exercises:
            continue
        messages.append(message)
    return messages
