"""Tests for the rep-count evaluation manifest and metrics."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from ai_trainer.evaluation import (
    ClipResult,
    ManifestError,
    extract_predicted_reps,
    format_metrics,
    load_manifest,
    manifest_warnings,
    summarize_results,
    write_results_csv,
)
from ai_trainer.labels import load_label_config

REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = REPO_ROOT / "labels.json"


def _write_manifest(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "eval" / "reps.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _touch_clip(tmp_path: Path, relative: str = "clips/squat.mp4") -> Path:
    path = tmp_path / "eval" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_load_manifest_resolves_relative_clips(tmp_path: Path) -> None:
    clip = _touch_clip(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        "clip,exercise,true_reps\nclips/squat.mp4,squat,10\n",
    )

    rows = load_manifest(manifest)

    assert len(rows) == 1
    row = rows[0]
    assert row.clip == "clips/squat.mp4"
    assert row.clip_path == clip.resolve()
    assert row.exercise == "squat"
    assert row.true_reps == 10
    assert row.line == 2


def test_load_manifest_accepts_bom_and_extra_columns(tmp_path: Path) -> None:
    _touch_clip(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        "\ufeffclip,exercise,true_reps,notes\n"
        "clips/squat.mp4,Squat,10,first take\n",
    )

    rows = load_manifest(manifest)

    assert rows[0].exercise == "squat"
    assert rows[0].true_reps == 10


def test_load_manifest_rejects_plank(tmp_path: Path) -> None:
    _touch_clip(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        "clip,exercise,true_reps\nclips/squat.mp4,plank,30\n",
    )
    with pytest.raises(ManifestError, match="hold timer"):
        load_manifest(manifest)


def test_load_manifest_rejects_unknown_exercise(tmp_path: Path) -> None:
    _touch_clip(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        "clip,exercise,true_reps\nclips/squat.mp4,burpee,10\n",
    )
    with pytest.raises(ManifestError, match="unsupported exercise"):
        load_manifest(manifest)


def test_load_manifest_rejects_missing_column(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, "clip,exercise\nclips/squat.mp4,squat\n")
    with pytest.raises(ManifestError, match="must contain the columns"):
        load_manifest(manifest)


def test_load_manifest_rejects_duplicate_pairs(tmp_path: Path) -> None:
    _touch_clip(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        "clip,exercise,true_reps\n"
        "clips/squat.mp4,squat,10\n"
        "clips/squat.mp4,squat,10\n",
    )
    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(manifest)


@pytest.mark.parametrize("value", ["ten", "-1"])
def test_load_manifest_rejects_invalid_reps(tmp_path: Path, value: str) -> None:
    _touch_clip(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        f"clip,exercise,true_reps\nclips/squat.mp4,squat,{value}\n",
    )
    with pytest.raises(ManifestError, match="true_reps"):
        load_manifest(manifest)


def test_load_manifest_rejects_missing_clip(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        "clip,exercise,true_reps\nclips/missing.mp4,squat,10\n",
    )
    with pytest.raises(ManifestError, match="clip not found"):
        load_manifest(manifest)


def test_extract_predicted_reps_for_every_exercise() -> None:
    bicep = {
        "bicep": {"left_reps": 7, "right_reps": 9},
    }
    assert extract_predicted_reps(bicep, "bicep_curl") == (9, 7, 9)
    assert extract_predicted_reps({"squat": {"reps": 5}}, "squat") == (5, None, None)
    assert extract_predicted_reps({"lunge": {"reps": 4}}, "lunge") == (4, None, None)
    assert extract_predicted_reps({"situp": {"reps": 6}}, "situp") == (6, None, None)
    with pytest.raises(ValueError, match="unsupported"):
        extract_predicted_reps({}, "plank")


def test_summarize_results_reports_mae_and_exact_match() -> None:
    results = [
        ClipResult("a.mp4", "bicep_curl", 10, 12, left_reps=12, right_reps=11),
        ClipResult("b.mp4", "bicep_curl", 8, 8, left_reps=8, right_reps=8),
        ClipResult("c.mp4", "squat", 10, 9),
        ClipResult("d.mp4", "lunge", 5, 5),
        ClipResult("e.mp4", "situp", 12, 10),
    ]

    per_exercise, pooled = summarize_results(results)

    assert [metrics.exercise for metrics in per_exercise] == [
        "bicep_curl",
        "squat",
        "lunge",
        "situp",
    ]
    bicep, squat, lunge, situp = per_exercise
    assert (bicep.clips, bicep.mae, bicep.exact) == (2, 1.0, 1)
    assert (squat.clips, squat.mae, squat.exact) == (1, 1.0, 0)
    assert (lunge.clips, lunge.mae, lunge.exact) == (1, 0.0, 1)
    assert (situp.clips, situp.mae, situp.exact) == (1, 2.0, 0)
    assert (pooled.clips, pooled.mae, pooled.exact) == (5, 1.0, 2)


def test_format_metrics_includes_every_row() -> None:
    results = [
        ClipResult("a.mp4", "bicep_curl", 10, 10),
        ClipResult("b.mp4", "bicep_curl", 10, 11),
    ]
    per_exercise, pooled = summarize_results(results)

    table = format_metrics(per_exercise, pooled)

    assert "bicep_curl" in table
    assert "ALL (pooled)" in table
    assert "50.0%" in table


def test_write_results_csv_round_trip(tmp_path: Path) -> None:
    results = [
        ClipResult("a.mp4", "bicep_curl", 10, 9, left_reps=9, right_reps=8),
        ClipResult("b.mp4", "squat", 5, 6),
    ]
    output = write_results_csv(tmp_path / "nested" / "results.csv", results)

    with output.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0]["clip"] == "a.mp4"
    assert rows[0]["predicted_reps"] == "9"
    assert rows[0]["abs_error"] == "1"
    assert rows[0]["exact"] == "0"
    assert rows[0]["left_reps"] == "9"
    assert rows[0]["right_reps"] == "8"
    assert rows[1]["left_reps"] == ""
    assert rows[1]["right_reps"] == ""


def test_manifest_warnings_only_cover_present_exercises() -> None:
    config = load_label_config(LABELS_PATH)

    assert manifest_warnings(config, {"bicep_curl"}) == []
    squat_warnings = manifest_warnings(config, {"squat"})
    assert len(squat_warnings) == 1
    assert "squat" in squat_warnings[0]
    lunge_warnings = manifest_warnings(config, {"lunge"})
    assert len(lunge_warnings) == 1
    assert "knee-over-toe" in lunge_warnings[0]
