# Repository history and release layout

This document records how the published snapshot was prepared. The original
capstone repository and its working folders were deleted after this clean
history was verified; this repository is now the authoritative copy.

## History rewrite (Option B)

A fresh clone was rewritten with `git filter-repo` to remove model weights from
every revision. The rewrite was needed because
`models/best_model_2307.keras` is 104,039,556 bytes, above GitHub's 100 MB
per-file limit.

- Every `*.keras`, `*.pt`, and `*.pkl` blob was removed from history and from
  the working tree.
- Commits that contained only weights became empty and were pruned. The
  remaining commits keep their messages, dates, and order.
- All author and committer identities were normalized to the maintainer's
  GitHub noreply address. No private email remains in the history.
- The rewritten history is small enough for a normal clone; no Git LFS is used.
- The original repository was deleted. The rewritten history in this repository
  is the authoritative copy.

## Release assets

The seven model artifacts are published on Release `v0.1.0`, not stored in Git:

```text
best_model_2307.keras
lunge_err_LR_model.pkl
lunge_input_scaler.pkl
lunge_stage_SVC_model.pkl
plank_input_scaler.pkl
plank_LR_model.pkl
squat_LR_model.pkl
```

Their SHA256 values are in [`model-checksums.txt`](model-checksums.txt).
`.gitignore` ignores `models/*.keras` and `models/*.pkl` so weights are not
committed again by accident.

`best.pt` is a **separate** AGPL-3.0 asset with its own SHA256 in the release
notes. It is not part of the MIT source tree and is not required by the main
pipeline.

## Verification

Run these checks from the repository root:

```powershell
# No weights are tracked
git ls-files | Select-String "\.(keras|pt|pkl)$"   # expect no output

# No historical blob is larger than 50 MB
git rev-list --objects --all | ForEach-Object {
    $parts = $_ -split ' ', 2
    $size = [int](git cat-file -s $parts[0])
    if ($size -gt 50000000) { "{0} {1}" -f $size, $parts[1] }
}   # expect no output

# Every commit uses the public noreply identity
git log --all --format='%ae%n%ce' | Sort-Object -Unique

# The suite passes without downloaded weights
python -m pytest -q
```

The privacy scan covered working-tree files, every historical revision, commit
messages, and commit identities. It found no old usernames, absolute home
paths, private email addresses, or spreadsheet links.

## Release procedure

The release assets were uploaded and their SHA256 values were verified before
the repository was made public. The upload, checksum, and publish steps are
recorded in [`release-checklist.md`](release-checklist.md). The clean-room
install with a real exercise clip was not run. The tag is `v0.1.0`.

If the rewrite must be redone, start from a new clone of the untouched original
repository and repeat the steps above. Do not rewrite a published tag.
