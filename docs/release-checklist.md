# Release checklist: `v0.1.0`

**Status: executed on 2026-12-13.** Release `v0.1.0` was published from commit
`3b1b259`, all eight assets were re-downloaded and matched their SHA256 values,
and the repository was made public after verification. The clean-room install in
step 4 was not run with a real exercise clip.

The release publishes the seven model artifacts so the source repository stays
under GitHub's 100 MB per-file limit. The tag, the eight assets, and their
checksums were verified before the repository was made public.

## Release assets

| Asset | Bytes | SHA256 |
| --- | ---: | --- |
| `best_model_2307.keras` | 104,039,556 | `6e9be4b50257c94b7dab68522a216f2abe98b9b4bde948e7cb478a040b406a53` |
| `lunge_err_LR_model.pkl` | 1,127 | `1dc70bcce708f2e8473b6a5c5162653ab0253a8634632055637c70d03dd5174e` |
| `lunge_input_scaler.pkl` | 2,605 | `d457c53018c4dc91702e4da9b5dcb5d9a06100e2a631666645c356b7efaf87f3` |
| `lunge_stage_SVC_model.pkl` | 370,598 | `d81a1fb1d60f1f6a2ffb855861e2864e3cb38450c5dc84a7198e68bbabcdf71e` |
| `plank_input_scaler.pkl` | 3,237 | `3d45d71b2c452254952c397813d7f656d45751f6233acd7eef1c2a1a7646d399` |
| `plank_LR_model.pkl` | 2,367 | `fa8c7f04a52748972fd6e630c0e9bbdb6d324068e9ec246cdc021f183b7128df` |
| `squat_LR_model.pkl` | 999 | `9e2484843da20e7874d5ff15c92cab46fa4f4bf6d6fbc873d5c1501a5569347b` |

The same values are machine-readable in [`model-checksums.txt`](model-checksums.txt).

`archive/yolo/best.pt` is a **separate** AGPL-3.0 release asset. Upload it
separately from the seven MIT model artifacts and verify its own checksum:

| Asset | Bytes | SHA256 |
| --- | ---: | --- |
| `best.pt` (AGPL-3.0) | 22,529,187 | `30a3904ef8bc420299329edc5c9751eaabadd6850c30ae310242c7a9c2caa448` |

## 0. Preconditions

- [x] Option A or Option B from [`fresh-repo.md`](fresh-repo.md) is complete.
- [x] `git status --short` is empty on the branch that will be tagged.
- [x] The seven files in `../model-assets/` match `model-checksums.txt` exactly.
- [x] No tag named `v0.1.0` exists locally or on the target repository.
- [x] The target repository was **private** and CI was green before publishing.
- [x] A GitHub token with release permission was available (the `gh` CLI was not installed).
- [x] The working tree contains **no** thesis zip, private footage, credentials,
      or `outputs/` files.
- [x] `README.md` still states that no accuracy metrics exist.

## 1. Draft the release

Run from the repository root. Replace `<owner>/<repo>` with the target.

```powershell
$repo = "<owner>/<repo>"
$tag  = "v0.1.0"

gh release create $tag --repo $repo --draft `
  --title "AI Personal Trainer v0.1.0" `
  --notes-file docs/release-notes-v0.1.0.md
```

Drafts are invisible to the public and can be edited or deleted without
affecting the repository.

## 2. Upload the seven assets

```powershell
Get-ChildItem ..\model-assets -File |
    Sort-Object Name |
    ForEach-Object {
        gh release upload $tag $_.FullName --repo $repo
    }
```

`gh release upload` fails if an asset with the same name already exists; add
`--clobber` only when intentionally replacing an asset **before** publishing.
Never replace an asset after publishing: publish a new patch release instead.

## 2b. Upload the separate AGPL asset

Upload `best.pt` from its offline location, on its own, so the license boundary
is explicit:

```powershell
gh release upload $tag <path-to-best.pt> --repo $repo
```

Do not mix it into the `models/` download directory used by the main pipeline.

## 3. Verify the uploaded assets

List what GitHub actually stored:

```powershell
gh release view $tag --repo $repo --json assets `
  --jq '.assets[] | [.name, .size] | @tsv'
```

Expect exactly eight rows: the seven model artifacts plus `best.pt`.

Download into a clean directory and compare hashes:

```powershell
$check = Join-Path $env:TEMP "ai-trainer-release-check"
if (Test-Path $check) { Remove-Item $check -Recurse -Force }
New-Item -ItemType Directory -Force $check | Out-Null

gh release download $tag --repo $repo --dir $check --pattern "*"
Get-ChildItem $check -File | Sort-Object Name |
    ForEach-Object {
        "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(),
            $_.Name
    } | Set-Content "$check\actual-checksums.txt"

Compare-Object (Get-Content docs\model-checksums.txt) `
               ((Get-Content "$check\actual-checksums.txt") |
                   Where-Object { $_ -notmatch '  best\.pt$' })
# Expect no output.

(Get-FileHash "$check\best.pt" -Algorithm SHA256).Hash.ToLower()
# Expect 30a3904ef8bc420299329edc5c9751eaabadd6850c30ae310242c7a9c2caa448
```

Also confirm the download created exactly eight files:

```powershell
(Get-ChildItem $check -File).Count   # expect 8
```

## 4. Clean-room install check

> **Not run with a real clip.** A fresh public clone passed the test suite and
> the downloaded assets were hashed. A clean-room install with video remains a
> manual check.

Use a throwaway virtual environment; do not reuse the development environment.

```powershell
python -m venv .venv-release-check
.\.venv-release-check\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m ai_trainer --version
```

Run a forced-exercise smoke test against the downloaded weights. Any short clip
with a visible full body works; the point is that `--model-dir` reads the release
layout and the pipeline completes without the action model.

```powershell
python -m ai_trainer --source <clip.mp4> --model-dir $check `
    --exercise squat --no-display
```

Then confirm the main install has no YOLO dependencies:

```powershell
python -c "import importlib.util as u; print(u.find_spec('ultralytics')); print(u.find_spec('torch'))"
# Expect None and None.
```

Deactivate and remove the throwaway environment afterwards.

## 5. Publish

Publish only after the asset checks pass. The clean-room install is strongly
recommended but was not run for this release.

```powershell
gh release edit $tag --repo $repo --draft=false
```

Make the repository public **after** the release is published and downloadable.
If the repository is already public, verify the assets before announcing it.

## 6. Post-publish audit

- [x] The release page lists the seven model assets plus the separate `best.pt`.
- [x] `docs/release-notes-v0.1.0.md` in the tagged commit matches the published
      notes.
- [x] A fresh `git clone` contains no files under `models/`.
- [x] `python -m pytest -q` in the clone passes; weight-dependent tests skip.
- [x] The downloaded weights pass the SHA256 comparison from step 3.
- [x] CI is green on the tagged commit and on `main`.
- [x] The README download commands use the real tag and repository name.
- [x] The separate `best.pt` AGPL asset downloads and matches its SHA256.
- [x] No accuracy, FPS, or form-accuracy claims were added.
- [x] The old prototype repository was deleted; this repository is the only copy.

## Rollback

**Before publishing:** delete the draft. No public state changes.

```powershell
gh release delete v0.1.0 --repo $repo --yes
```

**After publishing but before announcing:** delete the release and tag, fix the
problem, and publish `v0.1.0` again only if nobody downloaded it; otherwise use
`v0.1.1`.

```powershell
gh release delete v0.1.0 --repo $repo --yes --cleanup-tag
```

**Bad source in the repository:** set the repository back to private, keep the
release downloadable for the maintainers, fix on a branch, and publish a patch
release. Do not rewrite a published tag; downstream checksum files would break.

**Lost local work:** restore from the preflight bundle:

```powershell
git clone ..\backups\ai-trainer-refactor-p0.bundle restored-ai-trainer
```

Keep `..\model-assets\` and the bundle until at least one release has been
downloaded and verified by someone other than the release author.
