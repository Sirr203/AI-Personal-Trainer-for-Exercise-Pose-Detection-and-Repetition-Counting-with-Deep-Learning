# Fresh repository and history plan

**Status: planning document. Nothing here has been executed.** The current
prototype branch is intentionally kept intact, with one commit per P0 step.
Do not rewrite history or push `refactor/p0` as-is until the checklist at the
bottom is approved.

## Why this is needed

- `models/best_model_2307.keras` is **104,039,556 bytes**. GitHub rejects Git
  blobs over 100 MB, so the current branch cannot be pushed to GitHub unchanged.
- Six small scikit-learn pickles are tracked next to it in `models/`.
- `archive/yolo/best.pt` is 22.5 MB (AGPL-3.0). It is under the limit and can
  stay in `archive/yolo/` with its license, unless a separate AGPL release is
  preferred.
- The 1.4 GB thesis/source zip in the working directory is untracked and
  ignored by `*.zip`. It must never be added.
- `origin` currently points at the existing GitHub repository. Use a separate
  remote name while preparing a new repository so nothing is overwritten by
  accident.

## Decisions to approve

| Decision | Recommended option | Alternative |
| --- | --- | --- |
| History | Fresh single-commit repository | `git filter-repo`, preserving commits |
| Weights | Seven assets on Release `v0.1.0` | — |
| `archive/yolo/best.pt` | Keep in the archive with AGPL text | Move to a separate AGPL asset |
| Target | New empty GitHub repository, private until the release is verified | Rewrite the existing repository after explicit approval |
| Tag | `v0.1.0` | — |

Git LFS is not recommended here: it complicates clones and CI, and the model
tests are designed to skip when weights are absent.

## Preflight (both options)

Run from the repository root on `refactor/p0`:

```powershell
git status --short          # expect no output
git log --oneline --decorate -12
git remote -v               # origin points at the existing repository
```

Create a safety bundle and copy the weights outside the repository:

```powershell
New-Item -ItemType Directory -Force ..\backups | Out-Null
git bundle create ..\backups\ai-trainer-refactor-p0.bundle --all
git bundle verify ..\backups\ai-trainer-refactor-p0.bundle

New-Item -ItemType Directory -Force ..\model-assets | Out-Null
Copy-Item models\* ..\model-assets\ -Force
```

Verify both copies against `docs/model-checksums.txt`:

```powershell
$expected = Get-Content docs\model-checksums.txt
$actual = Get-ChildItem ..\model-assets -File |
    Sort-Object Name |
    ForEach-Object {
        "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.Name)"
    }
Compare-Object $expected $actual   # expect no output
```

The bundle restores the full branch if anything goes wrong:

```powershell
git clone ..\backups\ai-trainer-refactor-p0.bundle restored-ai-trainer
```

## Option A (recommended): fresh repository, single commit

Create an **empty** GitHub repository (no README, no license, no `.gitignore`).
Keep it private until the release is published and checked.

From the prototype repository root:

```powershell
$source  = (Get-Location).Path
$parent  = Split-Path $source
$target  = Join-Path $parent "ai-trainer-public"
$assets  = Join-Path $parent "model-assets"
$archive = Join-Path $env:TEMP "ai-trainer-public.zip"

if (Test-Path $target) { throw "Target already exists: $target" }

# Export only tracked files; the 1.4 GB zip cannot be included.
git archive --format=zip -o "$archive" refactor/p0
Expand-Archive -Path $archive -DestinationPath $target
Remove-Item $archive

# Keep a second copy of the weights (the preflight copy is authoritative).
Copy-Item "$target\models\*" $assets -Force
Remove-Item "$target\models" -Recurse -Force

# Weights become release assets, not source.
Add-Content -Path "$target\.gitignore" -Value @"

# Release assets, not source (fresh public repository)
models/*.keras
models/*.pkl
"@
```

Edit `README.md` in `$target` before the first commit. Replace this paragraph:

> The action model is ~104 MB, above GitHub's 100 MB per-file limit. The fresh
> repository plan moves all weights to a GitHub Release with SHA256 checksums;
> the prototype branch keeps them only so the refactor can be verified locally.

with:

````markdown
The seven model artifacts are distributed as GitHub Release assets for tag
`v0.1.0`:

```bash
mkdir -p models
gh release download v0.1.0 --pattern "*.keras" --pattern "*.pkl" --dir models
(cd models && sha256sum -c ../docs/model-checksums.txt)
```

Downloaded weights are ignored by Git. Model and smoke tests skip when
`models/` is empty.
````

The rest of the artifact list remains useful as a reference.

Initialize and inspect the new history:

```powershell
Set-Location $target
git init -b main
git add .
git status --short
git commit -m "Initial public release: AI Personal Trainer v0.1.0"

git ls-files | Select-String "^models/"   # expect no output
git count-objects -vH
```

If `git init -b` is unsupported, run `git init`, then `git branch -M main`.

Add the new repository as a **separate** remote and push:

```powershell
git remote add clean https://github.com/<owner>/<new-repo>.git
git remote -v
git push -u clean main
```

Now follow [`release-checklist.md`](release-checklist.md). Publish the release,
verify the downloads, and only then make the repository public. Rename `clean`
to `origin` afterwards if desired.

## Option B: keep commit history with `git filter-repo`

Only do this after explicit approval. It rewrites every commit ID, so existing
clones cannot merge cleanly.

```powershell
python -m pip install git-filter-repo==2.47.0
python -m git_filter_repo --version

$source = (Get-Location).Path
$target = Join-Path (Split-Path $source) "ai-trainer-history"
git clone --no-local $source $target

Set-Location $target
git checkout refactor/p0
python -m git_filter_repo --path models --invert-paths --force
```

`filter-repo` removes the `origin` remote as a safety measure and deletes the
tracked weights from the rewritten working tree. The `..\model-assets` copy is
now the source for the release.

Apply the same `.gitignore` addition and README download section from Option A,
then commit the documentation change:

```powershell
git add .gitignore README.md
git commit -m "docs: load model weights from release assets"
git branch -M main
```

Check that no large blobs remain:

```powershell
git rev-list --objects --all | ForEach-Object {
    $parts = $_ -split ' ', 2
    $size = [int](git cat-file -s $parts[0])
    if ($size -gt 50000000) { "{0} {1}" -f $size, $parts[1] }
}
```

Expected output: nothing above 50 MB. `archive/yolo/best.pt` (22.5 MB) may
remain.

If the AGPL weight should also leave the repository, run the rewrite again
**before pushing** and update `archive/yolo/README.md` and `NOTICE`:

```powershell
python -m git_filter_repo --path archive/yolo/best.pt --invert-paths --force
```

Push to a new remote (never force-push the existing `origin` without explicit
approval):

```powershell
git remote add clean https://github.com/<owner>/<new-repo>.git
git push -u clean main
```

## Verification after either option

```powershell
# No weights tracked
git ls-files | Select-String "^models/"

# No Git blob above 50 MB
git rev-list --objects --all | ForEach-Object {
    $parts = $_ -split ' ', 2
    $size = [int](git cat-file -s $parts[0])
    if ($size -gt 50000000) { "{0} {1}" -f $size, $parts[1] }
}

# Tests must pass without any weights
python -m pytest -q

# After downloading the release assets
python -c "import ai_trainer, sys; print(ai_trainer.__version__)"
python -m ai_trainer --source clip.mp4 --exercise squat --no-display
```

Confirm the main environment has no YOLO dependencies:

```powershell
python -c "import importlib.util as u; print(u.find_spec('ultralytics')); print(u.find_spec('torch'))"
```

Both should print `None` in a clean virtual environment. Also confirm CI is
green and the README download commands use the actual tag.

## Approval checklist

- [ ] Choose Option A (fresh history) or Option B (`filter-repo`).
- [ ] Approve the target owner/repository name.
- [ ] Approve publishing the seven model assets on Release `v0.1.0`.
- [ ] Approve keeping `archive/yolo/best.pt` in the repository under AGPL, or
      moving it to a separate release asset.
- [ ] Confirm `docs/model-checksums.txt` matches the weights twice (source and
      backup).
- [ ] Confirm no thesis zip, private data, or credentials are included.
- [ ] Confirm the README says **no accuracy metrics**.
- [ ] Confirm the release is published and downloaded successfully before the
      repository becomes public.
- [ ] Confirm branch protection and CI on the new repository.
- [ ] For Option B only: explicitly approve the history rewrite and force push.
- [ ] Record the approver and date here: ______________________

## Rollback

- **Nothing pushed yet:** delete `$target`; the original branch and `origin`
  are untouched.
- **New repository pushed:** delete the new GitHub repository. The prototype
  branch remains local.
- **History rewritten locally:** restore from the bundle:
  `git clone ..\backups\ai-trainer-refactor-p0.bundle restored-ai-trainer`.
- **Existing repository force-pushed:** restore the bundle to a local clone and
  push it back only after a second approval. Keep the pre-rewrite bundle until
  the new repository has been stable for at least one release.
