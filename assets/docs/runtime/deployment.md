# Runtime Deployment

Last updated: 2026-11-25

## Deployment Scope

- XREPORT Inference is a local client/server application.
- Windows users start Inference with start_on_windows.bat or Studio with start_studio_on_windows.bat.
- setup_and_maintenance.ps1 contains dependency setup, build, and maintenance actions.
- macOS and Linux source instructions use a manually started development backend and Angular development server.

## Windows Runtime Preparation

The app launchers prepare portable runtimes and repair missing or stale dependencies during launch. To prepare or repair dependencies separately, run setup_and_maintenance.ps1 and select Install / update dependencies.

## Runtime Prerequisites

- Windows prerequisites are downloaded into `runtimes/` by the launcher.
- Manual environments require Python 3.14.7, uv 0.11.9, Node.js 22.22.3/npm
  10.9.8, rustup with Rust 1.95.0, and the Windows MSVC Build Tools/SDK for
  desktop packaging.

## Dependency Consistency

- XREPORT Inference's Windows source environment uses the locked `cuda` extra. Studio
  uses a separate environment with the locked `studio` and either `standard`
  (CPU) or `cuda` extra from `app/server/pyproject.toml` and `uv.lock`.
- Python dependencies are synchronized with `uv sync --frozen` from the
  profile-specific extras in `app/server/pyproject.toml` and `app/server/uv.lock`.
- Frontend dependencies are always installed with `npm ci` from
  `app/client/package-lock.json`.
- Desktop Tauri dependencies are always installed with `npm ci` from
  `app/desktop/package-lock.json`.

## Database Migration Lifecycle

- Install/update and every backend startup run the same synchronous Alembic
  coordinator before the application reports readiness.
- Development migrations are generated and reviewed from `Base.metadata`; the
  application only applies checked-in revisions.
- Production upgrades use the shared connection/transaction path, SQLite
  exclusive locking, and PostgreSQL advisory locking. Back up persistent data
  before deploying a release containing a schema migration.
- The frozen backend packages `xreport_inference/migrations` as immutable runtime data;
  the database remains in the user data root.

## Desktop release layout

Tauri release packages continue to use `frontendDist: "ui"` and the existing
Rust-managed backend sidecar. The release frontend is served by Tauri's bundled
assets; `npm preview` is not used as a production web server.

The Windows release command always synchronizes the locked desktop Python and
Node environments, freezes the backend with the pinned desktop PyInstaller
extra, builds the Angular client once, and streams each variant's runtime into
a ZIP64 archive. The archive audit records the commit, architecture,
dirty-tree state, payload hash, file count, sizes, and largest entries, and
rejects secrets, databases, logs, caches, models, symlinks, and duplicate
members. `runtime.zip` and `ui/` are generated inputs and are never committed.

The canonical command is `setup_and_maintenance.ps1 -Action BuildDesktopRelease`.
`app/desktop` also exposes `npm run tauri:build`, which delegates to that
launcher (CPU by default; pass `-DesktopRuntime Cuda` or `All` after `--`).
Raw `tauri build` is an internal shell operation and is not a complete release
path.

After a release build, verify each variant's checksums, embedded runtime,
metadata, portable payload, and MSI payload, then launch the actual portable
executables through the packaged startup smoke test:

```powershell
.\app\desktop\build\verify_desktop_artifacts.ps1 -Variant cpu -Version 4.0.1 -SourceCommit (git rev-parse HEAD)
.\app\desktop\build\verify_desktop_artifacts.ps1 -Variant cuda -Version 4.0.1 -SourceCommit (git rev-parse HEAD)
.\app\desktop\build\smoke_desktop.ps1 -Variant cpu -Version 4.0.1
.\app\desktop\build\smoke_desktop.ps1 -Variant cuda -Version 4.0.1
```

The smoke command uses a short temporary profile by default and writes its
temporary reports under `runtimes/cache/desktop-validation/`. Record the scoped result and any
remaining limit in the campaign ledger; do not retain duplicate receipt files
in the tracked tree. If `-DataRoot` is supplied for preserved runtime evidence,
use a short path: a deeply nested repository path can exceed the Windows DLL
loader's effective path limit for native frozen extensions such as
`regex._regex`, causing a test-harness startup failure even though the same
artifact starts correctly under a normal user profile.

To re-verify CI-built artifacts outside the build runner, extract the
`runtime-manifest.json` embedded in each portable and pass it with
`-RuntimeAudit` (and `-ReleaseRoot` for the download folder). The release
approval phase does the same with the audits committed beside the approval
manifest in `assets/docs/validation/runtime-<variant>-<version>.json`.

`desktop-release.yml` runs in two phases, both on the release tag:

1. Pushing tag `vX.Y.Z` runs the preparation phase, which builds, verifies and
   smoke-tests both variants and retains them as run artifacts.
2. After validation, commit the approved manifest and runtime audits to `main`,
   then dispatch the approval phase on the same tag:

   ```powershell
   gh workflow run desktop-release.yml --ref vX.Y.Z -f package_run_id=<preparation run ID> -f approval_commit=<main commit SHA>
   ```

   It re-verifies the retained packages against the audits at
   `approval_commit`, which must be on `main`, then publishes the release on
   the tag.

Never dispatch the approval phase from a branch. Publishing must target the
run's own commit, because GitHub refuses the workflow token (HTTP 403) a
release whose target commit has different workflow files. That is why the
workflow used is the tagged copy: fix the workflow before tagging, and re-tag
if the tagged copy is broken.

The shell extracts atomically to
`%LOCALAPPDATA%\XREPORT\runtime\<variant>\<version>\<payload-sha256>`. The
backend executable and client are immutable there. First launch atomically
seeds `%LOCALAPPDATA%\XREPORT\data\.env` only when absent, then creates or
upgrades `%LOCALAPPDATA%\XREPORT\data\database.db` and its
`application_settings` row. Settings changes are persisted transactionally in
that database; no JSON settings file is staged or recreated. Logs are bounded
and readiness/session files are removed at shutdown. An upgrade extracts the
new version beside the old one; earlier version folders are not pruned.

CPU uses an isolated target overlay for the official `torch==2.10.0+cpu` and
`torchvision==0.25.0+cpu` wheels. CUDA uses the existing locked cu130 stack;
the development environment is not replaced by the CPU build. Models are
downloaded on demand into user data and are never bundled.

Portable files are unsigned, single-executable PE overlays, and depend on the
maintained system WebView2 runtime. MSI packages are per-machine products with
`runtime.zip` as an immutable Tauri resource and embedded WebView2 bootstrapper
mode by default. The tagged `desktop-release.yml` workflow publishes the
verified CPU/CUDA portable, MSI, checksum, and build-metadata files to the
matching GitHub Release. Signing is deliberately absent.

## Inference-only packages

Tauri MSI and portable packages contain only XREPORT Inference. `xreport_inference.desktop_entry` runs the `xreport` profile, the
PyInstaller spec collects only `xreport_shared` and `xreport_inference` (the Studio package is
excluded and never imported), and the runtime-bundle audit forbids `studio`
and `studio-angular` members. XREPORT Studio has no installer, package, or release workflow. A unit test (`test_packaging_boundary.py`) keeps `xreport_inference` and `xreport_shared` free of Studio imports. The 4.0.0 and 4.0.1 CPU and CUDA packages were inspected: their payloads contain no Studio module and a running package exposes no Studio routes (see the campaign ledger). Models are still not
bundled; imported checkpoints live under the user data folder like other models.
