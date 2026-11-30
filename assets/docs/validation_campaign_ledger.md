# XREPORT Validation Campaign Ledger

Last updated: 2026-11-27

## Release 4.0.1 (2026-11-25, patch over 4.0.0)

- Scope: 19 `develop` commits since `v4.0.0` (launcher/maintenance split,
  cleanup and uninstall hardening, Keras repair retry, window minimum removal,
  backend layering/typing refactors) plus the release fixes below. No schema
  migration and no new feature; contents in [CHANGELOG.md](../../CHANGELOG.md).
- Release blockers found and fixed: (1) hosted CI on `develop` had failed on
  every push since 2026-11-09 because
  `test_launcher_cleanup_is_allowlisted_dry_run_capable_and_appdata_aware`
  still expected `Remove-Item`; the module deletes entries non-recursively
  with `[IO.File]/[IO.Directory]::Delete`, which the test now asserts.
  (2) `desktop-release.yml` invoked the renamed `start_on_windows.ps1`, so a
  tag could not build packages; it now calls `setup_and_maintenance.ps1`, and
  `test_desktop_release_uses_separate_build_and_approval_phases` fails if the
  workflow names a launcher that does not exist (checked against the old
  workflow). (3) `ISSUE-006`, chosen by the maintainer as the minimal safety fix:
  Copy and Export prepend a research-use-only notice, model and revision,
  source image(s) and export time; study exports list all images.
- PASSED (Windows, source mode, isolated SQLite roots): Ruff; Pyright 0 errors
  (local runs had scanned `.venv-studio`; now excluded); backend unit 355
  passed, 2 skipped; Angular unit 122 (48/41/33) with the new export-header
  case; both builds, lint and built-server test; live API E2E Inference 7/7
  and Studio 11/11; Playwright (installed Chrome) Inference UI 19/19, including
  a new download assertion on the exported header and filename, and Studio
  UI/dataset/filesystem 16/16. The E2E process must share the server's
  `XREPORT_RESOURCES_DIR`, because history and checkpoint fixtures seed the
  database directly; with mismatched roots 3 cases fail spuriously.
- Hosted CI: `develop` and `main` at `db4dc4e0` passed (runs 45603183031 and
  45603829508; first green `develop` run since 2026-11-09). Tag `v4.0.1`
  resolves to `db4dc4e0`; package run 45604469247 built CPU and CUDA from a
  clean tree and its in-workflow audits and portable smoke passed.
- Packages (downloaded CI artifacts, RTX 3060 Windows host): checksums and
  `verify_desktop_artifacts.ps1` passed for both variants, with the runtime
  audit recovered from each portable (payload hash equals the build metadata).
  Payloads hold only `backend`, `client`, `settings/.env.example` (empty
  `HF_TOKEN`) and the manifest: no Studio module, `.env`, database, log, PDB
  or checkpoint. Packaged portable smoke: CPU ready at 17.1 s, CUDA at 36.4 s;
  health, index, close and removal of backend, listener and contract files
  passed. CPU MSI lifecycle (elevated, maintainer-approved UAC): the published
  4.0.0 MSI installed and ran (seed set to 4011), the 4.0.1 MSI upgraded it in
  place (one product registered, 4.0.1; the app reported 4.0.1 with seed 4011
  and 4 catalogue models), and uninstall removed the product and install
  folder while keeping `%LOCALAPPDATA%\XREPORT\data`. The test data root was
  removed afterwards.
- Publish-phase blocker found and fixed: since `63604084` the verifier read
  the runtime audit only from ignored `runtimes/cache`, so the approval run
  would fail on a fresh checkout. The audits now live beside the approval
  manifest (`validation/runtime-<variant>-4.0.1.json`) and the approval
  phase passes them with `-RuntimeAudit`; checked locally with the cache audit
  removed (fails without, passes with).
- Limits observed: the per-version runtime extraction under
  `%LOCALAPPDATA%\XREPORT\runtime\<variant>\` is not pruned on upgrade (the
  4.0.0 CPU copy, about 0.9 GB, remained); the `.sha256` files use CRLF line
  endings, so `sha256sum -c` needs `tr -d '\r'` (the project verifier accepts them).
- Not run: the study-export filename in a browser (unit-tested formatting
  only), PostgreSQL integration (CI covers it), real model generation or
  checkpoint import in a package, CUDA MSI lifecycle, GPU-less CUDA fallback,
  Studio training (`ISSUE-007`). Approved by the maintainer in chat on
  2026-11-25; the [approval manifest](validation/approved-release-manifest.json)
  binds the eight SHA-256 hashes.
- Publication: approval-phase run 45657287992 (dispatched from `main` at
  `c434cf0d`) passed package re-verification against the committed audits,
  portable smoke, asset-set validation and the manifest check, then failed
  creating the release with HTTP 403 "Resource not accessible by integration"
  even though its token had `contents: write` (the same settings published
  4.0.0); re-running it failed the same way. With the maintainer's approval,
  the release was created with the maintainer's `gh` CLI from the existing
  tag and the eight locally re-verified files. The large uploads needed a
  stable connection, so the release was published on 2026-11-27 as
  [v4.0.1](https://github.com/CTCycle/XREPORT-radiological-reports-generator/releases/tag/v4.0.1)
  (latest). All eight GitHub asset digests equal the manifest hashes, the tag
  resolves to `db4dc4e0`, and anonymous downloads return the expected files
  and sizes.
- Workflow 403 cause (diagnosed 2026-11-30): GitHub refuses a workflow's
  `GITHUB_TOKEN` a release whose target commit has different
  `.github/workflows` files from the commit the run started on, because that
  case needs `workflows: write`, which `GITHUB_TOKEN` can never hold. The 4.0.1
  run started at `c434cf0d`, whose `desktop-release.yml` differs from the
  target `db4dc4e0` (the manifest-path fix), so it was refused. The 4.0.0 run
  started at `96ed6794`, whose workflows matched its target `a01e7949`, so it
  succeeded. Fix before the next release: give the publish step a token with
  `contents` + `workflows` write, or avoid workflow edits between the source
  and approval commits.

## Web application E2E audit (2026-11-18, `develop` at `f429e655`)

- Verdict: **hold release for this configuration.** Research-draft generation
  works mechanically; training does not start in the tested Studio runtime.
  Scope: built Inference and Studio frontends on Windows (in-app browser and
  installed Chrome via the repository's Playwright infrastructure), fresh SQLite
  roots, CXRMate Multi TF copied from an existing cache, the checked-in S27
  synthetic dataset. Chrome supplied the fixture path in place of the folder
  picker; upload, matching, processing, validation, training and persistence
  used the real services. No source changed. Existing suites: Inference and
  Studio UI 28 passed, dataset workflow 5 passed (some use seeded or intercepted
  data).
- PASSED: fresh migrations and navigation in both apps; catalogue search and
  model-constrained file admission; persisted outputs for single, independent
  (two reports) and study (one report) modes; edit/save/reload and real TXT
  download; 8/8 image-report matching, rejection of a CSV without `text`,
  viewer; split `0.25` build (6 train / 2 validation) with correct statistics
  (104 words, 32,768 pixels); custom preset duplicate/save/restart/export
  (838-byte JSON); restart persistence of the edited report, processed dataset,
  preset and validation report.
- FAILED / open (tracked as `ISSUE-006` to `ISSUE-010` in the status ledger):
  1. High: 64x64 synthetic images produced "Normal chest radiograph" and an
     invented prior-CABG history, saved as succeeded and exported as TXT
     without a research-only marking. The page warning exists but the export
     carries none. Establishes a missing safeguard, not model accuracy.
  2. High: Studio training job `ffab3c23` was admitted then failed at epoch 0
     with `ModuleNotFoundError` for a Keras `base_image_preprocessing_layer`
     module; no metrics or checkpoint. A standalone import in the same
     environment failed identically (incomplete Keras install; compare the
     2026-11-04 launcher probe-retry change). The official launcher repair
     was not run, so this is established only for the direct browser launch.
  3. Medium: a combined study report shows "Image 1 / first filename" in the
     Reports card and exports as `xreport-<first image>.txt` without study
     provenance (export uses the current viewer image).
  4. Medium: split `0.9` was submitted despite min/max and surfaced raw HTTP
     422 JSON in the Data Source area away from the field.
  5. Medium: browser-mode **Upload Image Folder** opens a server-side Windows
     Forms dialog on the backend host. In the in-app browser it showed
     `Desktop - 27 images` and no chooser (consistent with the 2026-11-11
     "disabled at Opening folder picker" observation). An ordinary interactive
     Windows pick remains unverified.
  6. Low: before the first validation run the results icon is labelled "Open
     validation route" but opens the Validation Report dialog.
- UNTESTED: fresh managed-model install/update, provider access, long-job
  cancellation terminal status (cancel returned the UI to a usable state),
  clipboard contents, checkpoint resume/evaluation/export and cross-app import
  after a successful training, preset re-import and in-use editing, successful
  PostgreSQL switch, screen-reader, cross-browser/device and packaged desktop.
- Remediation order: (1) protect report output (flag or decline unsuitable
  inputs; carry research status, source ids, view count and model revision in
  exports and copies; keep separate/combined distinguishable in history);
  (2) restore and gate Studio training (verify launcher repair, surface
  readiness before admission, then require a real epoch and checkpoint and
  re-run resume/evaluation/exchange); (3) field-level dataset errors and a
  browser-usable folder selection flow; (4) close the untested gaps above.
- Evidence retention: the untracked screenshots and narrative report were
  removed after these outcomes were recorded; no per-run archive is kept.

## Web application E2E follow-up (2026-11-11, `develop` at `5e2b9932`)

- Scope: real-browser review of XREPORT Inference and Studio on isolated local
  SQLite roots, plus the existing Playwright browser suites. No product code
  changed; the temporary runtime was removed after the run.
- Test references: [Inference UI](../../app/tests/e2e/test_angular_ui.py),
  [Inference API/settings](../../app/tests/e2e/test_api_inference_settings.py),
  [Studio UI](../../app/tests/e2e/test_studio_ui.py),
  [dataset workflow](../../app/tests/e2e/test_dataset_workflow.py),
  [folder selection](../../app/tests/e2e/test_preparation_filesystem.py),
  [file uploads](../../app/tests/e2e/test_upload_api.py),
  [training API](../../app/tests/e2e/test_training_api.py), and
  [Studio-to-Inference exchange](../../app/tests/e2e/test_studio_inference_exchange.py).
- PASSED: Inference UI/settings E2E, 25 cases, and Studio UI/dataset/filesystem/
  upload/training E2E, 27 cases, were run with the installed Chrome channel and
  the correct Studio profile. Manual browser checks covered model catalogue
  filtering/selection and gated access, report empty state and filters, settings
  persistence/reset and failed database probe, Studio architecture preset save
  and reload, validation messages, and help/notification states. The 8-row
  non-clinical CSV uploaded and rendered as 8 rows × 2 columns.
- PARTIAL: In the hidden in-app browser, Studio's **Upload Image Folder** control
  remained disabled at “Opening folder picker…” and no OS dialog surfaced. The
  folder could not be selected, so this run did not complete load/process/train.
  Existing Studio E2E cases route-mock `/api/preparation/folder/select`; verify
  this path through the normal foreground launcher before treating it as a
  product defect. The small CSV showed 0% progress for about two minutes before
  settling; attribution to the app versus browser automation is unknown.
- TEST DEFECT: Inference finished 25 passed / 1 failed. The responsive case at
  `test_angular_ui.py:736` uses `.model-card` index 1; with the E2E custom model
  listed first, that index is the already-selected default model. The test
  failed twice expecting its dismissed notice to reappear. Manual selection of
  the same model kept it dismissed; selecting CheXOne displayed its notice.
  Select a known different model by accessible name or reset the fixture.
- UNTESTED: The Studio-to-Inference exchange test skipped because the pinned
  encoder and DistilBERT tokenizer are absent under `data/models`. No real
  model download, generation, training, checkpoint exchange, or long-running
  cancellation/recovery was run. The keyboard/semantic smoke and route matrix
  passed; no screen-reader review was performed. The 280×320 and 320×640
  captures show limited first-screen workspace despite no horizontal overflow.
- Follow-up priority: verify the folder picker through the foreground launcher;
  run the real-weight exchange journey when pinned assets are available; make
  the model-notice browser assertion select a named, non-selected model; review
  compact-height layout and small-file upload progress if the slow 0% interval
  reproduces outside this automation session.
- Screenshots were captured and reviewed during the audit, then removed after
  recording these durable outcomes; no per-run image archive is retained.

## Launcher cleanup and uninstall (2026-11-04 performance follow-up, working tree)

- Scope: existing `ClearCache`, `RemoveAllData`, `RemoveLogs`, desktop artifact removal, and `Uninstall` actions retain their validated roots, process checks, confirmation, and MSI selection. Cleanup now counts or deletes with a streaming .NET traversal after target-root validation; output groups counts by target and `-Verbose` lists individual paths. Reparse points remain protected and independent targets continue after errors.
- PASSED (Windows): focused `test_launcher_cleanup.ps1`, including a 1,024-file nested fixture, read-only counts, preserved `.gitkeep`, verbose path reporting, grouped default output, missing and outside-root targets, locked-file strict failure with independent sibling cleanup, per-app data boundaries, uninstall cache-target exclusion, and mocked MSI discovery/uninstall. Final launcher dry runs exited 0: `ClearCache` counted 37,281 entries in 22.70 s, `RemoveAllData -App Xreport` counted 8 in 1.04 s, and `Uninstall` counted 106,096 in 48.44 s. All reported zero failures and made no changes.
- Benchmark (single run, same host, fixture creation excluded): baseline 1,120-entry preview/counting plus deletion was 82.53 s; optimized was 1.77 s (46.6×). Counts matched at 1,120. The real checkout `ClearCache -DryRun` was 22.70 s versus the earlier 132.78 s observation; use the isolated fixture as the controlled comparison because real cache state affects elapsed time.
- NOT RUN: destructive cleanup against repository or profile data, full `run_tests.bat`, real MSI uninstall, or MSI install/upgrade. Junction creation was denied by this host, so the updated junction behavior was not exercised here; MSI execution remains mocked.

## Release 4.0.0 (2026-10-28, `develop` at `aaba4725` plus documentation commits)

- Scope: major release marking the Inference/Studio split. Only XREPORT Inference is packaged; Studio stays repository-run. No new features beyond `develop`; the changelog is [CHANGELOG.md](../../CHANGELOG.md).
- PASSED (Windows, source mode): full backend unit and integration collection 383 passed, 6 PostgreSQL skipped, 2 failed (below); 121 Angular unit tests in three projects; both Angular builds, both lint targets and the built-server test; Ruff; Studio live e2e 27/27 and Inference live e2e 26/26 on a clean resource directory (CXRMate custom-checkpoint debris in the shared `data` folder made one responsive-layout case fail on the first run: it expected a model notice on the first selected model). Hosted CI on `develop` passed for each of the last five commits.
- Findings: (1) `run_tests.bat` reported the 13 Studio browser cases failing with connection refused on port 8013 although its live-server phase passed; the same cases passed 27/27 with the Studio servers started by hand, so this is a runner race and not a product defect, left unfixed. (2) `test_app_lifespan_uses_returned_settings_for_state_and_health` fails while a live backend owns `data/` and passed alone (50 passed with the packaging-boundary suite). (3) Local Pyright with the Studio environment reports 14 errors in Studio modules and two Inference lines that hosted CI does not; CI remains the reference and the local drift (library stubs) was not resolved. (4) The local `data/` copy of the CXRMate Multi TF snapshot had `modelling_multi.py` modified (18480 bytes against the recorded 17211) before this session's runs; the installer's integrity check rejected it with `integrity_failed` and the catalogue showed the model as runtime unavailable. The check worked as designed; the snapshot needs a repair (re-download), which was not performed. (5) Unknown `/api/*` paths in the packaged build return the Angular index with HTTP 200 rather than 404 (observed for Studio endpoints, which are absent); not changed in this release.
- Packages: CPU and CUDA portable and MSI built locally from a clean tree at `e0a9be80`/`00696363` with `BuildDesktopRelease -Version 4.0.0` (CPU 350 MB portable, 348 MB MSI; CUDA 2.03 GB portable, 2.03 GB MSI). `verify_desktop_artifacts.ps1` and `smoke_desktop.ps1` passed for both variants. Independent checks: the PyInstaller module tables (`PYZ`/`PKG`) of both builds contain no `xreport_studio` entry (it appears only in the spec's exclude list); the extracted CPU runtime has no Studio-named file; the running CPU portable reported `version 4.0.0`, served the Inference catalogue (4 models) and returned only the Angular index for `/api/training`, `/api/preparation`, `/api/upload` and `/api/validation`.
- Screenshots: README figures were recaptured from running applications (Playwright against the real servers, 1440 px, dark theme, 1.5x). Inference used CheXOne generating on a CC0 chest radiograph; Studio used a 12-record synthetic fixture (the CC0 radiograph with brightness/rotation variants and synthetic report text), processed with the DistilBERT tokenizer and trained for two epochs with the compact preset. The capture stimuli and workflow are recorded here; temporary PNGs were removed after the README update.
- Not run: MSI install, upgrade and uninstall (needs elevation), packaged inference with a model, packaged checkpoint import, GPU-less CUDA fallback, PostgreSQL, MedGemma (gated), a fresh batch-report walkthrough in the browser (covered only by the Angular and Playwright suites above), and the Studio Standard (CPU) profile.
- Release artifacts: tag `v4.0.0` at `a01e7949` built both variants in workflow run 40742944678 (in-workflow audits and portable smoke passed). The artifacts were downloaded and re-checked locally: the embedded runtime audit of each portable matches its build metadata, and the packaged portable startup smoke passed for CPU and CUDA. The maintainer approved them in chat on 2026-10-28 and the approval manifest binds the eight SHA-256 hashes. Published 2026-10-28 by the approval phase (run 40766474090) as [v4.0.0](https://github.com/CTCycle/XREPORT-radiological-reports-generator/releases/tag/v4.0.0): eight assets whose GitHub digests equal the manifest hashes. The tag resolves to `a01e7949`; `main` and `develop` both contain the approval and runtime-audit commits (an earlier approval-phase run failed because the runtime audits committed from the local builds did not match the CI artifacts; they were replaced with the audits recovered from the CI portables). Installation from the published assets was not repeated beyond the packaged portable smoke on the identical CI artifacts.
- Local packaged smoke timings: CPU reached the backend-ready contract at 21.669 s and closed at 22.489 s; CUDA reached it at 38.394 s and closed at 39.126 s. Health and the frontend index passed for both. Backend process, listener, session, and readiness files were removed; no data root was retained and native WebView acceptance was not part of these receipts.

## Database separation (2026-10-27, `develop`)

- Scope: per-application ORM schemas, Alembic streams, version tables and settings rows; ownership guard; profile-aware database initialization; Settings → Database schema status. There is no conversion of shared-schema databases.
- PASSED (Windows, source mode):
  - backend unit suite (305), Pyright on the changed backend modules, and Ruff with no new findings;
  - both Angular builds, lint, and 101 Angular unit tests;
  - Studio e2e 26/26 against a live Studio;
  - Inference e2e passed 21/26; 4 failures are pre-existing stale expectations (three browser cases expect 4 Settings tabs instead of the current 5, one API case expects a removed `features` settings field) and one font-request abort passed on rerun against a live XREPORT Inference.
- PASSED (live):
  - each application created only its own tables at its own head;
  - cross-application test and switch were refused with the active configuration retained;
  - SQLite switching kept settings per database;
  - a real 1-epoch Studio training was exported (553 MB), imported into XREPORT Inference, and generated one report that was saved to history;
  - Studio data persisted across a restart.
- NOT RUN: PostgreSQL (the user chose to skip it), the packaged desktop build with the narrowed migrations bundle, and the launcher's `Initialize database` menu path (`initialize_database.py --app xreport|studio` was run directly on a scratch resource root and refused a mismatched `XREPORT_APP`).

## Browser validation plan (2026-10-24, run `xr-20261024-01`)

- V00–V03 passed on Windows against source `04820a7fdda5d9a36072fc0f54163037d366f894` and isolated SQLite roots. Hosted CI run [40114328827](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/40114328827) passed; local XREPORT and Studio builds/lints and all 79 Angular tests passed. The XREPORT live Chromium UI suite passed 17/17. The Studio runner preview could not bind its test URL (`8013`), so the same 7 Studio UI cases were run directly against the official Studio launcher and passed 7/7.
- V01 verified simultaneous XREPORT/Studio launch, isolated profile routes and databases, independent theme preferences, and fail-closed duplicate-resource-root locks. V02 verified Studio seed persistence across reload, XREPORT database-candidate apply/revert, and restored the original SQLite path across an official launcher restart.
- V03 used synthetic files only. The clean CSV loaded 8/8 rows; malformed and missing-text CSVs were rejected; partial matching required explicit confirmation and imported 7/8 rows. The viewer navigated records and retained the full long source path in its title while truncating the displayed cell. The S23 browser cleanup case now creates its own deterministic PNG/CSV fixture under `tmp_path` instead of depending on an ignored `s27` directory; focused Studio Chromium run passed 1/1.
- V04 processed the clean synthetic 8-row source to 7 train/1 validation rows, generated pixel/text/image statistics, and reopened the saved report after a page reload. A missing synthetic image was rejected before job creation. The UI accepts validation splits through `1.0`, while the backend schema caps them at `0.5`; a split of `1.2` produced the backend's typed 422. This is an open UI finding, recorded as `ISSUE-003`; no production code was changed. The scoped result and finding are recorded here.
- V05 is `BLOCKED`: the Standard CPU profile and local tokenizer are usable, but the pinned BEiT encoder is absent at `data/models/XRAYEncoder`. No weights were fetched. V06 and V07 are `BLOCKED` on the UI-trained V05 checkpoint.
- V08 is `PARTIAL` on XREPORT source `9b298c54`: the UI rejected a lone `.keras` file and a four-core manifestless ZIP with typed HTTP 400 responses before job admission, and the catalogue remained at zero custom checkpoints. The import dialog copy now matches the exchange contract; checksum/version/conflict paths, positive import, cancellation and restart recovery require a V05 checkpoint.
- V09 is `PARTIAL` on app source `9b298c54`: validation and dataset-processing jobs completed, the UI recovered after one interrupted validation poll, and both apps remained healthy when the other app alone was stopped and restarted. The short validation finished before the DELETE arrived, so live cancellation and duplicate-start refusal remain unverified.
- V10 is `PARTIAL` on app source `9b298c54`. The in-app Chromium review covered all seven primary routes across both profiles at 1440×900, 1024×720, 390×844, and 320×640; the document root stayed within the viewport. At 320px, Studio's dataset table clips the `Rows` column (`x=302–336` in a 320px viewport), recorded as `ISSUE-005`. Viewer, validation, and five-step training dialogs were reachable; XREPORT's report history was empty and model generation/import remained gated. Keyboard focus return, disabled controls, and theme switching were reviewed. The Browser tool could not emulate `prefers-reduced-motion`; screen-reader speech and model-dependent positive paths remain unverified.
- V11 passed on exact code/test SHA `e8ad7bedd776800ee3099239d6b257ee4d5cd0c6` (`develop`): hosted CI [40122131254](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/40122131254) passed; live Chromium suites passed XREPORT 18/18 and Studio 14/14; 54 affected checkpoint/job unit tests, 79 Angular tests, and 9 built-server tests passed. Both Angular builds and both app lint targets passed. Pytest collected 331 Python cases; the full Python collection was not executed locally. V05–V07 remain blocked by the absent pinned encoder and dependent UI-trained checkpoint.
- Gate map for this campaign (the exact runtime SHA is shown; `PARTIAL` retains any recorded finding or limit):

  | Gate | Status | SHA / branch | Evidence and limit |
  | --- | --- | --- | --- |
  | V00 | `PASS` | `04820a7f` / `develop` | Hosted CI 40114328827; builds, lints, 79 Angular tests; XREPORT Chromium 17/17; Studio Chromium 7/7 against official launcher after runner preview 8013 failed. |
  | V01 | `PASS` | `04820a7f` / `develop` | Isolated dual launch, profile routes, theme independence, duplicate-root locks; no package scope. |
  | V02 | `PASS` | `04820a7f` / `develop` | Seed and database-candidate persistence across reload/restart; isolated SQLite only. |
  | V03 | `PASS` | `04820a7f` app UI; `919e3b61` S23 harness | Synthetic upload/matching/viewer paths; self-contained S23 focused browser test 1/1. |
  | V04 | `PARTIAL` | `04820a7f` / `develop` (product code; live UI) | Processing and all validation metrics pass; UI/backend validation-split bounds mismatch is open as `ISSUE-003`. |
  | V05 | `BLOCKED` | `919e3b61` / `develop` | Pinned encoder absent; no model weights fetched. |
  | V06 | `BLOCKED` | `9b298c54` / `develop` | Requires a V05 UI-trained checkpoint for format-2 export/import. |
  | V07 | `BLOCKED` | `9b298c54` / `develop` | Requires V06 imported custom model for real XREPORT inference. |
  | V08 | `PARTIAL` | `9b298c54` / `develop` | UI lone-`.keras` and manifestless four-core ZIP rejected before job; no custom entry. Further archive cases depend on a V05 checkpoint. |
  | V09 | `PARTIAL` | `9b298c54` / `develop` | Job completion, transient-poll recovery, and app-scoped stop/restart verified. Cancellation arrived after completion; duplicate-start refusal is unverified. |
  | V10 | `PARTIAL` | `9b298c54` / `develop` | Seven routes × four viewports across both apps; no document-level horizontal overflow. Studio `Rows` values clip at 320px (`ISSUE-005`). Reachable modal, keyboard, disabled-state and theme checks passed; reduced-motion emulation and screen-reader output were unavailable. Positive checkpoint/report paths remain blocked by V05. |
  | V11 | `PASS` | `e8ad7bed` / `develop` | Exact-SHA CI 40122131254; live Chromium 18/18 XREPORT and 14/14 Studio; 54 affected contract/job units; Angular 79/79 and Node 9/9; both builds and both lints. 331 Python cases were collected, not all run locally. V05–V07 remain independently blocked. |
- Per-run logs and screenshots were temporary; the outcomes and limits are recorded in this ledger. V00–V10 changed no production code; V11 adds a live UI regression for manifestless checkpoint import. The campaign ledgers now reflect current `develop` evidence separately from release/package evidence.

This ledger summarizes current validation gates, release evidence, and known
scope limits. The [project status ledger](project_status_ledger.md) owns
component status and active issues; architecture and workflow documents own
their respective contracts. This is not a per-run archive.

Validation here means technical software evidence for a stated scope. It does
not establish clinical validity, diagnostic performance, regulatory approval,
or suitability for patient care.

## Shim and legacy cleanup (2026-10-23, `develop` at `25561838` plus working tree)

- Scope: remove the browser theme-storage migration, manifestless/v1 checkpoint
  imports, Studio data-copy utility, its launcher action, and the old single-case
  inference-validation CLI path. Alembic history was not changed.
- PASSED (Windows): 300 XREPORT Python tests, 3 skipped; 26 Studio E2E tests;
  72 Angular tests; 9 built-server Node tests; Pyright; focused Ruff excluding
  existing complexity checks and ESLint on changed files.
  The app-lifespan lock test was deselected while the live backend owned its
  resource root, then passed alone after the services stopped.
- The inference draft E2E now waits for the asynchronously selected model to
  enable multi-image input before supplying two files. The earlier live
  checkpoint import used format version 1, so current version 2 live and
  packaged import remain unverified.
- Whole-project lint still reports complexity in the retained inference
  validation helpers and three array-type issues in the untouched inference
  draft spec.

## Persistent inference draft editing (2026-10-23, develop)

- Scope: XREPORT inference and report review. Successful job results expose the
  persisted request ID; the inference draft loads canonical history before
  enabling edits, saves only changed report rows, retains the original generated
  output, and links to Reports for recovery. Study-level output maps to its one
  persisted row. No Studio or persistence-schema changes.
- PASSED (Windows): Angular client suite, 13 files and 73 tests, using a
  temporary one-worker Vitest configuration after the default worker run hit a
  Windows temp-directory rename (`EPERM`). `npm run build` passed. Focused
  inference backend module: 21 passed, 1 deselected. History CRUD API E2E: 1
  passed. Browser edit/save/navigation/reload E2E: 1 passed, using a seeded
  SQLite history record and an intercepted deterministic generation job.
- The inference backend module's existing
  `test_inference_api_returns_conflict_for_a_degraded_public_model` was
  deselected after its Windows `TestClient` run hung; this is an environment
  limitation, not a confirmed product failure. Real-provider generation was
  not exercised in this campaign. The browser run validates persistence and
  recovery through the real history API, not model output quality.

The v3.2.1 candidate at
`1a15d24cb07fecbf66601940752a164c47972fc7` passed hosted CI run
[39667709442](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/39667709442).
That run passed backend unit tests, Ruff, Pyright, the PostgreSQL persistence
contract, retained API E2E, client build/server, lint, and client unit tests.
The candidate repairs upgrades from published database revisions
`f48a7c2e91b6` and `e91a4f6c2d73` and retains the v3.2.0 browser theme
preference. Its 16 focused database-initialization tests, four version/OpenAPI
tests, 65 client unit tests, and both lint gates pass locally. Current-source
navigation and seed persistence across a launcher restart passed with isolated
resources, with backend version 3.2.1. Official packages remain unverified.
Live authenticated PostgreSQL switching remains unverified.
Removed the ignored `.scratch-db-config-tests`, `.scratch-db-switch`, and
`.scratch-openapi` directories after consolidating their durable outcomes in
the existing ledgers. Unresolved scopes and their reasons remain recorded
there without retaining a separate capture archive.

## Application split (2026-10-23, branch `feature/split-studio`)

- Scope: XREPORT / XREPORT Studio separation, `.xreportckpt` exchange, Studio launcher, migration script.
- PASSED (Windows, source mode): backend unit + integration suite (including new profile, exchange, lock, migration, packaging-boundary and launcher tests); Ruff and Pyright on `app/server`; client build for both Angular projects, lint, and 66 unit tests; XREPORT inference/settings API e2e and `test_angular_ui` (23 tests) against a live XREPORT; Studio upload/training/dataset/preparation API and UI e2e (19 tests) plus `test_studio_ui` (7 tests) against a live Studio; both servers running together with isolated data folders; app-scoped kill; stale-build rebuild of only the changed project.
- PASSED (live, negative paths): import of a lone `.keras`, a traversal archive, a legacy archive without the encoder installed, and a crafted archive with a broken model were all rejected with explicit errors, with no checkpoint registered and the staging folder removed.
- PASSED (live, real model): with the encoder and tokenizer installed in a disposable data root, a tiny checkpoint registered in Studio was exported with the bundled encoder, downloaded, and imported into a separate XREPORT data root without an encoder; the model became `ready`, a report was generated from a synthetic image, history survived a restart, a repeat import returned `already_imported`, a mid-flight cancel and a mid-import process kill left no checkpoint, and the next start removed the staging folder. The checkpoint came from Studio's model builder, not from a UI training run.
- NOT RUN: Studio journey through the UI with real training, cancel/resume and evaluation; import into a packaged CPU or CUDA build; package contents audit; migration of real data; `run_tests.bat` end to end with the two-server setup.
- Facts versus claims: the XREPORT bundle isolation and the import-closure result are observed; the claim that packaged builds exclude Studio code follows from the spec and is untested until a package is built.
- PR #9 review fixes: source database configuration is checked before migration (PostgreSQL refusal and configured SQLite path); training/export start is mutually exclusive and deletion holds the job-registration lock. The 41 focused exchange, migration, and job-lifecycle tests, full backend unit suite (272 tests), Ruff, and full backend Pyright passed locally. The initial hosted run failed Pyright on the Keras output conversion; NumPy normalization repairs that error. SonarCloud reported 4.7% duplication, dominated by generated API types; `.sonarcloud.properties` excludes only those two generated files from duplication checks. Hosted CI passed at `0121c6b4` in [run 39931654917](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/39931654917): backend unit tests, Ruff, Pyright, PostgreSQL persistence, both profiles' retained API E2E, both client builds, built-server tests, client lint and unit tests. SonarCloud and GitGuardian also passed.

## Release 3.3.0 smoke (2026-10-22)

- Scope: source launcher on develop plus the portable-Node recovery fix from draft PR 8 (cherry-picked; hosted CI on the PR passed). Backend unit suite (232), integration/backend suites (4 passed, 3 skipped), Ruff, client lint, 65 client unit tests, production client build, and PowerShell parse check passed locally.
- Official `Launch` with isolated resources served `/api/health` (version 3.3.0 after bump, SQLite, Alembic head `42c8e1f7b0d3`), `/`, `/dataset`, `/training`, `/settings`, and `/api/inference/models` with HTTP 200 and the port closed afterward.
- Full standard runner on 3.3.0 (2026-10-22): 278 passed, 3 skipped, 2 failed in the Python phase; 65 client unit tests and 18 Angular browser E2E passed. Failure 1 (`S23`, missing `s27` fixtures) is `BLOCKED` by environment. Failure 2 (request-drain gate test) was a test defect: an earlier Playwright test left a running loop, so `asyncio.run` raised; the test now runs on a clean thread and passes in isolation, and the full runner rerun afterward (2026-10-22) passed it: 279 passed, 3 skipped, 1 failed (`S23`, same missing-fixture `FileNotFoundError`, `BLOCKED`); 65 client unit tests and 18 Angular browser E2E passed (`PASSED`).
- Real `Launch` (isolated resources): health 3.3.0 and all routes returned 200; `/training` rendered in the in-app browser with no console errors. `KillProcesses` reported a failure stopping PID 21860 but ports 5003/8003 were clear afterward Root cause reproduced: `Stop-XReportProcesses` checked for survivors immediately after `taskkill`, before the process finished exiting. Fixed in `setup_and_maintenance.ps1` with a bounded wait (up to 5 s). Retest: `Launch` then `KillProcesses` exited 0, a second call reported nothing to stop, and ports 5003/8003 had no listeners (`PASSED`). Rendered `/dataset` and `/inference` loaded in the in-app browser after the startup splash with no console errors.
- Superseded shim-removal suite logs (full suite PASS) were consolidated here and deleted.
- Live E2E on `develop` at `a442133` plus the working-tree fixes (2026-10-22, isolated resources, source `Launch`, 3.3.0): restoring the git-history `s27` fixture pack (now maintained in `app/tests/fixtures/s27`) cleared the S23 block, and the S21/S23 dataset UI/API and S15 filesystem E2E (6 tests) passed against the live app (`PASSED`). A scripted API journey then ran upload, load (8/8 matched), processing, a real 2-epoch training job (checkpoint `ready`, val_loss 3.95), dataset validation (image/text statistics), checkpoint evaluation (accuracy 0.71, BLEU 0.158), and custom-checkpoint inference on `cuda:0` with a saved history entry (all `PASSED`; synthetic 64x64 data, not quality evidence). The in-app browser rendered `/reports` and `/training` with the new session, checkpoint, and datasets and no console errors. `KillProcesses` then relaunch on the same resources kept the checkpoint, history, and processed datasets, with ports clear after each stop (`PASSED`).
- Environment finding: training loads the pinned BEiT encoder (`microsoft/beit-base-patch16-224`, `f02e8f77`) with `local_files_only`; on a machine without `models/XRAYEncoder` the job fails with a generic "couldn't connect to huggingface.co" message. This was an environment prerequisite, not a code defect; the encoder was downloaded with user approval for this run and removed afterward. Not changed in code; a clearer offline-encoder message is a possible improvement.
- Not re-run: live PostgreSQL switching, packaged-artifact smoke before publication, GPU-less CUDA fallback, MedGemma (`BLOCKED`, gated access). Existing limits in the gate map still apply.

## Release 3.3.1 patch (2026-10-22)

- Scope: patch over 3.3.0 containing the `KillProcesses` exit-wait fix and the request-gate test fix; no application, API, or UI changes. Backend unit suite (232) and Ruff passed locally; the 3.3.0 live E2E and launcher lifecycle evidence above covers the same source apart from the version bump (`PASSED`).
- Packages: tag `v3.3.1` at `7402615` built CPU and CUDA MSI and portable artifacts in workflow run 39810518968 (in-workflow runtime/MSI audit and packaged portable smoke passed). The artifacts were downloaded and re-verified locally with `verify_desktop_artifacts.ps1` and the packaged portable startup smoke for both variants (backend ready, frontend index served, clean process/listener shutdown; `PASSED`). Runtime audits were recovered from the portable payload manifests.
- Not run: MSI install, upgrade from 3.3.0, and uninstall (needs an elevated per-machine install; manual check required), packaged CPU/CUDA inference, GPU-less CUDA fallback, live PostgreSQL switching (`NOT RUN`). README screenshots were audited and left unchanged.

## Desktop runtime audit receipts

The recovered Windows x64 runtime audits use format 2. Payload hashes below identify the embedded runtime payload, not the full portable/MSI release artifact. The current approval manifest contains the published artifact hashes; the 4.0.1 audits are tracked beside it because the approval phase verifies against them.

| Version | Variant | Audited UTC | Source commit | Files | Payload bytes | Payload SHA-256 |
| --- | --- | --- | --- | ---: | ---: | --- |
| 3.3.0 | CPU | 2026-10-22 09:14:38Z | `70957f61e853de1143f9d936e1ac7614c91d0f16` | 6,761 | 1,144,491,705 | `2eca5521d9d8125f8776a56deacf9458b9142f69ed29fcdefb9770bbc2212915` |
| 3.3.0 | CUDA | 2026-10-22 09:16:19Z | `70957f61e853de1143f9d936e1ac7614c91d0f16` | 6,786 | 3,218,311,201 | `f037a1cb19cb2f578ee8b000f69eb0027fd6573346a04d930d83975e7e5731c4` |
| 3.3.1 | CPU | 2026-10-22 16:09:36Z | `740261541374cec45e91e6170b9cb283331f8a8a` | 6,761 | 1,144,491,705 | `48f4ee6a956ad24605f883b1a9a7ba5960f08b6f08a055db7b00578b977d98f9` |
| 3.3.1 | CUDA | 2026-10-22 16:09:17Z | `740261541374cec45e91e6170b9cb283331f8a8a` | 6,786 | 3,218,311,201 | `3cf34bf81f6e4174cffa561e6abf5f2492e987d452aafb7a232d69340a944b3f` |
| 4.0.0 | CPU | 2026-10-28 18:18:53Z | `a01e7949962c4fc214b40d5178cee72470ed7673` | 5,698 | 933,729,093 | `22c551e1090ea0c377ec000defbdbfa79850402eb9912e25c2ac4100b9902bdc` |
| 4.0.0 | CUDA | 2026-10-28 18:19:40Z | `a01e7949962c4fc214b40d5178cee72470ed7673` | 5,723 | 3,007,548,589 | `67f5a3dfc29a34628c72f601baaabc945512519d9f006d2b84e66293fe43de03` |
| 4.0.1 | CPU | 2026-11-25 11:32:36Z | `db4dc4e08d6a729e2e8b9f61b2e62c16dd283a81` | 5,698 | 933,731,768 | `6232621937b4ec300d83926b7e7a4924ee638a11cd5a1f9f550fcb742b06feae` |
| 4.0.1 | CUDA | 2026-11-25 11:33:46Z | `db4dc4e08d6a729e2e8b9f61b2e62c16dd283a81` | 5,723 | 3,007,551,264 | `c9945972e7bfad48a0d5e4c87f5634c64c91c30e8bdfaf4747af6e1b5f91c828` |

## Gate map

| Tier | Scope | Current result | Boundary |
| ---: | --- | --- | --- |
| 0 | CI baseline, source readiness, deterministic quality gates, rendered [startup](runtime/startup.md) | `PARTIAL` (`S00` candidate CI passed; current-source navigation and restart persistence passed; focused local migration/version/OpenAPI/client/lint checks passed; official packages remain open; rendered `S02` checks pass) | Candidate commit `1a15d24` passed hosted run 39667709442, including backend unit tests, Ruff, Pyright, PostgreSQL persistence, retained API E2E, client build/server/lint/unit tests. The official launcher used isolated resources on ports 5003/8003; Inference, Reports, Dataset, Training, and Settings loaded; seed `317` survived navigation and restart; backend version was 3.2.1, SQLite integrity passed, and Alembic reached `42c8e1f7b0d3`. CPU/CUDA packages and package smoke are still open. SonarCloud is excluded because the available plan does not support this repository's over-50k LOC analysis. |
| 1 | UI state, settings, jobs, [persistence](architecture/persistence.md), filesystem controls | `PARTIAL` (`S10`–`S15`; database runtime switch partial) | The v3.2.1 candidate restores the browser theme preference to database settings when the released database has no saved value; client unit tests cover import and stale-copy removal. SQLite migration tests cover both revisions from published v3.2.0 and preserve settings/data. Successful authenticated PostgreSQL connection and UI activation remain unverified; live PostgreSQL testing was deferred on 2026-10-21. Broader Tier 1 workflows retain their existing limits. |
| 2 | [Dataset, training, and evaluation workflows](operations/workflows.md) | `PARTIAL` (`S20`–`S28`) | S23 passed with the non-clinical synthetic fixture now kept at [`app/tests/fixtures/s27`](../../app/tests/fixtures/s27). Other workflows use synthetic or small datasets; this is not representative-data or clinical-quality evidence. |
| 3 | Catalogue, installation, browser inference, custom and public [models](runtime/local_inference_models.md) | Complete (`S30`–`S37`; `S35` retired) | `CXRMate-ED` was retired after collapsing distinct fixtures; MedGemma's gated behavior passed, but model access remains blocked. Model quality remains unvalidated. |
| 4 | Heavy providers and Windows desktop [deployment](runtime/deployment.md) | `PARTIAL` (`S40`–`S43`) | `S43` remains partial for broader packaged/live-service ownership; GPU-less CUDA fallback and cross-variant performance remain untested. The v3.2.0 release package scope is recorded below. |
| 5 | Recovery, concurrency, [accessibility](ui/experience.md), performance | `PARTIAL` (`S50`–`S53`) | The S51 deterministic job-admission and harness-contract unit checks passed on the current source; live heavy-worker/GPU contention and hardware metrics remain untested. Browser accessibility checks passed; spoken Narrator/Speech Recap output and packaged performance were not observed. |

Run the Tier 0 sequence in order: `S00 → S01 → S03 → S02`. A failed hard gate
blocks claims about dependent workflows until the current source is repaired
and revalidated. Select the smallest relevant regression set for other changes;
see [testing and quality rules](coding/testing_and_quality.md).

## Current candidate: launcher and Tier 0

- The follow-on compatibility cleanup removed the neutral
  `generation_profile_contract_version` field from validation contract hashes,
  so existing receipts with former hashes are stale and may require fresh
  validation. Launcher cache cleanup now targets only the canonical runtime
  cache; startup documentation reflects that scope. The client replaced
  `openapi-typescript` with pinned `@hey-api/openapi-ts` `0.99.0`, generates
  TypeScript types only, pins Angular tooling to `22.1.8`, and no longer bypasses
  npm peer checks. A clean npm install and dependency tree, generated API types,
  client production build/lint, 64 client unit tests, 18 dedicated Angular E2E
  tests, backend Ruff, and Pyright passed. The full standard runner collected
  252 tests: 245 passed, 3 skipped, and 4 failed. The failures were the missing
  S23 fixture, an S10 browser console 502 (its focused retry could not connect
  to the runner listener), a transient upload request reset (the focused retry
  passed), and the request-drain gate test failing before its body due to
  Windows asyncio loop initialization. The overall end-to-end result remains
  partial. A broader Ruff invocation that included tests reported nine
  complexity/statement-count findings in existing test files; the backend
  source Ruff gate passed.
- On 2026-10-21 the application source dropped its legacy compatibility layers:
  the Alembic stream was squashed to the single current-schema baseline
  `b1e7a2c4d908`, the database-configuration bootstrap stopped reading legacy
  `.env`/`DATABASE_*` values and now creates a default SQLite configuration,
  the former packaged settings-JSON cleanup was removed, and the client no
  longer migrates a browser-stored theme preference into the database.
  Post-change reruns on Windows: backend pytest excluding live-server E2E
  passed 205 cases with 3 skipped, the Angular production build, lint, and all
  64 client unit tests passed, the browser/UI E2E runner passed 18 cases
  against a rebuilt bundle, and the Python browser/API E2E suite passed 43
  cases; its single remaining failure was `S23`, blocked at the time because
  the fixture inputs were absent. Successful launcher
  current-source launcher startup on standard ports and rendered inference UI
  now pass. Current-source restart reuse and a fresh hosted CI run for the
  modified working tree remain open.
- Current working-tree verification on 2026-10-21, based on HEAD
  `ef1ae34ad8e9dc073415e5ec1a0eaec588f81999`: the official launcher started
  the rebuilt bundle and backend on ports `8003`/`5003` with an isolated
  `XREPORT_RESOURCES_DIR`; health and the rendered `/inference` page returned
  HTTP 200. Fresh SQLite integrity was `ok` at Alembic head
  `42c8e1f7b0d3`. The full backend unit suite passed 223 tests, Ruff and
  Pyright passed, client lint passed, all 64 Angular unit tests passed, and
  all 9 built-server tests passed. Local Node was `22.23.1`; the workflow pins
  `22.22.3`. One real local run completed for public CC0 chest-radiograph
  input using CXRMate Multi TF revision
  `330721b9aa5bba201a3eb88eba4dd9a6607f3e7a`; provenance reports
  `cuda:0`/CUDA used and the UI showed Findings and Impression for a public
  [CC0 radiograph from Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg). Catalogue
  status became `ready`, but `validation_status` is still `pending` and the
  receipt is missing, so this is technical execution evidence only.
- The latest [GitHub Actions run for HEAD
  `ef1ae34`](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/39643961325)
  reported two PostgreSQL 16 persistence-contract failures caused by redundant
  reflected parentheses; Ruff, unit tests, Pyright, and the other persistence
  cases passed. The current working tree adds normalization and a regression
  case, and its unit suite passes. The live PostgreSQL contract was not rerun
  after the user deferred PostgreSQL testing; no hosted run can include the
  uncommitted working-tree changes.
- The application-source candidate validated before the legacy cleanup is
  `b98a9b60492b63fb41a904e3cff4815325b8d075` on `develop`; the CI and launcher
  evidence bullets below pinned to that revision. Its
  [Backend And Client Validation run](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/39424015542/job/118631860560)
  passed backend unit tests, Ruff, Pyright, PostgreSQL persistence, retained
  API E2E, client build, built-server, lint, and unit checks. This exact-commit
  CI result complements, but does not replace, the Windows startup checks below.
- `S00` passed: the exact application-source candidate has a successful
  [GitHub Actions run](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/39424015542)
  covering backend unit tests, Ruff, Pyright, PostgreSQL persistence, retained
  API E2E, client build, built-server, lint, and unit checks. SonarCloud is not
  a project gate: the available plan does not support analysis for this
  repository's over-50k LOC, so no Sonar result is required for S00.
- `S01` current-source launch/render passed on 2026-10-21 using an isolated
  `XREPORT_RESOURCES_DIR` on standard ports `5003`/`8003`: backend health and
  the rendered inference route returned HTTP 200, and fresh SQLite integrity
  passed at `42c8e1f7b0d3`. The current backend unit suite also passed the
  non-empty unversioned-database rejection case. Current-source process restart
  reuse remains unverified, so the broader S01 sequence is still partial.
- `S03` passed locally on the current candidate: Ruff and Pyright passed;
  all 191 backend unit tests passed; after `npm ci`, the Angular production
  build and lint passed, as did all 53 client unit tests. The backend test
  commands were rerun with an absolute cache path under `runtimes/cache`.
- `S02` rendered startup and recovery checks passed in Chromium. Both browser
  tests passed: feature requests stayed gated through failed health probes,
  the shell showed progress and unavailable/retry states, retry recovered to
  the workspace, and a later catalogue error remained in-app. Temporary
  screenshots were removed after recording those states here.
- Settings follow-up validated on `ef1ae34ad8e9dc073415e5ec1a0eaec588f81999`:
  the rendered General, Data access, Advanced, and Database tabs were exercised
  in the in-app browser on isolated SQLite resources. Autosaved values survived
  reload and backend restart; bounds rejected out-of-range seed, polling, and
  timeout values; reset restored defaults; and separate SQLite files retained
  distinct settings. A failed PostgreSQL connection probe and an unconfirmed
  database draft left SQLite active and Apply disabled. `/api/settings` exposed
  only the user-facing inference timeout, not the private process policy.
  Four focused browser/API E2E cases and 14 focused client settings specs passed.
- The same revision's full backend unit suite passed (222 tests). An isolated
  `.env` fixture validated defaults, accepted boolean/device/list values,
  rejected invalid boolean/device values and wildcard origins with credentials,
  and exercised allowed and rejected CORS preflights. Empty CORS origins left
  CORS disabled. A SQLite database created at baseline `b1e7a2c4d908` upgraded
  through normal initialization to `42c8e1f7b0d3`; user settings and a dataset
  record were preserved, the former `inference_hf_local_only` and
  `inference_device` columns were removed, and repeat initialization succeeded.
  Backend Ruff and Pyright passed. The ignored local `settings/.env` remained
  read-only; only isolated fixture/source-level environment behavior is
  recorded here. Successful PostgreSQL activation remains unverified; the user
  explicitly deferred that test in the current follow-up, and the separate
  request-drain gate remains unverified.
- The official launcher then completed a full start on isolated ports
  `51873`/`41873` with a disposable `XREPORT_RESOURCES_DIR`. It detected the
  missing frontend build manifest, rebuilt the production bundle, and returned
  HTTP 200 from both the UI root and backend `/api/health`. The launched
  listeners and disposable data were removed afterward, and `settings/.env`
  was restored byte-for-byte. The configured UI port `8003` was still owned by
  the pre-existing repository `serve-built.cjs` PID `37384`; a default-port
  non-interactive launch failed closed and left that process running. Successful
  startup on the standard ports and process-ownership races remain open.
- Launcher behavior passed isolated disposable fixtures: single-package
  cleanup recalculated remaining checksums and release metadata; per-version
  cleanup removed only that version's payloads and stale sidecars; all-version
  cleanup removed matching release artifacts and generated desktop state while
  preserving unrelated files, source fixtures, and user data. A throwing
  `Write-Progress` fallback completed cleanup. Valid, stale-source,
  stale-dependency, missing, invalid, and missing-output frontend manifests
  produced the expected states. The occupied-port non-interactive path failed
  closed; the interactive decline path was exercised with a disposable
  listener and simulated prompt input and preserved that listener.
- `git check-ignore` confirmed the launcher and test-runner cache paths are
  ignored, including `app/client/.angular/cache/`, while allowlisted source
  and `runtimes/cache/.gitkeep` remain trackable. Temporary validation outputs
  now use the ignored runtime cache. The configured
  Windows test runner uses `runtimes/cache` and a per-run pytest base-temp.
  Direct pytest instructions now resolve the absolute cache root; using a
  relative `cache_dir` had placed pytest state under `app/server/runtimes/cache`
  and those instructions were corrected. Launcher cache clear now operates
  only on canonical `runtimes/cache`, and uninstall no longer scans historical
  cache locations. Existing historical cache contents were not modified.

## Current release evidence

- Test-suite consolidation on the uncommitted working tree based on
  `1cc34750dce461408bee513f42015e0dfd7f294a` (2026-10-22) reduced executable
  test sources from 71 to 32 and collected cases from 357 to 355. The full
  Windows runner passed 281 Python tests with 3 skipped and 62 Angular tests
  in 162.86 seconds; the pre-change run took 310.91 seconds and repeated the
  18-case browser suite. The separately focused browser command passed all 18
  cases, and the CI-selected API E2E set passed 19. Integration tests passed
  4 cases and skipped 3; the PostgreSQL contract remains gated in local runs.
  The after timing followed standalone test and build checks that warmed the
  shared caches, so the full-run comparison is observed rather than normalized.
  Hosted CI was not run, and no production source was changed.
- v3.2.0 was [published](https://github.com/CTCycle/XREPORT-radiological-reports-generator/releases/tag/v3.2.0)
  on 2026-10-18 from source `a8d75a0c0d5f02a29c85e9ac58f4837fc3081449`.
  [Package run 39056753392](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/39056753392)
  supplied the accepted CPU and CUDA artifacts;
  [release workflow run 39103683278](https://github.com/CTCycle/XREPORT-radiological-reports-generator/actions/runs/39103683278)
  published them. The tag resolves to the source commit, all
  eight published SHA-256 digests match the [approved release manifest](validation/approved-release-manifest.json),
  and release verification plus portable smoke passed for both variants.
- CPU and CUDA portable and MSI packages were exercised on an RTX 3060 Windows
  host. Native routes, Training submit/cancel, active-work close/reopen,
  synthetic inference, and install/uninstall lifecycles passed. CPU inference
  resolved to `cpu` with CUDA unused; CUDA inference resolved to `cuda:0`.
- The final CPU MSI uninstall returned exit code `0`; no product registration,
  install tree, shortcut, XREPORT process, or listener remained.
- This is a technical release scope. No GPU-less Windows host was available,
  so CUDA fallback remains untested. `S42` and `S51` remain `PARTIAL`; these
  gaps do not invalidate the narrower package results. Synthetic inference is
  not clinical or diagnostic-performance evidence.

## Durable decisions and limits

- `CXRMate-ED` remains retired: its bounded qualification run produced the
  same full report for three distinct fixtures. Do not restore it without a
  new independent qualification. See [local inference models](runtime/local_inference_models.md).
- The MedGemma gated-provider contract is validated, including rejection
  before job start and a disabled Generate action. Real installation and
  inference require authorized provider access; see `ISSUE-002` in the
  [status ledger](project_status_ledger.md).
- `S50` recovery, `S52` responsive/accessibility checks, and `S53` source
  performance baselines passed for their stated technical scopes. S52 covered
  Dataset, Inference, Reports, Settings, and Training at 1440×900, 1024×720,
  640×800, 390×844, and 320×640; narrow Inference and Settings were also
  checked in dark and light themes. Packaged
  timing, genuine no-GPU fallback, broader representative-data behavior, and
  spoken accessibility remain outside those results.
- `S51` bounded concurrency recheck passed 15 tests across
  [`test_job_lifecycle.py`](../../app/tests/unit/test_job_lifecycle.py)
  and
  [`test_resilience_harness.py`](../../app/tests/unit/test_resilience_harness.py)
  on source candidate `b98a9b60492b63fb41a904e3cff4815325b8d075`. These checks
  cover atomic duplicate-start rejection, overlap and cleanup for distinct job
  types, and the resilience harness's scenario and worker-observation
  contracts with stubbed workers. The live S51 workload matrix remains unrun.
  Its non-clinical source fixture is maintained at
  [`app/tests/fixtures/s27`](../../app/tests/fixtures/s27). No real heavy worker
  was started despite this host exposing an RTX 3060 Laptop GPU; GPU contention,
  high-water resource samples and real-worker cleanup remain
  unvalidated, so S51 stays `PARTIAL`.
- Public-model technical checks and output review do not show diagnostic
  accuracy. Keep model readiness and `validation_status` separate from any
  clinical or quality claim.

## Evidence and maintenance

- Keep current outcomes, source revision, scope, and limitations in this
  ledger or the component entry in the status ledger. Link existing tests,
  CI runs, architecture/workflow docs, or the release manifest where they
  support the claim; do not create a parallel report for each slice.
- Put temporary screenshots, logs, and receipts under ignored `runtimes/cache/`
  and remove them after the run. Keep
  only artifacts required by project tooling in the tracked tree. The approved
  release manifest and the current runtime audits are indexed under
  `validation/` because the release verifiers consume them; the manifest
  binds one source commit to the published artifact hashes. Remove a
  superseded version's audits when the next release replaces the manifest.
- Keep `PASS`, `PARTIAL`, `BLOCKED`, `FAIL`, and `UNTESTED` scoped to what was
  actually exercised. A unit test does not prove a browser workflow; a
  synthetic technical run does not prove model quality; package evidence does
  not prove behavior on hardware that was not tested.
- When a regression is found, record the affected scope, fix it narrowly, run
  the adjacent checks, and update the relevant status and limit. Do not retain
  superseded failures as active issues.
