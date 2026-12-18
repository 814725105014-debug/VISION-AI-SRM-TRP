# Hand-over: continuing Phase 1.5

> **Current update (2026-12-18):** VISION AI 0.13.0 adds faster gate processing (12 fps busy / 8 fps
> idle), short fast tracks kept (2 hits, 0.2 s), deblur OCR variant for fast vehicles, night IR
> headlight glare suppression, front/rear view per vehicle, duplicate merge when the state code is
> lost, and a vehicle photo always saved when no plate is read. Tested on real gate footage from the
> Drive folder; 287 Python tests pass. See `docs/reports/VISION_AI_v0.13_Update.md`. No 0.13.0
> Windows installer is built yet.
>
> **Earlier update (2026-12-16):** Development has advanced to VISION AI 0.12.2 on Arena branch
> `arena/53e346a6-vision-ai-srm-trp`, fast-forwarded from 0.9.0 through upstream 0.12.1. Firebase
> Authentication + Supabase reviewed-metadata sync is implemented; Supabase migration/Edge Function
> are active. Verification: 271 Python tests passed, 4 skipped; 49 Worker tests passed. No real event
> data/media was uploaded. The 0.12.2 Windows installer and real auth/sync smoke test remain undone.
> Pre-update working-tree changes are preserved in the local Git stash.

Paste everything below the line into your coding assistant on the new machine to continue.

---

You are continuing work on VISION AI, a campus ANPR (number-plate) gate system for the SRM TRP college
gate (Tamil Nadu, India). Phase 0 (audit), Phase 1 (implementation) and Phase 1.5 (validation + first
fixes) are done. Continue Phase 1.5 from where it stopped.

## Get the code

```
git clone https://github.com/814725105014-debug/alpr.git
cd alpr
git switch phase-1.5-validation
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dashboard]" pytest
python -m vision_ai models download          # all five models, offline afterwards
python -m pytest -q                          # expect 263 passed (a few skipped, platform-specific)
```

(If `uv` is available, `uv sync --all-extras` also works; `uv.lock` is up to date.)

## Read first (in this order)

1. `docs/reports/VISION_AI_Phase1.5_Validation_Report.md`: what was measured, bugs, prioritised fix
   list. Section 11 lists the fixes already applied and their re-measured results.
2. `docs/reports/VISION_AI_Phase1_Report.md`: what Phase 1 built.
3. `docs/vision-ai-architecture.md`, `docs/vision-ai-reference.md`, `docs/vision-ai-dataset.md`.
4. `tools/validation/README.md`: the measurement scripts (synthetic rendered TN plates on
   `assets/test_image.png`, real models, real pipeline).

Code: `vision_ai/` (engine.py = per-camera pipeline, detectors.py = models + PlateReader, voting.py,
recognition.py, direction.py, tracker.py, db.py, server.py, static/index.html; dedup.py, live.py,
testdata.py and xlsx.py since 0.9, tilt.py since 0.10). `fast_alpr/` is the
original MIT library: keep it unchanged with its licence.

## State at hand-over

- Phase 1.5 fixes done: admin creation; long waits at the barrier; two-row plates; `cct-s-v2-global`
  default OCR; 60 px minimum width; #5 one-sided vehicles logged as UNKNOWN; #9 evidence frame follows
  the growing plate; #10 orphan evidence sweep; #11 storage-cap loop; #12 `load_models(str)`;
  #7 blurry and too-small read counts in System health; #8 vehicle type shown as "detected", editable in review.
- CI: format, ruff, yamllint, pylint, mypy and tests pass on Linux as well as Windows.
- Dashboard redesigned around the last vehicle; a barrier-stripe band appears only when no plates are
  being read. Decisions in `docs/vision-ai-architecture.md` (ADR-003 accepted; ADR-004 and ADR-005 proposed).
- Branding: VISION AI badge and SRM Group of Institutions logos (transparent PNGs in
  `vision_ai/static/`, served at `/static/`) in the sidebar, on the sign-in screen,
  favicon, app and tray icon, and the installer wizard pictures (made by `installer/make_icon.py`).
- Registered vehicles (migration 3, `vision_ai/vehicles.py`, **Vehicles** tab): owner and category on events,
  CSV import/export, blocked-plate alarm. Only trusted plates match; unconfirmed reads show "check plate".
- Dashboard redesign (dark by default): sidebar app shell, KPIs against the same time yesterday,
  Gates today, a Cameras page (cameras grouped by gate, 1/2×2/3×3), vehicle log as table or photos.
  Cameras have a `gate` (default "Main gate").
- v0.8 (see `docs/reports/VISION_AI_v0.8_Model_Update.md`): live video at camera speed without boxes
  (boxes only via *System health → Detection check*), adaptive AI rate (`idle_fps`), edge plates not read,
  bundled `cct-xs-in` plate reader (fine-tuned) and `vehicle-type-in` (autos, not-a-vehicle),
  `min_agreement` 0.70, update installer (`installer/build_update.sh`). Measured on one public Delhi/UP
  video only; no Tamil Nadu footage was available.
- v0.9 (see `docs/reports/VISION_AI_v0.9_Update.md`): testing phase (trial results with a TEST mark,
  saved to Excel with plate photos and checked training plates before clearing), camera grids up to
  4×4 as one stream, live video at the source frame rate, ONNX threads per model capped (multi-camera
  throughput 15.8 → 40.6 frames/s for 3 cameras), cross-camera duplicates merged per gate, I/O never
  accepted as series letters, one setup file that installs or updates.
- v0.10 (see `docs/reports/VISION_AI_v0.10_Update.md`): second look for tilted plates (photo check
  always; live cameras when switched on), Cameras page says what to change when plates are blurred,
  too small or the picture is low-resolution. Unblur/super-resolution models (FSRCNN, ESPCN,
  Real-ESRGAN) were measured and made reading worse, so none is shipped. The desktop shortcut opens
  the dashboard in its own app window (Edge/Chrome `--app`, own profile under `data\window`),
  falling back to the browser.
- Scripted scenes: 15/15 pass. Two-row plates: 100 % clean, 93 % low light, 63 % at 45 px (synthetic).
- No real gate footage or real Tamil Nadu plate photos exist yet. **No field accuracy has been measured.**
- Development PC: 2-core AMD A4, 3.5 GB RAM, no GPU. One camera runs at about 92 % CPU.

## Remaining work (in priority order)

1. On the gate PC: create the admin account (`python -m vision_ai user add admin`; the first account
   becomes admin), add the camera, draw the line.
2. Record real gate footage. Follow `docs/vision-ai-dataset.md` (split by day, frozen test set,
   human-verified labels only), run `replay` + `evaluate events`, and re-check the two-row crop
   proportions (1.4x height, 30 % side padding, 0.6x width rule) and the 60 px minimum on real plates.
3. Re-measure live performance on the gate PC with `tools/validation/live_perf.py`, with one and then two
   cameras (ADR-004).
4. Owner decisions: Phase 2 sync option (ADR-005); the secret-scanning check flags a deliberate fake
   password in the first commit's tests, which can only be cleared by rewriting history (not allowed) or
   by excluding that commit from the scan.

## Rules (must follow)

- Explain any proposed code change before applying it; preserve the existing architecture; do not
  rewrite the project or remove useful features or tests without justification.
- Do not commit or push unless I explicitly approve. Never rewrite Git history or force-push. Do not
  change the Git author identity.
- Do not add AI-assistant branding, names, logos, attribution or co-author lines to code, docs, UI or
  commit messages.
- Do not invent results or claim accuracy without real measurements; label synthetic results as
  synthetic.
- Never silently turn uncertain readings into confirmed registrations; never train on unverified OCR
  output; never use test data for training.
- All inference stays local on the gate PC; keep the API on localhost by default; never expose it to
  the internet; no secrets in the repo.
- No face recognition or unrelated personal surveillance.
- Firebase Authentication + Supabase metadata backend was approved. The Supabase metadata table and
  Firebase-token-verifying Edge Function were deployed on 2026-12-16; no real event rows were uploaded.
  Photos/videos remain local. The desktop installer and real sign-in/sync smoke test remain outstanding.

Start by running the tests, then summarise the open items and ask which one to take next.
