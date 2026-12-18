# VISION AI architecture

Decisions are recorded newest first. Proposed records need the project owner's sign-off before any work.

## ADR-006: Firebase administrator authentication with Supabase metadata sync

**Status:** Approved and deployed as an additive backend. The 0.12.2 desktop integration is in progress.

### Decision

Firebase Authentication is the login provider for the configured, verified administrator UID. Supabase Postgres stores only allowlisted reviewed event metadata in `public.reviewed_event_metadata`, through the `firebase-reviewed-sync` Edge Function. The function verifies the Firebase JWT and fixes the owner UID server-side; it never trusts caller-supplied role/UID values. Offline processing remains local, with queued/retried metadata sync. This metadata integration never sends evidence photos or videos and does not enable the separate optional Worker/R2 upload feature.

The Supabase migration is additive and does not alter the existing `gate_events`, device, or media tables. The service-role credential remains in Supabase-managed runtime secrets. Real user/event sync and installer validation are not yet smoke-tested; no event rows were uploaded during deployment.

---

## ADR-005: Keep inference and data on the gate PC; Phase 2 sync options

**Status:** Decided in 0.11 (2026-12-17): optional, outbound-only sync to Supabase + Cloudflare R2 (a managed variant of option B), off by default; see `docs/CLOUD_VERSION.md` and `docs/CLOUD_SETUP.md`  **Date:** 2026-12-11
**Deciders:** Project owner (SRM TRP ANPR team), campus IT for any network change

### Context

Phase 1 runs entirely on the gate PC: models are downloaded once and verified by SHA-256, the API listens
on localhost unless `--allow-lan` is given, binding to a public IP is refused, and there are no external
services. The data is sensitive (who enters and leaves campus, with photos). Phase 2 has been mentioned
with Firebase as a possible backend for a central view. This record fixes the boundary that holds today and
lays out the options so the Phase 2 decision can be made deliberately.

### Decision

Today: inference, database and evidence stay on the gate PC. Nothing leaves it.
For Phase 2, the recommendation is option B below, subject to approval.

### Options considered

#### Option A: Stay local-only (status quo)
| Dimension | Assessment |
|---|---|
| Complexity | Low |
| Cost | None |
| Scalability | One gate PC per gate; no combined view |
| Privacy | Best: data never leaves campus hardware |

**Pros:** nothing new to secure; works when the network is down. **Cons:** each gate is an island; the
"on campus now" estimate cannot combine gates; backups are manual.

#### Option B: Gate PCs push trusted events to a campus server (one-way, outbound only)
| Dimension | Assessment |
|---|---|
| Complexity | Medium: an outbox table, retry, a small receiving service |
| Cost | A campus VM or spare PC |
| Scalability | Many gates; the gate keeps working offline and catches up |
| Privacy | Data stays on campus infrastructure |

**Pros:** gates stay independent (no inbound ports); a combined view and backups become possible; only
accepted/confirmed/corrected events need to be sent, photos optionally. **Cons:** a second system to run
and patch; needs campus IT for TLS and accounts.

#### Option C: Firebase (Firestore + Storage) as the central store
| Dimension | Assessment |
|---|---|
| Complexity | Medium: SDK, security rules, service account on each gate PC |
| Cost | Usage-based; photos dominate |
| Scalability | High |
| Privacy | Vehicle movements and photos held by a third-party cloud; needs an institutional data decision |

**Pros:** managed, quick to stand up, web/mobile clients easy. **Cons:** a service-account secret on every
gate PC; data residency and consent questions; vendor lock-in; contradicts the current "no cloud" rule.

### Trade-off analysis

The deciding forces are privacy and offline operation. B keeps both while giving a combined view; C trades
privacy and a stored secret for less setup work. A is enough while there is one gate.

### Consequences

- Any sync must be outbound from the gate PC and must never send pending or rejected readings as registrations.
- The outbox pattern (insert event and outbox row in one SQLite transaction) keeps the gate correct when the link is down.
- Revisit when a second gate is installed or the college asks for a central view.

### Action items

1. [x] Owner decided: Supabase (sign-in, event records) and Cloudflare R2 (plate and vehicle crops; full
   frames only if switched on), outbound only, off by default (0.11).
2. [ ] Write the data-sharing note for campus IT before switching photo upload on at a live gate.

---

## ADR-004: Running more than one camera on the gate PC

**Status:** Proposed (needs measurement on the gate PC)  **Date:** 2026-12-11
**Deciders:** Project owner

### Context

Each enabled camera gets its own `CameraWorker` with a full pipeline (vehicle detector, plate detector, OCR).
On the development PC (2-core AMD A4, 3.5 GB RAM, no GPU) one camera uses about 92 % CPU. A typical gate
has an entry lane and an exit lane, so two cameras is the realistic target.

### Decision

Proposed: keep one pipeline per camera, and reach two cameras by lowering work per frame (motion gate
already on, `max_fps` 4–5, `yolox-nano`, OCR stops once a plate has settled) before considering a shared
detector. Decide after `tools/validation/live_perf.py` has been run on the real gate PC with two cameras.

### Options considered

#### Option A: One pipeline per camera (current)
| Dimension | Assessment |
|---|---|
| Complexity | Low (exists) |
| Cost | CPU scales linearly per camera |
| Scalability | 1 camera on the dev PC; likely 2 on a 4-core PC |
| Team familiarity | High |

**Pros:** cameras are isolated; a stalled camera cannot block another; the engine already shares one
model bundle between workers. **Cons:** inference calls are not batched, so workers compete for the same cores.

#### Option B: Shared inference worker with batching across cameras
| Dimension | Assessment |
|---|---|
| Complexity | High: a queue, batching, back-pressure, per-camera fairness |
| Cost | Better CPU/GPU use when several frames are ready at once |
| Scalability | Better for 3+ cameras or with a GPU |
| Team familiarity | Low |

**Pros:** batched ONNX calls. **Cons:** a slow camera can delay others; harder to test.

#### Option C: Better hardware (4+ cores or a small NVIDIA/Intel GPU via CUDA/DirectML/OpenVINO)
| Dimension | Assessment |
|---|---|
| Complexity | Low (providers already supported) |
| Cost | Hardware purchase |
| Scalability | Highest per rupee of engineering time |

### Trade-off analysis

Option B costs the most engineering and helps most only beyond two cameras. For one gate, tuning (A) plus,
if needed, modest hardware (C) is cheaper and keeps camera isolation.

### Consequences

- The System health page already shows p50/p95 per stage and CPU; use it to decide.
- Revisit B only if a site needs three or more cameras on one PC.

### Action items

1. [ ] Run `live_perf.py` on the gate PC with one, then two cameras; record CPU and AI FPS.
2. [ ] If AI FPS < 3 per camera with two cameras, apply option C before writing option B.

---

## ADR-003: Dashboard stays a single HTML file without a build step

**Status:** Accepted  **Date:** 2026-12-11  **Deciders:** Project owner

### Context

The dashboard is used by guards and operators on the gate PC (and optionally on the campus LAN). It must
work fully offline, be easy to audit for security, and be maintainable by a small student team. It was
redesigned on 2026-12-11 around the "last vehicle" view, with a barrier-stripe band that appears only when
no plates are being read.

### Decision

Keep `vision_ai/static/index.html` as one file of vanilla HTML, CSS and JavaScript: no framework, no npm,
no external fonts or CDNs. Fonts are system fonts (Bahnschrift on Windows, the DIN road-sign face).
DOM is built with `textContent` (no HTML injection from data); the only `innerHTML` writes numbers and fixed
labels into the chart SVG.

### Options considered

#### Option A: Single file, vanilla JS (current)
| Dimension | Assessment |
|---|---|
| Complexity | Low; about 920 lines |
| Cost | None |
| Scalability | Fine for 5 views; harder past ~2,000 lines |
| Team familiarity | High (plain web platform) |

**Pros:** no supply chain, works offline, served straight from FastAPI, easy to review. **Cons:** no
components or types; tests cover the API, not the page.

#### Option B: React/Vite single-page app
| Dimension | Assessment |
|---|---|
| Complexity | Medium: Node toolchain, build artefacts in the repo or release |
| Cost | npm dependency tree to audit and update |
| Scalability | Better for a large multi-site console |
| Team familiarity | Mixed |

**Pros:** components, typed props, ecosystem. **Cons:** a build step on an offline PC, hundreds of
transitive packages, larger attack surface for a security product.

### Trade-off analysis

The console is small and security-sensitive; a dependency tree buys little. If Phase 2 adds a central
multi-gate console (ADR-005 option B), that separate app can use a framework without changing the gate PC.

### Consequences

- Browser checks use Playwright against a running server with synthetic data (screenshots), not unit tests.
- Revisit if the file passes ~2,000 lines or a second UI (central console) is approved.

### Action items

1. [ ] Add a Playwright smoke test (login, live, review) when the CI budget allows.

---

## ADR-002: Phase 1 gate system (supersedes the single-camera prototype design in ADR-001)

**Status:** Accepted  **Date:** 2026-12-11

### Context

The prototype (ADR-001, kept below for history) read plates frame by frame and logged a plate once it had been
read the same way three times. That design could not tell direction, logged a vehicle twice when one
character flickered, logged nothing for a vehicle whose plate was unreadable, had no login, and let any
visitor point the server at any URL. Phase 1 needs a system that can be live-tested at the college gate:
one event per vehicle passage with evidence, IN/OUT/UNKNOWN direction, honest handling of uncertain
readings, review by staff, and a locked-down local dashboard, all running offline on the gate PC.

### Decision

Keep `fast_alpr` unchanged and build the gate system in `vision_ai` as a per-camera pipeline around
vehicle **tracks** instead of single reads.

```
Camera (USB / phone / RTSP / file)            one CameraWorker per enabled camera
   |  CameraSource thread: newest frame only, open/read timeouts, reconnect with back-off
   v
CameraPipeline.process_frame  (motion check on every frame, detectors <= max_fps)
   motion gate -> vehicle detector (YOLOX) -> plate detector (YOLO-v9)
   -> Tracker (ByteTrack-style, plate-only tracks too)
   -> per track: plate assignment, size/sharpness checks, OCR (single / enhanced / two-row variants)
      and best evidence frames, stop OCR once settled
   -> LineJudge (line mode) or fixed direction (in/out lane)
   -> on track end: vote (fuzzy grouping + per-character weighted vote)
                    -> decide accepted / pending / rejected (reasons recorded)
                    -> merge with a recent duplicate, or save evidence + insert one event
   v
Database (SQLite WAL, migrations)  +  EvidenceStore (data/evidence/YYYY/MM/DD)
   v
FastAPI app: auth + roles + CSRF header, /api/*, /video/{camera} (MJPEG), /events (SSE), single-file dashboard
RetentionWorker (hourly): image/event retention and storage cap
```

| Module | Responsibility |
|---|---|
| `models.py` | Model registry (official URLs, pinned SHA-256, licences), explicit download, offline resolve and verify |
| `detectors.py` | ONNX vehicle detector (YOLOX decode + NMS), plate detector, `PlateReader` (OCR variants, per-character confidence trimmed to the text length), provider selection |
| `tracker.py` | Two-stage IoU tracker with constant-velocity prediction and time-based ageing |
| `voting.py` | Levenshtein grouping and weighted per-position voting over a track's reads |
| `recognition.py` | Accepted / pending / rejected decision with human-readable reasons |
| `direction.py` | Virtual-line crossing with a dead band; reversals and unclear paths become UNKNOWN |
| `engine.py` | Per-camera pipeline, workers, engine lifecycle, live event bus, offline replay |
| `plates.py` | Indian plate rules: normalisation, state codes, BH series, look-alike repair |
| `imaging.py` | Crops, sharpness, low-light enhancement, two-row split, motion gate |
| `db.py` | Schema migrations, events, reviews, settings, cameras, users, sessions, audit, analytics |
| `evidence.py` | Safe evidence storage and retention |
| `dedup.py` | One vehicle, one passage: merges duplicate events of one camera or of the cameras of one gate |
| `tilt.py` | Second look for tilted plates: the vehicle's picture turned by ±15°/±30° and searched again |
| `live.py` | Live video: one shared encode per camera frame, camera grids drawn into one stream |
| `testdata.py`, `xlsx.py` | Testing phase: trial results saved to an Excel report (plus plate photos and checked training plates) before clearing |
| `cameras.py`, `source.py` | Camera address policy and redaction; reconnecting capture thread |
| `auth.py`, `server.py` | Passwords, sessions, throttling; HTTP API and dashboard |
| `config.py` | Validated settings and camera configuration |
| `metrics.py` | Stage timings (p50/p95), CPU/RAM/GPU/disk |
| `evaluation.py` | Plate-level and event-level accuracy reports, verified-label export |
| `instance.py` | One running copy per data folder |
| `__main__.py` | Command line |

### Options considered

| Choice | Picked | Why |
|---|---|---|
| Unit of logging | Track (vehicle passage) | Gives one event per vehicle even when a plate is unreadable, enables direction and voting. |
| Vehicle detector | YOLOX nano/tiny (Apache-2.0) | Small, CPU-friendly, licence compatible with MIT; Ultralytics YOLOv5/8/11 were rejected because AGPL-3.0 would apply to the whole system. |
| Tracker | Own ByteTrack-style IoU tracker | Gate scenes are slow and sparse; no extra dependency or appearance model needed. |
| OCR aggregation | Fuzzy grouping + weighted character vote | Majority of exact strings splits one vehicle into two when one character flickers. |
| Uncertain readings | Pending queue, best guess kept separately | A wrong plate presented as a registration is worse than a missing one. |
| Direction | Line crossing with margin, decided at track end | Robust to jitter, stopping and reversing. |
| Duplicate passages | Merge same plate/camera/direction within a window | A vehicle that stops at the barrier can be lost and re-acquired by the tracker. |
| Long waits (line mode) | A vehicle in view longer than *Track: max age* keeps being tracked until it crosses; it is decided when it leaves, or 5 s after crossing if it stays in view | A vehicle held at the barrier for a check must still be logged when it finally drives through. |
| Two-row plates | When no valid number is read, also read the plate box extended downwards as two rows; two-row-shaped boxes may be 0.6× the minimum plate width | The plate detector often boxes only the top row of a motorcycle plate. |
| Fast vehicles | Camera thread buffers every frame; the pipeline takes them in capture order (never only the newest), the motion gate runs on all of them, and only the detectors are rate-capped | A bike at 30 km/h is in view under a second; taking only the newest frame at 3-8 fps lost it. |
| Small vehicles (two/three-wheelers) | Per-class vehicle confidence (motorcycle 0.22), a 2x2 zoomed second detector pass when the full pass finds nothing, and a zoomed/turned plate search inside the vehicle crop | A bike at 20 m is ~15x25 px in the detector's 416 px input; autos have no COCO class at all. |
| Wrong-plate safety | Auto-accept needs a valid Indian format, ≤1 look-alike repair, no close-call character, and at least one read of the plain plate crop | 0/O and 1/I mistakes live exactly in readings that only become valid after repair. |
| Auth | Local accounts, server-side sessions, CSRF header | No external identity service (Phase 1 is offline); easy to audit. |
| Storage | SQLite WAL + files on disk | Zero setup, crash-safe, easy to back up and inspect. |

### Consequences

- Each extra camera adds a full pipeline; on a 2-core PC more than one camera will be slow.
- Accuracy on Indian plates depends on an OCR model not trained on them; the evaluation tools exist so
  this can be measured on gate footage before relying on auto-accepted results.
- COCO vehicle classes cannot tell scooter, van or auto-rickshaw; the vehicle-type model labels autos, and
  reviewers can set scooter/van by hand. A fine-tuned detector is still the proper fix.
- Phase 2 (not started): custom vehicle classes, OCR fine-tuning on verified gate data, optional sync to a
  central server.

---

## ADR-001: Live camera and dashboard layer (prototype, superseded)

**Status:** Superseded by ADR-002  **Date:** 2026-12-10  **Deciders:** Hari (SRM TRP ANPR team)

The prototype added a `vision_ai` package next to `fast_alpr` with: an OpenCV camera thread that keeps
only the newest frame and reconnects; an engine thread calling `ALPR.predict` up to 6 times per second
with Indian-format repair; a `PlateLocker` that logged a plate after N identical reads in a time window
with a cooldown; an SQLite entry log with snapshots; and a FastAPI server with MJPEG video, server-sent
events and a single-file dashboard without a build step. It had no login and logged plates, not vehicles.
The camera thread, MJPEG/SSE delivery, single-file dashboard, SQLite storage and Indian plate rules were
kept in Phase 1; the locker and entry store are kept only for the database upgrade path and their tests.
