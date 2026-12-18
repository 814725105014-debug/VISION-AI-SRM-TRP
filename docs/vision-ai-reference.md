# VISION AI: operating reference

Contents: [dashboard](#dashboard) · [how a vehicle becomes an event](#how-a-vehicle-becomes-an-event) ·
[review workflow](#review-workflow) · [database](#database) · [evidence images](#evidence-images) ·
[HTTP API](#http-api) · [security](#security) · [privacy and retention](#privacy-and-retention) ·
[troubleshooting](#troubleshooting)

## Dashboard

Open <http://127.0.0.1:8000> and sign in. Tabs depend on your role.

| Tab | What it shows |
|---|---|
| **Dashboard** | Today's entries and exits (with the change against the same time yesterday), the approximate on-campus count, the review count, the live camera of your choice or a grid of the cameras you pick (**1, 2×2, 2×3, 3×3, 3×4, 4×4**; *Cameras* chooses which, remembered in this browser), **Gates today** (IN/OUT per gate, cameras online) and the last vehicle, big, with earlier vehicles below. Timings (camera fps, AI fps, time per stage, reconnects) sit under the video. |
| **Cameras** | Every camera, grouped by gate, labelled Entry, Exit or Both ways, with a live/offline dot. Show one gate or all, in 1, 2×2, 2×3, 3×3, 3×4 or 4×4 layouts, all live video; select a camera to see it alone. |
| **History** | Search by plate (partial, e.g. `TN45`), date and time, direction, vehicle type, recognition status, camera. Click a row for the evidence (full frame, vehicle, plate crop), per-character OCR confidence, OCR candidates, review history and *All visits of this plate*. **Export CSV** exports every matching row (no row limit). |
| **Analytics** | Entries, exits, unknown direction, unique trusted plates, traffic by hour (stacked IN/OUT/unknown), last 7 days, vehicle types, recognition outcomes, frequent vehicles, and the **approximate** on-campus count. |
| **Vehicles** | The list of registered vehicles: plate, owner or label, category (staff, student, college bus, visitor, service / delivery, blocked) and a note. Everyone can search it; admins add, edit, delete and **Import CSV** (columns `plate,owner,category,note`; `name` is accepted for `owner`); operators and admins **Export CSV**. See [registered vehicles](#registered-vehicles). |
| **Review** (operator, admin) | Readings the system was not sure about. See [review workflow](#review-workflow). |
| **Settings** (admin) | Cameras (gate, name, role: Entry / Exit / Both ways; add, test, draw line), detection and recognition thresholds, storage and security, users, **testing phase** (save to Excel and clear), system health, activity log. |

**Live video.** The live picture is the camera as it is, at its own speed (every frame the camera
sends, up to 60 a second; 1280 px wide on the dashboard), without boxes drawn on it. Several viewers of
one camera share one encoded picture. A grid of cameras is drawn by the gate PC into **one** stream
(up to 30 pictures a second, each camera's tile updated when that camera has a new frame), because a
browser keeps only about six connections open to one server. Measured on the 4-core test PC with 7
cameras recognising at the same time: each stream ran at its video's own rate (30.1 fps for a 30 fps
video, 10.3 for a 10 fps video) while recognition held 7.8 frames/s per camera. Recognition runs separately: at *max fps*
while vehicles or plates are in view, and at *idle fps* (default 3) when the road is empty, so a vehicle
entering the picture is picked up within a third of a second and then followed at full rate. To check
what the detector sees, an admin can tick *System health → Detection check → Show detection boxes on
the live video*; this only affects that browser tab and is cleared at sign-out.

**Testing phase and trial results.** While *Settings → Testing phase* is on (the default until the
gate goes live), every vehicle from every camera, the phone included, is recorded as a **trial
result** (`events.test = 1`). Trial results show on the dashboard, in the vehicle log, review queue,
reports and counts with a **TEST** mark. A camera that plays a recorded video (or the demo picture)
is always a test camera, also after go-live.

Trial results are **saved before they are cleared**: *Save to Excel and clear* (Settings → Testing
phase, administrators; *Test → Save to Excel and clear* for operators), removing a test camera, and
the automatic clear of results older than *auto_clear_hours* (default 24; 0 keeps them) each write a
folder `data\test-archive\<date_time>\` with an Excel report (Summary, one row per vehicle,
Training sheet) and the plate photos, then delete the results and their photos. The report also
downloads in the browser and stays listed under *Saved reports*. Plates a person **confirmed or
corrected** on a live camera are copied to `training\` with `labels.csv`: these are the phone-camera
training data. Unchecked readings are never training labels, and recorded videos are left out.
Real results are cleared only if an administrator ticks *Also clear the real results* during the
testing phase. After go-live (testing phase off) new results are real and kept; recorded-video
results stay out of the real views and are listed only under **Test → Test results**.

**One vehicle, one passage.** A vehicle is recorded once even when its track breaks in two, or when
two cameras of the same gate see it (a front and a rear camera on one lane). Within *dedup_window_s*
(30 s), an event with the same direction and a plate within the edit distance is merged into the first
one. Across cameras the rule is stricter: same gate, same direction, and two different plates that
were each read with confidence stay two vehicles. Entry and exit cameras never merge with each
other.

**Plates on screen.** A solid plate is trusted (auto-accepted, confirmed or corrected). A **dashed** plate
is only the best guess for an uncertain reading; it is not a registration and is not counted as a trusted
plate anywhere. *no plate read* means the vehicle passed but no plate could be read.

**On campus (approx.)** is the number of trusted plates whose latest event today is IN. A missed or
misread exit leaves a vehicle "on campus", and vehicles without a readable plate are not counted. Use it
as a guide only.

## Registered vehicles

Events show the category and owner of a listed plate next to the plate (Live, History, the event
details). The list is checked when an event is shown, so a change applies at once, also to older events.

- Only a **trusted** plate (auto-accepted, confirmed or corrected) gives a match. When a reading is not
  trusted but its best guess equals a listed plate, the dashboard shows a dashed *Check plate: may be …*
  label instead. That is never shown or counted as a confirmed registration.
- A **blocked** plate raises a red alarm bar with three beeps on every open dashboard, on any tab, with
  *Show photos*, *Sound on/off* and *Dismiss*. An unconfirmed match with a blocked plate raises an amber
  *Possible blocked vehicle: check the plate* bar with one beep. A reviewer who confirms that reading turns
  it into the red alarm.
- Plates are stored normalised (`TN 45 AB-1234` → `TN45AB1234`); 4 to 12 letters and digits.
- CSV import adds new plates and updates existing ones in one transaction. A plate listed twice keeps its
  last row; rows with an unreadable plate or unknown category are skipped and reported by line (up to 50).
  Category names are forgiving: `College Bus`, `bus`, `faculty` (staff), `blacklisted` (blocked)… Files
  saved by Excel on Windows (cp1252) are accepted. Limit 2 MB / 20 000 rows.

## How a vehicle becomes an event

1. **Detect.** Each processed frame finds vehicles (YOLOX) and plates (YOLO-v9). With *Skip inference when
   nothing moves* on, an unchanged scene costs almost nothing.
2. **Track.** A ByteTrack-style tracker follows each vehicle across frames (two-stage matching of strong and
   weak detections, so a vehicle partly hidden for a moment keeps its identity). A plate seen without a
   vehicle box (e.g. a close-up motorcycle) gets its own track.
3. **Read.** Each plate is assigned to the vehicle that contains it. Plates that are too small or too blurry
   are skipped. Up to *Max OCR reads per vehicle* readings are taken, and reading stops early once
   *Stop after N agreeing reads* readings agree. The sharpest frames are kept as evidence.
   With *Live cameras: also look for tilted plates* on (off by default), a vehicle on which no plate was
   found is searched again with its picture turned by ±15° and ±30°, up to 3 times as it comes closer;
   only a confident reading in an Indian format is used. *Test → Read a photo* always does this second
   look (`vision_ai/tilt.py`, measurements in `docs/reports/VISION_AI_v0.10_Update.md`).
4. **Vote.** When the vehicle leaves, readings that differ by at most one character are grouped as the same
   plate, and each character position is voted on, weighted by OCR confidence, sharpness and plate size. One
   bad frame (`TN45AB1Z34` among several `TN45AB1234`) does not split the vehicle into two.
5. **Direction.** In entry/exit lane mode it is fixed. In line mode the vehicle's path (bottom-centre of its
   box) must cross the line by the margin; a vehicle that turned back is UNKNOWN with the reason recorded.
6. **Decide.** The reading is **accepted** only if all of these hold: overall confidence ≥ *Auto-accept
   confidence*, weakest character ≥ *Weakest character at least*, enough matching reads, agreement ≥ the
   minimum, and (by default) a valid Indian format. Very low confidence with too few reads is **rejected**
   (kept, but hidden from counts). Everything else is **pending** and goes to the review queue with the
   reasons listed. Nothing uncertain is ever stored as a confirmed registration.
7. **De-duplicate.** If the same plate, camera and direction was logged within *Merge duplicates within*
   seconds (e.g. the vehicle stopped and the tracker lost it), the passages are merged into one event
   (`merged_tracks` counts them) instead of creating a second one.
8. **Store.** One event row per passage with all the data above, the model versions and up to three evidence
   images, then pushed live to every open dashboard.

## Review workflow

The *Review* tab lists pending readings, newest first, with the photo, the reason, the raw OCR
output and the alternative candidates (click one to use it).

- **Confirm** if the plate is right. Status becomes *confirmed*.
- Type the right plate and **Save correction**. Status becomes *corrected*.
- **Reject** if it is not a vehicle passage (a person, a reflection, a duplicate). It stays in the database
  but is excluded from counts.
- Direction and vehicle type can be fixed at the same time; a note is optional.

The original OCR output (`plate_raw`, `plate_candidate`) is never overwritten. Every decision is stored in
the `reviews` table (who, when, old → new) and in the activity log. Confirmed and corrected readings are
the only ones exported for training.

## Database

`data/vision_ai.db`, SQLite in WAL mode (safe against power loss, readers never block the camera). The
schema is upgraded automatically on start by numbered migrations recorded in `schema_migrations`; each
migration runs in one transaction, so a failed upgrade leaves the old schema intact. A prototype database
(`entries` table) is upgraded in place and its rows are copied into `events` (ids `legacy-<n>`, status
*accepted* if the plate was a valid Indian format, otherwise *pending*).

| Table | Contents |
|---|---|
| `events` | One row per vehicle passage: time (`ts`, `first_seen`, `last_seen`, Unix seconds), `camera_id`, `track_id`, `direction` (IN/OUT/UNKNOWN) and `direction_reason`, `vehicle_type` and confidence, `plate` (trusted plate or empty), `plate_candidate` (best guess), `plate_raw` (OCR output), `plate_normalized`, `ocr_confidence`, `min_char_confidence`, `char_confidences` (JSON), `det_confidence`, `reads`, `agreement`, `format_valid`, `status` (accepted/pending/rejected/confirmed/corrected) and `status_reason`, `candidates` (JSON), `model_version`, image paths, `track_boxes` (JSON path), `merged_tracks`, `reviewed_by/at`. |
| `reviews` | Every confirm/correct/reject with old and new values, user, note and time. |
| `settings` | Saved settings (JSON per section). |
| `cameras` | Camera configuration (JSON). Addresses may contain credentials: protect the file. |
| `users`, `sessions` | Local authorization roles and sign-in sessions (only a SHA-256 of each session token is stored). Firebase is the production credential provider; no Firebase password is stored locally. |
| `cloud_sync` | Outbox state for reviewed real event metadata, retries, and remote-delete tombstones. It contains no Firebase token. |
| `audit_log` | Sign-ins, failed sign-ins, reviews, exports, deletions and configuration changes. |
| `vehicles` | Registered vehicles: `plate` (normalised, key), `owner`, `category`, `note`, `created_at`, `updated_at`, `updated_by`. |
| `schema_migrations` | Applied migrations. |

### Inspecting records

With the system running or stopped (WAL allows reading at any time):

```powershell
python -c "import sqlite3; c=sqlite3.connect('data/vision_ai.db'); [print(r) for r in c.execute(\"SELECT datetime(ts,'unixepoch','localtime'), direction, plate, plate_candidate, status, status_reason FROM events ORDER BY ts DESC LIMIT 20\")]"
```

or open the file in [DB Browser for SQLite](https://sqlitebrowser.org/) (read-only mode recommended). Useful
queries:

```sql
-- today's trusted entries
SELECT datetime(ts,'unixepoch','localtime') AS time, plate, vehicle_type FROM events
WHERE status IN ('accepted','confirmed','corrected') AND direction='IN' AND ts >= strftime('%s','now','start of day');
-- what reviewers changed
SELECT e.plate_raw, r.old_plate, r.new_plate, r.username, datetime(r.ts,'unixepoch','localtime') FROM reviews r JOIN events e ON e.id = r.event_id;
-- integrity check
PRAGMA integrity_check;
```

**Backup:** stop the system and copy `data/` (database and evidence), or with it running use
`sqlite3 data/vision_ai.db ".backup backup.db"`.

## Evidence images

Stored under `data/evidence/YYYY/MM/DD/<event id>_<kind>.jpg`, where kind is `frame` (whole camera
image with the boxes), `vehicle` (vehicle crop) or `plate` (plate crop). Open them from the event details
in the dashboard, or find the path in the event row (`frame_image`, `plate_image`, `vehicle_image`,
relative to `data/evidence`). Files are written atomically and only through the event id; the web server
never serves a path taken from a request.

## HTTP API

The dashboard uses this JSON API. All endpoints except `/`, `/api/health` and `/api/login` need a signed-in
session cookie; every request that changes something must also send the header `X-VisionAI: 1`
(cross-site request protection). Production sign-in is Firebase email/password; the configured verified
admin UID is required. Interactive API docs are disabled.

| Method and path | Role | Purpose |
|---|---|---|
| `GET /api/health` | none | Liveness; Firebase configuration and sync status |
| `POST /api/login` `{username: email, password}` | none | Firebase sign-in; only the configured verified admin UID is authorized (throttled) |
| `POST /api/logout`, `GET /api/me` | any | Sign out / who am I |
| `GET /api/status` | security | Models, cameras (fps, latency, reconnects, errors), CPU/RAM/GPU/disk, database, storage |
| `GET /api/events?plate=&start=&end=&direction=&vehicle_type=&status=&camera_id=&limit=&offset=` | security | Search (max 1000 per page; `total` gives the full count) |
| `GET /api/events.csv?…same filters…` | security | Streaming CSV of every match (audited) |
| `GET /api/events/{id}` | security | One event with its reviews |
| `GET /api/events/{id}/image/{frame\|vehicle\|plate}` | security | Evidence image |
| `GET /api/plates/{plate}/history` | security | All events of a plate |
| `GET /api/analytics?days=7` | security | Counts, hourly, daily, types, frequent plates, on-campus estimate (`approximate: true`) |
| `GET /api/cameras` | security | Cameras with redacted addresses |
| `GET /api/cameras/{id}/snapshot.jpg`, `GET /video/{id}?width=960&overlay=0` | security | Latest frame / MJPEG live video (every camera frame, up to 60 fps; `overlay=1` draws the detection boxes) |
| `GET /video-grid?cams=a,b,c&cols=3&rows=2&width=1280&overlay=0` | security | Several cameras as one MJPEG stream (up to 4×4) |
| `GET /events` | security | Server-sent events: `event`, `event_updated`, `cameras` |
| `GET /api/review?status=pending` | operator | Review queue |
| `POST /api/events/{id}/review` `{action: confirm\|correct\|reject, plate?, direction?, vehicle_type?, note?}` | operator | Review a reading |
| `DELETE /api/events/{id}` | admin | Delete an event and its images (audited) |
| `GET/PUT /api/settings` | admin | Read / change settings (validated; unknown fields rejected) |
| `POST /api/cameras`, `DELETE /api/cameras/{id}` | admin | Add or change / remove a camera (address policy enforced) |
| `POST /api/cameras/test` `{source}`, `POST /api/cameras/{id}/test` | admin | Try to open a camera |
| `GET/POST /api/users`, `DELETE /api/users/{name}` | admin | Accounts (the last admin cannot be removed or demoted) |
| `GET /api/audit`, `POST /api/retention/run` | admin | Activity log / apply retention now |
| `GET /api/vehicles?q=&category=&limit=&offset=` | security+ | Registered vehicles (search by plate or owner) and counts per category |
| `POST /api/vehicles` `{plate, owner, category, note}`, `DELETE /api/vehicles/{plate}` | admin | Add or update one vehicle; remove one |
| `POST /api/vehicles/import` (raw CSV body, ≤ 2 MB) | admin | Bulk add/update; returns `added`, `updated`, `skipped`, `problems` |
| `GET /api/vehicles.csv` | operator+ | The whole list as CSV (spreadsheet formulas neutralised) |
| `POST /api/setup` `{username, password}` | nobody signed in | Disabled in the Firebase-enabled build; manage the admin identity in Firebase Console |
| `POST /api/test/photo` (raw image body) | operator | Read the plates in one photo; returns plates and an annotated JPEG. Nothing is saved |
| `GET /api/videos`, `POST /api/videos?name=` (raw body, ≤ 2 GB), `DELETE /api/videos/{name}` | admin | Test videos in `data/videos`; a video used by a camera cannot be deleted |
| `GET /api/events?test=true` | security | Trial results only. Without `test`, searches return real results, plus trial results while the testing phase is on (`test: 1` on each) |
| `DELETE /api/test-events` | operator | Save all trial results to Excel, then clear them |
| `POST /api/testing/clear` `{include_real}` | admin | The same; `include_real: true` (testing phase only) also clears real results |
| `GET /api/testing/archives`, `GET /api/testing/archives/{name}/report.xlsx` | operator | Saved reports and counts / download one report |
| `GET /api/entries?q=&limit=` | security | Prototype-compatible event list (newest first) |

## Security

- Listens on `127.0.0.1` only unless started with `--host … --allow-lan`; refuses public IP addresses and
  refuses LAN mode before an admin account exists. Do not expose it to the internet; for LAN use prefer
  HTTPS (`--ssl-certfile/--ssl-keyfile` or a reverse proxy).
- Firebase email/password identity is required for the packaged cloud-connected build. The configured UID
  and verified email are checked; the Firebase password and ID/refresh tokens are never written to SQLite
  or logs. A local HttpOnly, SameSite=Strict session cookie (Secure when HTTPS is used) protects dashboard
  APIs; only its token hash is stored. Sign-in attempts are throttled. Tokens stay in process memory; after
  restarting the app, sign in again.
- Every state change needs the `X-VisionAI` header, which a cross-site form cannot send.
- Camera addresses are restricted to private networks, allow-listed hostnames, USB indexes and files in
  `data/videos` (no `file://`, no other paths, no public hosts), which prevents the server being used to
  reach other machines or read local files. Camera credentials are removed from every response, log line
  and audit entry; `{env:NAME}` keeps them out of the database.
- Evidence is served only by event id and image kind; paths from requests are never used.
- Strict Content-Security-Policy, `X-Frame-Options: DENY`, no-store caching for API responses, no external
  scripts, fonts or CDNs.
- The activity log records sign-ins (including failures), reviews, exports, deletions and settings, camera
  and user changes.
- Optional campus cloud (`docs/CLOUD_SETUP.md`), off by default:
  - Campus e-mail sign-in checks the password over HTTPS with Firebase Authentication (public web
    apiKey only; a new account waits until an administrator allows it in Settings → Users and never
    becomes admin by itself) or with Supabase Auth (public publishable key only; access needs
    `app_metadata.campus_id` equal to this gate's campus and a known role).
    Local accounts are unaffected and work offline.
  - Photo upload uses a per-device key: an HMAC signature with a single-use nonce on every request. The
    key is stored owner-only in `data/cloud/device.json` and can be revoked by a campus admin. The
    Supabase secret key and R2 keys never reach the gate PC.

## Privacy and retention

VISION AI records vehicle number plates and images of the gate area, which can show people. It does not
do face recognition or identify people. Recommended practice:

- Put up a notice at the gate that vehicle numbers are recorded for campus security.
- Give accounts only to people who need them, with the lowest role that works.
- Keep the defaults or shorter: images are deleted after **30 days**, events after **365 days**, and the
  oldest images are deleted first when evidence storage passes **20 GB** (*Settings → Storage and
  security*). Retention runs every hour; *Apply retention now* runs it immediately.
- Exports (CSV, training crops) leave the system's protection; store and delete them accordingly.
- With campus cloud upload on, plate and vehicle crops and each event's plate, time, gate, direction and
  status are also stored in the campus Supabase project and the private R2 bucket. Local retention does
  not delete those copies: agree a retention period with campus IT and set it on the bucket (`cloud/r2/README.md`).
  Full scene frames and trial results are not sent unless switched on.
- Protect `data/` (it contains plates, images and camera addresses) with Windows account permissions and
  disk encryption (BitLocker).
- Firebase sync sends only accepted/confirmed/corrected real event metadata; no photos/video, camera
  addresses, or credentials. The first sign-in backfills existing eligible events, as approved. The local
  outbox retries offline and is rate-limited to five events per minute. Firebase Spark quotas can pause
  sync; the app does not enable billing. See [Firebase cloud sync](firebase-cloud-sync.md).

## Troubleshooting

| Symptom | Check |
|---|---|
| `Models not installed` on the dashboard or at start | Run `python -m vision_ai models download` (internet needed once), then `models verify`. |
| `already running with data folder` | Another copy is running (perhaps in another window or as a service). Stop it first. |
| Camera *offline* | *Test connection* in the camera editor shows the error. Phone: same Wi-Fi? app still running and screen not locked? IP changed? RTSP: correct path and password? Open the address in VLC on the gate PC. |
| Adding a camera says "Unprocessable Entity" (before v0.8.1) | The camera ID was empty or had capitals/spaces. Since v0.8.1 the ID is optional (made from the name) and errors say what is wrong. For a phone, type the IP (192.168.1.7) or paste the whole address the app shows. |
| Camera address refused | Only private-network IPs are allowed; use the IP instead of a hostname or ask an admin to allow the hostname. Video files must be inside `data/videos`. |
| Very low AI fps | See *Speed* in [setup](vision-ai-setup.md#7-speed-on-your-pc): smaller models, lower max fps, motion gate on, lower camera resolution, or a GPU. |
| Vehicles logged but no plate read | Plates too small (< 60 px wide), blurred or at a steep angle. Move/zoom the camera; check the *System health* counters `ocr_skipped_small` and `ocr_skipped_blur`. |
| Wrong IN/OUT | Flip *Entering vehicles end up on the* for that camera, or move the line to where vehicles fully cross. |
| Too many pending readings | Expected at first: check the review reasons. Improve camera placement before lowering thresholds; lowering *Auto-accept confidence* means more wrong plates accepted. |
| Can't sign in on a new PC | Install the Firebase-enabled app and sign in with the verified admin account; internet is required for sign-in. |
| Firebase sign-in fails | Check Email/Password is enabled, the account email is verified, and the configured UID matches. |
| Cloud sync shows an error | Check internet and verify the Supabase Firebase-sync function is deployed. Local events remain queued. |
| Forgot the admin password | Use Firebase Console → Authentication → Users to send a password reset email. |
| Database error after a crash | Stop the system and run `PRAGMA integrity_check;` (above); restore `data/` from backup if it is not `ok`. |

Logs are printed to the console window that runs `python -m vision_ai run`.
