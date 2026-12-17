# VISION AI — SRM TRP · Phase 2: Cloudflare R2 + Secure Media Infrastructure

This folder holds everything for Phase 2: a private Cloudflare R2 bucket for evidence, a
Cloudflare Worker (`vision-ai-api`) that is the only gatekeeper, Supabase tables/RLS for media
metadata, and a Python gate-device client. **Nothing in here is deployed to campus production.**

> **Connected to the gate application since 0.11.** The gate PC's VISION AI program reports
> its events (`POST /v1/events`, stored in `public.gate_events`) and uploads their plate and
> vehicle crops through this Worker; campus e-mail sign-in uses Supabase Auth. Both are optional
> and off by default. Set-up with every key and command: [`docs/CLOUD_SETUP.md`](../docs/CLOUD_SETUP.md).
> The gate client source is `vision_ai/gate_uploader.py`; `gate_client/gate_uploader.py` loads it.

```
  Gate PC (cloud/gate_client)                 Dashboard / review user
        │  HMAC-signed requests                     │  Supabase Auth JWT
        ▼                                           ▼
  ┌─────────────────────────────────────────────────────────┐
  │              Cloudflare Worker  vision-ai-api            │
  │  • device auth (per-device key + nonce, revocable)       │
  │  • JWT validation (/auth/v1/user)                        │
  │  • validates kind / content-type / size / event / scope  │
  │  • mints short-lived presigned S3 URLs (SigV4)           │
  │  • verifies object after upload, then marks row ready    │
  └───────┬─────────────────────────────┬───────────────────┘
          │ service-role REST/RPC       │ presigned PUT/GET (bytes bypass the Worker)
          ▼                             ▼
  ┌──────────────────┐        ┌───────────────────────────────┐
  │ Supabase (public)│        │ Cloudflare R2  vision-ai-evidence │
  │ event_media,     │        │  private, no public access     │
  │ continuous_rec., │        │  campus/{campus}/gates/{gate}/ │
  │ campus_devices,  │        │    events/{event}/{kind}/...   │
  │ nonces, meta     │        │    continuous-recordings/...   │
  └──────────────────┘        └───────────────────────────────┘
```

File bytes never traverse the Worker: the device PUTs straight to R2 with a 15-minute presigned
URL (single PUT or S3 multipart for files > 8 MiB), and downloads are 5-minute presigned GETs.
The Worker only verifies the finished object through its R2 binding before flipping the Supabase
row to `ready`.

---

## Folder map

| Path | What it is |
| --- | --- |
| `supabase/migrations/20261216070339_phase2_media_tables.sql` | Phase 2 tables, indexes, trigger, SECURITY DEFINER RPCs (matches the SQL recorded in live `supabase_migrations.schema_migrations`) |
| `supabase/migrations/20261216070351_phase2_security.sql` | RLS enable, campus-scoped policies, views, claim helper |
| `supabase/migrations/20261216070418_phase2_view_grants_hardening.sql` | View/function/default-grant hardening |
| `supabase/migrations/20261216070434_phase2_authenticated_select.sql` | Authenticated read grants on media tables, write lock-down |
| `supabase/migrations/20261217090000_gate_events.sql` | 0.11: `gate_events` table (RLS, campus-scoped read), `vision_ai_register_gate_event` RPC, event lookup that also finds gate events |
| `worker/vision-ai-api/` | Worker source (`src/`), config (`wrangler.toml` — `SUPABASE_PUBLISHABLE_KEY` in `[vars]`, `SUPABASE_SECRET_KEY` as a Wrangler secret), tests (`tests/`) |
| `gate_client/gate_uploader.py` | Stdlib-only Python client + CLI for gate PCs |
| `gate_client/test_gate_uploader.py` | 22 Python integration tests against the real Worker (Node dev server), including cross-platform credential-protection tests |
| `r2/lifecycle.json`, `r2/README.md` | R2 lifecycle rules in Wrangler format (single `abort-incomplete-multipart` rule, 2 days, prefix `campus/`; no expiry rule) |
| `synthetic/` | Tiny synthetic PNG/MP4 test files + `manifest.json` (SHA-256, bytes) |
| `tools/make_synthetic_media.py` | Regenerates the synthetic files from scratch (stdlib only) |
| `tools/dev_worker_server.mjs` | Runs the real Worker on Node against an in-memory Supabase/R2 mock |
| `tools/local_e2e.py` | Uploads all 5 synthetic files through the Worker mock end to end |

---

## What was already applied (live Supabase project `oklejqfzxzreqelynyat`)

Applied through the Supabase tool as four tracked migrations (in this order):

1. `phase2_media_tables` — tables `campus_devices`, `device_request_nonces`, `event_media`
   (unique on `event_id` + `kind`), `continuous_recordings`, `vision_ai_meta`; touch-updated-at
   trigger; RPCs `vision_ai_event_lookup`, `vision_ai_claim_nonce`, `vision_ai_cleanup_nonces`
   (all `SECURITY DEFINER`, executable only by `service_role`).
2. `phase2_security` — RLS on all 5 tables; policies `event_media_select_campus`,
   `continuous_select_campus`, `campus_devices_admin_select` keyed on
   `vision_ai_jwt_claim('campus_id')` (reads `app_metadata`, falls back to `user_metadata`);
   column-limited `campus_devices` grant (no `key_hash`/`activation_code_hash`); views
   `campus_devices_status`, `event_media_ready` (`security_invoker`).
3. `phase2_view_grants_hardening` — Supabase's default privileges give `anon`/`authenticated`
   ALL on new public views and PUBLIC execute on functions; this revokes those and leaves
   views SELECT-only for `authenticated`, nothing for `anon`.
4. `phase2_authenticated_select` — `SELECT` on `event_media` and `continuous_recordings` for
   `authenticated` (so the RLS policies are reachable), and explicit revoke of all write
   privileges on every Phase 2 table for `authenticated`.

Verified live: RLS enabled on all 5 tables, 3 policies present, `anon` has no table access,
`authenticated` can SELECT only, credential hash columns are not readable, RPCs are not
executable by `anon`/`authenticated`, and a simulated `authenticated` session with
`request.jwt.claims` for `srm-trp` sees only `srm-trp` rows.

To replay on a fresh project, run the four files in order with `supabase db push` or paste them
into the SQL editor. `transport_portal` (Phase 1) is untouched.

### Supabase Auth: required manual step for dashboard users

RLS policies and the Worker both read **`app_metadata.campus_id`** and **`app_metadata.role`**
(`admin` / `head_admin` for device management, anything else for read-only) from the Supabase
Auth JWT. Today the project has **0 auth users**, so there is nothing to set yet. When campus
accounts are created, an admin must set those claims with the service role, e.g.:

```bash
curl -X PUT "https://oklejqfzxzreqelynyat.supabase.co/auth/v1/admin/users/<USER_ID>" \
  -H "apikey: <SUPABASE_SECRET_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"app_metadata": {"campus_id": "srm-trp", "role": "admin"}}'
```

(Dashboard → Authentication → user → *App metadata* JSON does the same.) Without these claims
signed-in users get no rows and no admin access — they are never granted blanket access.

---

## Deploy runbook (manual steps — requires your Cloudflare account)

Everything below is interactive and account-specific, so it was **not** run in this session
(the Cloudflare connector is not available and no Cloudflare credentials exist in this
environment).

### 0. Prerequisites

- Node 20+ (`node --version`), `npx` (comes with npm).
- A Cloudflare account on the **free** plan. Do not enable billing.
- `cd cloud/worker/vision-ai-api && npx wrangler login` (one-time browser login).

### 1. Create the private R2 bucket

```bash
npx wrangler r2 bucket create vision-ai-evidence --location apac
```

Confirm in Dashboard → R2 → `vision-ai-evidence` → Settings that **Public access = Disabled**
(no `r2.dev` subdomain, no custom domain). `r2/README.md` explains the checks.

Optional (recommended): apply the lifecycle rule that aborts incomplete multipart uploads after
2 days. `cloud/r2/lifecycle.json` uses the Wrangler lifecycle format (`rules` array) and contains
**only** that rule — there is no expiry rule, so verified campus evidence is never auto-deleted.
Apply it from `cloud/worker/vision-ai-api` with Wrangler 4.x:

```bash
npx wrangler r2 bucket lifecycle set vision-ai-evidence --file ../../r2/lifecycle.json
npx wrangler r2 bucket lifecycle list vision-ai-evidence   # verify 1 rule: abort-incomplete-multipart
```

### 2. Create an R2 API token and set Worker secrets

Dashboard → R2 → *Manage R2 API Tokens* → Create API token → **Object Read & Write**, scoped to
`vision-ai-evidence` only. Then, from `cloud/worker/vision-ai-api`:

```bash
npx wrangler secret put SUPABASE_SECRET_KEY     # Supabase Dashboard -> Settings -> API keys -> secret key (sb_secret_...)
npx wrangler secret put R2_ACCESS_KEY_ID
npx wrangler secret put R2_SECRET_ACCESS_KEY
npx wrangler secret put R2_ACCOUNT_ID           # 32-hex account id (Dashboard URL or `npx wrangler whoami`)
```

`SUPABASE_URL` and the publishable key (`SUPABASE_PUBLISHABLE_KEY`) are already in `wrangler.toml`
`[vars]` (both public). Never put the secret key, the R2 secret, or the device secrets in
`gate_client` or in the Windows application.

**Supabase modern API key usage (important).**

| Key | Env name | Where it lives | How the Worker sends it |
| --- | --- | --- | --- |
| Publishable (`sb_publishable_...`) | `SUPABASE_PUBLISHABLE_KEY` | `wrangler.toml` `[vars]` (public) | `apikey: <publishable>` on GoTrue `/auth/v1/user` token verification only |
| Secret (`sb_secret_...`) | `SUPABASE_SECRET_KEY` | Wrangler secret (server-only) | `apikey: <secret>` **only** on server-side PostgREST `/rest/v1/*` and RPC calls |

All privileged PostgREST/RPC access is centralised in `cloud/worker/vision-ai-api/src/supabase.js`
(`serverKeyHeaders` → `sbRest`/`sbRpc` → typed helpers such as `listCampusDevices`,
`insertDevice`, `updateDevice`, `findEventMediaByEventKind`, `upsertContinuousRow`); `index.js`
contains no inline PostgREST helpers and never builds Supabase URLs or headers itself.

The modern keys are **not JWTs**. The Worker never sends `SUPABASE_SECRET_KEY` as
`Authorization: Bearer` (Supabase rejects a non-JWT bearer token as *Invalid JWT*);
`Authorization: Bearer` is used only for real signed-in user JWTs (the dashboard/API user
tokens), never for API keys. Elevated database access rides on the secret key's `apikey`
header (it resolves to the `service_role` Postgres role, which bypasses RLS). If
`SUPABASE_SECRET_KEY` is missing, elevated routes fail closed with
`500 supabase_not_configured` (they do **not** fall back to the legacy `SUPABASE_SERVICE_ROLE_KEY`
name). Verify after deploy with `GET /v1/health` → `supabase_secret_key_configured: true`.

### 3. Deploy the Worker

```bash
npx wrangler deploy
```

Note the printed `https://vision-ai-api.<your-subdomain>.workers.dev` URL. Check it:

```bash
curl -s https://vision-ai-api.<your-subdomain>.workers.dev/v1/health
```

Expected: `{"ok":true,"service":"vision-ai-api","version":"0.1.0","phase":2,"bucket":"vision-ai-evidence",...}`.

### 4. Register the first gate device (admin)

Requires a signed-in Supabase user whose JWT carries `app_metadata.campus_id` (e.g. `srm-trp`)
and `app_metadata.role` = `admin` (or `head_admin`).

```bash
curl -s -X POST https://vision-ai-api.<your-subdomain>.workers.dev/v1/admin/devices \
  -H "Authorization: Bearer <USER_JWT>" -H "Content-Type: application/json" \
  -d '{"device_id": "gate-pc-01", "gate_id": "main-gate", "name": "Main gate PC"}'
```

The response contains `activation_code` (`vac_…`) **once** — 15-minute validity. Hand it to the
gate PC operator; nothing else needs to be shared.

### 5. Activate and upload from the gate PC

Copy `cloud/gate_client/gate_uploader.py` to the gate PC (Python 3.9+, stdlib only, no pip
installs) and run:

```bash
python3 gate_uploader.py activate \
  --api-url https://vision-ai-api.<your-subdomain>.workers.dev \
  --device-id gate-pc-01 --code vac_...      # writes ~/.vision_ai/device.json (owner-only)

python3 gate_uploader.py upload \
  --file plate-crop.png --event-id <EVENT_ID> --kind plate-crop

python3 gate_uploader.py protect             # (re)apply + verify file/dir protection
```

Uploads are idempotent per `(event_id, kind)`; retries re-init or re-upload safely; the client
reports `verified: true` only after the Worker confirmed the object in R2.

**Credential file protection (Linux + Windows).** `DeviceCredentials.save()` creates the
credentials directory and file locked down for the current user, then verifies it; `load()`
re-checks the protection before reading the secret and refuses an insecure file
(`CredentialProtectionError`).

| Platform | Directory | File | How it is verified |
| --- | --- | --- | --- |
| Linux / macOS | `0700` | `0600` (created with `O_CREAT 0600`, never briefly world-readable) | `stat` mode bits — group/other bits must be zero |
| Windows | NTFS ACL: inheritance disabled, only current user + SYSTEM + Administrators (inherit to children) | NTFS ACL: same three principals only | DACL read as SDDL by SID (`GetNamedSecurityInfoW`); any inherited ACE or foreign principal (Everyone, Users, Authenticated Users, …) is rejected and re-fixed with `icacls /inheritance:r /grant:r ...`; a failed `icacls` raises |

`chmod(0600)` is not a security control on Windows, so the Windows path never relies on it: it
writes the temp file, locks it with `icacls`, renames it over the target (keeping the ACL) and
re-verifies the final file. Symlinks/junctions are never followed for credentials, and the
device secret is redacted from `repr()`, CLI output and error messages. On POSIX the test suite
also drops privileges (`sudo -n -u nobody`) to prove another user cannot read the file or list
the directory; on Windows the NTFS DACL test proves the same property.

### 6. Lifecycle policy (optional, read `r2/README.md` first)

`cloud/r2/lifecycle.json` contains exactly one rule: **abort incomplete multipart uploads**
older than 2 days under `campus/`. It carries **no** expiry rule, so verified event evidence and
continuous recordings are never auto-expired. Apply it with
`npx wrangler r2 bucket lifecycle set vision-ai-evidence --file ../../r2/lifecycle.json` (run
from `cloud/worker/vision-ai-api`; see `r2/README.md`) or paste the same rule into the Dashboard
(**R2 → vision-ai-evidence → Settings → Object lifecycle rules**). If a retention policy for
continuous recordings is decided later, add a separate, narrowly scoped rule — never an
`Expiration` on `campus/` or on `.../events/...`.

---

## Worker API (short reference)

Device routes use headers `x-device-key`, `x-device-timestamp`, `x-device-nonce`,
`x-device-signature`. Signature = `hex(HMAC-SHA256(key_hash, "ts\nnonce\nMETHOD\npath\nsha256hex(body)"))`
where `key_hash = sha256hex(secret)` is what the DB stores; `path` is the request path without
the query string, and `body` is the exact request body bytes. User routes use
`Authorization: Bearer <Supabase JWT>`.

**Empty-body signing (device auth).** For the two media routes below the Worker verifies the
signature against an **empty body** (`sha256hex("")`), regardless of whether the client sends a
body — `GET /v1/media/{event_id}` and `POST /v1/media/{event_id}/{kind}/download-url` (both GET
and POST are accepted on the download-url route). The Python client
(`cloud/gate_client/gate_uploader.py`) signs these two routes over `b""` and sends no body; a
signature computed over `{}` or any other body is rejected with `401 device_signature`. Bodies
are signed normally on `POST /v1/uploads*` (the JSON payload actually sent) and on JSON API
calls.

| Method + path | Auth | Purpose |
| --- | --- | --- |
| `GET /v1/health` | none | Liveness / config echo |
| `POST /v1/devices/activate` | activation code | Exchange one-time code for device key + secret (once) |
| `POST /v1/events` | device | Report a gate event (id, time, direction, vehicle type, plate, status); campus and gate come from the device; a device can only change its own events |
| `POST /v1/uploads` | device | Validate + create row + return presigned plan (single or multipart) |
| `POST /v1/uploads/{id}/parts` | device | More presigned part URLs (multipart) |
| `POST /v1/uploads/{id}/complete` | device | Complete multipart (if any), verify object in R2, mark `ready` |
| `POST /v1/uploads/{id}/abort` | device | Abort multipart, delete object, mark `failed` |
| `GET /v1/media/{event_id}` | device (empty-body signature) or JWT | List media metadata for an event (campus/gate scoped) |
| `POST /v1/media/{event_id}/{kind}/download-url` | device (empty-body signature) or JWT | 5-minute presigned GET (only when `ready`); the Python client sends **no body** and signs over the empty body |
| `GET /v1/events/{event_id}/media` | JWT | Event media list for the dashboard |
| `GET /v1/admin/devices` | JWT admin | List devices of the campus |
| `POST /v1/admin/devices` | JWT admin | Register device, returns one-time activation code |
| `POST /v1/admin/devices/{device_id}/revoke` | JWT admin | Revoke a device immediately |

Validation rules: kinds `full-frame|vehicle-crop|plate-crop|event-video` (+ continuous via
`kind=continuous-recording` with `recording_date=YYYY-MM-DD`); content types — images
`image/jpeg|png|webp`, video `video/mp4|webm|quicktime`; size caps — images 10 MiB, event video
256 MiB, continuous 512 MiB (configurable in `wrangler.toml`); events must exist in
`transport_portal.events`, belong to the device's gate (`403 event_gate_mismatch`) and to the
device's campus (`403 event_campus_mismatch`; every event in Phase 1 `transport_portal.events`
belongs to `EVENT_CAMPUS_ID` — unset means fail closed with `500 event_campus_not_configured`).
There is **no** client-controlled bypass: unknown events always return `422 event_not_found`, even
if the request body contains `allow_unlisted_event: true`. File names are sanitised; storage keys
are validated against the required layout (`keyIsAllowed`, `src/validate.js`) before any signed URL
is generated. Continuous-recording uploads are idempotent per `storage_key`: a retry (after an
interrupted upload, a failed verification or a completed upload) reuses the existing row
(`201` with a fresh upload plan, or `200 {already_ready:true}` once verified) and never creates a
duplicate row; only the device that created the row may reuse it (`403 device_scope`).

---

## Security properties (deliberate)

- Bucket is private; the only access path is a Worker-minted presigned URL (≤ 15 min upload,
  300 s download, attachment disposition).
- R2 credentials and the Supabase secret key (`SUPABASE_SECRET_KEY`, `sb_secret_...`) exist only
  as Worker secrets; the secret key travels on the `apikey` header only and never as a bearer
  token; the public publishable key (`sb_publishable_...`) is used only to verify user JWTs.
- Device secrets are shown once and stored only as SHA-256 (`key_hash`); signatures are verified
  in constant time; per-device nonces make every signed request single-use; a revoked device is
  rejected on its next request.
- On the gate PC the device secret is stored owner-only: POSIX `0600` file in a `0700` directory,
  or on Windows an NTFS DACL limited to the current user, SYSTEM and Administrators with
  inheritance disabled. Protection is verified after saving and re-checked before loading.
- Activation compares the activation-code hash in constant time (`safeEqual`), and unknown,
  revoked, expired and wrong-code activations all return the same `401 activation_invalid`
  (`"Activation failed"`) — responses never reveal whether a device exists or was revoked. Only
  an already-activated, non-revoked device gets the distinct `409 already_activated`.
- Every upload is tied to a device's campus + gate; cross-campus reads are denied both in the
  Worker and by Supabase RLS; cross-gate event association returns `403 event_gate_mismatch`.
- Supabase rows become `ready` only after the Worker confirms the object exists in R2 with the
  expected size and SHA-256 (content is stream-hashed with `crypto.DigestStream` for objects up
  to 32 MiB; larger objects rely on size + the signed `x-amz-meta-sha256` header because Workers
  cannot stream-hash unbounded objects in memory).
- Anonymous access is revoked on all Phase 2 tables/views/functions.

Known gaps / follow-ups (also in the phase report):

- `transport_portal.events` has no `campus_id` column (Phase 1 schema) — every event in that
  database is treated as belonging to the deployment's single campus declared in
  `EVENT_CAMPUS_ID` (set to `srm-trp` in `wrangler.toml`) and only devices registered to that
  campus can attach evidence to them. Add a campus column if multi-campus events arrive.
- `transport_portal` is not exposed through PostgREST; the Worker reaches it only through
  `vision_ai_event_lookup` (SECURITY DEFINER, service-role-only).
- No Supabase Auth users exist yet; `app_metadata.campus_id`/`role` must be provisioned before
  the dashboard (JWT) endpoints return anything.
- A synthetic event row `SYNTH-EVT-PHASE2-001` exists in `transport_portal.events`
  (`demo=true`, `source=phase2-synthetic-test`). Delete when no longer useful:
  `delete from transport_portal.events where _id = 'SYNTH-EVT-PHASE2-001';`
- The synthetic MP4 files are minimal containers without media samples (no ffmpeg available
  here) — valid for upload-path testing, not for playback.

---

## Tests (all run in this session, no Cloudflare needed)

Three separate layers, counted separately (no overlap between them):

| Layer | Command | Count |
| --- | --- | --- |
| Node Worker unit + route tests | `cd cloud/worker/vision-ai-api && node --test tests/*.test.mjs` | **49 tests** = 3 gate-event route tests (`tests/worker.events.test.mjs`) + 17 unit (`tests/worker.test.mjs`, pure functions: validation, signing, SigV4 goldens, `keyIsAllowed`, `safeEqual`, Supabase key headers, static guards against legacy keys/duplicated DB helpers) + 29 route (`tests/worker.routes.test.mjs`, the full Worker `fetch` against an in-memory Supabase/R2 mock, incl. modern `sb_secret_` header discipline and admin/device regressions) |
| Python integration tests | `python3 cloud/gate_client/test_gate_uploader.py` | **22 tests** (real `gate_uploader.py` client + CLI against the real Worker code running on the Node dev server; includes activation, event rejection, upload/idempotency, multipart, integrity, continuous retry, auth/replay, admin, and cross-platform credential protection: POSIX 0600, Windows NTFS ACL by SID, simulated Windows save/load/remediation, secret-redaction, and unauthorized-access checks; the Windows-only NTFS test is skipped on Linux and runs on Windows) |
| Synthetic end-to-end script | `python3 cloud/tools/local_e2e.py` | **1 script** uploading all 5 synthetic files (`cloud/synthetic/`) through the Worker mock and downloading one back; not a unit/integration test suite and not counted in either number above |

```bash
# Node Worker unit + route tests: 49 (17 unit + 29 route + 3 gate events)
cd cloud/worker/vision-ai-api && node --test tests/*.test.mjs

# Python gate client integration tests: 22 (21 pass + 1 Windows-only skip on Linux)
python3 cloud/gate_client/test_gate_uploader.py

# Synthetic end-to-end upload of all 5 files through the Worker mock
python3 cloud/tools/local_e2e.py

# Try the API locally (real Worker code, mocked Supabase/R2)
node cloud/tools/dev_worker_server.mjs   # http://127.0.0.1:8787, seeded device "dev-gate-pc"
```

The Python integration suite starts its own dev Worker on an ephemeral port (`cloud/tools/dev_worker_server.mjs`); it does not overlap with the Node suites (different process, different language, different assertions).

SigV4 signing was additionally cross-checked byte-for-byte against AWS `botocore` 1.45.1
(presigned PUT, presigned GET with response disposition, presigned multipart part, header-auth
POST `?uploads=`); golden signatures are asserted in the Worker unit tests.

## Free-tier budget

| Service | Free allowance | Phase 2 usage |
| --- | --- | --- |
| R2 storage | 10 GB-month | synthetic test files only (bytes) |
| R2 Class A ops | 1M / month | upload INIT/PUT/complete, list, multipart init/complete |
| R2 Class B ops | 10M / month | presigned GET downloads |
| R2 egress | free (unlimited) | — |
| Workers | 100k requests / day | one request per API call (never per byte) |
| Supabase | existing free project | 5 small tables in `public` |

Suggested budget guardrail: 512 MiB continuous-recording cap times a per-camera daily sync is
the main storage risk; enable the continuous-recordings expiry rule once the retention window is
decided (see `r2/README.md`).
