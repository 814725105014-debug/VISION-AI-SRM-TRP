# VISION AI and the campus cloud

Since 0.11 the cloud services live in the main line, next to the gate application. The cloud is
optional and off by default: without it, VISION AI is the same local gate system as before.

| | Gate PC (always) | Campus cloud (optional, `cloud.*` settings) |
| --- | --- | --- |
| Recognition | local ONNX models on the gate PC | none: no video or recognition in the cloud |
| Database | local SQLite (`data/`, git-ignored) | Supabase (Postgres + RLS): `gate_events`, `event_media`, devices |
| Sign-in | local accounts (scrypt hashes, server-side sessions) | campus e-mails through Firebase Authentication (roles given in VISION AI, new accounts wait for approval) or Supabase Auth (role and campus from `app_metadata`) |
| Photos | `data/evidence/` with retention | Cloudflare R2 private bucket `vision-ai-evidence` (presigned URLs only) |
| API | dashboard on localhost only | Cloudflare Worker `vision-ai-api` (`cloud/worker/vision-ai-api`) |
| Upload | — | `vision_ai/cloud.py` (queue) + `vision_ai/gate_uploader.py` (HMAC-signed device client) |

How the pieces connect:

- `vision_ai/cloud.py` holds two parts:
  - `cloud_sign_in`: a username with "@" is checked against Supabase Auth, and the local mirror
    account keeps the role.
  - `CloudSync`: a background thread that reports each finished event to the Worker and uploads
    its plate and vehicle crops.
- The Worker's `POST /v1/events` stores the event in `public.gate_events`, through the
  migration `cloud/supabase/migrations/20261217090000_gate_events.sql`.
- `vision_ai_event_lookup` now finds both Phase 1 `transport_portal.events` and gate events, so
  evidence can be attached to events the gate PC recorded itself.
- `cloud/gate_client/gate_uploader.py` loads `vision_ai/gate_uploader.py`, so the standalone
  commands in `cloud/README.md` still work.

Set-up, keys and commands: [`docs/CLOUD_SETUP.md`](CLOUD_SETUP.md). Worker architecture, API and
security properties: [`cloud/README.md`](../cloud/README.md).

## Guarantees

- No secret is stored in the repository or in VISION AI settings:
  - the Supabase secret key and R2 keys are Worker secrets (`wrangler secret put`);
  - the device secret is an owner-only file on the gate PC.
- The dashboard still listens on this PC only. The cloud is reached by outgoing HTTPS from the
  gate PC; nothing on the internet connects to the gate PC.
- Pending and rejected readings keep their status in the cloud; nothing is turned into a
  confirmed registration on the way.
- Trial results (testing phase, videos) are not uploaded unless `cloud.include_tests` is on.
- Full scene frames are not uploaded unless `frame` is added to `cloud.upload_kinds`.

## History

The cloud services were built on the branch `feature/cloud-connected-version` (from `main` at
`c0f1d6f`). There they were kept apart from the gate application while being audited (fixes F1–F9,
`cloud/REMEDIATION-F1-F9.md`). In 0.11 that branch was merged into `main`, and the gate
application was connected to it.
