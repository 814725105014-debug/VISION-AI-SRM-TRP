# VISION AI — SRM TRP: two independent versions

| | LOCAL (original) | CLOUD (this repository) |
| --- | --- | --- |
| Folder | `VISION-AI-SRM-TRP` | `VISION-AI-SRM-TRP-CLOUD` |
| Git branch | `main` @ `c0f1d6f` | `feature/cloud-connected-version` (from `main` @ `c0f1d6f`) |
| Database | local SQLite (`data/`, git-ignored) | Supabase (Postgres + RLS) for media/device metadata; local SQLite still used for local ANPR |
| Authentication | existing local authentication | Supabase Auth (JWT), plus per-device HMAC keys |
| Evidence storage | existing local evidence storage | Cloudflare R2 private bucket `vision-ai-evidence` (presigned URLs only) |
| API | none | Cloudflare Worker `vision-ai-api` (`cloud/worker/vision-ai-api`) |
| Gate upload | n/a | `cloud/gate_client/gate_uploader.py` (stdlib-only, HMAC-signed, retry-safe) |
| Cloud dependency | **none** | Supabase + Cloudflare (free tier) |

## Guarantees

- The original local folder is treated as **read-only**: no Python source, database, config,
  entry point or dashboard changes, and no commits/pushes to `main`.
- All cloud work lives in `VISION-AI-SRM-TRP-CLOUD` on branch `feature/cloud-connected-version`.
  Nothing is pushed until approved; `main` is never merged into or modified.
- The ANPR engine architecture (`vision_ai/`) and SQLite functionality are preserved unchanged in
  the cloud repository; Supabase and Cloudflare integration are separate modules under `cloud/`
  with their own configuration (`cloud/worker/vision-ai-api/wrangler.toml`, `cloud/r2/lifecycle.json`)
  and their own runtime data; no `.env`, `.dev.vars`, credentials, `node_modules`, virtualenvs or
  databases are copied between the two versions.

## Cloud implementation (all under `cloud/`)

- `cloud/supabase/migrations/` — 4 SQL migrations, byte-identical to the statements applied in
  live `supabase_migrations.schema_migrations` (timestamps `20261216070339` … `20261216070434`).
- `cloud/worker/vision-ai-api/` — Worker source (`src/`), config (`wrangler.toml`), tests
  (`tests/`: 15 unit + 24 route = 39 Node tests; uses the modern Supabase keys
  `SUPABASE_PUBLISHABLE_KEY` in `[vars]` and `SUPABASE_SECRET_KEY` as a Worker secret, sent on
  the `apikey` header only — never as `Authorization: Bearer`).
- `cloud/gate_client/` — Python gate uploader + 22 integration tests (incl. cross-platform credential-file protection).
- `cloud/r2/` — R2 lifecycle policy (`lifecycle.json`, Wrangler format; only the 2-day
  abort-incomplete-multipart rule, **never** an expiry rule on verified evidence) + README.
- `cloud/synthetic/` — tiny synthetic PNG/MP4 test files + `manifest.json` (hashes, bytes).
- `cloud/tools/` — `dev_worker_server.mjs` (real Worker on an in-memory mock), `local_e2e.py`,
  `make_synthetic_media.py`.
- `cloud/README.md` — full architecture, deployment runbook, API reference and test counts.
- `cloud/REMEDIATION-F1-F9.md` — deployment-readiness audit fixes F1–F9, before/after.

## Deployment status

Nothing is deployed from this branch yet. The Worker, R2 bucket, lifecycle policy, secrets and
Supabase Auth users are created by operator steps listed in `cloud/README.md`; the live Supabase
project already has the 4 Phase 2 migrations applied and was not modified during the F1–F9
remediation.
