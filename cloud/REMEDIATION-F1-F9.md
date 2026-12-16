# Remediation report — deployment-readiness findings F1–F9

Scope: local branch `arena/53e346a6-vision-ai-srm-trp` and files under `cloud/` only.
No Worker deployment, no Cloudflare change, no migration executed against the live Supabase
project (verified: `supabase_migrations.schema_migrations` still holds the same 4 rows).

## Before / after findings table

| ID | Severity | Before | After | Evidence |
| --- | --- | --- | --- | --- |
| F1 | High | Local migration files `202612160001..0004` diverged from the SQL actually applied live. Disk `0003` would have **revoked** `authenticated` execute on `vision_ai_jwt_claim(text)` (live keeps it and needs it for RLS), carried extra revokes absent live and omitted the live `vision_ai_touch_updated_at` grants; disk `0004` had 2 extra view revokes and was missing the `anon` write revokes. | Files replaced with the **exact** live statements under the live timestamps `20261216070339_phase2_media_tables.sql`, `20261216070351_phase2_security.sql`, `20261216070418_phase2_view_grants_hardening.sql`, `20261216070434_phase2_authenticated_select.sql`; old `0001..0004` deleted; `cloud/README.md` folder map updated. No SQL was executed against live. | `sha256sum` of each disk file equals the live `statements[1]` hash: `455da026…`, `307c282c…`, `3022d302…`, `0bea06c8…` (see details below). |
| F2 | High | `cloud/r2/lifecycle.json` was in the AWS S3 lifecycle format (uppercase `Rules`, `Expiration`, `AbortIncompleteMultipartUpload`), which `wrangler r2 bucket lifecycle set` rejects (`must contain a 'rules' array`), and it contained an **expiry rule** that could delete verified campus evidence. Docs said `lifecycle set --file` with S3-format description. | Rewritten to the Wrangler 4.174.0 format: `{"rules":[{"id":"abort-incomplete-multipart","enabled":true,"conditions":{"prefix":"campus/"},"abortMultipartUploadsTransition":{"condition":{"type":"Age","maxAge":172800}}}]}` — one rule, 2-day abort of incomplete multipart uploads under `campus/`, **no expiry rule**. `cloud/r2/README.md` and `cloud/README.md` now give the verified command `npx wrangler r2 bucket lifecycle set vision-ai-evidence --file ../../r2/lifecycle.json` (run from `cloud/worker/vision-ai-api`) and `… lifecycle list vision-ai-evidence`. | Format/semantics checked against the installed `wrangler@4.174.0` `wrangler-dist/cli.js` (`r2BucketLifecycleSetCommand`, `putLifecycleRules`, `tableFromLifecycleRulesResponse`). `python3 -c json.load` confirms 1 rule with `maxAge: 172800`. |
| F3 | Med | Client could pass `allow_unlisted_event: true` and attach evidence to an unknown event; no campus check on event association. | Bypass removed from `src/index.js` (`checkEventAssociation` never reads the flag). Server-side rules: event must exist (`422 event_not_found`), belong to the device's gate (`403 event_gate_mismatch`) and to the device's campus (`403 event_campus_mismatch`, comparing `device.campus_id` with `EVENT_CAMPUS_ID`, which is `srm-trp` in `wrangler.toml`; missing config fails closed with `500 event_campus_not_configured`). `EVENT_ASSOCIATION_MODE` removed. | Node routes: `F3: allow_unlisted_event is ignored…`, `F3: cross-campus event references are rejected…`, `F3: missing EVENT_CAMPUS_ID fails closed`; Python: `test_05b_allow_unlisted_event_bypass_is_ignored`. |
| F4 | Med | Retrying a continuous-recording upload on the same `storage_key` hit the UNIQUE index → Worker returned 502; the mock had no duplicate check, so the bug was invisible to tests. | `upsertContinuousRow()` reuses the existing row by `storage_key`: in-flight/failed rows are re-planned (`201`, `attempt` bumped), verified rows return `200 {already_ready:true, media}`; only the creating device may reuse the row (`403 device_scope`); concurrent-insert race handled. Mock now mirrors the `storage_key` unique index. Python client surfaces `already_ready` on `UploadResult` and signs continuous uploads as `demo` flag preserved. | Node routes: retry-after-success, retry-after-interrupted-upload (+ failed verification), other-device-cannot-reuse; Python: `test_08b_continuous_recording_retry_is_idempotent`, `test_08c_continuous_recording_retry_after_interrupted_upload`; `local_e2e.py` unchanged (1 continuous row). |
| F5 | Med | `.gitignore` lacked `node_modules/`, `.wrangler/`, `.dev.vars`, `.env.*`, `*.pem`, `*.key` (only `.env` at line 109). | Added a `cloud/` section: `node_modules/`, `.wrangler/`, `.worker/`, `.dev.vars`, `.env`, `.env.*` (with `!.env.example`, `!.env.sample`), `*.pem`, `*.key`, `__pycache__/`, `*.pyc`, `cloud/gate_client/credentials*.json`. Verified with `git check-ignore` that the required non-secret configs (`wrangler.toml`, `lifecycle.json`, `manifest.json`, `README.md`) stay tracked and no secret/credential file is staged. | `git status`: only `M .gitignore` and `?? cloud/`; secret scan clean. |
| F6 | Low | `keyIsAllowed()` in `src/validate.js` was never called — keys were generated correctly but never re-validated before signing. | `requireAllowedKey()` is now called before every presign: `buildUploadPlan()` (upload plans), event-media and continuous-row creation, and the `download-url` route (before `presignGet`). A tampered row outside the layout returns `500 invalid_storage_key` and **no** URL. Docs match (`cloud/r2/README.md` object layout). | Node unit: `keyIsAllowed rejects malformed paths, traversal attempts and unauthorized prefixes`; Node routes: `F6: download-url refuses a storage key outside the evidence layout (no signed URL)`, `F6: uploads with an invalid path segment are refused before any row or presign`. |
| F7 | Low | `cloud/README.md` said "20 tests" (Worker) and "13 tests" (Python) — both stale, and the layers were not distinguished. | Counts corrected and separated: **34 Node tests** (13 unit in `tests/worker.test.mjs` + 21 route in `tests/worker.routes.test.mjs`), **16 Python integration tests** (`cloud/gate_client/test_gate_uploader.py`), **1 synthetic e2e script** (`cloud/tools/local_e2e.py`, not counted in either suite). Migration filenames in the folder map updated to the live ones. | README "Tests" section; counts from `grep -c '^test('` and `def test_`. |
| F8 | Low | The empty-body signature rule for `GET /v1/media/{event_id}` and `POST /v1/media/{event_id}/{kind}/download-url` was undocumented (a client signing `{}` got `401 device_signature`). | Worker verifies these two routes against an **empty body** (`sha256("")`) regardless of sent bytes; documented in `cloud/README.md` ("Empty-body signing (device auth)" + route table). Python client signs `b""` and sends no body for both routes — Worker and client agree exactly. | Node route: `F8: device signatures on media routes must be computed over an empty body` (empty body → 200, `{}` signature → 401 `device_signature`); Python `test_03`, `test_09`, `test_10` exercise both routes. |
| F9 | Low | Activation returned `403 device_revoked` before checking the code (disclosing device state) and compared hashes with `!==`. | `safeEqual()` (constant-time) compares the activation-code hash; unknown, revoked, expired and wrong-code devices all return the identical `401 activation_invalid` / `"Activation failed"`; only an already-activated, non-revoked device gets `409 already_activated`. Docs updated. | Node routes: `F9: activation errors do not disclose revocation or existence; code compared in constant time`; Node unit: `safeEqual rejects different lengths without throwing`. |

## F1 migration reconciliation — details

Each file is byte-identical to `statements[1]` of the corresponding row in
`supabase_migrations.schema_migrations` (no trailing newline; adding one breaks the hash):

| Live version | Name | Chars | SHA-256 |
| --- | --- | --- | --- |
| 20261216070339 | phase2_media_tables | 9839 | `455da02682d103012bc06339b8c49a241ceb1c137ff6bd7a3290f8315a46e50e` |
| 20261216070351 | phase2_security | 3452 | `307c282c8d81599940f5feda0f4cfbab99f86a8a4130ddafd578c87bc50abfe2` |
| 20261216070418 | phase2_view_grants_hardening | 1016 | `3022d3021a1c0fb43f0280c588e0c70534b7935116be18efbecf91cfa613cc8b` |
| 20261216070434 | phase2_authenticated_select | 955 | `0bea06c8af8f4c25129d5ee2b72938b844e3de4d768e2164a8f76b73002913f1` |

Pre-reconciliation deltas (old disk → live):

- **0001 / 0002**: comments and whitespace only; identical SQL semantics.
- **0003 (view/function grants hardening)**:
  - old disk revoked `execute on vision_ai_jwt_claim(text)` from `public, anon, authenticated`;
    live revokes only `public, anon` and **grants** `execute … to authenticated, service_role`
    (the views' RLS policies call it — revoking from `authenticated` would break dashboard reads);
  - old disk had extra revokes of `vision_ai_event_lookup`, `vision_ai_claim_nonce`,
    `vision_ai_cleanup_nonces` from API roles (absent live);
  - old disk omitted the live `revoke all on function vision_ai_touch_updated_at()` from
    `public, anon, authenticated` + `grant execute … to service_role`.
- **0004 (authenticated select)**:
  - old disk had 2 extra revokes of the views from `authenticated`/`anon` beyond live;
  - live grants `select on event_media, continuous_recordings to authenticated` and revokes
    `insert, update, delete, truncate` on the 5 Phase 2 tables from `authenticated, anon`
    (old disk listed different tables and omitted `anon`).

Live privilege re-check (read-only): `authenticated` retains `execute` on
`vision_ai_jwt_claim(text)` and SELECT-only access to `event_media`, `continuous_recordings`,
`campus_devices_status`, `event_media_ready`; `anon` has no privileges.

## Final verification (all executed in this session)

| Check | Result |
| --- | --- |
| Node Worker unit + route tests (`node --test tests/*.test.mjs`) | **34 pass / 0 fail** (13 unit + 21 route) |
| Python gate-client integration tests (`python3 cloud/gate_client/test_gate_uploader.py`) | **16 pass / 0 fail** |
| Synthetic e2e (`python3 cloud/tools/local_e2e.py`) | **LOCAL E2E OK** (5 synthetic files; 4 event_media + 1 continuous rows; download round-trip verified) |
| `npx wrangler@4.174.0 deploy --dry-run --outdir /tmp/wrangler-dry-f9` | exit 0 — Total Upload 52.10 KiB / gzip 12.97 KiB; `.wrangler/` removed afterwards |
| Secret scan (`cloud/` for `sb_secret_`, JWTs, private keys, service-role values) | no secret values; only identifier/doc mentions |
| `git status` | `M .gitignore`, `?? cloud/` only; all `cloud/` work uncommitted by design |
| ANPR source + SQLite DB | untouched (`git status` clean for `vision_ai/`; no `*.db`/`*.sqlite` modified) |
| Live Supabase | no migration applied, no schema/privilege change this session; `schema_migrations` = same 4 rows |
| Worker deployment / Cloudflare | not performed |

## Readiness status

All nine approved findings (F1–F9) are fixed and covered by tests; the code and docs are
internally consistent. The cloud package is **ready for deployment once the remaining manual
operator steps are run by you** (none of them performed here):

1. Create the private R2 bucket `vision-ai-evidence` (`--location apac`, no public access).
2. Create R2 API token; set the 4 Worker secrets (`SUPABASE_SECRET_KEY` (modern `sb_secret_...`;
   previously `SUPABASE_SERVICE_ROLE_KEY`), `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`,
   `R2_SECRET_ACCESS_KEY`).
3. `npx wrangler deploy` from `cloud/worker/vision-ai-api`.
4. Optional but recommended: apply `cloud/r2/lifecycle.json` with
   `npx wrangler r2 bucket lifecycle set vision-ai-evidence --file ../../r2/lifecycle.json`.
5. Provision Supabase Auth users with `app_metadata.campus_id` / `role` before using dashboard
   JWT endpoints; remove synthetic event `SYNTH-EVT-PHASE2-001` when no longer needed.

Awaiting your approval before any commit/push/deploy step.
