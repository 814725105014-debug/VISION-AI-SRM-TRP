# VISION AI 0.12.2 — development report

## Goal

Continue from 0.12.1 while retaining its desktop window, dashboard, local ANPR, camera, history, review, testing, and optional cloud-device features. Use Firebase Authentication for the fixed verified administrator and Supabase for reviewed event metadata sync.

## Implemented

- Version metadata is set to 0.12.2.
- The Supabase `reviewed_event_metadata` table and `firebase-reviewed-sync` Edge Function are deployed. The function verifies Firebase JWT signature, issuer, audience, expiry, fixed UID/email, and verified-email claim before accepting metadata operations.
- The desktop sign-in path checks the Firebase account and verification state, maps only the fixed UID to local admin, and queues eligible reviewed events for sync.
- A separate SQLite `firebase_sync` outbox migration avoids changing the existing 0.12.1 `cloud_sync` table used by its optional Worker feature.
- Sync stays offline-safe, retries in the background, and processes at most five events per minute. It includes event metadata only; no photos or videos are sent by this integration.
- Firebase-only mode disables local account setup and management. The 0.12.1 dashboard, cameras, recognition, reports, and local processing remain in place.
- System health includes an admin-only **Test Firebase → Supabase with synthetic data** control. It round-trips one labeled synthetic row and deletes it; it does not touch local events or media.

## Verification

- Python suite: **271 passed, 4 skipped**.
- Cloudflare Worker suite: **49 passed**.
- Ruff, Python compilation, and `git diff --check` passed.
- Supabase migration and Edge Function are active.
- No real event data, photos, or videos were uploaded. A real Firebase sign-in / synthetic sync smoke test has not been run.

## Release status

- 0.12.1 remains the latest published installer.
- No 0.12.2 Windows installer or GitHub release has been built or published.
- No Git push was made.
