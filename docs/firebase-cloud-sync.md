# Firebase login and Supabase metadata sync

## Data flow

- Firebase Authentication checks the configured administrator's email/password.
- The desktop app keeps Firebase ID/refresh tokens in process memory only.
- A Supabase Edge Function verifies the Firebase ID token signature, issuer, audience, expiry, UID, email, and verified-email claim. Authorization is based on the fixed UID, not values supplied in the request body.
- The function uses Supabase's managed service-role runtime secret to write to `public.reviewed_event_metadata`. The service-role key is never included in this repository or installer.
- The local SQLite outbox retries while offline. Up to five rows are processed per minute.

Only reviewed real event metadata is synchronized: event ID/time, camera ID, direction, vehicle type, plate text, review status, and review/update timestamps. Photos, video, camera addresses/credentials, test events, and Firebase tokens/passwords are never sent to Supabase.

## Supabase deployment

Project: `VISION AI SRM TRP` (`oklejqfzxzreqelynyat`, region `ap-southeast-2`).

The additive migration creates `reviewed_event_metadata`, separate from the existing `gate_events`, device, and evidence-media tables. RLS is enabled and all direct access for `anon` and `authenticated` is revoked. The `firebase-reviewed-sync` Edge Function is deployed with Supabase JWT verification disabled because its bearer token is a Firebase JWT; the function performs Firebase's cryptographic JWT verification itself before any operation. It accepts only `probe`, `upsert`, and `delete`, validates each field, and derives `owner_uid` and campus from fixed server constants.

No local event records have been backfilled or uploaded as part of deployment. Sync begins only after the desktop app is built/installed and an authorized user signs in.

## Firebase settings

Firebase project: `vision-ai-srmtrp`. Email/password authentication must remain enabled. The configured administrator UID is `1lmQetYFNbfIyXRSOOgYPYE9uTs2`; email verification is required. Firebase web API key and Supabase publishable key are public client identifiers, not passwords. Never put Firebase service-account keys, Supabase service-role keys, passwords, or user tokens into source code or chat.

## User smoke test

Run the 0.12.2 source build, sign in through the dashboard with the verified Firebase administrator, then open **Settings → System health** and click **Test Firebase → Supabase with synthetic data**. It inserts one clearly labeled synthetic row and immediately deletes it; it does not read or upload any local event, photo, or video. A success toast confirms Firebase token verification plus the Supabase database write/delete path. The button is available only to an authenticated admin.

To check app configuration from Git Bash while the app is running:

```bash
curl -fsS http://127.0.0.1:8000/api/health | python -m json.tool
```

Expect `firebase_auth_required` and `firebase_configured` to be `true`. This health check confirms bundled configuration only; use the signed-in synthetic smoke-test button to verify the live backend path.

## Local development and verification

Run the tests with:

```bash
python -m pytest -q tests/test_firebase_cloud.py tests/test_firebase_cloud_sync.py tests/test_firebase_auth_flow.py
```

The integration has not yet been tested with a real Firebase sign-in or event sync. Until the updated Windows installer is built and tested, the published 0.9.0 installer remains the old local-login build.
