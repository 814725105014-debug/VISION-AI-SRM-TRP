# Campus cloud set-up: Firebase or Supabase sign-in, Cloudflare photo storage

VISION AI works fully on the gate PC without any of this. Turning the cloud on adds two things:

| What | Where it lives | Off by default |
| --- | --- | --- |
| **Sign-in with a campus e-mail.** Either **Firebase** (easiest: you add e-mail and password in the Firebase console, and give each person a role in VISION AI) or **Supabase** (roles kept in Supabase). Choose one. | Firebase Authentication (project `vision-ai-srmtrp`) or Supabase Auth (project `oklejqfzxzreqelynyat`) | yes |
| **Events and photos sent to the campus cloud.** Plate and vehicle crops (the full scene only if you ask for it) go to a private Cloudflare R2 bucket; each event's time, gate, direction, vehicle type, plate and status go to Supabase. | Cloudflare R2 bucket `vision-ai-evidence`, Supabase table `gate_events` | yes |

What stays the same:
- Recognition runs on the gate PC.
- The dashboard listens only on this PC.
- Local accounts (names without "@") still work, including when the internet is down.
- Events are recorded locally first; anything not yet sent is sent later.
- Pending and rejected readings keep that status in the cloud too, and trial results (testing phase, videos) are not sent.

```
 Gate PC (VISION AI)                         Supabase                  Cloudflare
 ───────────────────                         ────────                  ──────────
 sign-in "name@campus" ──── password ──────► Auth (users, roles)
 events + photos ── signed device requests ──────────────────────────► Worker vision-ai-api
                                             gate_events, event_media ◄─┤  checks the device,
                                                                        │  hands out 15-min upload links
 photo bytes ─────────── presigned PUT ────────────────────────────────► R2 vision-ai-evidence (private)
```

## The keys: what each one is and where it goes

**Never put a secret key in the repository, in a chat, or in the VISION AI settings.**

| Key | Secret? | Where you get it | Where it goes |
| --- | --- | --- | --- |
| Firebase Web API key `AIza...` | no (public by design) | Firebase → Project settings → General → Your apps | `vision_ai cloud setup --firebase-api-key` |
| Supabase URL `https://oklejqfzxzreqelynyat.supabase.co` | no | Supabase → Project Settings → API | `wrangler.toml` (already there), and `vision_ai cloud setup --supabase-url` |
| Publishable key `sb_publishable_...` | no (public by design) | Supabase → Project Settings → API Keys | `wrangler.toml` (already there), and `vision_ai cloud setup --publishable-key` |
| Secret key `sb_secret_...` | **yes** | Supabase → Project Settings → API Keys → Secret keys | **only** `npx wrangler secret put SUPABASE_SECRET_KEY` |
| R2 Access Key ID | **yes** | Cloudflare → R2 → Manage R2 API Tokens | **only** `npx wrangler secret put R2_ACCESS_KEY_ID` |
| R2 Secret Access Key | **yes** | same page; it is shown once | **only** `npx wrangler secret put R2_SECRET_ACCESS_KEY` |
| Cloudflare Account ID (32 hex characters) | not secret, but kept private | `npx wrangler whoami`, or the dashboard URL | `npx wrangler secret put R2_ACCOUNT_ID` |
| Device activation code `vac_...` | **yes**, single use, 15 min | printed once when an admin registers a gate PC (step 4) | typed once into `vision_ai cloud activate --code` |
| Device secret | **yes** | created at activation | saved by VISION AI in `%LOCALAPPDATA%\VISION AI\data\cloud\device.json`, readable only by the Windows user, SYSTEM and Administrators |

If a secret ever leaks:
- **Supabase secret key:** create a new one in the dashboard, run `wrangler secret put SUPABASE_SECRET_KEY` again, then delete the old key.
- **R2 token:** roll it the same way.
- **Gate PC:** revoke the device (step 4c) and register it again.

---

## 0. Firebase sign-in (the easy way; skip if you use Supabase sign-in)

Firebase only checks e-mail and password. **Who may do what is decided in VISION AI**, by you:

- Everyone you add in Firebase can try to sign in.
- The first time they do, their account appears in VISION AI under **Settings → Users** as
  **waiting for approval**, and they are told to ask an administrator.
- To let them in, click the account, untick **Disabled**, choose the role
  (security / operator / admin) and click **Save user**.
- Or add their e-mail there first, with a role and no password: they get in straight away at
  their first sign-in.
- To take access away, tick **Disabled** or delete the account in VISION AI; disabling the user in
  Firebase also works.

### 0a. In the Firebase console (once)
Open https://console.firebase.google.com → project **vision-ai-srmtrp**.

1. **Build → Authentication → Get started → Sign-in method → Email/Password → Enable → Save.**
   Leave "Email link" off.
2. **Authentication → Settings → User actions:** untick **Enable create (sign-up)** and
   **Enable deletion**, then **Save**. Only you then create accounts. Even if someone did sign up,
   they would only appear as "waiting for approval".
3. **Authentication → Users → Add user:** the person's e-mail and a password of at least
   10 characters. Repeat for each person.
4. Find the **Web API key**: **Project settings (gear) → General → Your apps → Web app →
   SDK setup and configuration → `apiKey`**. It starts with `AIza`.
   - This key is **not a password**: Google designs it to be public, and it only identifies the
     project.
   - VISION AI needs only this key. The rest of the web snippet (`authDomain`, `appId`,
     `measurementId`, analytics) is not used. Analytics stays off, so the gate PC sends no
     usage tracking.

### 0b. On the gate PC (PowerShell)

```powershell
$VAI  = "$env:LOCALAPPDATA\Programs\VISION AI\python\python.exe"
$DATA = "$env:LOCALAPPDATA\VISION AI\data"

& $VAI -m vision_ai --data-dir $DATA cloud setup --firebase-api-key AIza... --firebase-login
& $VAI -m vision_ai --data-dir $DATA cloud test-login --email person@trp.srmtrichy.edu.in
```

`test-login` asks for the password (hidden) and says whether Firebase accepts it. Then **restart
VISION AI** (tray icon → Stop VISION AI, then the desktop shortcut) and sign in with the e-mail.

To let new Firebase accounts in at once as view-only staff, without the approval step:
`cloud setup --firebase-default-role security`. They can never become admin automatically.
To switch Firebase sign-in off again: `cloud setup --no-firebase-login`.

If Firebase cannot be reached (no internet), campus e-mail sign-in says so. Local accounts, such
as the first `admin`, still work.

---

## 1. Supabase (in the browser, once; needed for photo upload, and for Supabase sign-in)

### 1a. Add the gate-events table
Supabase → **SQL Editor** → New query. Paste the whole file
`cloud/supabase/migrations/20261217090000_gate_events.sql` and click **Run**.

If the project has never had the other migrations, first run the four older files in
`cloud/supabase/migrations/`, oldest first. The live project already has them.

Alternatively, use the Supabase command line from the repository folder:

```bash
npx supabase login
npx supabase link --project-ref oklejqfzxzreqelynyat
npx supabase db push
```

### 1b. Close public sign-up
Supabase → **Authentication → Sign In / Providers**: turn **Allow new users to sign up** off.
Accounts are created only by an administrator.

### 1c. Create the people who may sign in
Supabase → **Authentication → Users → Add user → Create new user**. Enter the e-mail and a
password of at least 10 characters, and tick **Auto Confirm User**.

Then give each person a campus and a role, again in the **SQL Editor**:

```sql
-- role: head_admin or admin -> VISION AI administrator; operator -> can review readings;
--       security -> view only. Any other role, or another campus, cannot sign in.
update auth.users
set raw_app_meta_data = raw_app_meta_data || '{"campus_id": "srm-trp", "role": "admin"}'::jsonb
where email = 'transport.admin@trp.srmtrichy.edu.in';

-- check
select email, raw_app_meta_data from auth.users order by email;
```

To take access away, change the role to something else (for example `"none"`) or delete the
user.

The role is checked at every sign-in. A session that is already open lasts until it ends; the
default is 12 hours, set by "Sign-in lasts (hours)" in Settings. To end a session sooner,
disable the person in VISION AI under Settings → Users.

## 2. Cloudflare (from the repository folder, once)

Install Node.js 20 or newer from https://nodejs.org first. Then:

```bash
cd cloud/worker/vision-ai-api
npx wrangler login                     # opens the browser once
npx wrangler whoami                    # shows your Account ID
npx wrangler r2 bucket create vision-ai-evidence --location apac
npx wrangler r2 bucket lifecycle set vision-ai-evidence --file ../../r2/lifecycle.json
```

In the dashboard, open **R2 → vision-ai-evidence → Settings** and check that **Public access**
is **Disabled**.

Then create the storage key: **R2 → Manage R2 API Tokens → Create API token**.
- Permission: **Object Read & Write**.
- Apply to: **only the `vision-ai-evidence` bucket**.

Copy the Access Key ID and the Secret Access Key, then store the four secrets in the Worker.
Each command asks for the value; paste it and press Enter.

```bash
npx wrangler secret put SUPABASE_SECRET_KEY     # sb_secret_...
npx wrangler secret put R2_ACCESS_KEY_ID
npx wrangler secret put R2_SECRET_ACCESS_KEY
npx wrangler secret put R2_ACCOUNT_ID           # the 32-character Account ID
npx wrangler deploy
```

`wrangler deploy` prints the Worker address, for example
`https://vision-ai-api.<your-subdomain>.workers.dev`. Check it:

```bash
curl -s https://vision-ai-api.<your-subdomain>.workers.dev/v1/health
```

The answer should contain `"ok":true` and `"supabase_secret_key_configured":true`.

To update the Worker later (for example after `git pull`), run `npx wrangler deploy` again in
the same folder. The secrets stay as they are.

## 3. The gate PC: Supabase sign-in (only if you do not use Firebase sign-in)

These two lines save typing:

```powershell
$VAI  = "$env:LOCALAPPDATA\Programs\VISION AI\python\python.exe"
$DATA = "$env:LOCALAPPDATA\VISION AI\data"
```

Turn on Supabase e-mail sign-in, then check one account. If you use Firebase sign-in
(section 0), skip this section; the `$VAI` and `$DATA` lines are still needed for steps 4–5.

```powershell
& $VAI -m vision_ai --data-dir $DATA cloud setup `
    --supabase-url https://oklejqfzxzreqelynyat.supabase.co `
    --publishable-key sb_publishable_ZYN0-EZ0DZnlYZ4fyEkqJw_3FeT73Oh `
    --campus srm-trp --login

& $VAI -m vision_ai --data-dir $DATA cloud test-login --email transport.admin@trp.srmtrichy.edu.in
```

`test-login` asks for the password and prints the role VISION AI would give.

## 4. Register the gate PC with the cloud

A gate PC uploads with its own device key, never with your password. An admin registers it once
and hands over a one-time code.

### 4a. Get an admin sign-in token
In PowerShell, as a Supabase user with role `admin` or `head_admin`:

```powershell
$SB   = "https://oklejqfzxzreqelynyat.supabase.co"
$PUB  = "sb_publishable_ZYN0-EZ0DZnlYZ4fyEkqJw_3FeT73Oh"
$API  = "https://vision-ai-api.<your-subdomain>.workers.dev"
$cred = Get-Credential -Message "Supabase admin e-mail and password"
$body = @{ email = $cred.UserName; password = $cred.GetNetworkCredential().Password } | ConvertTo-Json
$TOKEN = (Invoke-RestMethod -Method Post -Uri "$SB/auth/v1/token?grant_type=password" `
          -Headers @{ apikey = $PUB } -ContentType "application/json" -Body $body).access_token
```

### 4b. Register the device
`gate_id` is the gate this PC watches: lower case, letters, digits, `-` and `_`.

```powershell
$dev = @{ device_id = "gate-pc-01"; gate_id = "main-gate"; name = "Main gate PC" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$API/v1/admin/devices" `
    -Headers @{ Authorization = "Bearer $TOKEN" } -ContentType "application/json" -Body $dev
```

The answer contains `activation_code` (`vac_...`). It is shown once and is valid for 15 minutes.

### 4c. List or revoke devices

```powershell
Invoke-RestMethod -Uri "$API/v1/admin/devices" -Headers @{ Authorization = "Bearer $TOKEN" }
Invoke-RestMethod -Method Post -Uri "$API/v1/admin/devices/gate-pc-01/revoke" `
    -Headers @{ Authorization = "Bearer $TOKEN" }
```

## 5. The gate PC: activate and start uploading

```powershell
& $VAI -m vision_ai --data-dir $DATA cloud setup --api-url $API --upload
& $VAI -m vision_ai --data-dir $DATA cloud activate --device-id gate-pc-01 --code vac_...
& $VAI -m vision_ai --data-dir $DATA cloud sync      # send what is waiting now, and show the result
& $VAI -m vision_ai --data-dir $DATA cloud status
```

**Restart VISION AI** (tray icon → Quit, then the desktop shortcut) so that the running program
uses the new settings. From then on it sends new events every 30 seconds. The **System health**
page has a **Campus cloud** card showing what was sent, what is waiting and any problem.

Options for `cloud setup`:

| Option | Meaning |
| --- | --- |
| `--kinds plate,vehicle` | Which photos to upload: `plate`, `vehicle`, `frame` (the whole scene, which also shows people and other cars, so it is off unless you add it). |
| `--include-tests` | Also send trial results (testing phase, videos). Off by default. |
| `--no-upload` / `--no-login` | Turn either part off again. |

## 6. Where to find things afterwards

- **Photos:** Cloudflare → R2 → `vision-ai-evidence`, under
  `campus/srm-trp/gates/<gate>/events/<event id>/plate-crop/...`. The bucket is private; links
  are made by the Worker and expire after 5 minutes.
- **Events:** Supabase → Table Editor → `gate_events`. Photo records are in `event_media`
  (`status = ready` means the photo was checked after upload).
- **Who signed in:** VISION AI → Settings → Activity log (`login` with the e-mail).

## 7. If something does not work

| What you see | What to do |
| --- | --- |
| "Campus sign-in unreachable; use a local account." | No internet, or wrong `--supabase-url` / `--publishable-key`. Local accounts still work. |
| "Wrong username or password." for a campus e-mail | Wrong password, or the user has no `campus_id: srm-trp` / no allowed role (step 1c). Check with `cloud test-login`. |
| Campus cloud card: "on, but this PC is not activated" | Do step 4 and `cloud activate`. |
| "Cloud refused: 401 ..." | The device was revoked or the PC clock is more than 5 minutes off. Fix the clock, or register and activate again. |
| "Cloud not reachable" | No internet. Nothing is lost: it retries with growing pauses (up to an hour). |
| "Refused by the cloud" count grows | Run `cloud status` and read `last_error`. Usually the Worker or Supabase migration is older than this version: redo steps 1a and 2 (`npx wrangler deploy`). |
