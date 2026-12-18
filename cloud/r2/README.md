# Cloudflare R2 — private evidence bucket (`vision-ai-evidence`)

Phase 2 keeps **all** evidence in one private bucket. Nothing is publicly readable: there is no
r2.dev subdomain and no custom domain attached. The only way in or out is a short-lived presigned
URL minted by the `vision-ai-api` Worker, and the Worker only mints one after authenticating the
caller (device HMAC or Supabase Auth JWT).

## Bucket facts

| Setting | Value |
| --- | --- |
| Account | your Cloudflare account (the Worker needs `R2_ACCOUNT_ID`) |
| Bucket name | `vision-ai-evidence` |
| Binding (wrangler) | `EVIDENCE_BUCKET` -> `vision-ai-evidence` (see `worker/vision-ai-api/wrangler.toml`) |
| Public access | **disabled** — no `r2.dev`, no custom domain |
| Location hint | `apac` recommended for a Tamil Nadu campus (create-time only; cannot be changed later) |
| Default storage class | Standard |

Free tier (as of Phase 2): 10 GB-month storage, 1M Class A operations/month, 10M Class B
operations/month, zero egress. The Worker itself is on the Workers free plan (100k requests/day).

### Create the bucket (manual, first deployment)

Dashboard route: **R2 Object Storage -> Create bucket -> name `vision-ai-evidence` -> location
APAC -> do not enable public access**.

CLI route (from `cloud/worker/vision-ai-api` after `npx wrangler login`):

```bash
npx wrangler r2 bucket create vision-ai-evidence --location apac
```

Then make sure the two R2 API tokens exist (Dashboard -> R2 -> Manage R2 API Tokens ->
Create API token -> **Object Read & Write** scoped to `vision-ai-evidence`):

```bash
npx wrangler secret put R2_ACCOUNT_ID          # 32-hex account id (Dashboard URL or `npx wrangler whoami`)
npx wrangler secret put R2_ACCESS_KEY_ID
npx wrangler secret put R2_SECRET_ACCESS_KEY
```

The S3 endpoint is `https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com` and region is `auto`.

## Object layout (fixed by the Worker)

```
campus/{campus_id}/gates/{gate_id}/events/{event_id}/
    full-frame/<file>
    vehicle-crop/<file>
    plate-crop/<file>
    event-video/<file>
campus/{campus_id}/gates/{gate_id}/continuous-recordings/{camera_id}/{YYYY-MM-DD}/<file>
```

The Worker validates every key against this layout (`keyIsAllowed` in `src/validate.js`) before
any signed URL is generated (upload plans and download URLs both call `requireAllowedKey`, and the
key is validated before a metadata row is written) and sanitises file names, so nothing outside
these prefixes can be written or signed through the API. A tampered row whose `storage_key` falls
outside the layout is refused with `500 invalid_storage_key` and no URL is returned.

## Lifecycle policy

`lifecycle.json` in this folder uses the **Wrangler R2 lifecycle format** (a lowercase `rules`
array with `id`, `enabled`, `conditions.prefix` and `abortMultipartUploadsTransition.condition`;
this is the shape `wrangler r2 bucket lifecycle set` parses — verified against wrangler
4.174.0). Apply it from `cloud/worker/vision-ai-api` (or adjust the relative path) with:

```bash
npx wrangler r2 bucket lifecycle set vision-ai-evidence --file ../../r2/lifecycle.json
npx wrangler r2 bucket lifecycle list vision-ai-evidence
```

You can also paste the same rule into
**R2 -> vision-ai-evidence -> Settings -> Object lifecycle rules**. The `--file` path is relative
to the current working directory; run the command from `cloud/worker/vision-ai-api` as above
(`../../r2/lifecycle.json` resolves to `cloud/r2/lifecycle.json`).

The file contains exactly **one** rule:

1. **`abort-incomplete-multipart`** (Enabled, prefix `campus/`) — aborts unfinished multipart
   uploads older than 2 days (`abortMultipartUploadsTransition.condition = {type: "Age",
   maxAge: 172800}`). This matters for the free tier: incomplete parts count towards storage
   until aborted.

There is **no `Expiration` rule** in the file. A lifecycle rule is a prefix match, so an
`Expiration` on `campus/` (or on anything containing `.../events/...`) would delete verified
campus evidence. Event evidence has `retention_class = 'event'` and a nullable `expires_at`
column in Supabase for future policy work; no automatic deletion is applied to it today.

If a retention window for continuous recordings is decided later, add a **separate, narrowly
scoped** rule (e.g. prefix `campus/srm-trp/gates/main-gate/continuous-recordings/` with a
`deleteObjectsTransition`), never an `Expiration` on `campus/`. Event evidence (`.../events/...`)
must never be placed under an expiry rule without an explicit campus retention decision.

## Checking that the bucket stayed private

- Dashboard -> R2 -> `vision-ai-evidence` -> Settings: **Public access** must be `Disabled`.
- `curl -sI https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com/vision-ai-evidence` without a
  signature should return `403`.
- An unsigned GET of any `campus/...` key must return `403`; only a URL carrying
  `X-Amz-Signature` issued by the Worker works, and it expires after 300 s.

## Cost guardrails baked into the Worker

| Guard | Value | Where |
| --- | --- | --- |
| Max image bytes | 10 MiB | `MAX_IMAGE_BYTES` |
| Max event video bytes | 256 MiB | `MAX_EVENT_VIDEO_BYTES` |
| Max continuous recording bytes | 512 MiB | `MAX_CONTINUOUS_BYTES` |
| Multipart part size | 8 MiB (min 5 MiB per R2) | `MULTIPART_PART_SIZE` |
| Presigned upload URL lifetime | 900 s | `UPLOAD_URL_TTL` |
| Presigned download URL lifetime | 300 s | `DOWNLOAD_URL_TTL` |
| Byte relay through the Worker | **none** — device PUTs to R2 directly; downloads are R2 GETs | `src/r2.js` |

Only verification (`complete`) reads an object through the binding, and it streams the hash
through `crypto.DigestStream` for objects up to 32 MiB (larger objects are checked by size and
stored SHA-256 metadata only).
