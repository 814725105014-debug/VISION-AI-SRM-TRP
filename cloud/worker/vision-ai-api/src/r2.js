// R2 (S3-compatible) operations:
//  - single PUT presigned URLs for images and small files
//  - multipart uploads straight to R2 (parts never pass through the Worker)
//  - complete/abort multipart, verify objects via the R2 binding
//  - short-lived GET presigned URLs

import { HttpError } from "./errors.js";
import { sha256HexOf, signR2Request } from "./sigv4.js";

const VERIFY_INLINE_MAX = 32 * 1024 * 1024; // stream-hash objects up to 32 MiB in the Worker

function creds(env) {
  const accessKeyId = env.R2_ACCESS_KEY_ID;
  const secretAccessKey = env.R2_SECRET_ACCESS_KEY;
  const accountId = env.R2_ACCOUNT_ID;
  if (!accessKeyId || !secretAccessKey || !accountId) {
    throw new HttpError(500, "r2_not_configured", "R2 credentials are not configured");
  }
  return { accessKeyId, secretAccessKey, accountId };
}

function bucketName(env) {
  return env.R2_BUCKET_NAME || "vision-ai-evidence";
}

/** Single-PUT presigned URL. Content-Type and x-amz-meta-sha256 are signed, so the device must
 * send exactly those headers. */
export async function presignPut(env, key, { contentType, sha256Hex, expiresIn }) {
  const c = creds(env);
  const out = await signR2Request({
    method: "PUT",
    ...c,
    bucket: bucketName(env),
    key,
    expiresIn,
    contentType,
    metaSha256Hex: sha256Hex,
  });
  return { url: out.url, method: "PUT", headers: out.headers, expiresIn };
}

/** Short-lived GET URL (forces attachment disposition when a file name is given). */
export async function presignGet(env, key, { expiresIn, fileName }) {
  const c = creds(env);
  const out = await signR2Request({
    method: "GET",
    ...c,
    bucket: bucketName(env),
    key,
    expiresIn,
    query: fileName ? { "response-content-disposition": `attachment; filename="${fileName}"` } : {},
  });
  return { url: out.url, method: "GET", headers: out.headers, expiresIn };
}

/** Small server-side R2 API call (initiate / complete / abort multipart). */
async function r2Api(env, { method, key, query, body = "", headers = {} }) {
  const c = creds(env);
  const out = await signR2Request({
    method,
    ...c,
    bucket: bucketName(env),
    key,
    expiresIn: 300,
    query,
    body,
    useHeaderAuth: true,
    contentType: headers["content-type"],
    metaSha256Hex: headers["x-amz-meta-sha256"],
  });
  // Workers derives `host` from the URL; setting it manually is forbidden there.
  const { host: _host, ...sendHeaders } = out.headers;
  const res = await fetch(out.url, {
    method,
    headers: { ...sendHeaders, ...(headers["content-type"] ? { "content-type": headers["content-type"] } : {}) },
    body: method === "GET" || method === "HEAD" || method === "DELETE" ? undefined : body,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new HttpError(502, "r2_error", `R2 ${method} failed (${res.status}): ${text.slice(0, 200)}`);
  }
  return res;
}

export async function initiateMultipart(env, key, { contentType, sha256Hex }) {
  const res = await r2Api(env, {
    method: "POST",
    key,
    query: { uploads: "" },
    headers: { "content-type": contentType, "x-amz-meta-sha256": sha256Hex },
  });
  const xml = await res.text();
  const m = /<UploadId>([^<]+)<\/UploadId>/.exec(xml);
  if (!m) throw new HttpError(502, "r2_multipart", "R2 did not return an upload id");
  return m[1];
}

export async function presignUploadPart(env, key, { uploadId, partNumber, expiresIn }) {
  const c = creds(env);
  const out = await signR2Request({
    method: "PUT",
    ...c,
    bucket: bucketName(env),
    key,
    expiresIn,
    query: { partNumber: String(partNumber), uploadId },
  });
  return { url: out.url, method: "PUT", headers: out.headers, expiresIn };
}

export async function completeMultipart(env, key, uploadId, parts) {
  const body =
    "<CompleteMultipartUpload>" +
    parts
      .slice()
      .sort((a, b) => a.partNumber - b.partNumber)
      .map((p) => `<Part><PartNumber>${p.partNumber}</PartNumber><ETag>${p.etag}</ETag></Part>`)
      .join("") +
    "</CompleteMultipartUpload>";
  await r2Api(env, { method: "POST", key, query: { uploadId }, body });
}

export async function abortMultipart(env, key, uploadId) {
  await r2Api(env, { method: "DELETE", key, query: { uploadId } }).catch(() => null);
}

/** Recompute SHA-256 by streaming the stored object through Cloudflare's DigestStream. */
async function streamSha256(objectBody) {
  if (typeof crypto.DigestStream !== "function" || typeof objectBody.pipeTo !== "function") {
    return null; // not available (e.g. plain Node test runtime)
  }
  const digest = new crypto.DigestStream("SHA-256");
  await objectBody.pipeTo(digest);
  const out = await digest.digest;
  return [...new Uint8Array(out)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Verify an uploaded object using the R2 binding: it must exist, have the expected size and
 * sha256 metadata; objects up to 32 MiB are also stream-hashed to prove the content matches.
 */
export async function verifyObject(env, key, expectedBytes, expectedSha256Hex) {
  const bucket = env.EVIDENCE_BUCKET;
  if (!bucket) throw new HttpError(500, "r2_not_configured", "R2 binding is missing");
  const head = await bucket.head(key);
  if (!head) return { ok: false, reason: "object not found in bucket" };
  const meta = head.customMetadata || {};
  const metaSha = String(meta.sha256 || "").toLowerCase();
  if (expectedBytes && head.size !== expectedBytes) {
    return { ok: false, reason: `size mismatch: stored ${head.size}, expected ${expectedBytes}` };
  }
  if (metaSha && metaSha !== expectedSha256Hex) {
    return { ok: false, reason: "sha256 metadata does not match the upload request" };
  }
  let computed = null;
  if (head.size <= VERIFY_INLINE_MAX) {
    const body = await bucket.get(key);
    if (body && body.body) computed = await streamSha256(body.body);
    if (computed && computed !== expectedSha256Hex) {
      return { ok: false, reason: "content sha256 does not match the upload request" };
    }
  }
  return {
    ok: true,
    size: head.size,
    sha256: computed || expectedSha256Hex,
    etag: head.etag,
    uploaded: head.uploaded,
    content_verified: Boolean(computed),
  };
}

export async function objectInfo(env, key) {
  const bucket = env.EVIDENCE_BUCKET;
  if (!bucket) throw new HttpError(500, "r2_not_configured", "R2 binding is missing");
  return bucket.head(key);
}

export async function deleteObject(env, key) {
  const bucket = env.EVIDENCE_BUCKET;
  if (bucket) await bucket.delete(key).catch(() => null);
}

export { sha256HexOf };
