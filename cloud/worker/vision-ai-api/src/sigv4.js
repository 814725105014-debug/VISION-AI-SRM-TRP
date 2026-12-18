// Minimal AWS SigV4 implementation for Cloudflare R2's S3-compatible API.
// Pure WebCrypto (Workers runtime + Node 20+). No dependencies.
//
// Two modes:
//  1. Presigned URLs (query-string auth) for browser/device PUT and GET. File bytes go directly
//     between the device and R2 — never through the Worker.
//  2. Header auth for tiny server-side API calls (initiate/complete/abort multipart upload).
//     Those request bodies are a few hundred bytes of XML.

const enc = new TextEncoder();

function toHex(buf) {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function sha256HexOf(data) {
  const bytes = typeof data === "string" ? enc.encode(data) : data;
  return toHex(await crypto.subtle.digest("SHA-256", bytes));
}

/** HMAC-SHA256 hex of `message` under `secret` (string or bytes). */
export async function hmacSha256Hex(secret, message) {
  const k = await crypto.subtle.importKey(
    "raw",
    typeof secret === "string" ? enc.encode(secret) : secret,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const sig = await crypto.subtle.sign("HMAC", k, enc.encode(message));
  return toHex(sig);
}

/** HMAC-SHA256 returning raw bytes (needed to chain the SigV4 signing key correctly). */
export async function hmacSha256Bytes(secret, message) {
  const k = await crypto.subtle.importKey(
    "raw",
    typeof secret === "string" ? enc.encode(secret) : secret,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  return new Uint8Array(await crypto.subtle.sign("HMAC", k, enc.encode(message)));
}

/** SigV4 signing key: HMAC chain over RAW digest bytes (not hex strings). */
async function deriveSigningKey(secretAccessKey, dateStamp, region, service) {
  let k = await hmacSha256Bytes("AWS4" + secretAccessKey, dateStamp);
  k = await hmacSha256Bytes(k, region);
  k = await hmacSha256Bytes(k, service);
  return hmacSha256Bytes(k, "aws4_request");
}

export function rfc3986Encode(str) {
  return encodeURIComponent(str).replace(
    /[!'()*]/g,
    (c) => "%" + c.charCodeAt(0).toString(16).toUpperCase(),
  );
}

function encodeKey(key) {
  return key
    .split("/")
    .map((seg) => rfc3986Encode(seg))
    .join("/");
}

function utcStamp(date) {
  const iso = date.toISOString().replace(/[-:]/g, "").replace(/\.\d{3}Z$/, "Z");
  return { amzDate: iso, dateStamp: iso.slice(0, 8) };
}

function canonicalQueryString(params) {
  return Object.keys(params)
    .sort()
    .map((k) => `${rfc3986Encode(k)}=${rfc3986Encode(String(params[k]))}`)
    .join("&");
}

function canonicalHeadersFor(entries) {
  // entries: [[name, value], ...] lower-case names, sorted by name
  const sorted = entries.slice().sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return {
    names: sorted.map((e) => e[0]).join(";"),
    block: sorted.map((e) => `${e[0]}:${e[1]}\n`).join(""),
  };
}

/**
 * Build the signed request.
 *
 * Query mode (default): returns { url, headers } where `headers` are the extra headers the
 * client MUST send (e.g. content-type, x-amz-meta-sha256). Host is added by fetch.
 *
 * Header mode (`useHeaderAuth: true`): returns { url, headers } ready for the Worker's own
 * fetch() call, including Authorization and x-amz-content-sha256.
 */
export async function signR2Request(o) {
  const now = o.now || new Date();
  const { amzDate, dateStamp } = utcStamp(now);
  const region = "auto";
  const service = "s3";
  const scope = `${dateStamp}/${region}/${service}/aws4_request`;
  const host = `${o.accountId}.r2.cloudflarestorage.com`;
  const canonicalUri = `/${o.bucket}/${encodeKey(o.key)}`;
  const method = o.method.toUpperCase();

  const extra = {};
  if (o.contentType) extra["content-type"] = o.contentType;
  if (o.metaSha256Hex) extra["x-amz-meta-sha256"] = o.metaSha256Hex.toLowerCase();

  if (o.useHeaderAuth) {
    const payloadHash = await sha256HexOf(o.body || "");
    const entries = [
      ["host", host],
      ["x-amz-content-sha256", payloadHash],
      ["x-amz-date", amzDate],
      ...Object.entries(extra),
    ];
    const ch = canonicalHeadersFor(entries);
    const query = o.query || {};
    const canonicalRequest = [
      method,
      canonicalUri,
      canonicalQueryString(query),
      ch.block,
      ch.names,
      payloadHash,
    ].join("\n");
    const stringToSign = [
      "AWS4-HMAC-SHA256",
      amzDate,
      scope,
      await sha256HexOf(canonicalRequest),
    ].join("\n");
    const signingKey = await deriveSigningKey(o.secretAccessKey, dateStamp, region, service);
    const signature = await hmacSha256Hex(signingKey, stringToSign);
    const qs = canonicalQueryString(query);
    return {
      url: `https://${host}${canonicalUri}${qs ? "?" + qs : ""}`,
      headers: {
        ...extra,
        host,
        "x-amz-content-sha256": payloadHash,
        "x-amz-date": amzDate,
        authorization:
          `AWS4-HMAC-SHA256 Credential=${o.accessKeyId}/${scope}, ` +
          `SignedHeaders=${ch.names}, Signature=${signature}`,
      },
    };
  }

  // Presigned query-string mode.
  const entries = [["host", host], ...Object.entries(extra)];
  const ch = canonicalHeadersFor(entries);
  const query = {
    "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
    "X-Amz-Credential": `${o.accessKeyId}/${scope}`,
    "X-Amz-Date": amzDate,
    "X-Amz-Expires": String(o.expiresIn),
    "X-Amz-SignedHeaders": ch.names,
    ...(o.query || {}),
  };
  const canonicalQuery = canonicalQueryString(query);
  const payloadHash = "UNSIGNED-PAYLOAD";
  const canonicalRequest = [
    method,
    canonicalUri,
    canonicalQuery,
    ch.block,
    ch.names,
    payloadHash,
  ].join("\n");
  const stringToSign = [
    "AWS4-HMAC-SHA256",
    amzDate,
    scope,
    await sha256HexOf(canonicalRequest),
  ].join("\n");
  const signingKey = await deriveSigningKey(o.secretAccessKey, dateStamp, region, service);
  const signature = await hmacSha256Hex(signingKey, stringToSign);
  return {
    url: `https://${host}${canonicalUri}?${canonicalQuery}&X-Amz-Signature=${signature}`,
    headers: extra,
  };
}
