// Unit tests for the vision-ai-api Worker internals (no network, no Cloudflare account needed).
// Run: node --test tests/   (from cloud/worker/vision-ai-api)
import test from "node:test";
import assert from "node:assert/strict";

import {
  continuousKey,
  eventMediaKey,
  keyIsAllowed,
  limitsFromEnv,
  safeFileName,
  validateContentType,
  validateDate,
  validateEventId,
  validateSha256Hex,
  validateSize,
  validateKind,
} from "../src/validate.js";
import { deviceMessage, signDeviceRequest } from "../src/deviceauth.js";
import { presignPut, presignGet } from "../src/r2.js";
import { signR2Request, sha256HexOf, hmacSha256Hex } from "../src/sigv4.js";
import { safeEqual } from "../src/errors.js";
import {
  SupabaseError,
  serverKeyHeaders,
  supabasePublishableKey,
  supabaseSecretKey,
} from "../src/supabase.js";

const LIMITS = limitsFromEnv({});

test("storage keys follow the Phase 2 layout", () => {
  assert.equal(
    eventMediaKey("srm-trp", "main-gate", "TN45AB1234-001", "plate-crop", "plate.jpg"),
    "campus/srm-trp/gates/main-gate/events/TN45AB1234-001/plate-crop/plate.jpg",
  );
  assert.equal(
    continuousKey("srm-trp", "main-gate", "entry-1", "2026-12-16", "clip.mp4"),
    "campus/srm-trp/gates/main-gate/continuous-recordings/entry-1/2026-12-16/clip.mp4",
  );
  for (const kind of ["full-frame", "vehicle-crop", "plate-crop", "event-video"]) {
    const k = eventMediaKey("campus-a", "gate-1", "evt-1", kind, "f.bin");
    assert.ok(keyIsAllowed(k), k);
  }
  assert.ok(keyIsAllowed(continuousKey("campus-a", "gate-1", "cam-1", "2026-12-16", "a.mp4")));
  // traversal / wrong shapes rejected
  assert.equal(keyIsAllowed("campus/a/gates/b/events/../secret"), false);
  assert.equal(keyIsAllowed("campus/a/gates/b/events/e/unknown-kind/f.jpg"), false);
  assert.equal(keyIsAllowed("other/a/gates/b/events/e/plate-crop/f.jpg"), false);
});

test("content type rules per kind", () => {
  assert.doesNotThrow(() => validateContentType("full-frame", "image/jpeg"));
  assert.doesNotThrow(() => validateContentType("event-video", "video/mp4"));
  assert.throws(() => validateContentType("full-frame", "video/mp4"), /content_type/);
  assert.throws(() => validateContentType("event-video", "application/octet-stream"), /content_type/);
  assert.throws(() => validateKind("secrets"), /kind must be/);
});

test("size limits per kind and multipart threshold", () => {
  assert.doesNotThrow(() => validateSize("full-frame", 2 * 1024 * 1024, LIMITS));
  assert.throws(() => validateSize("full-frame", 11 * 1024 * 1024, LIMITS), /too large/);
  assert.doesNotThrow(() => validateSize("event-video", 200 * 1024 * 1024, LIMITS));
  assert.throws(() => validateSize("event-video", 300 * 1024 * 1024, LIMITS), /too large/);
  assert.throws(() => validateSize("plate-crop", 0, LIMITS), /positive integer/);
  assert.equal(LIMITS.partSize, 8 * 1024 * 1024);
  assert.ok(LIMITS.partSize >= 5 * 1024 * 1024, "R2 multipart minimum part is 5 MiB");
});

test("file names are sanitised, never paths", () => {
  assert.equal(safeFileName("../../etc/passwd.jpg", "image/jpeg"), "passwd.jpg");
  assert.equal(safeFileName("C:\\Users\\gate\\plate #1.JPG", "image/jpeg"), "plate-1.JPG");
  assert.equal(safeFileName("", "image/jpeg"), "file.jpg");
  assert.equal(safeFileName("...", "video/mp4"), "file.mp4");
});

test("event ids, dates and sha256 validation", () => {
  assert.doesNotThrow(() => validateEventId("SYNTH-EVT-PHASE2-001"));
  assert.throws(() => validateEventId("bad id with spaces"));
  assert.throws(() => validateEventId("../escape"));
  assert.doesNotThrow(() => validateDate("2026-12-16"));
  assert.throws(() => validateDate("2026-13-01"));
  assert.throws(() => validateDate("16-12-2026"));
  validateSha256Hex("a".repeat(64));
  assert.throws(() => validateSha256Hex("A".repeat(64)), /lowercase hex/);
  assert.throws(() => validateSha256Hex("abc"));
});

test("device request signing is deterministic and verifiable", async () => {
  const keyHash = await sha256HexOf("test-device-secret");
  const req = { timestamp: 1765862400, nonce: "nonce-abc-1234", method: "POST", path: "/v1/uploads", body: '{"a":1}' };
  const sig1 = await signDeviceRequest(keyHash, req);
  const sig2 = await signDeviceRequest(keyHash, req);
  assert.equal(sig1, sig2);
  assert.equal(sig1.length, 64);
  const bodySha = await sha256HexOf(req.body);
  const msg = deviceMessage(req.timestamp, req.nonce, req.method, req.path, bodySha);
  const manual = await hmacSha256Hex(keyHash, msg);
  assert.equal(sig1, manual);
  // a different body or path yields a different signature
  assert.notEqual(sig1, await signDeviceRequest(keyHash, { ...req, body: '{"a":2}' }));
  assert.notEqual(sig1, await signDeviceRequest(keyHash, { ...req, path: "/v1/uploads/x/complete" }));
  // constant-time compare
  assert.equal(safeEqual(sig1, manual), true);
  assert.equal(safeEqual(sig1, sig1.replace(/.$/, (c) => (c === "0" ? "1" : "0"))), false);
});

test("R2 presigned PUT URL carries SigV4 query parameters for the right key", async () => {
  const env = {
    R2_ACCOUNT_ID: "0123456789abcdef0123456789abcdef",
    R2_ACCESS_KEY_ID: "AKIDEXAMPLE",
    R2_SECRET_ACCESS_KEY: "SECRETEXAMPLE",
    R2_BUCKET_NAME: "vision-ai-evidence",
  };
  const key = eventMediaKey("srm-trp", "main-gate", "evt-1", "plate-crop", "plate.jpg");
  const sha = "b".repeat(64);
  const out = await presignPut(env, key, { contentType: "image/jpeg", sha256Hex: sha, expiresIn: 900 });
  const u = new URL(out.url);
  assert.equal(u.protocol, "https:");
  assert.equal(u.hostname, "0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com");
  assert.equal(u.pathname, "/vision-ai-evidence/" + key);
  assert.equal(u.searchParams.get("X-Amz-Algorithm"), "AWS4-HMAC-SHA256");
  assert.match(u.searchParams.get("X-Amz-Credential"), /^AKIDEXAMPLE\/\d{8}\/auto\/s3\/aws4_request$/);
  assert.equal(u.searchParams.get("X-Amz-Expires"), "900");
  assert.equal(u.searchParams.get("X-Amz-SignedHeaders"), "content-type;host;x-amz-meta-sha256");
  assert.match(u.searchParams.get("X-Amz-Signature"), /^[0-9a-f]{64}$/);
  // the important headers are part of the signed set, so the client must send them
  assert.equal(out.headers["content-type"], "image/jpeg");
  assert.equal(out.headers["x-amz-meta-sha256"], sha);
});

test("R2 presigned GET URL is short lived and can force attachment", async () => {
  const env = {
    R2_ACCOUNT_ID: "0123456789abcdef0123456789abcdef",
    R2_ACCESS_KEY_ID: "AKIDEXAMPLE",
    R2_SECRET_ACCESS_KEY: "SECRETEXAMPLE",
    R2_BUCKET_NAME: "vision-ai-evidence",
  };
  const key = eventMediaKey("srm-trp", "main-gate", "evt-1", "full-frame", "frame.jpg");
  const out = await presignGet(env, key, { expiresIn: 300, fileName: "evt-1-frame.jpg" });
  const u = new URL(out.url);
  assert.equal(u.searchParams.get("X-Amz-Expires"), "300");
  assert.equal(u.searchParams.get("response-content-disposition"), 'attachment; filename="evt-1-frame.jpg"');
  assert.equal(u.searchParams.has("X-Amz-Signature"), true);
});

test("multipart part URLs carry uploadId and partNumber in the signed query", async () => {
  const env = {
    R2_ACCOUNT_ID: "0123456789abcdef0123456789abcdef",
    R2_ACCESS_KEY_ID: "AKIDEXAMPLE",
    R2_SECRET_ACCESS_KEY: "SECRETEXAMPLE",
    R2_BUCKET_NAME: "vision-ai-evidence",
  };
  const { presignUploadPart } = await import("../src/r2.js");
  const out = await presignUploadPart(env, "campus/srm-trp/gates/main-gate/events/evt-1/event-video/v.mp4", {
    uploadId: "UP123/abc+def==",
    partNumber: 2,
    expiresIn: 900,
  });
  const u = new URL(out.url);
  assert.equal(u.searchParams.get("partNumber"), "2");
  assert.equal(u.searchParams.get("uploadId"), "UP123/abc+def==");
  assert.equal(u.searchParams.get("X-Amz-Signature").length, 64);
});

test("header-auth signing produces Authorization + x-amz-content-sha256", async () => {
  const out = await signR2Request({
    method: "POST",
    accountId: "0123456789abcdef0123456789abcdef",
    accessKeyId: "AKIDEXAMPLE",
    secretAccessKey: "SECRETEXAMPLE",
    bucket: "vision-ai-evidence",
    key: "campus/srm-trp/gates/main-gate/events/evt-1/event-video/v.mp4",
    expiresIn: 300,
    query: { uploads: "" },
    body: "",
    useHeaderAuth: true,
    contentType: "video/mp4",
  });
  assert.match(out.headers.authorization, /^AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE\//);
  assert.match(out.headers["x-amz-content-sha256"], /^[0-9a-f]{64}$/);
  assert.equal(out.headers["content-type"], "video/mp4");
  assert.equal(out.url.includes("?uploads="), true);
});


test("SigV4 golden vectors (cross-checked against AWS botocore 1.45.1 S3SigV4Auth)", async () => {
  // Fixed timestamp; signature must match botocore's output byte for byte.
  const base = {
    accountId: "0123456789abcdef0123456789abcdef",
    accessKeyId: "AKIDEXAMPLE",
    secretAccessKey: "SECRETEXAMPLE",
    bucket: "vision-ai-evidence",
    now: new Date("2026-12-16T10:15:00Z"),
  };
  const key = "campus/srm-trp/gates/main-gate/events/SYNTH-EVT-PHASE2-001/plate-crop/plate-crop.png";
  const sha = "b".repeat(64);

  const put = await signR2Request({ ...base, method: "PUT", key, expiresIn: 900, contentType: "image/png", metaSha256Hex: sha });
  assert.equal(
    new URL(put.url).searchParams.get("X-Amz-Signature"),
    "1d6760b2ef45c2485961f8c847f13b1784717e49526d58362d4b100be4f04243",
  );

  const get = await signR2Request({
    ...base,
    method: "GET",
    key,
    expiresIn: 300,
    query: { "response-content-disposition": 'attachment; filename="evt-1-frame.jpg"' },
  });
  assert.equal(
    new URL(get.url).searchParams.get("X-Amz-Signature"),
    "3251df6dc2f1cc9b435303cab49d950625c5b85f07642f42b77ab3510293ffa3",
  );

  const post = await signR2Request({
    ...base,
    method: "POST",
    key,
    expiresIn: 300,
    query: { uploads: "" },
    body: "",
    useHeaderAuth: true,
    contentType: "video/mp4",
    metaSha256Hex: sha,
  });
  assert.equal(
    post.headers.authorization,
    "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20261216/auto/s3/aws4_request, " +
      "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-meta-sha256, " +
      "Signature=e63647d485998039df893538f9981f64487f0f3ab3daf0aa6acd328f6624a655",
  );
});

// ---- F6: storage-key validation (malformed paths, traversal, unauthorized prefixes) ---------
test("keyIsAllowed rejects malformed paths, traversal attempts and unauthorized prefixes", () => {
  const good = "campus/srm-trp/gates/main-gate/events/SYNTH-EVT-PHASE2-001/plate-crop/plate.png";
  assert.equal(keyIsAllowed(good), true);
  assert.equal(keyIsAllowed("campus/srm-trp/gates/main-gate/continuous-recordings/entry-1/2026-12-16/a.mp4"), true);

  // traversal attempts
  for (const bad of [
    "campus/srm-trp/gates/main-gate/events/../../../etc/passwd",
    "campus/srm-trp/gates/main-gate/events/evt/plate-crop/../../secret",
    "campus/../campus/srm-trp/gates/main-gate/events/evt/plate-crop/a.png",
    "campus/srm-trp\\gates\\main-gate\\events\\evt\\plate-crop\\a.png",
    "/campus/srm-trp/gates/main-gate/events/evt/plate-crop/a.png",
  ]) {
    assert.equal(keyIsAllowed(bad), false, bad);
  }
  // malformed paths / wrong shapes (keyIsAllowed checks the layout shape; real-date validity
  // of recording_date is enforced separately by validateDate before the key is built)
  for (const bad of [
    "",
    "campus/",
    "campus/srm-trp/gates/main-gate/events/evt/plate-crop/",
    "campus/srm-trp/gates/main-gate/events/evt/plate-crop/a/b.png",
    "campus/srm-trp/gates/main-gate/events/evt/unknown-kind/a.png",
    "campus/srm-trp/gates/main-gate/events/evt/plate-crop/.hidden.png",
    "campus/srm-trp/gates/main-gate/continuous-recordings/entry-1/2026-1-9/a.mp4",
    "campus/Upper/gates/main-gate/events/evt/plate-crop/a.png",
    "campus/srm-trp/gates/Main Gate/events/evt/plate-crop/a.png",
  ]) {
    assert.equal(keyIsAllowed(bad), false, bad);
  }
  // unauthorized prefixes (outside campus/{campus}/gates/{gate}/)
  for (const bad of [
    "other/srm-trp/gates/main-gate/events/evt/plate-crop/a.png",
    "campus/srm-trp/events/evt/plate-crop/a.png",
    "campus/srm-trp/gates/main-gate/other/evt/plate-crop/a.png",
    "campus/srm-trp/gates/main-gate/continuou-recordings/entry-1/2026-12-16/a.mp4",
    "campus/srm-trp/gates/main-gate/continuous-recordings/entry-1/a.mp4",
  ]) {
    assert.equal(keyIsAllowed(bad), false, bad);
  }
  assert.equal(keyIsAllowed(null), false);
  assert.equal(keyIsAllowed(42), false);
  assert.equal(keyIsAllowed("campus/" + "a".repeat(1100)), false);
});

test("safeEqual rejects different lengths without throwing", () => {
  assert.equal(safeEqual("abc", "abcd"), false);
  assert.equal(safeEqual("", ""), true);
  assert.equal(safeEqual("abc", "abc"), true);
});


// ---- Supabase modern API keys (sb_secret_...) ---------------------------------------------------
test("server-side Supabase headers put the secret key on apikey only, never on Authorization", () => {
  const env = { SUPABASE_SECRET_KEY: "sb_secret_example_not_a_jwt" };
  const h = serverKeyHeaders(env);
  assert.equal(h.apikey, "sb_secret_example_not_a_jwt");
  assert.equal(h.authorization, undefined, "secret key must never be a bearer token");
  const h2 = serverKeyHeaders(env, { "content-type": "application/json", prefer: "return=representation" });
  assert.equal(h2.apikey, "sb_secret_example_not_a_jwt");
  assert.equal(h2.authorization, undefined);
  assert.equal(h2["content-type"], "application/json");
  assert.equal(h2.prefer, "return=representation");
  // The helper refuses to leak through an overridden Authorization header.
  const h3 = serverKeyHeaders(env, { authorization: "Bearer sb_secret_example_not_a_jwt" });
  assert.equal(h3.authorization, undefined);
  // No header value may carry the secret key other than apikey.
  for (const [k, v] of Object.entries(h3)) {
    if (k !== "apikey") assert.ok(!String(v).includes("sb_secret_"), `secret leaked in ${k}`);
  }
});

test("Supabase key helpers require the modern env names and never fall back to the legacy key", () => {
  assert.equal(supabaseSecretKey({ SUPABASE_SECRET_KEY: "sb_secret_x" }), "sb_secret_x");
  assert.throws(() => supabaseSecretKey({}), SupabaseError);
  assert.throws(() => supabaseSecretKey({ SUPABASE_SERVICE_ROLE_KEY: "legacy-jwt" }), SupabaseError);
  assert.throws(() => serverKeyHeaders({ SUPABASE_SERVICE_ROLE_KEY: "legacy-jwt" }), SupabaseError);
  assert.equal(supabasePublishableKey({ SUPABASE_PUBLISHABLE_KEY: "sb_publishable_x" }), "sb_publishable_x");
  assert.equal(supabasePublishableKey({}), "");
});

// ---- static guards: no legacy key, no duplicated PostgREST helpers, no key-as-Bearer ----------
test("Worker source never references the legacy SUPABASE_SERVICE_ROLE_KEY (or anon key env)", async () => {
  const { readdir, readFile } = await import("node:fs/promises");
  const dir = new URL("../src/", import.meta.url);
  const files = (await readdir(dir)).filter((f) => f.endsWith(".js"));
  assert.ok(files.includes("index.js") && files.includes("supabase.js"));
  for (const f of files) {
    const src = await readFile(new URL(f, dir), "utf8");
    assert.ok(!src.includes("SUPABASE_SERVICE_ROLE_KEY"), `${f} references SUPABASE_SERVICE_ROLE_KEY`);
    assert.ok(!src.includes("SUPABASE_ANON_KEY"), `${f} references SUPABASE_ANON_KEY`);
  }
});

test("all elevated PostgREST/RPC calls live in supabase.js; index.js has no duplicated helpers", async () => {
  const { readFile } = await import("node:fs/promises");
  const index = await readFile(new URL("../src/index.js", import.meta.url), "utf8");
  const supa = await readFile(new URL("../src/supabase.js", import.meta.url), "utf8");
  // index.js must not define or call the old inline helpers
  for (const legacy of ["function sbHeaders", "function sbUrl", "function sbSelect", "function sbInsert", "function sbPatch", "sbHeaders(", "sbSelect(", "sbSelectOne(", "sbInsert(", "sbPatch(", "serverKeyHeaders"]) {
    assert.ok(!index.includes(legacy), `index.js still contains ${legacy}`);
  }
  // index.js must not talk to Supabase REST/auth directly
  assert.ok(!index.includes("/rest/v1/"), "index.js must not build PostgREST URLs directly");
  assert.ok(!index.includes("/auth/v1/"), "index.js must not call GoTrue directly");
  assert.ok(!/fetch\s*\(/.test(index.replace(/async fetch\(request, env\)/, "")), "index.js must not call fetch directly");
  // supabase.js is the single place that builds elevated headers
  assert.ok(supa.includes("export function serverKeyHeaders"));
  assert.ok(supa.includes("apikey: key"));
  assert.ok(supa.includes("delete headers.authorization"));
  // and the only place that SENDS a Bearer header is the user-JWT verification call
  const sendsBearer = supa.split("\n").filter((l) => /authorization:\s*`Bearer /.test(l));
  assert.equal(sendsBearer.length, 1, `unexpected Bearer header usage:\n${sendsBearer.join("\n")}`);
  assert.ok(sendsBearer[0].includes("Bearer ${token}"), "Bearer must carry the user JWT");
  // the Bearer line must carry the user JWT token, never the secret key
  assert.ok(!sendsBearer[0].includes("secretKey") && !sendsBearer[0].includes("supabaseSecretKey"));
  assert.ok(sendsBearer[0].includes("apikey: anonKey"), "publishable key accompanies the user JWT on apikey");
});
