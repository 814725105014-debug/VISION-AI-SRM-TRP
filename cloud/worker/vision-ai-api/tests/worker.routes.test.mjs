// End-to-end route tests for the vision-ai-api Worker with an in-memory mock of
// Supabase REST/Auth/RPC and R2 (S3 endpoint + bucket binding). No network, no Cloudflare.
// Run: node --test tests/worker.routes.test.mjs   (from cloud/worker/vision-ai-api)
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
const sha256B64 = (data) => createHash("sha256").update(data).digest("base64");

import worker from "../src/index.js";
import { addUser, call, makeWorld, sha256Hex, signedHeaders } from "./mock_env.mjs";


// ---- tests ----------------------------------------------------------------------------------
test("health endpoint is public and reports Phase 2", async () => {
  const world = makeWorld();
  try {
    const r = await call(world, "GET", "/v1/health");
    assert.equal(r.status, 200);
    assert.equal(r.data.ok, true);
    assert.equal(r.data.phase, 2);
    assert.equal(r.data.bucket, "vision-ai-evidence");
  } finally {
    world.restore();
  }
});

test("full flow: admin registers device -> device activates -> upload init/PUT/complete -> verified -> download URL", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    // 1. admin creates a device (activation code shown once)
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-01", gate_id: "main-gate", name: "Main gate PC" },
    });
    assert.equal(created.status, 201, JSON.stringify(created.data));
    const code = created.data.activation_code;
    assert.match(code, /^vac_[0-9a-f]{40}$/);
    assert.equal(created.data.device.key_hash, undefined, "hash must never be returned");
    const stored = world.db.campus_devices[0];
    assert.equal(stored.activation_code_hash, sha256Hex(code));

    // 2. device activates with the one-time code
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-01", activation_code: code, platform: "windows", agent_version: "0.9.0" },
    });
    assert.equal(act.status, 200, JSON.stringify(act.data));
    assert.match(act.data.key_id, /^vk_[0-9a-f]{18}$/);
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
    assert.equal(stored.key_hash, creds.keyHash);
    assert.equal(stored.activation_code_hash, null, "activation code is single use");

    // 3. upload init (synthetic PNG plate crop) for the synthetic event
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4, 5, 6, 7, 8]);
    const sha = sha256Hex(png);
    const initBody = {
      event_id: "SYNTH-EVT-PHASE2-001",
      kind: "plate-crop",
      content_type: "image/png",
      file_name: "plate-crop.png",
      bytes: png.length,
      sha256: sha,
      camera_id: "entry-1",
    };
    const initStr = JSON.stringify(initBody);
    const headers = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: initStr });
    const init = await call(world, "POST", "/v1/uploads", { headers, body: initStr });
    assert.equal(init.status, 201, JSON.stringify(init.data));
    assert.equal(init.data.mode, "single");
    assert.equal(
      init.data.media.storage_key,
      "campus/srm-trp/gates/main-gate/events/SYNTH-EVT-PHASE2-001/plate-crop/plate-crop.png",
    );
    assert.equal(init.data.media.status, "uploading");
    assert.equal(world.db.event_media.length, 1);
    const put = init.data.upload.upload;
    assert.equal(put.method, "PUT");
    assert.ok(put.url.includes("X-Amz-Signature="));
    assert.equal(put.headers["content-type"], "image/png");
    assert.equal(put.headers["x-amz-meta-sha256"], sha);

    // 4. the device PUTs the file bytes directly to R2 (mock S3 endpoint)
    const putRes = await fetch(put.url, { method: "PUT", headers: put.headers, body: png });
    assert.equal(putRes.status, 200);
    assert.ok(world.r2.has(init.data.media.storage_key));

    // 5. complete -> Worker verifies the object in R2 and only then marks it ready
    const mediaId = init.data.media.id;
    const completePath = `/v1/uploads/${mediaId}/complete`;
    const compBody = "{}";
    const compHeaders = await signedHeaders(creds, { method: "POST", path: completePath, body: compBody });
    const comp = await call(world, "POST", completePath, { headers: compHeaders, body: compBody });
    assert.equal(comp.status, 200, JSON.stringify(comp.data));
    assert.equal(comp.data.verified, true);
    assert.equal(comp.data.media.status, "ready");
    assert.ok(comp.data.media.verified_at);
    assert.equal(comp.data.media.bytes_uploaded, png.length);
    assert.equal(comp.data.media.sha256_uploaded, sha);

    // 6. unauthenticated download is refused
    const anon = await call(world, "POST", "/v1/media/SYNTH-EVT-PHASE2-001/plate-crop/download-url");
    assert.equal(anon.status, 401);

    // 7. a signed-in user of the campus gets a short-lived download URL
    addUser(world, "viewer-jwt", { campus_id: "srm-trp", role: "operator" });
    const dl = await call(world, "POST", "/v1/media/SYNTH-EVT-PHASE2-001/plate-crop/download-url", {
      headers: { authorization: "Bearer viewer-jwt" },
    });
    assert.equal(dl.status, 200, JSON.stringify(dl.data));
    const dlUrl = new URL(dl.data.download.url);
    assert.equal(dlUrl.searchParams.get("X-Amz-Expires"), "300");
    const got = await fetch(dl.data.download.url);
    assert.equal(got.status, 200);
    assert.deepEqual(new Uint8Array(await got.arrayBuffer()), png);

    // 8. a user of another campus cannot see it (RLS-equivalent scope check in the Worker)
    addUser(world, "other-campus-jwt", { campus_id: "other-campus", role: "operator" });
    const other = await call(world, "POST", "/v1/media/SYNTH-EVT-PHASE2-001/plate-crop/download-url", {
      headers: { authorization: "Bearer other-campus-jwt" },
    });
    assert.equal(other.status, 404);

    // 9. event listing for signed-in users shows the ready item
    const list = await call(world, "GET", "/v1/events/SYNTH-EVT-PHASE2-001/media", {
      headers: { authorization: "Bearer viewer-jwt" },
    });
    assert.equal(list.status, 200);
    assert.equal(list.data.items.length, 1);
    assert.equal(list.data.items[0].status, "ready");
  } finally {
    world.restore();
  }
});

test("replay, bad signature, revoked device and scope violations are refused", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-02", gate_id: "main-gate" },
    });
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-02", activation_code: created.data.activation_code },
    });
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
    const bodyStr = JSON.stringify({ device_id: "gate-pc-02", activation_code: "x" });
    const h = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: bodyStr });

    // replay: same nonce + timestamp again
    const first = await call(world, "POST", "/v1/uploads", { headers: h, body: bodyStr });
    assert.notEqual(first.status, 401, "first use passes authentication (fails validation later)");
    const replay = await call(world, "POST", "/v1/uploads", { headers: h, body: bodyStr });
    assert.equal(replay.status, 401);
    assert.equal(replay.data.error.code, "device_replay");

    // wrong signature
    const bad = { ...(await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: "{}" })), "x-device-signature": "0".repeat(64) };
    const badRes = await call(world, "POST", "/v1/uploads", { headers: bad, body: "{}" });
    assert.equal(badRes.status, 401);
    assert.equal(badRes.data.error.code, "device_signature");

    // stale timestamp
    const stale = { ...(await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: "{}" })), "x-device-timestamp": String(Math.floor(Date.now() / 1000) - 3600) };
    const staleRes = await call(world, "POST", "/v1/uploads", { headers: stale, body: "{}" });
    assert.equal(staleRes.status, 401);

    // another gate's device cannot upload for main-gate events
    const created2 = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "hostel-pc", gate_id: "hostel-gate" },
    });
    const act2 = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "hostel-pc", activation_code: created2.data.activation_code },
    });
    const creds2 = { keyId: act2.data.key_id, keyHash: sha256Hex(act2.data.secret) };
    const scopeBody = JSON.stringify({ event_id: "SYNTH-EVT-PHASE2-001", kind: "plate-crop", content_type: "image/png", bytes: 10, sha256: "a".repeat(64) });
    const scopeHeaders = await signedHeaders(creds2, { method: "POST", path: "/v1/uploads", body: scopeBody });
    const scopeRes = await call(world, "POST", "/v1/uploads", { headers: scopeHeaders, body: scopeBody });
    assert.equal(scopeRes.status, 403);
    assert.equal(scopeRes.data.error.code, "event_gate_mismatch");

    // revoke device 1 -> its next signed request is refused
    const rev = await call(world, "POST", "/v1/admin/devices/gate-pc-02/revoke", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { reason: "test revoke" },
    });
    assert.equal(rev.status, 200);
    const afterBody = "{}";
    const afterHeaders = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: afterBody });
    const after = await call(world, "POST", "/v1/uploads", { headers: afterHeaders, body: afterBody });
    assert.equal(after.status, 403);
    assert.equal(after.data.error.code, "device_revoked");
  } finally {
    world.restore();
  }
});

test("validation: unknown kind, wrong content type, oversize, unknown event, missing fields", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-03", gate_id: "main-gate" },
    });
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-03", activation_code: created.data.activation_code },
    });
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
    async function init(payload) {
      const body = JSON.stringify(payload);
      const headers = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body });
      return call(world, "POST", "/v1/uploads", { headers, body });
    }
    const base = { event_id: "SYNTH-EVT-PHASE2-001", kind: "plate-crop", content_type: "image/png", bytes: 100, sha256: "a".repeat(64) };

    let r = await init({ ...base, kind: "database-dump" });
    assert.equal(r.status, 422);
    r = await init({ ...base, content_type: "video/mp4" });
    assert.equal(r.status, 422);
    r = await init({ ...base, bytes: 20 * 1024 * 1024 });
    assert.equal(r.status, 422);
    assert.match(r.data.error.message, /too large/);
    r = await init({ ...base, sha256: "not-a-hash" });
    assert.equal(r.status, 422);
    r = await init({ ...base, event_id: "NO-SUCH-EVENT" });
    assert.equal(r.status, 422);
    assert.equal(r.data.error.code, "event_not_found");
    r = await init({ ...base, content_type: "image/jpeg", file_name: "../../evil.jpg" });
    assert.equal(r.status, 201);
    assert.equal(r.data.media.storage_key, "campus/srm-trp/gates/main-gate/events/SYNTH-EVT-PHASE2-001/plate-crop/evil.jpg");
  } finally {
    world.restore();
  }
});

test("multipart upload for a large synthetic event video: part URLs, complete, hash verified", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-04", gate_id: "main-gate" },
    });
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-04", activation_code: created.data.activation_code },
    });
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };

    // 9 MiB synthetic "video" > 8 MiB part size -> multipart with 2 parts
    const partSize = 8 * 1024 * 1024;
    const total = 9 * 1024 * 1024;
    const video = new Uint8Array(total);
    for (let i = 0; i < total; i++) video[i] = (i * 31 + 7) & 0xff;
    const sha = sha256Hex(video);

    const initBody = JSON.stringify({
      event_id: "SYNTH-EVT-PHASE2-001",
      kind: "event-video",
      content_type: "video/mp4",
      file_name: "event-video.mp4",
      bytes: total,
      sha256: sha,
      camera_id: "entry-1",
    });
    const headers = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: initBody });
    const init = await call(world, "POST", "/v1/uploads", { headers, body: initBody });
    assert.equal(init.status, 201, JSON.stringify(init.data));
    assert.equal(init.data.mode, "multipart");
    const plan = init.data.upload;
    assert.equal(plan.parts_count, 2);
    assert.equal(plan.part_urls.length, 2);
    assert.equal(plan.part_size, partSize);
    assert.equal(
      init.data.media.storage_key,
      "campus/srm-trp/gates/main-gate/events/SYNTH-EVT-PHASE2-001/event-video/event-video.mp4",
    );

    // device PUTs each part directly to R2 via the presigned part URLs
    const etags = [];
    for (const p of plan.part_urls) {
      const start = (p.part_number - 1) * partSize;
      const chunk = video.slice(start, Math.min(total, start + partSize));
      const res = await fetch(p.url, { method: "PUT", headers: p.headers, body: chunk });
      assert.equal(res.status, 200);
      etags.push({ part_number: p.part_number, etag: res.headers.get("etag") });
    }

    const completePath = `/v1/uploads/${init.data.media.id}/complete`;
    const compBody = JSON.stringify({ parts: etags });
    const compHeaders = await signedHeaders(creds, { method: "POST", path: completePath, body: compBody });
    const comp = await call(world, "POST", completePath, { headers: compHeaders, body: compBody });
    assert.equal(comp.status, 200, JSON.stringify(comp.data));
    assert.equal(comp.data.verified, true);
    assert.equal(comp.data.media.status, "ready");
    assert.equal(comp.data.media.bytes_uploaded, total);
    assert.equal(comp.data.media.sha256_uploaded, sha);
  } finally {
    world.restore();
  }
});

test("integrity check fails when the uploaded bytes do not match the declared sha256", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-05", gate_id: "main-gate" },
    });
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-05", activation_code: created.data.activation_code },
    });
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
    const good = new Uint8Array([1, 2, 3, 4]);
    const initBody = JSON.stringify({
      event_id: "SYNTH-EVT-PHASE2-001",
      kind: "full-frame",
      content_type: "image/jpeg",
      file_name: "frame.jpg",
      bytes: good.length,
      sha256: sha256Hex(good),
      camera_id: "entry-1",
    });
    const headers = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: initBody });
    const init = await call(world, "POST", "/v1/uploads", { headers, body: initBody });
    assert.equal(init.status, 201);
    // Device lies: uploads different bytes but sets the metadata header to the declared hash
    const wrong = new Uint8Array([9, 9, 9, 9]);
    const put = init.data.upload.upload;
    await fetch(put.url, { method: "PUT", headers: put.headers, body: wrong });
    // Simulate a malicious client that rewrote the metadata header too
    const stored = world.r2.get(init.data.media.storage_key);
    stored.meta.sha256 = "f".repeat(64);
    const completePath = `/v1/uploads/${init.data.media.id}/complete`;
    const compHeaders = await signedHeaders(creds, { method: "POST", path: completePath, body: "{}" });
    const comp = await call(world, "POST", completePath, { headers: compHeaders, body: "{}" });
    assert.equal(comp.status, 422);
    assert.equal(comp.data.verified, false);
    assert.match(comp.data.reason, /sha256/);
    assert.equal(comp.data.media.status, "failed");
    assert.equal(world.db.event_media[0].status, "failed");
  } finally {
    world.restore();
  }
});

test("continuous recording upload uses the continuous-recordings layout and refuses anon download", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-06", gate_id: "main-gate" },
    });
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-06", activation_code: created.data.activation_code },
    });
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
    const clip = new Uint8Array(1024).fill(7);
    const initBody = JSON.stringify({
      kind: "continuous-recording",
      recording_date: "2026-12-16",
      camera_id: "entry-1",
      content_type: "video/mp4",
      file_name: "2026-12-16_10-00.mp4",
      bytes: clip.length,
      sha256: sha256Hex(clip),
      demo: true,
    });
    const headers = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: initBody });
    const init = await call(world, "POST", "/v1/uploads", { headers, body: initBody });
    assert.equal(init.status, 201, JSON.stringify(init.data));
    assert.equal(
      init.data.media.storage_key,
      "campus/srm-trp/gates/main-gate/continuous-recordings/entry-1/2026-12-16/2026-12-16_10-00.mp4",
    );
    assert.equal(world.db.continuous_recordings.length, 1);
    const put = init.data.upload.upload;
    await fetch(put.url, { method: "PUT", headers: put.headers, body: clip });
    const completePath = `/v1/uploads/${init.data.media.id}/complete`;
    const compHeaders = await signedHeaders(creds, { method: "POST", path: completePath, body: "{}" });
    const comp = await call(world, "POST", completePath, { headers: compHeaders, body: "{}" });
    assert.equal(comp.status, 200, JSON.stringify(comp.data));
    assert.equal(comp.data.media.status, "ready");
    assert.equal(world.db.continuous_recordings[0].status, "ready");
  } finally {
    world.restore();
  }
});

test("admin device endpoints require a campus admin JWT", async () => {
  const world = makeWorld();
  try {
    addUser(world, "op-jwt", { campus_id: "srm-trp", role: "operator" });
    addUser(world, "nocampus-jwt", { role: "admin" });
    let r = await call(world, "GET", "/v1/admin/devices", { headers: { authorization: "Bearer op-jwt" } });
    assert.equal(r.status, 403);
    r = await call(world, "GET", "/v1/admin/devices", { headers: { authorization: "Bearer nocampus-jwt" } });
    assert.equal(r.status, 403);
    r = await call(world, "GET", "/v1/admin/devices", {});
    assert.equal(r.status, 401);
    addUser(world, "adm-jwt", { campus_id: "srm-trp", role: "admin" });
    r = await call(world, "GET", "/v1/admin/devices", { headers: { authorization: "Bearer adm-jwt" } });
    assert.equal(r.status, 200);
    assert.deepEqual(r.data.items, []);
    // malformed ids are rejected
    r = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer adm-jwt" },
      body: { device_id: "bad id!", gate_id: "main-gate" },
    });
    assert.equal(r.status, 422);
    r = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer adm-jwt" },
      body: { device_id: "ok-device", gate_id: "Main Gate" },
    });
    assert.equal(r.status, 422);
  } finally {
    world.restore();
  }
});

test("synthetic media manifest hashes match the Worker's sha256 helper", async () => {
  const { readFile } = await import("node:fs/promises");
  const { fileURLToPath } = await import("node:url");
  const path = await import("node:path");
  const here = path.dirname(fileURLToPath(import.meta.url));
  const syntheticDir = path.resolve(here, "../../../synthetic");
  const manifest = JSON.parse(await readFile(path.join(syntheticDir, "manifest.json"), "utf8"));
  for (const [name, meta] of Object.entries(manifest)) {
    const bytes = await readFile(path.join(syntheticDir, name));
    assert.equal(sha256Hex(bytes), meta.sha256, name);
    assert.equal(bytes.length, meta.bytes, name);
  }
  // sha256 base64 helper agrees with hex helper (used by checksum signing in the Python client)
  assert.equal(Buffer.from(sha256B64("x"), "base64").toString("hex"), sha256Hex("x"));
});



test("multipart parts pagination route and abort route", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-07", gate_id: "main-gate" },
    });
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-07", activation_code: created.data.activation_code },
    });
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
    const partSize = 8 * 1024 * 1024;
    const total = 25 * 1024 * 1024; // 4 parts
    const initBody = JSON.stringify({
      event_id: "SYNTH-EVT-PHASE2-001",
      kind: "event-video",
      content_type: "video/mp4",
      file_name: "long.mp4",
      bytes: total,
      sha256: "c".repeat(64),
      camera_id: "entry-1",
    });
    const headers = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: initBody });
    const init = await call(world, "POST", "/v1/uploads", { headers, body: initBody });
    assert.equal(init.status, 201, JSON.stringify(init.data));
    assert.equal(init.data.upload.parts_count, 4);
    assert.equal(init.data.upload.part_urls.length, 4);
    const mediaId = init.data.media.id;

    // ask for parts 2..3 again through /parts; out-of-range numbers are rejected
    const partsPath = `/v1/uploads/${mediaId}/parts`;
    const pBody = JSON.stringify({ part_numbers: [2, 3] });
    const pHeaders = await signedHeaders(creds, { method: "POST", path: partsPath, body: pBody });
    const parts = await call(world, "POST", partsPath, { headers: pHeaders, body: pBody });
    assert.equal(parts.status, 200, JSON.stringify(parts.data));
    assert.deepEqual(parts.data.part_urls.map((p) => p.part_number), [2, 3]);
    const badBody = JSON.stringify({ part_numbers: [99] });
    const badHeaders = await signedHeaders(creds, { method: "POST", path: partsPath, body: badBody });
    const bad = await call(world, "POST", partsPath, { headers: badHeaders, body: badBody });
    assert.equal(bad.status, 422);

    // another device cannot fetch parts or abort this upload
    const other = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-08", gate_id: "main-gate" },
    });
    const act2 = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-08", activation_code: other.data.activation_code },
    });
    const creds2 = { keyId: act2.data.key_id, keyHash: sha256Hex(act2.data.secret) };
    const abortPath = `/v1/uploads/${mediaId}/abort`;
    const otherAbortHeaders = await signedHeaders(creds2, { method: "POST", path: abortPath, body: "{}" });
    const otherAbort = await call(world, "POST", abortPath, { headers: otherAbortHeaders, body: "{}" });
    assert.equal(otherAbort.status, 403);

    // owner aborts: row becomes failed and the multipart upload is cleaned up
    assert.equal(world.r2.size + world.db.event_media.length >= 1, true);
    const abortHeaders = await signedHeaders(creds, { method: "POST", path: abortPath, body: "{}" });
    const aborted = await call(world, "POST", abortPath, { headers: abortHeaders, body: "{}" });
    assert.equal(aborted.status, 200, JSON.stringify(aborted.data));
    assert.equal(world.db.event_media[0].status, "failed");
    // completing an aborted upload is refused
    const completePath = `/v1/uploads/${mediaId}/complete`;
    const completeHeaders = await signedHeaders(creds, { method: "POST", path: completePath, body: "{}" });
    const complete = await call(world, "POST", completePath, { headers: completeHeaders, body: "{}" });
    assert.equal(complete.status, 409);
  } finally {
    world.restore();
  }
});

test("continuous uploads require an allowed video content type", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "gate-pc-09", gate_id: "main-gate" },
    });
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "gate-pc-09", activation_code: created.data.activation_code },
    });
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
    const body = JSON.stringify({
      kind: "continuous-recording",
      recording_date: "2026-12-16",
      camera_id: "entry-1",
      content_type: "image/png",
      bytes: 100,
      sha256: "a".repeat(64),
    });
    const headers = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body });
    const r = await call(world, "POST", "/v1/uploads", { headers, body });
    assert.equal(r.status, 422);
  } finally {
    world.restore();
  }
});

// ---- helpers for the F3/F4/F6/F8/F9 regression tests ----------------------------------------
async function registerAndActivate(world, { device_id, gate_id, jwt = "admin-jwt" }) {
  const created = await call(world, "POST", "/v1/admin/devices", {
    headers: { authorization: `Bearer ${jwt}` },
    body: { device_id, gate_id },
  });
  assert.equal(created.status, 201, JSON.stringify(created.data));
  const act = await call(world, "POST", "/v1/devices/activate", {
    body: { device_id, activation_code: created.data.activation_code },
  });
  assert.equal(act.status, 200, JSON.stringify(act.data));
  return { creds: { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) }, deviceRowId: act.data.device_id };
}

async function initUpload(world, creds, payload) {
  const body = JSON.stringify(payload);
  const headers = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body });
  return call(world, "POST", "/v1/uploads", { headers, body });
}

// ---- F3: server-side event association ------------------------------------------------------
test("F3: allow_unlisted_event is ignored — unknown events are always rejected", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const { creds } = await registerAndActivate(world, { device_id: "f3-pc", gate_id: "main-gate" });
    const base = {
      kind: "plate-crop",
      content_type: "image/png",
      bytes: 100,
      sha256: "a".repeat(64),
      camera_id: "entry-1",
    };
    // Legacy client-controlled bypass must have no effect.
    let r = await initUpload(world, creds, { ...base, event_id: "NO-SUCH-EVENT", allow_unlisted_event: true });
    assert.equal(r.status, 422);
    assert.equal(r.data.error.code, "event_not_found");
    // Even with a well-formed id the event must exist.
    r = await initUpload(world, creds, { ...base, event_id: "EVT-DOES-NOT-EXIST-9" });
    assert.equal(r.status, 422);
    assert.equal(world.db.event_media.length, 0);
    // The legitimate event still works.
    r = await initUpload(world, creds, { ...base, event_id: "SYNTH-EVT-PHASE2-001" });
    assert.equal(r.status, 201, JSON.stringify(r.data));
  } finally {
    world.restore();
  }
});

test("F3: cross-campus event references are rejected (server-side campus check)", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    addUser(world, "other-admin-jwt", { campus_id: "other-campus", role: "admin" });
    const { creds } = await registerAndActivate(world, {
      device_id: "other-pc",
      gate_id: "main-gate",
      jwt: "other-admin-jwt",
    });
    const payload = {
      event_id: "SYNTH-EVT-PHASE2-001", // belongs to srm-trp (EVENT_CAMPUS_ID)
      kind: "plate-crop",
      content_type: "image/png",
      bytes: 100,
      sha256: "a".repeat(64),
      camera_id: "entry-1",
    };
    let r = await initUpload(world, creds, payload);
    assert.equal(r.status, 403);
    assert.equal(r.data.error.code, "event_campus_mismatch");
    // Claiming another campus/gate in the body is also refused.
    r = await initUpload(world, creds, { ...payload, campus_id: "srm-trp" });
    assert.equal(r.status, 403);
    assert.equal(r.data.error.code, "device_scope");
    r = await initUpload(world, creds, { ...payload, gate_id: "hostel-gate" });
    assert.equal(r.status, 403);
    assert.equal(world.db.event_media.length, 0);
  } finally {
    world.restore();
  }
});

test("F3: missing EVENT_CAMPUS_ID fails closed", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const { creds } = await registerAndActivate(world, { device_id: "f3b-pc", gate_id: "main-gate" });
    const saved = world.env.EVENT_CAMPUS_ID;
    delete world.env.EVENT_CAMPUS_ID;
    try {
      const r = await initUpload(world, creds, {
        event_id: "SYNTH-EVT-PHASE2-001",
        kind: "plate-crop",
        content_type: "image/png",
        bytes: 100,
        sha256: "a".repeat(64),
      });
      assert.equal(r.status, 500);
      assert.equal(r.data.error.code, "event_campus_not_configured");
    } finally {
      world.env.EVENT_CAMPUS_ID = saved;
    }
  } finally {
    world.restore();
  }
});

// ---- F4: continuous recording retries are idempotent ----------------------------------------
test("F4: continuous recording retry after successful upload is idempotent (no duplicate rows)", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const { creds } = await registerAndActivate(world, { device_id: "f4-pc", gate_id: "main-gate" });
    const clip = new Uint8Array(512).fill(9);
    const payload = {
      kind: "continuous-recording",
      recording_date: "2026-12-16",
      camera_id: "entry-1",
      content_type: "video/mp4",
      file_name: "10-00.mp4",
      bytes: clip.length,
      sha256: sha256Hex(clip),
    };
    const first = await initUpload(world, creds, payload);
    assert.equal(first.status, 201, JSON.stringify(first.data));
    const key = "campus/srm-trp/gates/main-gate/continuous-recordings/entry-1/2026-12-16/10-00.mp4";
    assert.equal(first.data.media.storage_key, key);
    const put = first.data.upload.upload;
    await fetch(put.url, { method: "PUT", headers: put.headers, body: clip });
    const completePath = `/v1/uploads/${first.data.media.id}/complete`;
    const compHeaders = await signedHeaders(creds, { method: "POST", path: completePath, body: "{}" });
    const comp = await call(world, "POST", completePath, { headers: compHeaders, body: "{}" });
    assert.equal(comp.status, 200, JSON.stringify(comp.data));
    assert.equal(comp.data.media.status, "ready");

    // Retry the very same upload: already_ready, same row, still exactly one record.
    const retry = await initUpload(world, creds, payload);
    assert.equal(retry.status, 200, JSON.stringify(retry.data));
    assert.equal(retry.data.already_ready, true);
    assert.equal(retry.data.media.id, first.data.media.id);
    assert.equal(retry.data.media.storage_key, key);
    assert.equal(world.db.continuous_recordings.length, 1);
    assert.equal(world.db.continuous_recordings[0].status, "ready");
    // A different recording in the same day is a separate row.
    const other = await initUpload(world, creds, { ...payload, file_name: "10-05.mp4" });
    assert.equal(other.status, 201, JSON.stringify(other.data));
    assert.equal(world.db.continuous_recordings.length, 2);
  } finally {
    world.restore();
  }
});

test("F4: continuous recording retry after an interrupted upload reuses the row and bumps attempt", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const { creds } = await registerAndActivate(world, { device_id: "f4b-pc", gate_id: "main-gate" });
    const clip = new Uint8Array(300).fill(3);
    const payload = {
      kind: "continuous-recording",
      recording_date: "2026-12-16",
      camera_id: "entry-1",
      content_type: "video/mp4",
      file_name: "interrupted.mp4",
      bytes: clip.length,
      sha256: sha256Hex(clip),
    };
    const first = await initUpload(world, creds, payload);
    assert.equal(first.status, 201, JSON.stringify(first.data));
    assert.equal(world.db.continuous_recordings.length, 1);
    assert.equal(world.db.continuous_recordings[0].attempt, 1);
    // Interrupted: no PUT, no complete. Retry with the same parameters.
    const second = await initUpload(world, creds, payload);
    assert.equal(second.status, 201, JSON.stringify(second.data));
    assert.equal(second.data.already_ready, undefined);
    assert.equal(second.data.media.id, first.data.media.id, "same row reused");
    assert.equal(world.db.continuous_recordings.length, 1, "no duplicate row");
    assert.equal(world.db.continuous_recordings[0].attempt, 2);
    assert.equal(second.data.media.status, "uploading");

    // Now finish the retried upload; it becomes ready.
    const put = second.data.upload.upload;
    await fetch(put.url, { method: "PUT", headers: put.headers, body: clip });
    const completePath = `/v1/uploads/${second.data.media.id}/complete`;
    const compHeaders = await signedHeaders(creds, { method: "POST", path: completePath, body: "{}" });
    const comp = await call(world, "POST", completePath, { headers: compHeaders, body: "{}" });
    assert.equal(comp.status, 200, JSON.stringify(comp.data));
    assert.equal(comp.data.media.status, "ready");
    assert.equal(world.db.continuous_recordings.length, 1);

    // A retry after a failed verification also reuses the row.
    const badClip = new Uint8Array(64).fill(1);
    const badPayload = { ...payload, file_name: "fails-then-works.mp4", bytes: badClip.length, sha256: sha256Hex(badClip) };
    const start = await initUpload(world, creds, badPayload);
    await fetch(start.data.upload.upload.url, { method: "PUT", headers: start.data.upload.upload.headers, body: new Uint8Array(64).fill(2) });
    // Force the metadata to mismatch so verification fails.
    world.r2.get(start.data.media.storage_key).meta.sha256 = "f".repeat(64);
    const failPath = `/v1/uploads/${start.data.media.id}/complete`;
    const failHeaders = await signedHeaders(creds, { method: "POST", path: failPath, body: "{}" });
    const failed = await call(world, "POST", failPath, { headers: failHeaders, body: "{}" });
    assert.equal(failed.status, 422);
    assert.equal(failed.data.media.status, "failed");
    const again = await initUpload(world, creds, badPayload);
    assert.equal(again.status, 201, JSON.stringify(again.data));
    assert.equal(again.data.media.id, start.data.media.id);
    assert.equal(world.db.continuous_recordings.length, 2);
  } finally {
    world.restore();
  }
});

test("F4: another device on the same gate cannot reuse a continuous recording row", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const a = await registerAndActivate(world, { device_id: "f4-owner", gate_id: "main-gate" });
    const b = await registerAndActivate(world, { device_id: "f4-sibling", gate_id: "main-gate" });
    const payload = {
      kind: "continuous-recording",
      recording_date: "2026-12-16",
      camera_id: "entry-1",
      content_type: "video/mp4",
      file_name: "shared-name.mp4",
      bytes: 100,
      sha256: "a".repeat(64),
    };
    const first = await initUpload(world, a.creds, payload);
    assert.equal(first.status, 201);
    const second = await initUpload(world, b.creds, payload);
    assert.equal(second.status, 403);
    assert.equal(second.data.error.code, "device_scope");
    assert.equal(world.db.continuous_recordings.length, 1);
  } finally {
    world.restore();
  }
});

// ---- F6: storage key validated before any signed URL is generated ---------------------------
test("F6: download-url refuses a storage key outside the evidence layout (no signed URL)", async () => {
  const world = makeWorld();
  try {
    addUser(world, "viewer-jwt", { campus_id: "srm-trp", role: "operator" });
    // Seed a ready row whose storage_key was tampered with in the DB.
    world.db.event_media.push({
      id: "tampered-row",
      event_id: "SYNTH-EVT-PHASE2-001",
      campus_id: "srm-trp",
      gate_id: "main-gate",
      kind: "plate-crop",
      bucket: "vision-ai-evidence",
      storage_key: "campus/srm-trp/gates/main-gate/events/../../other-bucket/file.png",
      file_name: "x.png",
      status: "ready",
      bytes_expected: 10,
      bytes_uploaded: 10,
      sha256_expected: "a".repeat(64),
      sha256_uploaded: "a".repeat(64),
      verified_at: new Date().toISOString(),
    });
    const r = await call(world, "POST", "/v1/media/SYNTH-EVT-PHASE2-001/plate-crop/download-url", {
      headers: { authorization: "Bearer viewer-jwt" },
    });
    assert.equal(r.status, 500);
    assert.equal(r.data.error.code, "invalid_storage_key");
    assert.equal(r.data.download, undefined, "no signed URL may be returned");
  } finally {
    world.restore();
  }
});

test("F6: uploads with an invalid path segment are refused before any row or presign", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const { creds } = await registerAndActivate(world, { device_id: "f6-pc", gate_id: "main-gate" });
    // camera_id ends up in the continuous-recording storage key; traversal segments are refused.
    const r = await initUpload(world, creds, {
      event_id: "SYNTH-EVT-PHASE2-001",
      kind: "plate-crop",
      content_type: "image/png",
      bytes: 100,
      sha256: "a".repeat(64),
      file_name: "ok.png",
      camera_id: "..",
    });
    assert.equal(r.status, 422, "invalid camera_id rejected");
    assert.equal(world.db.event_media.length, 0);
    // A traversal event_id is rejected too, and no presigned URL is ever returned.
    const r2 = await initUpload(world, creds, {
      event_id: "../escape",
      kind: "plate-crop",
      content_type: "image/png",
      bytes: 100,
      sha256: "a".repeat(64),
    });
    assert.equal(r2.status, 422);
    assert.equal(r2.data.upload, undefined);
    assert.equal(world.db.event_media.length, 0);
  } finally {
    world.restore();
  }
});

// ---- F8: empty-body signatures on the two media routes --------------------------------------
test("F8: device signatures on media routes must be computed over an empty body", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const { creds } = await registerAndActivate(world, { device_id: "f8-pc", gate_id: "main-gate" });
    // Upload and verify one small item so download-url can return a URL.
    const png = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const init = await initUpload(world, creds, {
      event_id: "SYNTH-EVT-PHASE2-001",
      kind: "plate-crop",
      content_type: "image/png",
      file_name: "p.png",
      bytes: png.length,
      sha256: sha256Hex(png),
      camera_id: "entry-1",
    });
    await fetch(init.data.upload.upload.url, { method: "PUT", headers: init.data.upload.upload.headers, body: png });
    const cPath = `/v1/uploads/${init.data.media.id}/complete`;
    const cH = await signedHeaders(creds, { method: "POST", path: cPath, body: "{}" });
    await call(world, "POST", cPath, { headers: cH, body: "{}" });

    // GET /v1/media/{event} signed with an empty body -> 200
    const mediaPath = "/v1/media/SYNTH-EVT-PHASE2-001";
    const h1 = await signedHeaders(creds, { method: "GET", path: mediaPath, body: "" });
    const got = await call(world, "GET", mediaPath, { headers: h1 });
    assert.equal(got.status, 200, JSON.stringify(got.data));
    // Signed over a non-empty body -> refused
    const h1wrong = await signedHeaders(creds, { method: "GET", path: mediaPath, body: "{}" });
    const wrong = await call(world, "GET", mediaPath, { headers: h1wrong });
    assert.equal(wrong.status, 401);
    assert.equal(wrong.data.error.code, "device_signature");

    // POST download-url signed with an empty body (no JSON body sent) -> 200 + URL
    const dlPath = "/v1/media/SYNTH-EVT-PHASE2-001/plate-crop/download-url";
    const h2 = await signedHeaders(creds, { method: "POST", path: dlPath, body: "" });
    const dl = await call(world, "POST", dlPath, { headers: h2 });
    assert.equal(dl.status, 200, JSON.stringify(dl.data));
    assert.ok(dl.data.download.url.includes("X-Amz-Signature="));
    // Signed over "{}" while sending no body -> refused
    const h2wrong = await signedHeaders(creds, { method: "POST", path: dlPath, body: "{}" });
    const dlWrong = await call(world, "POST", dlPath, { headers: h2wrong });
    assert.equal(dlWrong.status, 401);
    assert.equal(dlWrong.data.error.code, "device_signature");
  } finally {
    world.restore();
  }
});

// ---- F9: activation hardening ----------------------------------------------------------------
test("F9: activation errors do not disclose revocation or existence; code compared in constant time", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    // register+activate one device, then revoke it
    const { creds } = await registerAndActivate(world, { device_id: "f9-revoked", gate_id: "main-gate" });
    const rev = await call(world, "POST", "/v1/admin/devices/f9-revoked/revoke", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { reason: "f9 test" },
    });
    assert.equal(rev.status, 200);
    // a second, still-pending device with a known code
    const pending = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "f9-pending", gate_id: "main-gate" },
    });
    assert.equal(pending.status, 201);
    const goodCode = pending.data.activation_code;
    const wrongCode = "vac_" + "0".repeat(40);

    const unknown = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "no-such-device", activation_code: goodCode },
    });
    const revoked = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "f9-revoked", activation_code: goodCode },
    });
    const wrong = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "f9-pending", activation_code: wrongCode },
    });
    // All three are identical 401 activation_invalid with the same message.
    for (const r of [unknown, revoked, wrong]) {
      assert.equal(r.status, 401, JSON.stringify(r.data));
      assert.equal(r.data.error.code, "activation_invalid");
      assert.equal(r.data.error.message, "Activation failed");
    }
    assert.deepEqual(unknown.data, revoked.data);
    assert.deepEqual(unknown.data, wrong.data);
    assert.notEqual(revoked.data.error.code, "device_revoked");

    // already activated (not revoked) keeps its distinct 409, which does not leak secrets.
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "f9-revoked", activation_code: goodCode },
    });
    assert.equal(act.status, 401, "revoked device stays uniform even with a valid-looking code");
    // activate the pending device properly, then repeat
    const ok = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "f9-pending", activation_code: goodCode },
    });
    assert.equal(ok.status, 200);
    const repeat = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "f9-pending", activation_code: goodCode },
    });
    assert.equal(repeat.status, 409);
    assert.equal(repeat.data.error.code, "already_activated");
    void creds;
  } finally {
    world.restore();
  }
});

// ---- modern Supabase keys (sb_secret_ / sb_publishable_) -------------------------------------
test("Supabase server-side calls send the secret key on apikey only, never as Bearer", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    // exercise REST (select/insert/patch), RPC and activation paths
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "sb-call-pc", gate_id: "main-gate", name: "SB call" },
    });
    assert.equal(created.status, 201, JSON.stringify(created.data));
    const act = await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "sb-call-pc", activation_code: created.data.activation_code },
    });
    assert.equal(act.status, 200, JSON.stringify(act.data));
    const creds = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
    const png = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const initBody = JSON.stringify({
      event_id: "SYNTH-EVT-PHASE2-001",
      kind: "plate-crop",
      content_type: "image/png",
      file_name: "sb.png",
      bytes: png.length,
      sha256: sha256Hex(png),
      camera_id: "entry-1",
    });
    const initHeaders = await signedHeaders(creds, { method: "POST", path: "/v1/uploads", body: initBody });
    const init = await call(world, "POST", "/v1/uploads", { headers: initHeaders, body: initBody });
    assert.equal(init.status, 201, JSON.stringify(init.data));
    const listing = await call(world, "GET", "/v1/media/SYNTH-EVT-PHASE2-001", {
      headers: await signedHeaders(creds, { method: "GET", path: "/v1/media/SYNTH-EVT-PHASE2-001", body: "" }),
    });
    assert.equal(listing.status, 200, JSON.stringify(listing.data));

    const restCalls = world.requests.filter((r) => r.path.startsWith("/rest/"));
    assert.ok(restCalls.length >= 4, `expected several PostgREST calls, got ${restCalls.length}`);
    for (const r of restCalls) {
      assert.equal(r.headers.apikey, world.env.SUPABASE_SECRET_KEY, `${r.method} ${r.path} apikey`);
      assert.equal(r.headers.authorization, null, `${r.method} ${r.path} must not send Authorization`);
      assert.ok(!JSON.stringify(r.headers).includes("Bearer"), "no Bearer header on elevated calls");
    }
    // The publishable key is not used for elevated calls either.
    for (const r of restCalls) {
      assert.notEqual(r.headers.apikey, world.env.SUPABASE_PUBLISHABLE_KEY);
    }
  } finally {
    world.restore();
  }
});

test("user-token validation keeps the user JWT on Authorization and the publishable key on apikey", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const r = await call(world, "GET", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
    });
    assert.equal(r.status, 200, JSON.stringify(r.data));
    const authCalls = world.requests.filter((q) => q.path === "/auth/v1/user");
    assert.ok(authCalls.length >= 1);
    for (const q of authCalls) {
      assert.equal(q.headers.apikey, world.env.SUPABASE_PUBLISHABLE_KEY);
      assert.equal(q.headers.authorization, "Bearer admin-jwt", "real user JWT preserved");
      assert.ok(!JSON.stringify(q.headers).includes("sb_secret_"), "secret key never sent to /auth/v1/user");
    }
  } finally {
    world.restore();
  }
});

test("elevated Supabase access fails closed when SUPABASE_SECRET_KEY is missing", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const saved = world.env.SUPABASE_SECRET_KEY;
    // legacy name alone must not be accepted
    world.env.SUPABASE_SERVICE_ROLE_KEY = "legacy-service-role-jwt";
    delete world.env.SUPABASE_SECRET_KEY;
    try {
      const r = await call(world, "GET", "/v1/admin/devices", {
        headers: { authorization: "Bearer admin-jwt" },
      });
      assert.equal(r.status, 500, JSON.stringify(r.data));
      assert.equal(r.data.error.code, "supabase_not_configured");
      assert.match(r.data.error.message, /SUPABASE_SECRET_KEY/);
      assert.ok(!r.data.error.message.includes("legacy-service-role-jwt"), "no key value in errors");
      const h = await call(world, "GET", "/v1/health");
      assert.equal(h.status, 200);
      assert.equal(h.data.supabase_secret_key_configured, false);
      assert.equal(h.data.supabase_publishable_key_configured, true);
      assert.equal(JSON.stringify(h.data).includes("sb_secret"), false);
    } finally {
      world.env.SUPABASE_SECRET_KEY = saved;
      delete world.env.SUPABASE_SERVICE_ROLE_KEY;
    }
    // with the modern key restored, the same call succeeds
    const ok = await call(world, "GET", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
    });
    assert.equal(ok.status, 200);
  } finally {
    world.restore();
  }
});

// ---- REGRESSION: Worker Supabase authentication mismatch (admin/devices on modern keys) -----
test("REG: admin JWT validation + empty device list returns 200 (not 502)", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    assert.equal(world.db.campus_devices.length, 0, "precondition: no devices registered");
    const r = await call(world, "GET", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
    });
    assert.equal(r.status, 200, JSON.stringify(r.data));
    assert.deepEqual(r.data, { campus_id: "srm-trp", items: [] });
    // JWT validation hit GoTrue with the publishable key + real user JWT
    const authCall = world.requests.find((q) => q.path === "/auth/v1/user");
    assert.ok(authCall, "expected /auth/v1/user call");
    assert.equal(authCall.headers.apikey, world.env.SUPABASE_PUBLISHABLE_KEY);
    assert.equal(authCall.headers.authorization, "Bearer admin-jwt");
    // the campus_devices list used the modern secret key on apikey only (no Bearer, no legacy key)
    const listCall = world.requests.find((q) => q.path.startsWith("/rest/v1/campus_devices"));
    assert.ok(listCall, "expected campus_devices REST call");
    assert.equal(listCall.headers.apikey, world.env.SUPABASE_SECRET_KEY);
    assert.equal(listCall.headers.authorization, null);
    assert.ok(!("SUPABASE_SERVICE_ROLE_KEY" in world.env), "no legacy key in env");
  } finally {
    world.restore();
  }
});

test("REG: device registration uses the modern secret key and needs no legacy key", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    assert.ok(!("SUPABASE_SERVICE_ROLE_KEY" in world.env));
    const r = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "reg-pc-01", gate_id: "main-gate", name: "Regression gate PC" },
    });
    assert.equal(r.status, 201, JSON.stringify(r.data));
    assert.match(r.data.activation_code, /^vac_[0-9a-f]{40}$/);
    assert.equal(world.db.campus_devices.length, 1);
    assert.equal(world.db.campus_devices[0].campus_id, "srm-trp");
    const restCalls = world.requests.filter((q) => q.path.startsWith("/rest/v1/"));
    assert.ok(restCalls.length >= 2, "lookup + insert");
    for (const q of restCalls) {
      assert.equal(q.headers.apikey, world.env.SUPABASE_SECRET_KEY, `${q.method} ${q.path}`);
      assert.equal(q.headers.authorization, null, `${q.method} ${q.path} must not send Authorization`);
    }
    // Now the list shows the registered device (campus-scoped).
    const list = await call(world, "GET", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
    });
    assert.equal(list.status, 200);
    assert.equal(list.data.items.length, 1);
    assert.equal(list.data.items[0].device_id, "reg-pc-01");
    assert.equal(list.data.items[0].activation_code_hash, undefined, "hash never returned");
  } finally {
    world.restore();
  }
});

test("REG: invalid or missing JWTs are still rejected; non-admins are refused", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    addUser(world, "op-jwt", { campus_id: "srm-trp", role: "operator" });
    // unknown token -> 401
    let r = await call(world, "GET", "/v1/admin/devices", { headers: { authorization: "Bearer not-a-real-jwt" } });
    assert.equal(r.status, 401);
    assert.equal(r.data.error.code, "auth_required");
    // malformed header -> 401
    r = await call(world, "GET", "/v1/admin/devices", { headers: { authorization: "Token admin-jwt" } });
    assert.equal(r.status, 401);
    r = await call(world, "GET", "/v1/admin/devices", { headers: { authorization: "Bearer " } });
    assert.equal(r.status, 401);
    // no header -> 401
    r = await call(world, "GET", "/v1/admin/devices", {});
    assert.equal(r.status, 401);
    // signed-in non-admin -> 403
    r = await call(world, "GET", "/v1/admin/devices", { headers: { authorization: "Bearer op-jwt" } });
    assert.equal(r.status, 403);
    assert.equal(r.data.error.code, "admin_required");
    // and no admin data leaks on any of these
    for (const res of [r]) assert.equal(res.data.items, undefined);
  } finally {
    world.restore();
  }
});

test("REG: cross-campus access remains prohibited (admin + device scope)", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    addUser(world, "other-admin-jwt", { campus_id: "other-campus", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "srm-pc-01", gate_id: "main-gate" },
    });
    assert.equal(created.status, 201);
    // other-campus admin lists only their own campus (empty), never srm-trp's device
    const otherList = await call(world, "GET", "/v1/admin/devices", {
      headers: { authorization: "Bearer other-admin-jwt" },
    });
    assert.equal(otherList.status, 200);
    assert.deepEqual(otherList.data, { campus_id: "other-campus", items: [] });
    // global device_id uniqueness still blocks re-registering the same id
    const dup = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer other-admin-jwt" },
      body: { device_id: "srm-pc-01", gate_id: "main-gate" },
    });
    assert.equal(dup.status, 409);
    // other-campus admin cannot revoke an srm-trp device (404, not 200)
    const revoke = await call(world, "POST", "/v1/admin/devices/srm-pc-01/revoke", {
      headers: { authorization: "Bearer other-admin-jwt" },
      body: { reason: "cross-campus attempt" },
    });
    assert.equal(revoke.status, 404);
    assert.ok(!world.db.campus_devices[0].revoked_at, "device must not be revoked by another campus");
    // and the other-campus admin cannot see srm-trp media listings
    const media = await call(world, "GET", "/v1/events/SYNTH-EVT-PHASE2-001/media", {
      headers: { authorization: "Bearer other-admin-jwt" },
    });
    assert.equal(media.status, 200);
    assert.equal(media.data.campus_id, "other-campus");
    assert.deepEqual(media.data.items, []);
  } finally {
    world.restore();
  }
});

test("REG: no request to Supabase ever carries the sb_secret_ key as a Bearer token", async () => {
  const world = makeWorld();
  try {
    addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
    const created = await call(world, "POST", "/v1/admin/devices", {
      headers: { authorization: "Bearer admin-jwt" },
      body: { device_id: "bearer-check", gate_id: "main-gate" },
    });
    assert.equal(created.status, 201);
    await call(world, "GET", "/v1/admin/devices", { headers: { authorization: "Bearer admin-jwt" } });
    await call(world, "POST", "/v1/devices/activate", {
      body: { device_id: "bearer-check", activation_code: created.data.activation_code },
    });
    assert.ok(world.requests.length >= 5);
    for (const q of world.requests) {
      const bearer = q.headers.authorization || "";
      assert.ok(!bearer.includes("sb_secret_"), `secret key sent as Bearer to ${q.path}`);
      assert.ok(!bearer.includes(world.env.SUPABASE_SECRET_KEY), `secret key sent as Bearer to ${q.path}`);
      assert.ok(!bearer.includes(world.env.SUPABASE_PUBLISHABLE_KEY), `publishable key sent as Bearer to ${q.path}`);
      if (q.path.startsWith("/rest/v1/")) {
        assert.equal(q.headers.authorization, null, `elevated call ${q.path} must not send Authorization`);
        assert.equal(q.headers.apikey, world.env.SUPABASE_SECRET_KEY);
      }
      if (q.path === "/auth/v1/user") {
        assert.equal(q.headers.apikey, world.env.SUPABASE_PUBLISHABLE_KEY);
        assert.ok(bearer === "Bearer admin-jwt", `user JWT must be preserved, got ${bearer}`);
      }
    }
  } finally {
    world.restore();
  }
});
