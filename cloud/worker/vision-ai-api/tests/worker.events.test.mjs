// Gate events: a gate PC reports its own event, then attaches evidence to it.
import test from "node:test";
import assert from "node:assert/strict";
import { addUser, call, makeWorld, sha256Hex, signedHeaders } from "./mock_env.mjs";

async function activatedDevice(world, deviceId, gateId) {
  addUser(world, "admin-jwt", { campus_id: "srm-trp", role: "admin" });
  const created = await call(world, "POST", "/v1/admin/devices", {
    headers: { authorization: "Bearer admin-jwt" },
    body: { device_id: deviceId, gate_id: gateId, name: deviceId },
  });
  assert.equal(created.status, 201, JSON.stringify(created.data));
  const act = await call(world, "POST", "/v1/devices/activate", {
    body: { device_id: deviceId, activation_code: created.data.activation_code },
  });
  assert.equal(act.status, 200, JSON.stringify(act.data));
  return { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
}

async function signedPost(world, creds, path, payload) {
  const body = JSON.stringify(payload);
  const headers = await signedHeaders(creds, { method: "POST", path, body });
  return call(world, "POST", path, { headers, body });
}

const EVENT = {
  event_id: "0f1e2d3c4b5a69788796a5b4c3d2e1f0",
  occurred_at: "2026-12-17T08:30:00Z",
  camera_id: "entry-1",
  direction: "IN",
  vehicle_type: "motorcycle",
  plate: "TN46AD9007",
  status: "accepted",
  ocr_confidence: 0.97,
};

test("a device registers its event and can then upload evidence for it", async (t) => {
  const world = makeWorld();
  t.after(() => world.restore());
  const creds = await activatedDevice(world, "gate-pc-01", "main-gate");
  const unknown = await signedPost(world, creds, "/v1/uploads", {
    event_id: EVENT.event_id, kind: "plate-crop", content_type: "image/jpeg",
    file_name: "plate.jpg", bytes: 10, sha256: sha256Hex("0123456789"),
  });
  assert.equal(unknown.status, 422, "evidence for an unreported event is refused");

  const reg = await signedPost(world, creds, "/v1/events", EVENT);
  assert.equal(reg.status, 200, JSON.stringify(reg.data));
  assert.equal(reg.data.created, true);
  const again = await signedPost(world, creds, "/v1/events", { ...EVENT, status: "corrected" });
  assert.equal(again.status, 200);
  assert.equal(again.data.created, false, "re-sending the same event updates it");

  const init = await signedPost(world, creds, "/v1/uploads", {
    event_id: EVENT.event_id, kind: "plate-crop", content_type: "image/jpeg",
    file_name: "plate.jpg", bytes: 10, sha256: sha256Hex("0123456789"), camera_id: "entry-1",
  });
  assert.equal(init.status, 201, JSON.stringify(init.data));
  assert.equal(
    init.data.media.storage_key,
    `campus/srm-trp/gates/main-gate/events/${EVENT.event_id}/plate-crop/plate.jpg`,
  );
});

test("event reports are validated and need a signed device", async (t) => {
  const world = makeWorld();
  t.after(() => world.restore());
  const creds = await activatedDevice(world, "gate-pc-01", "main-gate");
  const anon = await call(world, "POST", "/v1/events", { body: EVENT });
  assert.equal(anon.status, 401);
  for (const bad of [
    { status: "maybe" },
    { direction: "SIDEWAYS" },
    { occurred_at: "yesterday" },
    { plate: "TN 46'; drop" },
    { event_id: "../x" },
  ]) {
    const res = await signedPost(world, creds, "/v1/events", { ...EVENT, ...bad });
    assert.equal(res.status, 422, JSON.stringify(bad));
  }
});

test("a device cannot overwrite another device's event", async (t) => {
  const world = makeWorld();
  t.after(() => world.restore());
  const one = await activatedDevice(world, "gate-pc-01", "main-gate");
  const created = await call(world, "POST", "/v1/admin/devices", {
    headers: { authorization: "Bearer admin-jwt" },
    body: { device_id: "gate-pc-02", gate_id: "back-gate", name: "Back gate" },
  });
  const act = await call(world, "POST", "/v1/devices/activate", {
    body: { device_id: "gate-pc-02", activation_code: created.data.activation_code },
  });
  const two = { keyId: act.data.key_id, keyHash: sha256Hex(act.data.secret) };
  assert.equal((await signedPost(world, one, "/v1/events", EVENT)).status, 200);
  const res = await signedPost(world, two, "/v1/events", { ...EVENT, plate: "XX00XX0000" });
  assert.notEqual(res.status, 200);
  assert.equal(world.events[EVENT.event_id].plate, "TN46AD9007");
});
