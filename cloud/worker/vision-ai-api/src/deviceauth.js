// Registered campus gate device authentication.
//
// Each device has a key_id (public) and a secret (shown once, never stored). The database keeps
// key_hash = sha256(secret). A request is signed with HMAC-SHA256 using key_hash as the key:
//
//   message   = timestamp + "\n" + nonce + "\n" + METHOD + "\n" + path + "\n" + sha256hex(body)
//   signature = hex(hmac_sha256(key_hash, message))
//
// Headers: x-device-key, x-device-timestamp, x-device-nonce, x-device-signature
//
// The Worker checks: key exists, not revoked, timestamp inside the clock-skew window, nonce not
// seen before (replay), signature matches.

import { HttpError, safeEqual } from "./errors.js";
import { hmacSha256Hex, sha256HexOf } from "./sigv4.js";
import { claimNonce, findDeviceByKeyId, touchDevice } from "./supabase.js";

export function deviceMessage(timestamp, nonce, method, path, bodySha256Hex) {
  return [timestamp, nonce, method.toUpperCase(), path, bodySha256Hex].join("\n");
}

/** Sign a request exactly as the gate device client does (also used by tests). */
export async function signDeviceRequest(keyHash, { timestamp, nonce, method, path, body }) {
  const bodySha = await sha256HexOf(body || "");
  return hmacSha256Hex(keyHash, deviceMessage(timestamp, nonce, method, path, bodySha));
}

export async function authenticateDevice(request, env, bodyBytes, limits) {
  const keyId = request.headers.get("x-device-key");
  const ts = request.headers.get("x-device-timestamp");
  const nonce = request.headers.get("x-device-nonce");
  const signature = request.headers.get("x-device-signature");
  if (!keyId || !ts || !nonce || !signature) {
    throw new HttpError(401, "device_auth_required", "Device credentials are required");
  }
  const tsNum = Number(ts);
  const nowS = Math.floor(Date.now() / 1000);
  if (!Number.isFinite(tsNum) || Math.abs(nowS - tsNum) > limits.clockSkew) {
    throw new HttpError(401, "device_timestamp", "Device request is outside the allowed time window");
  }
  if (!/^[A-Za-z0-9_-]{8,128}$/.test(nonce)) {
    throw new HttpError(401, "device_nonce", "Device nonce is invalid");
  }
  const device = await findDeviceByKeyId(env, keyId);
  if (!device || !device.key_hash) {
    throw new HttpError(401, "device_unknown", "Unknown device key");
  }
  if (device.revoked_at) {
    throw new HttpError(403, "device_revoked", "This device has been revoked");
  }
  const url = new URL(request.url);
  const bodySha = await sha256HexOf(bodyBytes || new Uint8Array());
  const message = deviceMessage(ts, nonce, request.method, url.pathname, bodySha);
  const expected = await hmacSha256Hex(device.key_hash, message);
  if (!safeEqual(expected, signature)) {
    throw new HttpError(401, "device_signature", "Device signature is invalid");
  }
  const fresh = await claimNonce(env, device.id, nonce);
  if (!fresh) {
    throw new HttpError(401, "device_replay", "Device request was already used");
  }
  touchDevice(env, device.id);
  return device;
}

/** A device may only touch its own campus and gate. */
export function assertDeviceScope(device, campusId, gateId) {
  if (device.campus_id !== campusId || device.gate_id !== gateId) {
    throw new HttpError(403, "device_scope", "This device cannot access that campus or gate");
  }
}
