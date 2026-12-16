// vision-ai-api: Cloudflare Worker for VISION AI SRM TRP Phase 2.
//
// Responsibilities
//   - authenticate registered campus gate devices (individual revocable credentials, HMAC)
//   - validate Supabase Auth JWTs for user (dashboard) operations
//   - validate file type, size, event association, campus/gate authorisation
//   - create short-lived S3 (R2) presigned URLs for uploads (single + multipart) and downloads
//   - NEVER relay file bytes: the device PUTs directly to R2; download URLs go to the client
//   - after the device finishes, verify the object in R2 (exists, size, SHA-256) and ONLY THEN
//     mark the Supabase event_media / continuous_recordings row as ready/verified
//
// Routes (JSON; see cloud/README.md for the full contract):
//   GET  /v1/health
//   POST /v1/devices/activate                        (device_id + one-time activation code)
//   POST /v1/uploads                                 (device signed) -> presigned plan
//   POST /v1/uploads/{media_id}/parts                (device signed) -> more part URLs
//   POST /v1/uploads/{media_id}/complete             (device signed) -> verify + mark ready
//   POST /v1/uploads/{media_id}/abort                (device signed)
//   GET  /v1/media/{event_id}                        (device signed or user JWT) -> metadata
//   POST /v1/media/{event_id}/{kind}/download-url    (device signed or user JWT) -> 5-min URL
//   GET  /v1/events/{event_id}/media                 (user JWT)
//   GET  /v1/admin/devices                           (user JWT, campus admin)
//   POST /v1/admin/devices                           (user JWT, campus admin) -> activation code
//   POST /v1/admin/devices/{device_id}/revoke        (user JWT, campus admin)

import { assertDeviceScope, authenticateDevice } from "./deviceauth.js";
import { corsHeaders, handleError, HttpError, json, safeEqual } from "./errors.js";
import {
  abortMultipart,
  completeMultipart,
  deleteObject,
  initiateMultipart,
  presignGet,
  presignPut,
  presignUploadPart,
  verifyObject,
} from "./r2.js";
import { sha256HexOf } from "./sigv4.js";
import {
  SupabaseError,
  findContinuousById,
  listEventMedia,
  lookupEvent,
  serverKeyHeaders,
  validateJwt,
} from "./supabase.js";
import {
  EVENT_KINDS,
  ValidationError,
  continuousKey,
  eventMediaKey,
  keyIsAllowed,
  limitsFromEnv,
  safeFileName,
  validateCameraId,
  validateContentType,
  validateDate,
  validateEventId,
  validateKind,
  validateSha256Hex,
  validateSize,
} from "./validate.js";

const VERSION = "0.1.0";
const MAX_PARTS_PER_RESPONSE = 64;
const MAX_JSON_BYTES = 64 * 1024;
const CONTINUOUS_KIND = "continuous-recording";

const SECURITY_HEADERS = {
  "x-content-type-options": "nosniff",
  "referrer-policy": "no-referrer",
  "cache-control": "no-store",
};

/** F6: refuse to sign anything for a key outside the Phase 2 evidence layout. */
function requireAllowedKey(key) {
  if (!keyIsAllowed(key)) {
    throw new HttpError(
      500,
      "invalid_storage_key",
      "Refusing to sign a URL for a storage key outside the evidence layout",
    );
  }
}

function normalizeGate(gate) {
  return String(gate || "")
    .trim()
    .toLowerCase()
    .replace(/\s+/g, "-");
}

function requireCampusAdmin(user) {
  if (!user.campus_id) throw new HttpError(403, "no_campus", "The account has no campus_id claim");
  if (!["admin", "head_admin"].includes(user.role)) {
    throw new HttpError(403, "admin_required", "This needs a campus admin account");
  }
}

async function readBody(request, maxBytes = MAX_JSON_BYTES) {
  const buf = new Uint8Array(await request.arrayBuffer());
  if (buf.byteLength > maxBytes) throw new HttpError(413, "body_too_large", "Request body is too large");
  return buf;
}

function parseJson(buf) {
  if (!buf.byteLength) return {};
  try {
    return JSON.parse(new TextDecoder().decode(buf));
  } catch {
    throw new HttpError(400, "bad_json", "Request body is not valid JSON");
  }
}

function mediaPublic(row) {
  if (!row) return null;
  const out = { ...row };
  delete out.created_by;
  delete out.sha256_expected;
  return out;
}

function devicePublic(row) {
  if (!row) return null;
  return {
    id: row.id,
    device_id: row.device_id,
    campus_id: row.campus_id,
    gate_id: row.gate_id,
    name: row.name,
    platform: row.platform,
    agent_version: row.agent_version,
    activated_at: row.activated_at,
    revoked_at: row.revoked_at,
    revoked_reason: row.revoked_reason,
    last_seen_at: row.last_seen_at,
    created_at: row.created_at,
  };
}

function newKeyId() {
  const bytes = crypto.getRandomValues(new Uint8Array(9));
  return "vk_" + [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function newActivationCode() {
  const bytes = crypto.getRandomValues(new Uint8Array(20));
  return "vac_" + [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function newSecret() {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const b64 = btoa(String.fromCharCode(...bytes));
  return b64.replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** Signed device (body bytes) or a Supabase user JWT. */
async function deviceOrUser(request, env, limits, bodyBytes) {
  if (request.headers.get("x-device-key")) {
    const bytes = bodyBytes ?? new Uint8Array(await request.clone().arrayBuffer());
    const device = await authenticateDevice(request, env, bytes, limits);
    return { kind: "device", device, campus_id: device.campus_id, gate_id: device.gate_id };
  }
  const user = await validateJwt(env, request.headers.get("authorization"));
  if (!user) throw new HttpError(401, "auth_required", "Sign in or use device credentials");
  if (!user.campus_id) throw new HttpError(403, "no_campus", "The account has no campus_id claim");
  return { kind: "user", user, campus_id: user.campus_id, gate_id: null };
}

// ---- the Worker -----------------------------------------------------------------------------
export default {
  async fetch(request, env) {
    const cors = corsHeaders(request, env);
    const finish = (res) => {
      for (const [k, v] of Object.entries(SECURITY_HEADERS)) {
        if (!res.headers.has(k)) res.headers.set(k, v);
      }
      for (const [k, v] of Object.entries(cors)) res.headers.set(k, v);
      return res;
    };
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: { ...cors, ...SECURITY_HEADERS } });
    }
    try {
      return finish(await route(request, env));
    } catch (err) {
      if (err instanceof ValidationError) {
        return finish(
          json({ error: { code: "invalid_request", message: err.message } }, err.status || 422),
        );
      }
      if (err instanceof SupabaseError) {
        // e.g. SUPABASE_SECRET_KEY / SUPABASE_PUBLISHABLE_KEY not configured, or PostgREST error.
        return finish(
          json({ error: { code: "supabase_error", message: err.message } }, err.status || 502),
        );
      }
      return finish(handleError(err));
    }
  },
};

async function route(request, env) {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, "") || "/";
  const method = request.method.toUpperCase();
  const limits = limitsFromEnv(env);

  if (method === "GET" && (path === "/v1/health" || path === "/health")) {
    return json({
      ok: true,
      service: "vision-ai-api",
      version: VERSION,
      phase: 2,
      bucket: env.R2_BUCKET_NAME || "vision-ai-evidence",
      // Non-secret config status only (never the values).
      supabase_secret_key_configured: Boolean(env.SUPABASE_SECRET_KEY),
      supabase_publishable_key_configured: Boolean(env.SUPABASE_PUBLISHABLE_KEY),
      time: new Date().toISOString(),
    });
  }

  // device activation: the one-time activation code is the credential (no keys yet)
  if (method === "POST" && path === "/v1/devices/activate") {
    const data = parseJson(await readBody(request));
    const device = await sbSelectOne(env, "campus_devices", {
      device_id: `eq.${String(data.device_id || "")}`,
    });
    // Uniform failure for unknown, revoked, expired and wrong-code devices: the response
    // must not disclose whether a device exists or has been revoked.
    const activationFailed = () => new HttpError(401, "activation_invalid", "Activation failed");
    if (!device) throw activationFailed();
    if (device.revoked_at) throw activationFailed();
    if (device.activated_at || device.key_id) {
      // An already-activated (and not revoked) device only needs its saved credentials.
      throw new HttpError(409, "already_activated", "This device is already activated");
    }
    if (!device.activation_code_hash || !device.activation_expires_at) throw activationFailed();
    const codeHash = await sha256HexOf(String(data.activation_code || ""));
    // Constant-time comparison of the activation-code hash.
    if (!safeEqual(codeHash, device.activation_code_hash)) throw activationFailed();
    if (new Date(device.activation_expires_at).getTime() < Date.now()) throw activationFailed();
    const keyId = newKeyId();
    const secret = newSecret();
    const keyHash = await sha256HexOf(secret);
    const updated = await sbPatch(env, "campus_devices", device.id, {
      key_id: keyId,
      key_hash: keyHash,
      activated_at: new Date().toISOString(),
      activation_code_hash: null,
      activation_expires_at: null,
      platform: String(data.platform || device.platform || "").slice(0, 64),
      agent_version: String(data.agent_version || device.agent_version || "").slice(0, 32),
    });
    void updated;
    // The secret is returned ONCE; only its sha256 is stored.
    return json({
      ok: true,
      key_id: keyId,
      secret,
      campus_id: device.campus_id,
      gate_id: device.gate_id,
      device_id: device.device_id,
    });
  }

  // ---- uploads ------------------------------------------------------------------------------
  if (method === "POST" && path === "/v1/uploads") {
    const raw = await readBody(request);
    const device = await authenticateDevice(request, env, raw, limits);
    return uploadInit(env, device, parseJson(raw), limits);
  }

  let m = /^\/v1\/uploads\/([A-Za-z0-9-]{8,64})(?:\/(parts|complete|abort))?$/.exec(path);
  if (m) {
    const [, mediaId, action] = m;
    if (method === "POST" && action === "parts") {
      const raw = await readBody(request);
      const device = await authenticateDevice(request, env, raw, limits);
      return uploadParts(env, device, mediaId, parseJson(raw), limits);
    }
    if (method === "POST" && action === "complete") {
      const raw = await readBody(request);
      const device = await authenticateDevice(request, env, raw, limits);
      return uploadComplete(env, device, mediaId, parseJson(raw), limits);
    }
    if (method === "POST" && action === "abort") {
      const raw = await readBody(request);
      const device = await authenticateDevice(request, env, raw, limits);
      return uploadAbort(env, device, mediaId);
    }
  }

  // ---- media metadata + download URLs -------------------------------------------------------
  m = /^\/v1\/media\/([A-Za-z0-9_.-]{1,64})$/.exec(path);
  if (m && method === "GET") {
    const eventId = m[1];
    validateEventId(eventId);
    // F8: device signatures for this route MUST be computed over an EMPTY request body
    // (sha256("")), regardless of anything sent. See cloud/README.md ("Device request signing").
    const auth = await deviceOrUser(request, env, limits, new Uint8Array());
    const rows = await listEventMedia(env, eventId, auth.campus_id, auth.gate_id);
    return json({
      event_id: eventId,
      campus_id: auth.campus_id,
      gate_id: auth.gate_id,
      items: rows.map(mediaPublic),
    });
  }

  m = /^\/v1\/media\/([A-Za-z0-9_.-]{1,64})\/(full-frame|vehicle-crop|plate-crop|event-video)\/download-url$/.exec(
    path,
  );
  if (m && (method === "GET" || method === "POST")) {
    const [, eventId, kind] = m;
    // F8: device signatures for this route MUST be computed over an EMPTY request body
    // (sha256("")), regardless of anything sent. See cloud/README.md ("Device request signing").
    const auth = await deviceOrUser(request, env, limits, new Uint8Array());
    const row = await sbSelectOne(env, "event_media", {
      event_id: `eq.${eventId}`,
      kind: `eq.${kind}`,
    });
    if (!row || row.campus_id !== auth.campus_id) {
      throw new HttpError(404, "not_found", "No media found for this event");
    }
    if (auth.kind === "device") assertDeviceScope(auth.device, row.campus_id, row.gate_id);
    if (row.status !== "ready") {
      throw new HttpError(409, "not_ready", "This media upload has not been verified yet");
    }
    requireAllowedKey(row.storage_key);
    const dl = await presignGet(env, row.storage_key, {
      expiresIn: limits.downloadTtl,
      fileName: (row.file_name || `${eventId}-${kind}`).replace(/["\r\n]/g, ""),
    });
    return json({
      event_id: eventId,
      kind,
      media_id: row.id,
      bytes: row.bytes_uploaded ?? row.bytes_expected,
      sha256: row.sha256_uploaded || row.sha256_expected,
      verified_at: row.verified_at,
      download: dl,
    });
  }

  // ---- event media listing (user JWT) -------------------------------------------------------
  m = /^\/v1\/events\/([A-Za-z0-9_.-]{1,64})\/media$/.exec(path);
  if (m && method === "GET") {
    const eventId = m[1];
    validateEventId(eventId);
    const user = await validateJwt(env, request.headers.get("authorization"));
    if (!user) throw new HttpError(401, "auth_required", "Sign in required");
    if (!user.campus_id) throw new HttpError(403, "no_campus", "The account has no campus_id claim");
    const rows = await listEventMedia(env, eventId, user.campus_id, null);
    return json({ event_id: eventId, campus_id: user.campus_id, items: rows.map(mediaPublic) });
  }

  // ---- admin: device management (user JWT, campus admin) ------------------------------------
  if (path === "/v1/admin/devices" && method === "GET") {
    const user = await validateJwt(env, request.headers.get("authorization"));
    if (!user) throw new HttpError(401, "auth_required", "Sign in required");
    requireCampusAdmin(user);
    const rows = await sbSelect(env, "campus_devices", {
      campus_id: `eq.${user.campus_id}`,
      order: "created_at",
    });
    return json({ campus_id: user.campus_id, items: rows.map(devicePublic) });
  }

  if (path === "/v1/admin/devices" && method === "POST") {
    const data = parseJson(await readBody(request));
    const user = await validateJwt(env, request.headers.get("authorization"));
    if (!user) throw new HttpError(401, "auth_required", "Sign in required");
    requireCampusAdmin(user);
    const deviceId = String(data.device_id || "").trim();
    const gateId = String(data.gate_id || "").trim();
    if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(deviceId)) {
      throw new HttpError(422, "invalid_request", "device_id has an invalid format");
    }
    if (!/^[a-z0-9][a-z0-9_-]{0,31}$/.test(gateId)) {
      throw new HttpError(422, "invalid_request", "gate_id must be lowercase a-z, 0-9, - or _");
    }
    const existing = await sbSelectOne(env, "campus_devices", { device_id: `eq.${deviceId}` });
    if (existing) throw new HttpError(409, "exists", "A device with this device_id already exists");
    const code = newActivationCode();
    const codeHash = await sha256HexOf(code);
    const expiresAt = new Date(Date.now() + 15 * 60 * 1000).toISOString();
    const row = await sbInsert(env, "campus_devices", {
      device_id: deviceId,
      campus_id: user.campus_id,
      gate_id: gateId,
      name: String(data.name || "").slice(0, 80),
      activation_code_hash: codeHash,
      activation_expires_at: expiresAt,
      created_by: user.email || user.user_id,
    });
    return json({ ok: true, device: devicePublic(row), activation_code: code, activation_expires_at: expiresAt }, 201);
  }

  m = /^\/v1\/admin\/devices\/([A-Za-z0-9][A-Za-z0-9_.-]{0,63})\/revoke$/.exec(path);
  if (m && method === "POST") {
    const data = parseJson(await readBody(request));
    const user = await validateJwt(env, request.headers.get("authorization"));
    if (!user) throw new HttpError(401, "auth_required", "Sign in required");
    requireCampusAdmin(user);
    const device = await sbSelectOne(env, "campus_devices", { device_id: `eq.${m[1]}` });
    if (!device || device.campus_id !== user.campus_id) {
      throw new HttpError(404, "not_found", "Device not found");
    }
    if (device.revoked_at) return json({ ok: true, device: devicePublic(device) });
    const updated = await sbPatch(env, "campus_devices", device.id, {
      revoked_at: new Date().toISOString(),
      revoked_reason: String(data.reason || "revoked by admin").slice(0, 200),
    });
    return json({ ok: true, device: devicePublic(updated) });
  }

  throw new HttpError(404, "not_found", "No such endpoint");
}

// ---- upload handlers ------------------------------------------------------------------------
async function uploadInit(env, device, data, limits) {
  const kind = String(data.kind || "");
  const continuous = kind === CONTINUOUS_KIND || data.recording_date !== undefined;
  if (continuous) {
    if (!["video/mp4", "video/webm", "video/quicktime"].includes(String(data.content_type || ""))) {
      throw new ValidationError("content_type for continuous recordings must be video/mp4, video/webm or video/quicktime");
    }
  } else {
    validateKind(kind);
    validateContentType(kind, String(data.content_type || ""));
  }
  const campusId = String(data.campus_id || device.campus_id);
  const gateId = String(data.gate_id || device.gate_id);
  if (campusId !== device.campus_id || gateId !== device.gate_id) {
    throw new HttpError(403, "device_scope", "This device cannot upload for that campus or gate");
  }
  const contentType = String(data.content_type || "");
  const bytes = Number(data.bytes);
  validateSize(continuous ? CONTINUOUS_KIND : kind, bytes, limits);
  const sha256 = String(data.sha256 || "").toLowerCase();
  validateSha256Hex(sha256, "sha256");
  const fileName = safeFileName(String(data.file_name || ""), contentType);
  const cameraId = String(data.camera_id || device.gate_id).slice(0, 64);
  validateCameraId(cameraId);
  const mode = bytes > limits.partSize ? "multipart" : "single";

  if (!continuous) {
    const eventId = String(data.event_id || "");
    validateEventId(eventId);
    const association = await checkEventAssociation(env, device, eventId, gateId);
    let row = await sbSelectOne(env, "event_media", {
      event_id: `eq.${eventId}`,
      kind: `eq.${kind}`,
    });
    if (row && row.status === "ready") {
      return json(
        {
          ok: true,
          already_ready: true,
          media: mediaPublic(row),
          message: "This evidence is already uploaded and verified.",
        },
        200,
      );
    }
    const storageKey = eventMediaKey(campusId, gateId, eventId, kind, fileName);
    requireAllowedKey(storageKey);
    const base = {
      event_id: eventId,
      campus_id: campusId,
      gate_id: gateId,
      camera_id: cameraId,
      kind,
      bucket: env.R2_BUCKET_NAME || "vision-ai-evidence",
      storage_key: storageKey,
      content_type: contentType,
      file_name: fileName,
      bytes_expected: bytes,
      sha256_expected: sha256,
      upload_mode: mode,
      status: "uploading",
      error: "",
      retention_class: "event",
      metadata: {
        event_gate: association.gate,
        event_known: true,
        demo: Boolean(association.demo),
      },
      created_by: device.id,
    };
    row = row
      ? await sbPatch(env, "event_media", row.id, { ...base, attempt: (row.attempt || 1) + 1 })
      : await sbInsert(env, "event_media", base);
    const plan = await buildUploadPlan(env, "event_media", row, limits);
    return json({ ok: true, mode, media: mediaPublic(row), upload: plan }, 201);
  }

  const recordingDate = String(data.recording_date || "");
  validateDate(recordingDate);
  const storageKey = continuousKey(campusId, gateId, cameraId, recordingDate, fileName);
  requireAllowedKey(storageKey);
  const base = {
    campus_id: campusId,
    gate_id: gateId,
    camera_id: cameraId,
    recording_date: recordingDate,
    bucket: env.R2_BUCKET_NAME || "vision-ai-evidence",
    storage_key: storageKey,
    content_type: contentType,
    file_name: fileName,
    bytes_expected: bytes,
    sha256_expected: sha256,
    upload_mode: mode,
    attempt: 1,
    status: "uploading",
    error: "",
    metadata: { demo: Boolean(data.demo) },
    created_by: device.id,
  };
  const { row, ready } = await upsertContinuousRow(env, storageKey, base, device);
  if (ready) {
    return json(
      {
        ok: true,
        already_ready: true,
        media: mediaPublic(row),
        message: "This recording is already uploaded and verified.",
      },
      200,
    );
  }
  const plan = await buildUploadPlan(env, "continuous_recordings", row, limits);
  return json({ ok: true, mode, media: mediaPublic(row), upload: plan }, 201);
}

/**
 * F4: one continuous_recordings row per storage_key. A retry (after an interrupted upload, a
 * failed verification or a completed upload) reuses the existing row instead of inserting a
 * duplicate. Only the owning device may reuse a row.
 */
async function upsertContinuousRow(env, storageKey, base, device) {
  let row = await sbSelectOne(env, "continuous_recordings", {
    storage_key: `eq.${storageKey}`,
  });
  if (row && row.created_by && row.created_by !== device.id) {
    throw new HttpError(403, "device_scope", "This recording belongs to another device");
  }
  if (row && row.status === "ready") return { row, ready: true };
  if (row) {
    const updated = await sbPatch(env, "continuous_recordings", row.id, {
      ...base,
      attempt: (row.attempt || 1) + 1,
    });
    return { row: updated, ready: false };
  }
  try {
    return { row: await sbInsert(env, "continuous_recordings", base), ready: false };
  } catch (err) {
    // A concurrent request inserted the same storage_key first (unique constraint): reuse it.
    row = await sbSelectOne(env, "continuous_recordings", { storage_key: `eq.${storageKey}` });
    if (!row) throw err;
    if (row.created_by && row.created_by !== device.id) {
      throw new HttpError(403, "device_scope", "This recording belongs to another device");
    }
    if (row.status === "ready") return { row, ready: true };
    const updated = await sbPatch(env, "continuous_recordings", row.id, {
      ...base,
      attempt: (row.attempt || 1) + 1,
    });
    return { row: updated, ready: false };
  }
}

/**
 * F3: server-side event association. Evidence may only be attached to an event that exists in
 * the campus database, belongs to the device's campus and belongs to the device's gate.
 * There is no client-controlled bypass.
 */
async function checkEventAssociation(env, device, eventId, gateId) {
  const event = await lookupEvent(env, eventId);
  if (!event) {
    throw new HttpError(
      422,
      "event_not_found",
      "The event does not exist in the campus database, so evidence cannot be attached to it",
    );
  }
  if (normalizeGate(event.gate) !== normalizeGate(gateId)) {
    throw new HttpError(403, "event_gate_mismatch", "The event belongs to a different gate");
  }
  // Phase 1 `transport_portal.events` has no campus column: every event in that database
  // belongs to the deployment's campus, declared with EVENT_CAMPUS_ID. A device registered to
  // any other campus can never attach evidence to these events. Missing config = fail closed.
  const eventCampus = (env.EVENT_CAMPUS_ID || "").trim();
  if (!eventCampus) {
    throw new HttpError(
      500,
      "event_campus_not_configured",
      "EVENT_CAMPUS_ID is not configured, so event association cannot be verified",
    );
  }
  if (device.campus_id !== eventCampus) {
    throw new HttpError(403, "event_campus_mismatch", "The event belongs to a different campus");
  }
  return event;
}

async function buildUploadPlan(env, table, row, limits) {
  // F6: never hand out a signed URL for a key outside the Phase 2 evidence layout.
  requireAllowedKey(row.storage_key);
  if (row.upload_id) {
    // A previous attempt left an unfinished multipart upload behind: clean it up.
    await abortMultipart(env, row.storage_key, row.upload_id).catch(() => null);
    await sbPatch(env, table, row.id, { upload_id: null });
    row = { ...row, upload_id: null };
  }
  if (row.upload_mode === "single") {
    const put = await presignPut(env, row.storage_key, {
      contentType: row.content_type,
      sha256Hex: row.sha256_expected,
      expiresIn: limits.uploadTtl,
    });
    return { mode: "single", upload: put, complete_url: `/v1/uploads/${row.id}/complete` };
  }
  const uploadId = await initiateMultipart(env, row.storage_key, {
    contentType: row.content_type,
    sha256Hex: row.sha256_expected,
  });
  await sbPatch(env, table, row.id, { upload_id: uploadId });
  const partsCount = Math.ceil(row.bytes_expected / limits.partSize);
  const first = Math.min(partsCount, MAX_PARTS_PER_RESPONSE);
  const part_urls = [];
  for (let n = 1; n <= first; n++) {
    const p = await presignUploadPart(env, row.storage_key, {
      uploadId,
      partNumber: n,
      expiresIn: limits.uploadTtl,
    });
    part_urls.push({ part_number: n, url: p.url, method: p.method, headers: p.headers });
  }
  return {
    mode: "multipart",
    upload_id: uploadId,
    part_size: limits.partSize,
    parts_count: partsCount,
    part_urls,
    parts_url: `/v1/uploads/${row.id}/parts`,
    complete_url: `/v1/uploads/${row.id}/complete`,
    abort_url: `/v1/uploads/${row.id}/abort`,
  };
}

async function loadDeviceMedia(env, device, mediaId) {
  let table = "event_media";
  let row = await sbSelectOne(env, "event_media", { id: `eq.${mediaId}` });
  if (!row) {
    table = "continuous_recordings";
    row = await findContinuousById(env, mediaId);
  }
  if (!row) throw new HttpError(404, "not_found", "Upload not found");
  if (row.campus_id !== device.campus_id || row.gate_id !== device.gate_id) {
    throw new HttpError(403, "device_scope", "This device cannot access that upload");
  }
  // Upload management (parts / complete / abort) is owner-only: a sibling device on the same
  // gate must not be able to abort or complete another device's in-flight upload.
  if (row.created_by && row.created_by !== device.id) {
    throw new HttpError(403, "device_scope", "This upload belongs to another device");
  }
  return { table, row };
}

async function uploadParts(env, device, mediaId, data, limits) {
  const { row } = await loadDeviceMedia(env, device, mediaId);
  if (row.upload_mode !== "multipart" || !row.upload_id) {
    throw new HttpError(409, "not_multipart", "This upload is not a multipart upload");
  }
  if (row.status !== "uploading") {
    throw new HttpError(409, "not_uploading", "This upload is no longer accepting parts");
  }
  const numbers = Array.isArray(data.part_numbers) ? data.part_numbers.map(Number) : [];
  if (!numbers.length || numbers.length > MAX_PARTS_PER_RESPONSE) {
    throw new HttpError(422, "invalid_request", `Ask for 1 to ${MAX_PARTS_PER_RESPONSE} part numbers`);
  }
  const partsCount = Math.ceil(row.bytes_expected / limits.partSize);
  const part_urls = [];
  for (const n of numbers) {
    if (!Number.isInteger(n) || n < 1 || n > partsCount) {
      throw new HttpError(422, "invalid_request", "Part number out of range");
    }
    const p = await presignUploadPart(env, row.storage_key, {
      uploadId: row.upload_id,
      partNumber: n,
      expiresIn: limits.uploadTtl,
    });
    part_urls.push({ part_number: n, url: p.url, method: p.method, headers: p.headers });
  }
  return json({ ok: true, media_id: row.id, part_urls });
}

async function uploadComplete(env, device, mediaId, data) {
  const { table, row } = await loadDeviceMedia(env, device, mediaId);
  if (row.status === "ready") return json({ ok: true, already_ready: true, media: mediaPublic(row) });
  if (row.status !== "uploading") {
    throw new HttpError(409, "not_uploading", "This upload is not waiting for completion");
  }
  if (row.upload_mode === "multipart") {
    const parts = Array.isArray(data.parts) ? data.parts : [];
    if (!parts.length) {
      throw new HttpError(422, "invalid_request", "parts [{part_number, etag}] are required for multipart uploads");
    }
    for (const p of parts) {
      if (!Number.isInteger(p.part_number) || !/^"?[A-Za-z0-9-]+"?$/.test(String(p.etag || ""))) {
        throw new HttpError(422, "invalid_request", "Invalid part list");
      }
    }
    try {
      await completeMultipart(
        env,
        row.storage_key,
        row.upload_id,
        parts.map((p) => ({ partNumber: p.part_number, etag: String(p.etag).replace(/"/g, "") })),
      );
    } catch (err) {
      await markFailed(env, table, row.id, `complete failed: ${err.message}`);
      throw new HttpError(502, "r2_multipart", "R2 could not complete the multipart upload");
    }
  }
  const check = await verifyObject(env, row.storage_key, row.bytes_expected, row.sha256_expected);
  if (!check.ok) {
    await markFailed(env, table, row.id, check.reason);
    return json(
      { ok: false, verified: false, reason: check.reason, media: mediaPublic(await reloadMedia(env, table, row.id)) },
      422,
    );
  }
  const nowIso = new Date().toISOString();
  const patch = {
    status: "ready",
    bytes_uploaded: check.size,
    sha256_uploaded: check.sha256,
    error: "",
    uploaded_at: nowIso,
    verified_at: nowIso,
  };
  const updated = await sbPatch(env, table, row.id, patch);
  return json({
    ok: true,
    verified: true,
    content_verified: Boolean(check.content_verified),
    etag: check.etag || null,
    media: mediaPublic(updated),
  });
}

async function uploadAbort(env, device, mediaId) {
  const { table, row } = await loadDeviceMedia(env, device, mediaId);
  if (row.status === "ready") throw new HttpError(409, "already_ready", "This upload is already verified");
  if (row.upload_id) await abortMultipart(env, row.storage_key, row.upload_id).catch(() => null);
  await deleteObject(env, row.storage_key).catch(() => null);
  await markFailed(env, table, row.id, "aborted by device");
  return json({ ok: true });
}

async function markFailed(env, table, id, reason) {
  await sbPatch(env, table, id, { status: "failed", error: String(reason || "").slice(0, 300) });
}

async function reloadMedia(env, table, id) {
  return table === "continuous_recordings" ? findContinuousById(env, id) : sbSelectOne(env, "event_media", { id: `eq.${id}` });
}

// ---- tiny PostgREST helpers (server-side secret key only) ----------------------------------
// The modern Supabase secret key (sb_secret_...) is sent on the `apikey` header ONLY.
// It is NOT a JWT and must never be sent as `Authorization: Bearer` (Supabase rejects that).
// Authorization: Bearer is reserved for real user JWTs (see validateJwt / deviceOrUser).
function sbHeaders(env, body, prefer) {
  let headers;
  try {
    headers = serverKeyHeaders(env, {
      ...(body !== undefined ? { "content-type": "application/json" } : {}),
      ...(prefer ? { prefer } : {}),
    });
  } catch {
    throw new HttpError(
      500,
      "supabase_not_configured",
      "Supabase secret key (SUPABASE_SECRET_KEY) is not configured",
    );
  }
  return headers;
}

function sbUrl(env, table, filters) {
  const base = (env.SUPABASE_URL || "").replace(/\/+$/, "");
  const q = Object.entries(filters || {})
    .map(([k, v]) => (k === "order" ? `order=${v}` : `${k}=${encodeURIComponent(v)}`))
    .join("&");
  return `${base}/rest/v1/${table}${q ? "?" + q : ""}`;
}

async function sbSelect(env, table, filters) {
  const res = await fetch(sbUrl(env, table, { ...filters, select: "*" }), {
    headers: sbHeaders(env),
  });
  if (!res.ok) throw new HttpError(502, "supabase_error", `Supabase select failed (${res.status})`);
  const rows = await res.json();
  return Array.isArray(rows) ? rows : [];
}

async function sbSelectOne(env, table, filters) {
  const rows = await sbSelect(env, table, filters);
  return rows[0] || null;
}

async function sbInsert(env, table, row) {
  const res = await fetch(sbUrl(env, table, {}), {
    method: "POST",
    headers: sbHeaders(env, row, "return=representation"),
    body: JSON.stringify(row),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new HttpError(502, "supabase_error", `Supabase insert failed (${res.status}): ${text.slice(0, 160)}`);
  }
  const out = await res.json();
  return Array.isArray(out) ? out[0] : out;
}

async function sbPatch(env, table, id, patch) {
  const url = sbUrl(env, table, { id: `eq.${id}` });
  const res = await fetch(url, {
    method: "PATCH",
    headers: sbHeaders(env, patch, "return=representation"),
    body: JSON.stringify(patch),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new HttpError(502, "supabase_error", `Supabase update failed (${res.status}): ${text.slice(0, 160)}`);
  }
  const out = await res.json();
  return Array.isArray(out) ? out[0] : out;
}

export { EVENT_KINDS };
