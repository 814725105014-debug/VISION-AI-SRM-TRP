// Supabase access from the Worker. Uses the modern secret key (sb_secret_...) only inside the
// Worker (never in the Windows app, never in client code). Auth checks call GoTrue /auth/v1/user.
//
// Supabase's modern API keys are NOT JWTs:
//   * publishable key (sb_publishable_...) -> public / client-safe key (Auth verification calls)
//   * secret key (sb_secret_...)           -> server-only, bypasses RLS via the service_role
// Calling convention (Supabase docs, "API keys" / "Migrating to publishable and secret API keys"):
//   * API keys travel on the `apikey` header ONLY.
//   * Authorization: Bearer is reserved for real user access tokens (JWTs).
//   * Sending sb_secret_... as `Authorization: Bearer` makes the platform try to parse it as a
//     JWT and reject the request; never do it.
// The worker reads the secret from env.SUPABASE_SECRET_KEY (a Wrangler secret).

export class SupabaseError extends Error {
  constructor(message, status = 502, code = "supabase_error") {
    super(message);
    this.status = status;
    this.code = code;
  }
}

const baseUrl = (env) => (env.SUPABASE_URL || "").replace(/\/+$/, "");

/** The modern Supabase secret key (server-side only). Throws if not configured. */
export function supabaseSecretKey(env) {
  const key = env.SUPABASE_SECRET_KEY;
  if (!key) {
    throw new SupabaseError("SUPABASE_SECRET_KEY is not configured", 500, "supabase_not_configured");
  }
  return key;
}

/** The public publishable key, used only for user-token (JWT) verification calls. */
export function supabasePublishableKey(env) {
  return env.SUPABASE_PUBLISHABLE_KEY || "";
}

/**
 * Headers for server-side (elevated) PostgREST/RPC calls.
 * The secret key goes in `apikey` ONLY. There is deliberately NO `Authorization: Bearer` here:
 * the modern secret key is not a JWT, and Authorization is reserved for real user tokens.
 */
export function serverKeyHeaders(env, extra = {}) {
  const key = supabaseSecretKey(env);
  const headers = { ...extra, apikey: key };
  // Never allow the server-side key to travel as a bearer token, even if a caller passes one.
  delete headers.authorization;
  delete headers.Authorization;
  return headers;
}

/** Service-role REST call against PostgREST (public schema; RLS bypassed by service_role). */
export async function sbRest(env, path, { method = "GET", body, prefer, headers = {} } = {}) {
  const base = baseUrl(env);
  if (!base) throw new SupabaseError("SUPABASE_URL is not configured", 500, "supabase_not_configured");
  const res = await fetch(`${base}/rest/v1/${path}`, {
    method,
    headers: serverKeyHeaders(env, {
      ...(body !== undefined ? { "content-type": "application/json" } : {}),
      ...(prefer ? { prefer } : {}),
      ...headers,
    }),
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new SupabaseError(
      `Supabase REST ${method} ${path.split("?")[0]} failed (${res.status}): ${text.slice(0, 200)}`,
      res.status === 404 ? 404 : 502,
    );
  }
  const text = await res.text();
  return text ? JSON.parse(text) : null;
}

/** Call a public schema RPC with the server-side secret key. */
export async function sbRpc(env, fn, args) {
  return sbRest(env, `rpc/${fn}`, { method: "POST", body: args ?? {} });
}

/** Validate a user access token (Supabase Auth JWT) -> {user_id, email, role, campus_id}. */
export async function validateJwt(env, bearer) {
  if (!bearer || !bearer.startsWith("Bearer ")) return null;
  const token = bearer.slice(7).trim();
  if (!token) return null;
  const base = baseUrl(env);
  // User-token verification uses the public publishable key on `apikey` and the real user JWT
  // on `Authorization: Bearer`. The secret key is never used for this call.
  // The publishable key is public and shipped in wrangler.toml [vars]; if it is missing the
  // deployment is misconfigured, so fail loudly (500) rather than reporting every user as
  // unauthenticated.
  const anonKey = supabasePublishableKey(env);
  if (!anonKey) {
    throw new SupabaseError("SUPABASE_PUBLISHABLE_KEY is not configured", 500, "supabase_not_configured");
  }
  const res = await fetch(`${base}/auth/v1/user`, {
    headers: { apikey: anonKey, authorization: `Bearer ${token}` },
  });
  if (!res.ok) return null;
  const user = await res.json().catch(() => null);
  if (!user || !user.id) return null;
  const app = user.app_metadata || {};
  const usr = user.user_metadata || {};
  const pick = (k) => {
    const v = app[k] ?? usr[k];
    return typeof v === "string" ? v : "";
  };
  return {
    user_id: user.id,
    email: user.email || "",
    role: pick("role") || "user",
    campus_id: pick("campus_id"),
    claims: app,
  };
}

// ---- shared table helpers (ALL privileged access goes through sbRest -> apikey-only) --------
/**
 * List rows with simple equality filters. `filters` values are raw PostgREST values
 * (e.g. `eq.srm-trp`); `order` is an optional `column` or `column.desc` ordering.
 */
export async function selectRows(env, table, filters = {}, { order = null } = {}) {
  const parts = Object.entries(filters).map(([k, v]) => `${k}=${encodeURIComponent(v)}`);
  parts.push("select=*");
  if (order) parts.push(`order=${order}`);
  const rows = await sbRest(env, `${table}?${parts.join("&")}`);
  return Array.isArray(rows) ? rows : [];
}

/** First row matching the equality filters, or null. */
export async function selectOneRow(env, table, filters = {}) {
  const rows = await selectRows(env, table, filters);
  return rows[0] || null;
}

/** Insert one row (returns the stored row). */
export async function insertRow(env, table, row) {
  const out = await sbRest(env, table, {
    method: "POST",
    body: row,
    prefer: "return=representation",
  });
  return Array.isArray(out) ? out[0] : out;
}

/** Patch one row by primary key id (returns the updated row). */
export async function updateRowById(env, table, id, patch) {
  const out = await sbRest(env, `${table}?id=eq.${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: patch,
    prefer: "return=representation",
  });
  return Array.isArray(out) ? out[0] : out;
}

// ---- devices --------------------------------------------------------------------------------
export async function findDeviceByKeyId(env, keyId) {
  const rows = await sbRest(env, `campus_devices?key_id=eq.${encodeURIComponent(keyId)}&select=*`);
  return Array.isArray(rows) ? rows[0] || null : null;
}

export async function findDeviceByDeviceId(env, deviceId) {
  const rows = await sbRest(
    env,
    `campus_devices?device_id=eq.${encodeURIComponent(deviceId)}&select=*`,
  );
  return Array.isArray(rows) ? rows[0] || null : null;
}

export async function findDeviceById(env, id) {
  const rows = await sbRest(env, `campus_devices?id=eq.${encodeURIComponent(id)}&select=*`);
  return Array.isArray(rows) ? rows[0] || null : null;
}

export async function touchDevice(env, id) {
  await sbRest(env, `campus_devices?id=eq.${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: { last_seen_at: new Date().toISOString() },
  }).catch(() => null);
}

/** Devices of one campus, oldest first (GET /v1/admin/devices). */
export async function listCampusDevices(env, campusId) {
  return selectRows(env, "campus_devices", { campus_id: `eq.${campusId}` }, { order: "created_at" });
}

export async function insertDevice(env, row) {
  return insertRow(env, "campus_devices", row);
}

export async function updateDevice(env, id, patch) {
  return updateRowById(env, "campus_devices", id, patch);
}

export async function claimNonce(env, deviceRowId, nonce, keepSeconds = 900) {
  const fresh = await sbRpc(env, "vision_ai_claim_nonce", {
    p_device: deviceRowId,
    p_nonce: nonce,
  });
  // Opportunistic cleanup of old nonces; never blocks the request.
  sbRpc(env, "vision_ai_cleanup_nonces", { p_keep_seconds: keepSeconds }).catch(() => null);
  return fresh === true;
}

// ---- event_media ----------------------------------------------------------------------------
export async function findEventMediaByEventKind(env, eventId, kind) {
  const rows = await sbRest(
    env,
    `event_media?event_id=eq.${encodeURIComponent(eventId)}&kind=eq.${encodeURIComponent(kind)}&select=*`,
  );
  return Array.isArray(rows) ? rows[0] || null : null;
}

export async function findEventMediaById(env, id) {
  const rows = await sbRest(env, `event_media?id=eq.${encodeURIComponent(id)}&select=*`);
  return Array.isArray(rows) ? rows[0] || null : null;
}

export async function listEventMedia(env, eventId, campusId, gateId = null) {
  let path =
    `event_media?event_id=eq.${encodeURIComponent(eventId)}` +
    `&campus_id=eq.${encodeURIComponent(campusId)}&select=*&order=kind`;
  if (gateId) path += `&gate_id=eq.${encodeURIComponent(gateId)}`;
  const rows = await sbRest(env, path);
  return Array.isArray(rows) ? rows : [];
}

export async function insertEventMedia(env, row) {
  const rows = await sbRest(env, "event_media", {
    method: "POST",
    body: row,
    prefer: "return=representation",
  });
  return Array.isArray(rows) ? rows[0] : rows;
}

export async function updateEventMedia(env, id, patch) {
  const rows = await sbRest(env, `event_media?id=eq.${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: patch,
    prefer: "return=representation",
  });
  return Array.isArray(rows) ? rows[0] : rows;
}

export async function deleteEventMediaRow(env, id) {
  await sbRest(env, `event_media?id=eq.${encodeURIComponent(id)}`, { method: "DELETE" });
}

// ---- continuous_recordings ------------------------------------------------------------------
export async function findContinuousById(env, id) {
  const rows = await sbRest(env, `continuous_recordings?id=eq.${encodeURIComponent(id)}&select=*`);
  return Array.isArray(rows) ? rows[0] || null : null;
}

export async function findContinuousByStorageKey(env, storageKey) {
  return selectOneRow(env, "continuous_recordings", { storage_key: `eq.${storageKey}` });
}

export async function insertContinuous(env, row) {
  const rows = await sbRest(env, "continuous_recordings", {
    method: "POST",
    body: row,
    prefer: "return=representation",
  });
  return Array.isArray(rows) ? rows[0] : rows;
}

export async function updateContinuous(env, id, patch) {
  const rows = await sbRest(env, `continuous_recordings?id=eq.${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: patch,
    prefer: "return=representation",
  });
  return Array.isArray(rows) ? rows[0] : rows;
}

// ---- Phase 1 event lookup (SECURITY DEFINER RPC) --------------------------------------------
export async function lookupEvent(env, eventId) {
  const rows = await sbRpc(env, "vision_ai_event_lookup", { p_event_id: eventId });
  return Array.isArray(rows) ? rows[0] || null : null;
}

/** Insert or update an event reported by a gate device (campus and gate come from the device). */
export async function registerGateEvent(env, deviceRowId, ev) {
  const rows = await sbRpc(env, "vision_ai_register_gate_event", {
    p_device: deviceRowId,
    p_event_id: ev.event_id,
    p_camera_id: ev.camera_id,
    p_occurred_at: ev.occurred_at,
    p_direction: ev.direction,
    p_vehicle_type: ev.vehicle_type,
    p_plate: ev.plate,
    p_status: ev.status,
    p_ocr_confidence: ev.ocr_confidence,
  });
  return Array.isArray(rows) ? rows[0] || null : rows;
}
