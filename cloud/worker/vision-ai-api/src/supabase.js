// Supabase access from the Worker. Uses the service-role key only inside the Worker
// (never in the Windows app, never in client code). Auth checks call GoTrue /auth/v1/user.

export class SupabaseError extends Error {
  constructor(message, status = 502) {
    super(message);
    this.status = status;
  }
}

const baseUrl = (env) => (env.SUPABASE_URL || "").replace(/\/+$/, "");

function serviceKey(env) {
  const key = env.SUPABASE_SERVICE_ROLE_KEY;
  if (!key) throw new SupabaseError("SUPABASE_SERVICE_ROLE_KEY is not configured", 500);
  return key;
}

function serviceHeaders(env, extra = {}) {
  return {
    apikey: serviceKey(env),
    authorization: `Bearer ${serviceKey(env)}`,
    ...extra,
  };
}

/** Service-role REST call against PostgREST (public schema; RLS bypassed by service_role). */
export async function sbRest(env, path, { method = "GET", body, prefer, headers = {} } = {}) {
  const base = baseUrl(env);
  if (!base) throw new SupabaseError("SUPABASE_URL is not configured", 500);
  const res = await fetch(`${base}/rest/v1/${path}`, {
    method,
    headers: serviceHeaders(env, {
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

/** Call a public schema RPC with the service role. */
export async function sbRpc(env, fn, args) {
  return sbRest(env, `rpc/${fn}`, { method: "POST", body: args ?? {} });
}

/** Validate a user access token (Supabase Auth JWT) -> {user_id, email, role, campus_id}. */
export async function validateJwt(env, bearer) {
  if (!bearer || !bearer.startsWith("Bearer ")) return null;
  const token = bearer.slice(7).trim();
  if (!token) return null;
  const base = baseUrl(env);
  const anonKey = env.SUPABASE_PUBLISHABLE_KEY || env.SUPABASE_ANON_KEY || serviceKey(env);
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
