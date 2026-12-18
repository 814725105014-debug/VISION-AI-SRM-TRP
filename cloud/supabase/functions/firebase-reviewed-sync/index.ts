import { createClient } from "npm:@supabase/supabase-js@2";
import { createRemoteJWKSet, jwtVerify } from "npm:jose@5";

const PROJECT_ID = "vision-ai-srmtrp";
const ADMIN_UID = "1lmQetYFNbfIyXRSOOgYPYE9uTs2";
const ADMIN_EMAIL = "814725105014@trp.srmtrichy.edu.in";
const CAMPUS_ID = "srm-trp";
const jwks = createRemoteJWKSet(
  new URL("https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com"),
);
const supabase = createClient(
  Deno.env.get("SUPABASE_URL")!,
  Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!,
  { auth: { persistSession: false, autoRefreshToken: false } },
);
const allowedStatuses = new Set(["accepted", "pending", "rejected", "confirmed", "corrected"]);

function response(status: number, body: Record<string, unknown>) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
  });
}

function validId(value: unknown): value is string {
  return typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(value);
}

Deno.serve(async (req: Request) => {
  if (req.method !== "POST") return response(405, { error: "method_not_allowed" });
  const authorization = req.headers.get("authorization") ?? "";
  const token = authorization.startsWith("Bearer ") ? authorization.slice(7).trim() : "";
  if (!token || /\s/.test(token)) return response(401, { error: "firebase_auth_required" });

  let claims;
  try {
    const verified = await jwtVerify(token, jwks, {
      issuer: `https://securetoken.google.com/${PROJECT_ID}`,
      audience: PROJECT_ID,
      algorithms: ["RS256"],
    });
    claims = verified.payload;
  } catch {
    return response(401, { error: "invalid_firebase_token" });
  }
  if (
    claims.sub !== ADMIN_UID || claims.user_id !== ADMIN_UID ||
    claims.email !== ADMIN_EMAIL || claims.email_verified !== true
  ) return response(403, { error: "firebase_account_not_authorized" });

  let body: Record<string, unknown>;
  try {
    const raw = await req.text();
    if (raw.length > 16_384) return response(413, { error: "request_too_large" });
    body = JSON.parse(raw);
    if (!body || typeof body !== "object" || Array.isArray(body)) throw new Error("invalid");
  } catch {
    return response(400, { error: "invalid_json" });
  }
  const action = body.action;
  if (action === "probe") return response(200, { ok: true, provider: "supabase" });
  if (!validId(body.event_id)) return response(400, { error: "invalid_event_id" });

  if (action === "delete") {
    const { error } = await supabase.from("reviewed_event_metadata")
      .delete().eq("event_id", body.event_id).eq("owner_uid", ADMIN_UID);
    if (error) return response(503, { error: "database_write_failed" });
    return response(200, { ok: true, deleted: true });
  }
  if (action !== "upsert") return response(400, { error: "invalid_action" });

  const { event_time, camera_id, direction, vehicle_type, plate, status, reviewed_at, updated_at } = body;
  if (
    typeof event_time !== "string" || !Number.isFinite(Date.parse(event_time)) ||
    typeof reviewed_at !== "string" || !Number.isFinite(Date.parse(reviewed_at)) ||
    typeof updated_at !== "string" || !Number.isFinite(Date.parse(updated_at)) ||
    typeof camera_id !== "string" || camera_id.length > 128 ||
    typeof vehicle_type !== "string" || vehicle_type.length > 64 ||
    typeof plate !== "string" || plate.length > 16 ||
    typeof direction !== "string" || !["IN", "OUT", "UNKNOWN"].includes(direction) ||
    typeof status !== "string" || !allowedStatuses.has(status)
  ) return response(400, { error: "invalid_event_metadata" });

  const row = {
    event_id: body.event_id,
    owner_uid: ADMIN_UID,
    campus_id: CAMPUS_ID,
    occurred_at: event_time,
    camera_id,
    direction,
    vehicle_type,
    plate,
    status,
    reviewed_at,
    updated_at,
    synced_at: new Date().toISOString(),
  };
  const { error } = await supabase.from("reviewed_event_metadata")
    .upsert(row, { onConflict: "event_id" });
  if (error) return response(503, { error: "database_write_failed" });
  return response(200, { ok: true, synced: true });
});
