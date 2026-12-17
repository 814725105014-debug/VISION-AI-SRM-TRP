// In-memory mock of Supabase REST/Auth/RPC and R2 (S3 endpoint + bucket binding) for tests and
// for the local dev server (cloud/tools/dev_worker_server.mjs). Never talks to the network.
import { createHash, randomUUID } from "node:crypto";
import { signDeviceRequest } from "../src/deviceauth.js";
import worker from "../src/index.js";

export const sha256Hex = (data) => createHash("sha256").update(data).digest("hex");
const sha256B64 = (data) => createHash("sha256").update(data).digest("base64");

// ---- in-memory "Supabase" + R2 mock ---------------------------------------------------------
export function makeWorld() {
  const db = {
    campus_devices: [],
    event_media: [],
    continuous_recordings: [],
    device_request_nonces: [],
    continuous_meta: [],
  };
  const r2 = new Map(); // key -> {bytes, meta, etag}
  const multipart = new Map(); // uploadId -> {key, parts: Map, meta}
  const users = new Map(); // bearer token -> user
  const events = {
    "SYNTH-EVT-PHASE2-001": { event_id: "SYNTH-EVT-PHASE2-001", gate: "main-gate", camera_id: "entry-1", flagged: false, demo: true },
  };

  const jsonRes = (obj, status = 200) =>
    new Response(obj === undefined ? "" : JSON.stringify(obj), {
      status,
      headers: { "content-type": "application/json" },
    });

  function parseFilters(params) {
    const filters = {};
    for (const [k, v] of params.entries()) {
      if (k === "select" || k === "order") continue;
      const m = /^eq\.(.*)$/.exec(v);
      if (m) filters[k] = m[1];
    }
    return filters;
  }

  async function handleSupabase(url, init) {
    const method = (init.method || "GET").toUpperCase();
    const headers = init.headers instanceof Headers ? init.headers : new Headers(init.headers || {});
    const body = init.body ? JSON.parse(init.body) : undefined;
    const path = url.pathname.replace(/^\/rest\/v1\//, "");
    if (path.startsWith("rpc/")) {
      const fn = path.slice(4);
      if (fn === "vision_ai_event_lookup") {
        const ev = events[body.p_event_id];
        return jsonRes(ev ? [ev] : []);
      }
      if (fn === "vision_ai_register_gate_event") {
        const dev = db.campus_devices.find((d) => d.id === body.p_device && !d.revoked_at);
        if (!dev) return jsonRes({ code: "42501", message: "device not active" }, 403);
        const prev = events[body.p_event_id];
        if (prev && prev.device_row_id !== body.p_device) {
          return jsonRes({ code: "42501", message: "event belongs to another device" }, 403);
        }
        events[body.p_event_id] = {
          event_id: body.p_event_id,
          gate: dev.gate_id,
          camera_id: body.p_camera_id,
          flagged: false,
          demo: false,
          device_row_id: body.p_device,
          plate: body.p_plate,
          status: body.p_status,
        };
        return jsonRes([{ event_id: body.p_event_id, created: !prev }]);
      }
      if (fn === "vision_ai_claim_nonce") {
        const exists = db.device_request_nonces.some(
          (n) => n.device_row_id === body.p_device && n.nonce === body.p_nonce,
        );
        if (!exists) db.device_request_nonces.push({ device_row_id: body.p_device, nonce: body.p_nonce });
        return jsonRes(!exists);
      }
      if (fn === "vision_ai_cleanup_nonces") return jsonRes(0);
      return jsonRes({}, 404);
    }
    const table = path.split("?")[0];
    const rows = db[table];
    if (!rows) return jsonRes({ message: "no table" }, 404);
    const filters = parseFilters(url.searchParams);
    const matches = (r) => Object.entries(filters).every(([k, v]) => String(r[k]) === v);
    if (method === "GET") {
      let out = rows.filter(matches);
      if (url.searchParams.get("order")) {
        const [col, dir] = url.searchParams.get("order").split(".");
        out = out.slice().sort((a, b) => (a[col] < b[col] ? -1 : a[col] > b[col] ? 1 : 0) * (dir === "desc" ? -1 : 1));
      }
      return jsonRes(out);
    }
    if (method === "POST") {
      const row = { id: randomUUID(), created_at: new Date().toISOString(), updated_at: new Date().toISOString(), ...body };
      if (table === "event_media" && rows.some((r) => r.event_id === row.event_id && r.kind === row.kind)) {
        return jsonRes({ message: "duplicate" }, 409);
      }
      // Mirrors the unique index on continuous_recordings.storage_key.
      if (table === "continuous_recordings" && rows.some((r) => r.storage_key === row.storage_key)) {
        return jsonRes({ message: "duplicate storage_key" }, 409);
      }
      rows.push(row);
      return jsonRes(row, 201);
    }
    if (method === "PATCH") {
      const hit = rows.filter(matches);
      for (const r of hit) Object.assign(r, body, { updated_at: new Date().toISOString() });
      return jsonRes(hit[0] || null);
    }
    if (method === "DELETE") {
      db[table] = rows.filter((r) => !matches(r));
      return jsonRes(null, 204);
    }
    return jsonRes({ message: "method" }, 405);
  }

  async function handleR2(url, init) {
    const method = (init.method || "GET").toUpperCase();
    const headers = init.headers instanceof Headers ? init.headers : new Headers(init.headers || {});
    const key = decodeURIComponent(url.pathname.split("/").slice(2).join("/"));
    const q = url.searchParams;
    if (q.has("uploads") && method === "POST") {
      const uploadId = "UP" + randomUUID().replace(/-/g, "").slice(0, 16);
      multipart.set(uploadId, { key, parts: new Map(), meta: { sha256: headers.get("x-amz-meta-sha256") || "" } });
      return new Response(
        `<?xml version="1.0"?><InitiateMultipartUploadResult><UploadId>${uploadId}</UploadId></InitiateMultipartUploadResult>`,
        { status: 200 },
      );
    }
    if (q.has("uploadId") && method === "POST") {
      const up = multipart.get(q.get("uploadId"));
      if (!up) return new Response("<Error/>", { status: 404 });
      const body = init.body || "";
      const partNums = [...body.matchAll(/<PartNumber>(\d+)<\/PartNumber>/g)].map((m) => Number(m[1]));
      const parts = partNums.map((n) => up.parts.get(n)).filter(Boolean);
      const combined = Buffer.concat(parts);
      r2.set(up.key, { bytes: new Uint8Array(combined), meta: up.meta, etag: "multipart-etag" });
      multipart.delete(q.get("uploadId"));
      return new Response("<CompleteMultipartUploadResult/>", { status: 200 });
    }
    if (q.has("uploadId") && method === "DELETE") {
      multipart.delete(q.get("uploadId"));
      return new Response(null, { status: 204 });
    }
    if (q.has("partNumber") && method === "PUT") {
      const up = multipart.get(q.get("uploadId"));
      if (!up) return new Response("<Error/>", { status: 404 });
      const bytes = new Uint8Array(init.body);
      up.parts.set(Number(q.get("partNumber")), bytes);
      return new Response(null, { status: 200, headers: { etag: `"part-${q.get("partNumber")}-${sha256Hex(bytes).slice(0, 8)}"` } });
    }
    if (q.has("X-Amz-Signature") && method === "PUT") {
      const bytes = new Uint8Array(init.body);
      r2.set(key, {
        bytes,
        meta: { sha256: headers.get("x-amz-meta-sha256") || "" },
        etag: sha256Hex(bytes).slice(0, 16),
      });
      return new Response(null, { status: 200, headers: { etag: `"${sha256Hex(bytes).slice(0, 16)}"` } });
    }
    if (q.has("X-Amz-Signature") && method === "GET") {
      const obj = r2.get(key);
      if (!obj) return new Response("not found", { status: 404 });
      return new Response(obj.bytes, { status: 200, headers: { "content-type": "application/octet-stream" } });
    }
    return new Response("unhandled", { status: 500 });
  }

  const binding = {
    async head(key) {
      const obj = r2.get(key);
      if (!obj) return null;
      return { size: obj.bytes.length, customMetadata: obj.meta, etag: obj.etag, uploaded: new Date() };
    },
    async get(key) {
      const obj = r2.get(key);
      if (!obj) return null;
      return { body: new Blob([obj.bytes]).stream() };
    },
    async delete(key) {
      r2.delete(key);
    },
  };

  const requests = []; // every outbound Supabase call: {method, path, headers: {...}}
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (input, init = {}) => {
    const url = input instanceof URL ? input : new URL(typeof input === "string" ? input : input.url);
    if (url.hostname === "supabase.test") {
      const h = init.headers instanceof Headers ? init.headers : new Headers(init.headers || {});
      const record = {
        method: (init.method || "GET").toUpperCase(),
        path: url.pathname,
        headers: {
          apikey: h.get("apikey"),
          authorization: h.get("authorization"),
        },
      };
      requests.push(record);
      // Supabase rejects modern API keys (sb_secret_... / sb_publishable_...) on the
      // Authorization: Bearer header ("Invalid JWT") because they are not JWTs. Mirror that so
      // tests fail loudly if the modern secret key is ever sent as a bearer token.
      const sentBearer = record.headers.authorization || "";
      if (sentBearer) {
        const token = sentBearer.startsWith("Bearer ") ? sentBearer.slice(7) : "";
        if (token.startsWith("sb_secret_") || token.startsWith("sb_publishable_")) {
          return jsonRes({ message: "Invalid JWT" }, 401);
        }
      }
      if (url.pathname === "/auth/v1/user") {
        if (record.headers.apikey !== env.SUPABASE_PUBLISHABLE_KEY) {
          return jsonRes({ message: "No API key found in request" }, 401);
        }
        const m = /^Bearer (.+)$/.exec(record.headers.authorization || "");
        const user = m ? users.get(m[1]) : null;
        return user ? jsonRes({ id: user.id, email: user.email, app_metadata: user.app_metadata, user_metadata: {} }) : jsonRes({ message: "bad jwt" }, 401);
      }
      if (url.pathname.startsWith("/rest/")) {
        // Elevated server-side access requires the modern secret key on the apikey header only.
        if (record.headers.apikey !== env.SUPABASE_SECRET_KEY) {
          return jsonRes({ message: "No API key found in request" }, 401);
        }
        if (record.headers.authorization) {
          return jsonRes({ message: "Invalid JWT: Authorization must not carry an API key" }, 401);
        }
      }
      return handleSupabase(url, init);
    }
    if (url.hostname.endsWith(".r2.cloudflarestorage.com")) return handleR2(url, init);
    throw new Error("unexpected outbound fetch: " + url.href);
  };

  const env = {
    SUPABASE_URL: "https://supabase.test",
    SUPABASE_SECRET_KEY: "sb_secret_test_key_not_a_jwt",
    SUPABASE_PUBLISHABLE_KEY: "sb_publishable_test_key",
    R2_ACCOUNT_ID: "0123456789abcdef0123456789abcdef",
    R2_ACCESS_KEY_ID: "AKIDTEST",
    R2_SECRET_ACCESS_KEY: "SECRETTEST",
    R2_BUCKET_NAME: "vision-ai-evidence",
    EVENT_CAMPUS_ID: "srm-trp",
    EVIDENCE_BUCKET: binding,
    MAX_IMAGE_BYTES: "10485760",
    MAX_EVENT_VIDEO_BYTES: "268435456",
    MAX_CONTINUOUS_BYTES: "536870912",
    MULTIPART_PART_SIZE: "8388608",
    UPLOAD_URL_TTL: "900",
    DOWNLOAD_URL_TTL: "300",
    DEVICE_CLOCK_SKEW_S: "300",
  };
  return { db, r2, env, users, events, requests, handleR2, handleSupabase, restore: () => (globalThis.fetch = realFetch) };
}

export async function signedHeaders(creds, { method, path, body = "" }) {
  const timestamp = Math.floor(Date.now() / 1000);
  const nonce = "n-" + randomUUID().replace(/-/g, "");
  return signDeviceRequest(creds.keyHash, { timestamp, nonce, method, path, body }).then((signature) => ({
    "x-device-key": creds.keyId,
    "x-device-timestamp": String(timestamp),
    "x-device-nonce": nonce,
    "x-device-signature": signature,
    ...(body ? { "content-type": "application/json" } : {}),
  }));
}

export async function call(world, method, path, { headers = {}, body } = {}) {
  const init = { method, headers };
  if (body !== undefined) init.body = typeof body === "string" ? body : JSON.stringify(body);
  const req = new Request(`https://api.vision.test${path}`, init);
  const res = await worker.fetch(req, world.env);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = text;
  }
  return { status: res.status, data };
}

export function addUser(world, token, appMetadata) {
  world.users.set(token, { id: randomUUID(), email: "admin@srmtrp.edu", app_metadata: appMetadata });
}

