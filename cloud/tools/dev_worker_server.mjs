// Local development server: runs the REAL vision-ai-api Worker code against an in-memory
// mock of Supabase and R2 — no Cloudflare account, no network. Intended for integration
// testing of cloud/gate_client and for trying the API locally.
//
//   node cloud/tools/dev_worker_server.mjs            # listens on 127.0.0.1:8787
//   PORT=9000 node cloud/tools/dev_worker_server.mjs
//
// Routes:
//   /__r2/<bucket>/<key>?<sigv4 query>   -> mocked R2 S3 endpoint (accepts presigned PUT/GET,
//                                           multipart init/part/complete/abort)
//   /__mock/state                        -> JSON dump of the in-memory DB (debugging)
//   /v1/...                              -> the Worker's normal API surface
//
// Seeded state:
//   - Supabase Auth user token "dev-admin-jwt"  -> campus_id=srm-trp, role=admin
//   - Supabase Auth user token "dev-viewer-jwt" -> campus_id=srm-trp, role=operator
//   - Event SYNTH-EVT-PHASE2-001 on gate main-gate
//   - A registered device "dev-gate-pc" (gate main-gate) with a KNOWN activation code so
//     the Python client tests are fully scripted:  activation code = "vac_" + "d".repeat(40)
//     (the mock hashes it exactly like the Worker does: sha256hex → activation_code_hash)

import http from "node:http";
import { makeWorld, addUser, sha256Hex } from "../worker/vision-ai-api/tests/mock_env.mjs";
import worker from "../worker/vision-ai-api/src/index.js";

const PORT = Number(process.env.PORT || 8787);
const world = makeWorld();

addUser(world, "dev-admin-jwt", { campus_id: "srm-trp", role: "admin" });
addUser(world, "dev-viewer-jwt", { campus_id: "srm-trp", role: "operator" });

const DEVICE_ID = "dev-gate-pc";
const DEVICE_ACTIVATION_CODE = "vac_" + "d".repeat(40);
world.db.campus_devices.push({
  id: "00000000-0000-4000-8000-000000000001",
  device_id: DEVICE_ID,
  campus_id: "srm-trp",
  gate_id: "main-gate",
  name: "Dev gate PC",
  platform: "",
  agent_version: "",
  activation_code_hash: sha256Hex(DEVICE_ACTIVATION_CODE),
  activation_expires_at: new Date(Date.now() + 24 * 3600 * 1000).toISOString(),
  key_id: null,
  key_hash: null,
  activated_at: null,
  revoked_at: null,
  revoked_reason: null,
  last_seen_at: null,
  created_by: "dev-seed",
});

function readBody(req) {
  return new Promise((resolve) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks)));
  });
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
    const body = await readBody(req);

    if (url.pathname.startsWith("/__r2/")) {
      // Re-frame the request as the real S3 endpoint path /<bucket>/<key>?<query>
      const r2Path = url.pathname.replace(/^\/__r2/, "");
      const r2Url = new URL(`https://mock.r2.cloudflarestorage.com${r2Path}${url.search}`);
      const r2Res = await world.handleR2(r2Url, {
        method: req.method,
        headers: req.headers,
        body: body.length ? body : "",
      });
      const out = Buffer.from(await r2Res.arrayBuffer());
      res.writeHead(r2Res.status, Object.fromEntries(r2Res.headers.entries()));
      res.end(out);
      return;
    }

    if (url.pathname === "/__mock/tamper_meta" && req.method === "POST") {
      // Test-only: overwrite the stored custom metadata of an object (simulates a client that
      // bypassed the signed header). Used to prove the Worker's metadata check is enforced.
      const { key, sha256 } = JSON.parse(body.toString("utf8") || "{}");
      const obj = world.r2.get(key);
      if (!obj) {
        res.writeHead(404, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: "no such key" }));
        return;
      }
      obj.meta = { ...obj.meta, sha256 };
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }

    if (url.pathname === "/__mock/state") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify(
          {
            db: world.db,
            r2_keys: [...world.r2.keys()],
            device: { device_id: DEVICE_ID, activation_code: DEVICE_ACTIVATION_CODE },
          },
          null,
          2,
        ),
      );
      return;
    }

    // Everything else is the real Worker fetch handler.
    const headers = new Headers();
    for (const [k, v] of Object.entries(req.headers)) {
      if (v !== undefined && k !== "host" && k !== "connection" && k !== "content-length") headers.set(k, String(v));
    }
    const request = new Request(url.href, {
      method: req.method,
      headers,
      body: req.method === "GET" || req.method === "HEAD" ? undefined : body,
    });
    const response = await worker.fetch(request, world.env);
    let out = Buffer.from(await response.arrayBuffer());
    const contentType = response.headers.get("content-type") || "";
    // The Worker builds presigned URLs for the real R2 host. In dev, rewrite them to this
    // server's mocked S3 endpoint so the Python gate client works unmodified, locally.
    // (Produces byte-length changes, so only do it when there is no content-length header.)
    if (contentType.includes("application/json")) {
      const realHost = `https://${world.env.R2_ACCOUNT_ID}.r2.cloudflarestorage.com`;
      const localBase = `http://127.0.0.1:${PORT}/__r2`;
      const text = out.toString("utf8");
      if (text.includes(realHost)) {
        out = Buffer.from(text.split(realHost).join(localBase), "utf8");
      }
    }
    const outHeaders = Object.fromEntries(response.headers.entries());
    delete outHeaders["content-length"];
    outHeaders["content-length"] = String(out.length);
    res.writeHead(response.status, outHeaders);
    res.end(out);
  } catch (err) {
    res.writeHead(500, { "content-type": "application/json" });
    res.end(JSON.stringify({ error: { code: "dev_server_error", message: String(err && err.stack ? err.stack : err) } }));
  }
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`vision-ai-api dev server (mocked Supabase + R2) on http://127.0.0.1:${PORT}`);
  console.log(`device_id=${DEVICE_ID} activation_code=${DEVICE_ACTIVATION_CODE}`);
});
