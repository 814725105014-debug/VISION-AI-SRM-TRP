// Small JSON response helpers. Errors never include stack traces or secrets.

export function json(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      "x-content-type-options": "nosniff",
      ...extraHeaders,
    },
  });
}

export class HttpError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export function handleError(err) {
  if (err && err.status && err.code) {
    return json({ error: { code: err.code, message: err.message } }, err.status);
  }
  if (err && err.status) {
    return json({ error: { code: "invalid_request", message: err.message } }, err.status);
  }
  // Unexpected: log server-side, return a generic message.
  console.error("vision-ai-api error:", err && err.stack ? err.stack : String(err));
  return json({ error: { code: "internal_error", message: "Internal error" } }, 500);
}

export function safeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

const CORS_METHODS = "GET,POST,PUT,HEAD,OPTIONS";

export function corsHeaders(request, env) {
  const allowed = (env.ALLOWED_ORIGINS || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const origin = request.headers.get("origin") || "";
  if (!origin || !allowed.includes(origin)) return {};
  return {
    "access-control-allow-origin": origin,
    "access-control-allow-methods": CORS_METHODS,
    "access-control-allow-headers":
      "authorization,apikey,content-type,x-device-key,x-device-timestamp,x-device-nonce,x-device-signature",
    "access-control-max-age": "600",
    vary: "Origin",
  };
}
