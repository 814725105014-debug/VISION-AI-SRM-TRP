// Validation rules for VISION AI evidence uploads. Pure functions, no I/O.

export const EVENT_KINDS = ["full-frame", "vehicle-crop", "plate-crop", "event-video"];
export const IMAGE_KINDS = new Set(["full-frame", "vehicle-crop", "plate-crop"]);

const SLUG = /^[a-z0-9][a-z0-9_-]{0,31}$/;
const ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
const SHA256_HEX = /^[0-9a-f]{64}$/;
const SHA256_B64 = /^[A-Za-z0-9+/]{43}=$/;

export const CONTENT_TYPES = {
  "full-frame": new Set(["image/jpeg", "image/png", "image/webp"]),
  "vehicle-crop": new Set(["image/jpeg", "image/png", "image/webp"]),
  "plate-crop": new Set(["image/jpeg", "image/png", "image/webp"]),
  "event-video": new Set(["video/mp4", "video/webm", "video/quicktime"]),
};

const EXT_BY_TYPE = {
  "image/jpeg": ".jpg",
  "image/png": ".png",
  "image/webp": ".webp",
  "video/mp4": ".mp4",
  "video/webm": ".webm",
  "video/quicktime": ".mov",
};

export class ValidationError extends Error {
  constructor(message, status = 422) {
    super(message);
    this.status = status;
  }
}

export function isSlug(v) {
  return typeof v === "string" && SLUG.test(v);
}

export function isEventId(v) {
  return typeof v === "string" && ID.test(v);
}

export function isSha256Hex(v) {
  return typeof v === "string" && SHA256_HEX.test(v);
}

export function isSha256Base64(v) {
  return typeof v === "string" && SHA256_B64.test(v);
}

/** Sanitise a client file name to a safe basename (no paths, no odd characters). */
export function safeFileName(name, contentType) {
  const fallback = "file" + (EXT_BY_TYPE[contentType] || ".bin");
  if (typeof name !== "string" || !name.trim()) return fallback;
  const base = name.replace(/\\/g, "/").split("/").pop() || "";
  const cleaned = base.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[.-]+/, "").slice(0, 80);
  return cleaned || fallback;
}

export function validateKind(kind) {
  if (!EVENT_KINDS.includes(kind)) {
    throw new ValidationError(`kind must be one of ${EVENT_KINDS.join(", ")}`);
  }
}

export function validateContentType(kind, contentType) {
  validateKind(kind);
  const allowed = CONTENT_TYPES[kind];
  if (!allowed || !allowed.has(contentType)) {
    throw new ValidationError(
      `content_type for ${kind} must be one of ${[...allowed].join(", ")}`,
    );
  }
}

export function validateSize(kind, bytes, limits) {
  if (!Number.isInteger(bytes) || bytes <= 0) {
    throw new ValidationError("bytes must be a positive integer");
  }
  const max = IMAGE_KINDS.has(kind)
    ? limits.maxImageBytes
    : kind === "event-video"
      ? limits.maxEventVideoBytes
      : limits.maxContinuousBytes;
  if (bytes > max) {
    throw new ValidationError(`file is too large for ${kind} (limit ${max} bytes)`);
  }
}

export function validateEventId(eventId) {
  if (!isEventId(eventId)) {
    throw new ValidationError("event_id has an invalid format");
  }
}

export function validateCameraId(cameraId) {
  if (!ID.test(cameraId || "")) {
    throw new ValidationError("camera_id has an invalid format");
  }
}

export function validateDate(date) {
  if (typeof date !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(date)) {
    throw new ValidationError("recording_date must be YYYY-MM-DD");
  }
  const d = new Date(date + "T00:00:00Z");
  if (Number.isNaN(d.getTime()) || d.toISOString().slice(0, 10) !== date) {
    throw new ValidationError("recording_date is not a real date");
  }
}

export function validateSha256Hex(value, field = "sha256") {
  if (!isSha256Hex(value)) {
    throw new ValidationError(`${field} must be 64 lowercase hex characters`);
  }
}

// ---- storage keys (the exact Phase 2 layout) ------------------------------------------------

export function eventMediaKey(campusId, gateId, eventId, kind, fileName) {
  return `campus/${campusId}/gates/${gateId}/events/${eventId}/${kind}/${fileName}`;
}

export function continuousKey(campusId, gateId, cameraId, date, fileName) {
  return `campus/${campusId}/gates/${gateId}/continuous-recordings/${cameraId}/${date}/${fileName}`;
}

/** Every key the Worker hands out must match the allowed layout (belt and braces). */
export function keyIsAllowed(key, bucket) {
  if (typeof key !== "string" || !key || key.length > 1024) return false;
  if (key.startsWith("/") || key.includes("..") || key.includes("\\")) return false;
  const prefix = `campus/`;
  if (!key.startsWith(prefix)) return false;
  const eventRe =
    /^campus\/[a-z0-9][a-z0-9_-]{0,31}\/gates\/[a-z0-9][a-z0-9_-]{0,31}\/events\/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\/(full-frame|vehicle-crop|plate-crop|event-video)\/[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/;
  const contRe =
    /^campus\/[a-z0-9][a-z0-9_-]{0,31}\/gates\/[a-z0-9][a-z0-9_-]{0,31}\/continuous-recordings\/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\/\d{4}-\d{2}-\d{2}\/[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/;
  void bucket;
  return eventRe.test(key) || contRe.test(key);
}

export function limitsFromEnv(env) {
  const n = (v, d) => {
    const x = Number(v);
    return Number.isFinite(x) && x > 0 ? Math.trunc(x) : d;
  };
  return {
    maxImageBytes: n(env.MAX_IMAGE_BYTES, 10 * 1024 * 1024),
    maxEventVideoBytes: n(env.MAX_EVENT_VIDEO_BYTES, 256 * 1024 * 1024),
    maxContinuousBytes: n(env.MAX_CONTINUOUS_BYTES, 512 * 1024 * 1024),
    partSize: Math.max(5 * 1024 * 1024, n(env.MULTIPART_PART_SIZE, 8 * 1024 * 1024)),
    maxParts: n(env.MAX_PARTS, 10000),
    uploadTtl: n(env.UPLOAD_URL_TTL, 900),
    downloadTtl: n(env.DOWNLOAD_URL_TTL, 300),
    clockSkew: n(env.DEVICE_CLOCK_SKEW_S, 300),
  };
}
