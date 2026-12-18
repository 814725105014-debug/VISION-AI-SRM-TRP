"""Application settings: validated with pydantic, persisted as JSON in the SQLite `settings` table.

Every value has a safe default, so a fresh install works. Settings changed in the dashboard are
validated here before they are stored or applied.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Provider = Literal["auto", "cpu", "cuda", "directml", "openvino"]
PhotoKind = Literal["plate", "vehicle", "frame"]
# Plate and vehicle crops by default; the full scene (people, other cars) only when asked for.
DEFAULT_UPLOAD: tuple[PhotoKind, ...] = ("plate", "vehicle")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class DetectionSettings(_Section):
    vehicle_model: Literal["yolox-nano", "yolox-tiny"] = "yolox-nano"
    # Threshold for car, bus and truck. Two-wheelers are small, thin and often half hidden by
    # the rider, so they keep their own, lower thresholds (see below).
    vehicle_conf: float = Field(0.35, ge=0.05, le=0.95)
    # Motorcycles/scooters and bicycles are detected at a lower score than cars at the same
    # distance: a distant bike scores 0.2-0.35 where a car scores 0.6. 0.22 sits above YOLOX's
    # usual noise floor (~0.15) and below the car threshold; every extra box it admits still has
    # to pass the plate read and the vehicle-type model. Tune it with `evaluate classes` on real
    # gate footage (docs/reports/VISION_AI_v0.13_Two_Wheelers_First_Vehicle_Plate_Safety.md).
    vehicle_conf_motorcycle: float = Field(0.22, ge=0.05, le=0.95)
    vehicle_conf_bicycle: float = Field(0.25, ge=0.05, le=0.95)
    vehicle_iou: float = Field(0.45, ge=0.1, le=0.9)
    # COCO labels the vehicle detector may report. "bicycle" is off by default (no plates).
    vehicle_classes: list[str] = Field(
        default_factory=lambda: ["car", "motorcycle", "bus", "truck"]
    )
    plate_model: Literal["yolo-v9-t-384-plate"] = "yolo-v9-t-384-plate"
    # Second look at each vehicle's photo: auto-rickshaws (not a COCO class) and things that are
    # not vehicles (poles, planters). "none" keeps only the COCO labels.
    vehicle_type_model: Literal["vehicle-type-in", "none"] = "vehicle-type-in"
    plate_conf: float = Field(0.40, ge=0.05, le=0.95)
    provider: Provider = "auto"
    motion_gate: bool = True  # skip inference when nothing moves and no vehicle is tracked
    motion_threshold: float = Field(0.004, ge=0.0, le=0.2)  # share of changed pixels
    # A slow vehicle far from the camera changes too few pixels for the motion gate, so the gate
    # used to stay closed until the vehicle was at the barrier (and was then missed). While the
    # gate is empty, detect at least this often, moving or not (0 = never; motion gate only).
    idle_probe_s: float = Field(1.0, ge=0.0, le=30.0)
    # Plates outside every vehicle box still start a track (the vehicle detector can miss bikes).
    plate_only_tracks: bool = True
    # The vehicle detector sees 416x416 pixels: a bike 20 m away is about 15x25 pixels there. In
    # "when_empty" mode a second pass runs over 2x2 zoomed tiles (about 4x the pixels per
    # vehicle) only when the normal pass found nothing (a bike entering an empty gate); "always"
    # runs it every frame (more CPU), "off" never.
    vehicle_tiling: Literal["off", "when_empty", "always"] = "when_empty"
    tile_grid: int = Field(2, ge=1, le=3)
    tile_overlap: float = Field(0.12, ge=0.0, le=0.4)
    # Tiling only pays off on a picture with pixels to spare (it does nothing on a 640 px test
    # frame). 0 disables the check.
    tile_min_frame_width: int = Field(960, ge=0, le=8000)
    # The tiled pass costs `tile_grid^2` extra inferences. A fast vehicle entering an empty gate
    # makes every frame "empty" for the full pass, so without a cap the slowest frames would come
    # exactly when the vehicle is crossing. Run the tiled pass at most this often (0 = every
    # frame that qualifies).
    tile_min_interval_s: float = Field(0.25, ge=0.0, le=10.0)
    # Region of interest for the gate, as fractions of the picture: [x1, y1, x2, y2].
    # Empty = the whole picture (the default for a camera that only sees the lane). When set, the
    # motion gate looks only inside it (a swaying tree outside the zone no longer wakes the
    # detectors) and the vehicle detector runs on the crop, which puts more pixels on the
    # vehicles that matter. Plates are detected in the same region.
    vehicle_roi: list[float] = Field(default_factory=list)
    # When no plate is found in the whole frame, look again inside a zoomed crop of the vehicle,
    # where its plate is several times bigger for the plate detector. Applied to two-wheelers and
    # autos, and to any vehicle that is small on screen (a distant car), never to a close-up car.
    plate_zoom: bool = True
    # Run every model once on a blank picture after loading, so the first real vehicle does not
    # wait for the one-off graph set-up inside onnxruntime.
    warm_up: bool = True

    @field_validator("vehicle_roi")
    @classmethod
    def _check_roi(cls, value: list[float]) -> list[float]:
        """Accept [] (whole picture) or four fractions [x1, y1, x2, y2] inside the picture."""
        if not value:
            return []
        if len(value) != 4:
            raise ValueError("vehicle_roi needs 4 values: x1, y1, x2, y2")
        x1, y1, x2, y2 = (float(v) for v in value)
        if not all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)):
            raise ValueError("vehicle_roi values are fractions of the picture (0-1)")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("vehicle_roi needs x2 > x1 and y2 > y1")
        return [x1, y1, x2, y2]

    @property
    def min_vehicle_conf(self) -> float:
        """The lowest score any enabled vehicle class may start a track at."""
        values = [self.vehicle_conf]
        if "motorcycle" in self.vehicle_classes:
            values.append(self.vehicle_conf_motorcycle)
        if "bicycle" in self.vehicle_classes:
            values.append(self.vehicle_conf_bicycle)
        return min(values)

    def class_conf(self) -> dict[str, float]:
        """Per-class score thresholds for the vehicle detector."""
        return {
            "bicycle": self.vehicle_conf_bicycle,
            "motorcycle": self.vehicle_conf_motorcycle,
            "car": self.vehicle_conf,
            "bus": self.vehicle_conf,
            "truck": self.vehicle_conf,
        }


class OcrSettings(_Section):
    # cct-xs-in: cct-xs fine-tuned on Indian plates (synthetic, mostly Tamil Nadu, plus
    # hand-labelled real ones). On real traffic it read far more plates exactly than both
    # global models; see docs/reports/VISION_AI_v0.8_Model_Update.md.
    ocr_model: Literal["cct-xs-in", "cct-xs-v2-global", "cct-s-v2-global"] = "cct-xs-in"
    # Plates narrower than this are mostly misread, often with high confidence: skip them.
    # (Two-row-shaped plate boxes use 0.6x this width: same character size.) Since 0.13 a crop
    # this small is first enlarged (see upscale_small_plates), which is why 50 px is enough.
    min_plate_width_px: int = Field(50, ge=8, le=1000)
    # variance of Laplacian; 0 disables. 8 since 0.14: a vehicle crossing at speed adds motion
    # blur, and 10 threw away the only sharp-enough frames of a fast bike. A read below this is
    # skipped (never voted), and the passage then needs its reads from the remaining frames.
    min_sharpness: float = Field(8.0, ge=0.0, le=5000.0)
    low_light_enhance: bool = True
    # Gentle CLAHE on plate crops with headlight or sun glare, before reading.
    contrast_boost: bool = True
    low_light_brightness: float = Field(70.0, ge=0.0, le=255.0)
    two_row_split: bool = True  # also read squarish plates as two stacked rows
    two_row_max_aspect: float = Field(2.2, ge=1.0, le=4.0)
    # When no valid number is read, also read the box extended downwards as two rows (the plate
    # detector often boxes only the top row of a motorcycle plate).
    two_row_extend: bool = True
    # Enlarge plate crops shorter than `upscale_to_px` before reading (4x at most). Bike and auto
    # plates reach the reader at 15-25 px high; enlarging with a cubic filter and a mild unsharp
    # mask gave the reader more exact characters. These reads are marked as a variant, so they
    # can support a number but never auto-accept one on their own.
    upscale_small_plates: bool = True
    upscale_to_px: int = Field(64, ge=16, le=400)
    # Straighten a plate crop that is visibly tilted (3-18 degrees) before reading it. Like the
    # upscale, a read from a straightened crop can never auto-accept on its own.
    deskew_plates: bool = True
    deskew_max_deg: float = Field(18.0, ge=2.0, le=45.0)
    # Live cameras: when no plate is found on a vehicle, also search its picture turned by
    # +-15 and +-30 degrees (tilted plates; vision_ai/tilt.py). Off by default: on test footage
    # it nearly doubled the recognition time and changed no result; turn it on for a camera that
    # sees tilted plates. The photo test always does this second look.
    tilt_search_live: bool = False
    # The same second look, but only for two-wheelers and autos (tilted rear plates, fork-mounted
    # plates, plate partly behind the rider), where the default off setting lost the most plates.
    tilt_search_two_wheelers: bool = True
    indian_repair: bool = True
    max_reads_per_track: int = Field(16, ge=1, le=100)  # OCR budget per vehicle
    settle_reads: int = Field(4, ge=1, le=50)  # stop reading once this many reads agree

    # ---- hard conditions (0.15) ---------------------------------------------------------
    # Which recogniser reads the crops. "fast" is the bundled fast-plate-ocr (offline, always
    # installed); "paddle" is PP-OCR; "paddle_then_fast" runs both and keeps the better reading
    # (cross-check). Without the optional `paddle` extra the gate logs one line and uses fast.
    engine: Literal["fast", "paddle", "paddle_then_fast"] = "fast"
    # Motion deblurring of blurred plate crops, never of the whole frame (vision_ai/enhance.py).
    # Applied only below `deblur_min_sharpness`; a deblurred crop supports a number but can never
    # auto-accept one on its own (it is a variant, like the enlarged/straightened ones).
    deblur: bool = True
    deblur_min_sharpness: float = Field(80.0, ge=0.0, le=5000.0)
    deblur_method: Literal["richardson_lucy", "wiener", "unsharp"] = "richardson_lucy"
    deblur_iterations: int = Field(4, ge=1, le=40)
    # Optional deblurring network (NAFNet / DeblurGAN-v2 ONNX). Empty = classical only.
    deblur_onnx_model: str = Field("", max_length=500)
    # Night handling: gamma lift + CLAHE + light denoise + glare clipping of the plate crop.
    night_enhance: bool = True
    night_denoise: bool = True
    night_glare_clip: bool = True
    # Best K crops per track are voted on (ranked by sharpness, size, brightness, detector
    # confidence); 0 votes on every reading the track collected.
    best_crops: int = Field(8, ge=0, le=64)

    def read_options(self) -> dict:
        """The keyword arguments of PlateReader.read that come from these settings."""
        return {
            "indian_repair": self.indian_repair,
            "low_light_enhance": self.low_light_enhance,
            "contrast_boost": self.contrast_boost,
            "low_light_brightness": self.low_light_brightness,
            "two_row_split": self.two_row_split,
            "two_row_max_aspect": self.two_row_max_aspect,
            "upscale_small_plates": self.upscale_small_plates,
            "upscale_to_px": self.upscale_to_px,
            "deskew_plates": self.deskew_plates,
            "deskew_max_deg": self.deskew_max_deg,
            "deblur": self.deblur,
            "deblur_min_sharpness": self.deblur_min_sharpness,
            "deblur_method": self.deblur_method,
            "deblur_iterations": self.deblur_iterations,
            "deblur_onnx_model": self.deblur_onnx_model,
            "night_enhance": self.night_enhance,
            "night_denoise": self.night_denoise,
            "night_glare_clip": self.night_glare_clip,
        }


class RecognitionSettings(_Section):
    accept_conf: float = Field(0.85, ge=0.0, le=1.0)
    min_char_conf: float = Field(0.60, ge=0.0, le=1.0)
    # Share of the reads that must agree. 0.70 since v0.8: on test footage the only wrong
    # auto-accepts had 0.65-0.66 agreement (docs/reports/VISION_AI_v0.8_Model_Update.md).
    # 0.75 since 0.13, together with the checks below.
    min_agreement: float = Field(0.75, ge=0.0, le=1.0)
    min_reads: int = Field(2, ge=1, le=50)
    reject_conf: float = Field(0.35, ge=0.0, le=1.0)
    require_valid_format: bool = True  # auto-accept only plates matching an Indian layout
    max_edit_distance: int = Field(1, ge=0, le=3)  # reads this close are treated as one plate
    # Share of the weighted vote a character needs to count as confident. A 50/50 split between
    # two characters is not a confident character, even if OCR was sure of both readings.
    min_char_agreement: float = Field(0.60, ge=0.0, le=1.0)
    # A plate that only looks Indian after repairing more than this many characters goes to
    # review. Wrong reads of a real plate typically need 2-3 repairs: that is exactly where the
    # 0/O, 1/I, 8/B, 5/S and 2/Z mistakes live.
    max_repairs: int = Field(1, ge=0, le=10)
    # Number of character positions whose vote was too close to call (see min_char_agreement).
    max_weak_positions: int = Field(0, ge=0, le=20)
    # Auto-accept needs at least one reading of the plain crop (not only an enlarged or
    # straightened variant).
    require_plain_read: bool = True
    # Requirement of the registration rules: a track that was never seen moving (a car waiting at
    # the barrier, a bike parked beside the lane) may never be auto-registered. It is kept for the
    # review queue instead. Parked tracks are dropped without a passage (see MotionSettings).
    require_movement: bool = True


class TrackingSettings(_Section):
    # 0.20 since 0.13. This must not be above the vehicle detector's lowest class threshold
    # (0.22 for motorcycles) or those detections can never *start* a track: they could only keep
    # an existing one alive, which is why the first bike (and the first vehicle after start-up)
    # was sometimes not detected at all.
    high_thresh: float = Field(0.20, ge=0.05, le=0.99)
    low_thresh: float = Field(0.10, ge=0.01, le=0.95)
    # A vehicle crossing at speed moves most of its own width between processed frames, so its
    # boxes can overlap by very little. 0.15 (was 0.20) keeps the track; the entry/near matches
    # below make sure that never merges two different vehicles.
    match_iou: float = Field(0.15, ge=0.05, le=0.95)
    # Two frames are enough: a fast bike is visible for 3-5 processed frames in total and
    # requiring 3 hits lost the ones the detector caught late. A false box that appears twice in
    # a row is still filtered by min_track_s, the direction rule and the plate vote.
    min_hits: int = Field(2, ge=1, le=30)
    # The first track of a camera start needs this many hits only. The first vehicle is often
    # seen for a moment before the gate starts processing at full rate; waiting for 3 hits made
    # it "noise".
    min_hits_first: int = Field(1, ge=1, le=30)
    # Tracks younger than this many hits are matched generously (an entering, speeding vehicle is
    # half outside the picture, so its box changes shape fast and IoU alone loses it).
    entry_relax_hits: int = Field(4, ge=1, le=30)
    # Keep a track alive this long without a detection (unchanged: 1.5 s is already ~15 frames at
    # the detection rate, far more than the 2-5 frames a fast vehicle can be missed for; the
    # "same vehicle twice" merge test relies on shorter gaps ending a track).
    max_lost_s: float = Field(1.5, ge=0.1, le=30.0)
    max_track_age_s: float = Field(120.0, ge=5.0, le=3600.0)
    # A passage must be in view at least this long (was 0.4 s). A bike crossing the gate in
    # 0.4-0.5 s produced 3-5 processed frames = 0.3-0.5 s of track; the old value dropped those.
    min_track_s: float = Field(0.2, ge=0.0, le=30.0)


class MotionSettings(_Section):
    # Moving-vehicle only (vision_ai/motion.py). A track's centroid travel over `window_s` is
    # divided by its box diagonal, and the share of changed pixels inside its box is measured on
    # every frame; either one above its threshold means "moving".
    enabled: bool = True
    window_s: float = Field(1.0, ge=0.2, le=10.0)
    min_travel: float = Field(0.25, ge=0.0, le=10.0)  # box diagonals of centroid travel
    min_diff_share: float = Field(0.02, ge=0.0, le=1.0)  # changed pixels inside the box
    # Neither measure above its threshold for this long: parked. A parked track is never
    # registered (0 disables the rule and keeps every track eligible).
    parked_after_s: float = Field(3.0, ge=0.0, le=600.0)


class EventSettings(_Section):
    dedup_window_s: float = Field(30.0, ge=0.0, le=3600.0)
    record_uncrossed: bool = False  # line mode: also log tracks that never crossed (as UNKNOWN)


class ProcessingSettings(_Section):
    """How hard the gate works.

    Frame *intake* is no longer throttled (0.14): the camera thread hands over every frame it
    reads, the cheap motion check runs on all of them, and these two values cap only how often
    the *detectors* run. Throttling intake was what made a fast vehicle cross the gate between
    two processed frames.
    """

    # Recognition rate while vehicles are in view. 10 (was 8): a bike at 30 km/h is over the
    # line in ~0.5 s, so every extra detection is another chance to start and keep its track.
    max_fps: float = Field(10.0, ge=0.5, le=60.0)
    # Rate while the gate is empty. Only binds when idle_probe_s is 0 or very small; normally the
    # idle probe (below) sets the pace. Kept so existing settings keep loading.
    idle_fps: float = Field(5.0, ge=0.5, le=60.0)
    # Frames the worker may take from the camera buffer in one pass. A frame older than this many
    # frames is skipped (and counted as dropped) rather than processed late: a stale frame is
    # worse than none for a moving vehicle, and the tracker's timestamps stay honest.
    max_backlog: int = Field(2, ge=0, le=20)
    # Log frames read / processed / dropped this often (0 = never), e.g.
    # "camera gate: 24.9 fps in, 9.8 fps processed, 61 of 250 frames dropped (24%)".
    drop_log_s: float = Field(30.0, ge=0.0, le=3600.0)


class StorageSettings(_Section):
    retention_days_images: int = Field(30, ge=1, le=3650)
    retention_days_events: int = Field(365, ge=1, le=36500)
    max_storage_gb: float = Field(20.0, ge=0.1, le=10000.0)
    jpeg_quality: int = Field(85, ge=40, le=100)


class SecuritySettings(_Section):
    session_hours: float = Field(12.0, ge=0.25, le=168.0)
    # Hostnames (not IPs) cameras may use, e.g. "nvr.campus.local". Private IPs are always allowed.
    allowed_camera_hosts: list[str] = Field(default_factory=list)

    @field_validator("allowed_camera_hosts")
    @classmethod
    def _hosts(cls, v: list[str]) -> list[str]:
        out = []
        for raw in v:
            h = raw.strip().lower()
            if not h:
                continue
            if not all(c.isalnum() or c in "-." for c in h):
                raise ValueError(f"invalid hostname: {h}")
            out.append(h)
        return out


class TestingSettings(_Section):
    # Testing phase: every vehicle is recorded as a trial result. Trial results show on the
    # dashboard, log and reports with a TEST mark, and an administrator can save them to Excel
    # and clear them. Switch it off when the gate goes live: from then on results are real.
    # (Recorded videos and the demo picture are always trials.)
    active: bool = True
    # Trial results older than this are saved to Excel and then cleared (0 = keep them).
    auto_clear_hours: float = Field(24.0, ge=0.0, le=2160.0)


class CloudSettings(_Section):
    # Optional campus cloud (Firebase or Supabase sign-in, Cloudflare R2 evidence). Off by default:
    # the gate works fully offline. None of these values is a secret (Firebase's web apiKey and
    # Supabase's publishable key are public by design); the device secret is kept in its own
    # owner-only file (`<data>/cloud/device.json`), never in settings.
    firebase_login: bool = False  # sign in with an e-mail added in Firebase Authentication
    firebase_api_key: str = Field("", pattern=r"^(AIza[0-9A-Za-z_-]{35})?$")
    # Role of a Firebase account the first time it signs in. "none": it waits until an
    # administrator allows it (Settings -> Users). Never admin automatically.
    firebase_default_role: Literal["none", "security", "operator"] = "none"
    supabase_login: bool = False  # sign in with a campus e-mail managed in Supabase Auth
    supabase_url: str = Field("", max_length=200)
    publishable_key: str = Field("", max_length=200)  # sb_publishable_... (public by design)
    campus_id: str = Field("srm-trp", pattern=r"^[a-z0-9][a-z0-9_-]{0,31}$")
    upload: bool = False  # send events and their photos to the campus cloud
    api_url: str = Field("", max_length=200)  # the vision-ai-api Worker
    upload_kinds: list[PhotoKind] = Field(default_factory=lambda: list(DEFAULT_UPLOAD))
    include_tests: bool = False  # trial results (testing phase, videos) stay on this PC
    interval_s: float = Field(30.0, ge=5.0, le=3600.0)

    @field_validator("supabase_url", "api_url")
    @classmethod
    def _https(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        if v and not v.startswith("https://"):
            raise ValueError("must start with https://")
        return v

    @model_validator(mode="after")
    def _one_sign_in(self) -> CloudSettings:
        if self.firebase_login and self.supabase_login:
            raise ValueError("choose Firebase or Supabase sign-in, not both")
        return self


class Settings(_Section):
    detection: DetectionSettings = Field(default_factory=DetectionSettings)
    ocr: OcrSettings = Field(default_factory=OcrSettings)
    recognition: RecognitionSettings = Field(default_factory=RecognitionSettings)
    tracking: TrackingSettings = Field(default_factory=TrackingSettings)
    motion: MotionSettings = Field(default_factory=MotionSettings)
    events: EventSettings = Field(default_factory=EventSettings)
    processing: ProcessingSettings = Field(default_factory=ProcessingSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    testing: TestingSettings = Field(default_factory=TestingSettings)
    cloud: CloudSettings = Field(default_factory=CloudSettings)

    def merged(self, patch: dict) -> Settings:
        """Return new validated settings with `patch` (nested dict) applied on top."""
        data = self.model_dump()
        for section, values in patch.items():
            if section not in data or not isinstance(values, dict):
                raise ValueError(f"unknown settings section: {section}")
            data[section].update(values)
        return Settings.model_validate(data)


class LineConfig(_Section):
    """Virtual line in normalised image coordinates (0..1). `in_side` is the side vehicles
    end up on when they ENTER, seen walking from (x1, y1) to (x2, y2)."""

    x1: float = Field(0.05, ge=0.0, le=1.0)
    y1: float = Field(0.6, ge=0.0, le=1.0)
    x2: float = Field(0.95, ge=0.0, le=1.0)
    y2: float = Field(0.6, ge=0.0, le=1.0)
    in_side: Literal["left", "right"] = "left"
    margin: float = Field(0.02, ge=0.0, le=0.3)  # dead band, as a share of the image diagonal


CameraMode = Literal["in", "out", "line"]
# A camera that plays one of these files (or the demo picture) is a test: its events are kept
# apart from real ones and deleted after testing.
TEST_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")


class CameraConfig(_Section):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,31}$")
    name: str = Field(min_length=1, max_length=60)
    gate: str = Field("Main gate", min_length=1, max_length=40)  # cameras are grouped by gate
    source: str = Field(min_length=1, max_length=500)
    mode: CameraMode = "line"
    line: LineConfig = Field(default_factory=LineConfig)
    enabled: bool = True

    @property
    def is_test(self) -> bool:
        """True for a recorded video or the demo picture, never for a real camera."""
        source = str(self.source).strip().lower()
        return source == "demo" or ("://" not in source and source.endswith(TEST_VIDEO_EXTS))
