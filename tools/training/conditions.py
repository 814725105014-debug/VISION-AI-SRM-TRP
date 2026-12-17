"""Night, headlight-glare and weather versions of plate crops, for training and testing the reader.

Used by train_ocr.py as augmentation (VAI_CONDITION_AUG) and to build synthetic test sets. They
imitate what gate cameras see: IR night mode (grey, dark, noisy), headlight bloom over part of the
plate, a retro-reflective plate over-bright under IR, rain, fog, low sun, shadows and motion blur.
They are approximations: check results on real night and rain footage from the gate.

Rain, fog, sun glare, shadow and motion blur come from albumentations (MIT; training only, not part
of the gate program).
"""
import albumentations as A
import cv2
import numpy as np

def _gray(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

def night_ir(im, rng):
    """CCTV IR night mode: grayscale, dark, noisy, soft."""
    g = _gray(im).astype(np.float32) / 255
    g = (g ** rng.uniform(1.4, 2.2)) * rng.uniform(0.35, 0.6)
    g += rng.normal(0, rng.uniform(0.02, 0.05), g.shape)
    g = cv2.GaussianBlur(np.clip(g, 0, 1), (0, 0), rng.uniform(0.6, 1.2))
    return (g * 255).astype(np.uint8)

def headlight(im, rng):
    """Headlight glare: a bright bloom over part of the plate plus raised exposure, clipped."""
    base = _gray(im) if rng.random() < 0.6 else im
    f = base.astype(np.float32) / 255 * rng.uniform(0.5, 0.9)
    h, w = f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(rng.integers(1, 3)):
        cx = rng.uniform(-0.2, 1.2) * w; cy = rng.uniform(0.2, 1.3) * h
        sx = rng.uniform(0.25, 0.6) * w; sy = rng.uniform(0.4, 1.0) * h
        blob = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        f += rng.uniform(0.35, 0.8) * blob[..., None]
    f += rng.normal(0, 0.02, f.shape)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)

def ir_bloom(im, rng):
    """Retro-reflective plate under IR: whole plate over-bright, characters thin and washed out."""
    g = _gray(im).astype(np.float32) / 255
    g = np.clip(g * rng.uniform(1.25, 1.6) + rng.uniform(0.0, 0.1), 0, 1)
    g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.6, 1.2))
    return (g * 255).astype(np.uint8)

_ALB = {
    "rain": A.RandomRain(slant_range=(-15, 15), drop_length=4, drop_width=1, blur_value=2, brightness_coefficient=0.85, rain_type="drizzle", p=1),
    "fog": A.RandomFog(fog_coef_range=(0.4, 0.7), alpha_coef=0.15, p=1),
    "sun_glare": A.RandomSunFlare(flare_roi=(0, 0, 1, 1), src_radius=60, num_flare_circles_range=(3, 6), p=1),
    "shadow": A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2), shadow_dimension=4, p=1),
    "motion_blur": A.MotionBlur(blur_limit=(7, 11), p=1),
}

def alb(name):
    t = _ALB[name]
    def f(im, rng):
        t.set_random_seed(int(rng.integers(1 << 30)))
        return t(image=im)["image"]
    return f

CONDITIONS = {"night_ir": night_ir, "headlight": headlight, "ir_bloom": ir_bloom,
              **{k: alb(k) for k in _ALB}}
