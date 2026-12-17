"""Fine-tune a fast-plate-ocr CCT model on synthetic Indian plates plus hand-labelled real crops.

Real crops: only tracks that start before SPLIT_S (the test half is never seen). Six of those
tracks are held out as validation for choosing the checkpoint.
"""

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import cv2  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

import fast_plate_ocr.train.model.layers  # noqa: E402,F401
from fast_plate_ocr.train.model.loss import cce_loss  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import synth_plates as synth  # noqa: E402

# Share of training images given a night / glare / weather condition (conditions.py); 0 = off.
CONDITION_AUG = float(os.environ.get("VAI_CONDITION_AUG", "0"))
if CONDITION_AUG:
    from conditions import CONDITIONS  # noqa: E402

    COND_FNS = list(CONDITIONS.values())

HERE = Path(__file__).parent
# Folder made by extract_plate_crops.py, with labels.json ({track: plate}) written by hand.
DS = Path(os.environ.get("VAI_PLATE_DATASET", "data/training/plates"))
SPLIT_S = 70.0
# Tracks (from the training half) held out to choose the checkpoint.
VAL_TRACKS = set(os.environ.get("VAI_VAL_TRACKS", "44,46,48,52,53,54").split(","))
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
SLOTS, H, W = 10, 64, 128

# usage: train_ocr.py BASE.keras OUT_DIR STEPS [LR] [REAL_SHARE]
base, out_dir, steps = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 3e-4
real_share = float(sys.argv[5]) if len(sys.argv) > 5 else 0.35
out_dir.mkdir(parents=True, exist_ok=True)


def encode(text: str) -> np.ndarray:
    y = np.zeros((SLOTS, len(ALPHABET)), np.float32)
    text = text[:SLOTS].ljust(SLOTS, "_")
    for i, ch in enumerate(text):
        y[i, ALPHABET.index(ch)] = 1
    return y


def prep(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


meta = json.load(open(DS / "crops.json"))
labels = json.load(open(DS / "labels.json"))
first = defaultdict(lambda: 1e9)
for m in meta:
    first[str(m["track"])] = min(first[str(m["track"])], m["t"])


def usable(m):
    return m["w"] >= 40 and m["box"][3] < 716 and m["box"][0] > 2 and m["box"][2] < 1277


train_real, val_real = [], []
for m in meta:
    t = str(m["track"])
    if t not in labels or first[t] >= SPLIT_S or not usable(m):
        continue
    img = cv2.imread(str(DS / "crops" / m["file"]))
    (val_real if t in VAL_TRACKS else train_real).append((img, labels[t]))
print(f"real crops: train {len(train_real)}, val {len(val_real)}", flush=True)


def light_aug(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    dx, dy = int(rng.uniform(-0.03, 0.03) * w), int(rng.uniform(-0.06, 0.06) * h)
    M = np.float32([[1, rng.uniform(-0.05, 0.05), dx], [rng.uniform(-0.03, 0.03), 1, dy]])
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.25) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        f = rng.uniform(0.5, 0.9)
        img = cv2.resize(cv2.resize(img, (max(8, int(w * f)), max(4, int(h * f)))), (w, h))
    return img


class Data(keras.utils.PyDataset):
    def __init__(self, n, bs, seed, **kw):
        super().__init__(**kw)
        self.n, self.bs, self.seed = n, bs, seed

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = random.Random(self.seed * 1_000_003 + idx)
        np.random.seed((self.seed * 7919 + idx) % 2**32)
        xs, ys = [], []
        for _ in range(self.bs):
            if rng.random() < real_share:
                img, text = rng.choice(train_real)
                img = light_aug(img, rng)
            else:
                img, text = synth.sample(rng)
            if CONDITION_AUG and rng.random() < CONDITION_AUG:
                img = rng.choice(COND_FNS)(img, np.random.default_rng(rng.randrange(1 << 30)))
            xs.append(prep(img))
            ys.append(encode(text))
        return np.stack(xs).astype(np.float32), np.stack(ys)


src = keras.models.load_model(base, compile=False)
plate_out = src.outputs[0]
model = keras.Model(src.inputs[0], {"plate": plate_out}, name="CCT_OCR_IN")

val_x = np.stack([prep(i) for i, _ in val_real]).astype(np.float32)
val_y = [t for _, t in val_real]


def val_acc(m) -> float:
    p = m.predict(val_x, verbose=0, batch_size=128)["plate"].argmax(-1)
    got = ["".join(ALPHABET[i] for i in row).replace("_", "") for row in p]
    return float(np.mean([g == t for g, t in zip(got, val_y)]))


print("val acc before:", round(val_acc(model), 4), flush=True)

bs = 64
epoch_steps = 250
epochs = max(1, steps // epoch_steps)
sched = keras.optimizers.schedules.CosineDecay(0.0, epochs * epoch_steps, alpha=0.05,
                                               warmup_target=lr, warmup_steps=200)
model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=0.01, clipnorm=1.0),
              loss={"plate": cce_loss(len(ALPHABET), 0.05)}, jit_compile=False)


class Keep(keras.callbacks.Callback):
    best = -1.0

    def on_epoch_end(self, epoch, logs=None):
        a = val_acc(self.model)
        print(f"epoch {epoch + 1}/{epochs} loss {logs['loss']:.4f} val_acc {a:.4f}", flush=True)
        if a >= self.best:
            self.best = a
            self.model.save(out_dir / "best.keras")


model.fit(Data(epoch_steps, bs, 1, workers=4, use_multiprocessing=True), epochs=epochs,
          callbacks=[Keep()], verbose=0)
model.save(out_dir / "last.keras")
print("done; best val", Keep.best, flush=True)
