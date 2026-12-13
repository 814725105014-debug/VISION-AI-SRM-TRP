"""Vehicle-type classifier: MobileNetV3-Small (ImageNet) backbone + a small trained head.
Hand labels from the video; tracks before SPLIT_S train, after it test."""
import json, os, random, sys
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import cv2, keras, numpy as np

# Folder made by extract_vehicle_crops.py, with vlabels.json ({index: c|m|a|b|t|x}) by hand.
D = Path(os.environ.get("VAI_VEHICLE_DATASET", "data/training/vehicles"))
SPLIT_S = 70.0
CLASSES = ["car", "motorcycle", "auto", "bus", "truck", "none"]
MAP = {"c": "car", "m": "motorcycle", "a": "auto", "b": "bus", "t": "truck", "x": "none"}
S = 160
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
meta = json.load(open(D / "vcrops.json")); lab = json.load(open(D / "vlabels.json"))
items = [(m, CLASSES.index(MAP[lab[str(i)]])) for i, m in enumerate(meta) if str(i) in lab]
tr = [(m, y) for m, y in items if m["t"] < SPLIT_S]
te = [(m, y) for m, y in items if m["t"] >= SPLIT_S]
print("train", np.bincount([y for _, y in tr], minlength=6), "test", np.bincount([y for _, y in te], minlength=6))

def load(m):
    return cv2.cvtColor(cv2.imread(str(D / "crops" / m["file"])), cv2.COLOR_BGR2RGB)

def prep(img):  # letterbox to a square, as the pipeline will
    h, w = img.shape[:2]; s = S / max(h, w)
    r = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
    c = np.full((S, S, 3), 114, np.uint8); y0, x0 = (S - r.shape[0]) // 2, (S - r.shape[1]) // 2
    c[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return c

def aug(img, rng):
    h, w = img.shape[:2]
    x1, y1 = int(rng.uniform(0, .12) * w), int(rng.uniform(0, .12) * h)
    x2, y2 = w - int(rng.uniform(0, .12) * w), h - int(rng.uniform(0, .12) * h)
    img = img[y1:y2, x1:x2]
    if rng.random() < .5: img = img[:, ::-1]
    img = np.clip(img.astype(np.float32) * rng.uniform(.7, 1.3) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    if rng.random() < .3:
        f = rng.uniform(.3, .7); img = cv2.resize(cv2.resize(img, None, fx=f, fy=f), (img.shape[1], img.shape[0]))
    return img

base = keras.applications.MobileNetV3Small(input_shape=(S, S, 3), include_top=False, pooling="avg",
                                           weights="imagenet", include_preprocessing=True)
base.trainable = False
COCO = {"car": 0, "motorcycle": 1, "bus": 3, "truck": 4, "bicycle": 1}

def feats(pairs, rng, reps_fn):
    X, Y = [], []
    for m, y in pairs:
        img = load(m)
        for _ in range(reps_fn(y)):
            X.append(prep(aug(img, rng))); Y.append(y)
    return base.predict(np.stack(X).astype(np.float32), batch_size=64, verbose=0), np.array(Y)

def train_head(F, Y):
    head = keras.Sequential([keras.Input((F.shape[1],)), keras.layers.Dropout(0.3),
                             keras.layers.Dense(len(CLASSES), activation="softmax")])
    head.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy")
    w = {c: 1.0 for c in range(6)}
    head.fit(F, Y, epochs=60, batch_size=64, verbose=0)
    return head

def combine(p, coco_label, thr=0.5):
    if p[2] >= thr: return 2
    if p[5] >= 0.8: return 5
    return COCO[coco_label]

rng = random.Random(0)
reps = lambda y: 3 if y == 0 else 20
allp = sorted(items, key=lambda t: t[0]["t"])
fold = lambda m: min(3, int(m["t"] // 30))
res = []
for k in range(4):
    trn = [p for p in allp if fold(p[0]) != k]; tst = [p for p in allp if fold(p[0]) == k]
    F, Y = feats(trn, rng, reps); head = train_head(F, Y)
    Ft = base.predict(np.stack([prep(load(m)) for m, _ in tst]).astype(np.float32), verbose=0)
    P = head.predict(Ft, verbose=0)
    for (m, y), p in zip(tst, P): res.append((y, combine(p, m["coco"]), COCO[m["coco"]], p[2]))
res = np.array(res, dtype=float)
y, comb, coco = res[:, 0], res[:, 1], res[:, 2]
print("n", len(y), "coco acc", (coco == y).mean().round(3), "combined acc", (comb == y).mean().round(3))
for c in range(6):
    sel = y == c
    if sel.any(): print(CLASSES[c], int(sel.sum()), "coco", int((coco[sel] == c).sum()), "combined", int((comb[sel] == c).sum()))
print("false autos (non-auto called auto):", int(((comb == 2) & (y != 2)).sum()))
F, Y = feats(allp, rng, reps); head = train_head(F, Y)
inp = keras.Input((S, S, 3), dtype="float32")
model = keras.Model(inp, head(base(inp)))
model.export(str(out / "vtype.onnx"), format="onnx", input_signature=[keras.InputSpec(shape=(None, S, S, 3), dtype="float32", name="input")])
json.dump({"classes": CLASSES, "size": S}, open(out / "vtype.json", "w"))
