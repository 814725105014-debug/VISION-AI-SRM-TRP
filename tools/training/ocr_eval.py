"""Crop-level OCR accuracy on hand-labelled plate crops (test half: tracks after SPLIT_S)."""
import json, sys, cv2
from collections import defaultdict
from pathlib import Path
from fast_plate_ocr import LicensePlateRecognizer
from vision_ai.plates import correct_indian
SPLIT_S=70.0
d=Path(sys.argv[1]); onnx=sys.argv[2]; cfg=sys.argv[3]; split=sys.argv[4] if len(sys.argv)>4 else "test"
meta=json.load(open(d/"crops.json")); lab=json.load(open(d/"labels.json"))
tt=defaultdict(list)
for m in meta: tt[str(m["track"])].append(m["t"])
r=LicensePlateRecognizer(onnx_model_path=onnx, plate_config_path=cfg)
rgb=r.config.image_color_mode=="rgb"
def ok_crop(m): return m["w"]>=60 and m["box"][3]<716 and m["box"][0]>2 and m["box"][2]<1277
items=[m for m in meta if str(m["track"]) in lab and ok_crop(m) and ((min(tt[str(m["track"])])>=SPLIT_S)==(split=="test"))]
imgs=[]
for m in items:
    im=cv2.imread(str(d/"crops"/m["file"])); imgs.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB) if rgb else cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
preds=r.run(imgs)
hit=defaultdict(lambda:[0,0]); errs=[]
for m,p in zip(items,preds):
    txt=correct_indian((p.plate if hasattr(p,"plate") else p).replace("_",""))
    b="60-89" if m["w"]<90 else "90-129" if m["w"]<130 else "130+"
    good=txt==lab[str(m["track"])]
    hit[b][0]+=good; hit[b][1]+=1; hit["all"][0]+=good; hit["all"][1]+=1
    if not good: errs.append((lab[str(m["track"])],txt,m["w"]))
for k,(a,n) in sorted(hit.items()): print(f"{k:7} {a}/{n} = {a/n:.1%}")
if "-v" in sys.argv:
    from collections import Counter; print(Counter((e[0],e[1]) for e in errs).most_common(25))
