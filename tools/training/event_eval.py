"""Replay part of a video through the real pipeline and score events against hand labels."""
import os, argparse, json, shutil, tempfile, time
from pathlib import Path
import cv2
from vision_ai.config import CameraConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import PlateReader, load_models
from vision_ai.engine import CameraPipeline
from vision_ai.evidence import EvidenceStore
from vision_ai.voting import similar

ap=argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--labels", required=True)
ap.add_argument("--start", type=float, default=70.0); ap.add_argument("--end", type=float, default=1e9)
ap.add_argument("--fps", type=float, default=7.5, help="processing rate")
ap.add_argument("--ocr", default="cct-s-v2-global"); ap.add_argument("--ocr-onnx"); ap.add_argument("--ocr-cfg")
ap.add_argument("--out"); ap.add_argument("--set", action="append", default=[])
a=ap.parse_args()
s=Settings()
s.ocr.ocr_model=a.ocr
for kv in a.set:
    k,v=kv.split("="); sec,key=k.split(".")
    cur=getattr(getattr(s,sec),key); setattr(getattr(s,sec),key,type(cur)(v) if not isinstance(cur,bool) else v=="1")
b=load_models(s.detection,s.ocr,os.environ.get("VAI_MODELS", "models"))
if a.ocr_onnx: b.reader=PlateReader(a.ocr_onnx,a.ocr_cfg,name="custom")
out=Path(a.out or tempfile.mkdtemp()); shutil.rmtree(out,ignore_errors=True); out.mkdir(parents=True)
db=Database(out/"r.db"); ev=EvidenceStore(out/"evidence")
cam=CameraConfig(id="t",name="t",source="demo",mode="in")
pipe=CameraPipeline(cam,b,db,ev,lambda:s,live=False)
cap=cv2.VideoCapture(a.video); vfps=cap.get(5); cap.set(1,int(a.start*vfps))
i=int(a.start*vfps); step=vfps/a.fps; nxt=float(i); events=[]; t0=time.time()
while True:
    ok,f=cap.read()
    if not ok or i/vfps>a.end: break
    if i>=nxt:
        events+=pipe.process_frame(f,i/vfps); nxt+=step
    i+=1
events+=pipe.flush()
wall=time.time()-t0
labels=set(json.load(open(a.labels)).values()) if a.labels.endswith(".json") else set(open(a.labels).read().split())
cands=[e["plate_candidate"] for e in events]
found=[l for l in labels if l in cands]
near=[l for l in labels if any(similar(l,c,1) for c in cands)]
acc=[e for e in events if e["status"]=="accepted"]
acc_ok=[e for e in acc if e["plate"] in labels]
acc_other=[e["plate"] for e in acc if e["plate"] not in labels]
dups={l:sum(1 for c in cands if similar(l,c,1)) for l in labels}
print(json.dumps({"events":len(events),"labelled_plates":len(labels),"read_exactly":len(found),"read_within_1":len(near),
 "accepted":len(acc),"accepted_correct":len(acc_ok),"accepted_not_in_labels":acc_other,
 "logged_twice":{k:v for k,v in dups.items() if v>1},"missed":sorted(labels-set(found)),
 "no_plate_events":sum(1 for c in cands if not c),"wall_s":round(wall,1),
 "counters":pipe.stats.__dict__},indent=1))
