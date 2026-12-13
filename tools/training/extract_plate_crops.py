"""Plate crops from a video, grouped into simple IoU tracks, for hand labelling."""
import os, sys, json, cv2
from pathlib import Path
from vision_ai.config import Settings
from vision_ai.detectors import load_models
from vision_ai.imaging import crop
s=Settings(); s.detection.plate_conf=0.3
b=load_models(s.detection,s.ocr,os.environ.get("VAI_MODELS", "models"))
video,out,step=sys.argv[1],Path(sys.argv[2]),int(sys.argv[3])
(out/"crops").mkdir(parents=True,exist_ok=True)
cap=cv2.VideoCapture(video); fps=cap.get(5)
def iou(a,c):
    x1,y1=max(a[0],c[0]),max(a[1],c[1]); x2,y2=min(a[2],c[2]),min(a[3],c[3])
    i=max(0,x2-x1)*max(0,y2-y1); u=(a[2]-a[0])*(a[3]-a[1])+(c[2]-c[0])*(c[3]-c[1])-i
    return i/u if u else 0
tracks=[]; meta=[]; i=0
while True:
    ok,f=cap.read()
    if not ok: break
    if i%step==0:
        for p in b.plate.predict(f):
            w=p.box[2]-p.box[0]
            if w<40: continue
            best=None
            for t in tracks:
                if i-t["last"]<=step*4:
                    # predicted: grow box allowed
                    if iou(t["box"],p.box)>0.1 or (abs((t["box"][0]+t["box"][2])/2-(p.box[0]+p.box[2])/2)<w and abs(t["box"][3]-p.box[3])<2*(p.box[3]-p.box[1])):
                        if best is None or iou(t["box"],p.box)>iou(best["box"],p.box): best=t
            if best is None:
                best={"id":len(tracks),"box":p.box,"last":i}; tracks.append(best)
            best["box"]=p.box; best["last"]=i
            name=f"t{best['id']:04d}_f{i:05d}.png"
            c=crop(f,p.box,0.04,0.08); cv2.imwrite(str(out/"crops"/name),c)
            meta.append({"file":name,"track":best["id"],"frame":i,"t":round(i/fps,2),"box":list(p.box),"w":w,"conf":round(p.confidence,3)})
    i+=1
json.dump(meta,open(out/"crops.json","w"))
print(len(meta),len(tracks))
