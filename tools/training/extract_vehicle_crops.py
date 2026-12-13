"""Vehicle crops (YOLOX boxes) every N frames, for hand labelling of vehicle type."""
import os, sys, json, cv2, numpy as np
from pathlib import Path
from vision_ai.config import Settings
from vision_ai.detectors import load_models
from vision_ai.imaging import crop
s=Settings(); s.detection.vehicle_classes=["car","motorcycle","bus","truck","bicycle"]
b=load_models(s.detection,s.ocr,os.environ.get("VAI_MODELS", "models"))
video,out,step=sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]); (out/"crops").mkdir(parents=True,exist_ok=True)
cap=cv2.VideoCapture(video); fps=cap.get(5); meta=[]; i=0
while True:
    ok,f=cap.read()
    if not ok: break
    if i%step==0:
        for k,v in enumerate(b.vehicle.predict(f)):
            x1,y1,x2,y2=v.box
            if (x2-x1)*(y2-y1)<90*90: continue
            name=f"f{i:05d}_{k}.jpg"; cv2.imwrite(str(out/"crops"/name),crop(f,v.box,0.03,0.03))
            meta.append({"file":name,"frame":i,"t":round(i/fps,2),"box":list(v.box),"coco":v.label,"conf":round(v.confidence,3)})
    i+=1
json.dump(meta,open(out/"vcrops.json","w")); print(len(meta))
tiles=[]
for n,m in enumerate(meta):
    im=cv2.imread(str(out/"crops"/m["file"])); sc=min(150/im.shape[1],120/im.shape[0]); im=cv2.resize(im,None,fx=sc,fy=sc)
    t=np.full((140,150,3),25,np.uint8); t[20:20+im.shape[0],:im.shape[1]]=im
    cv2.putText(t,f"{n} {m['coco'][:4]}",(2,15),0,0.5,(0,255,255),1); tiles.append(t)
per=48
for k in range(0,len(tiles),per):
    ch=tiles[k:k+per]
    while len(ch)%8: ch.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out/f"vsheet_{k//per:02d}.jpg"),np.vstack([np.hstack(ch[j:j+8]) for j in range(0,len(ch),8)]))
