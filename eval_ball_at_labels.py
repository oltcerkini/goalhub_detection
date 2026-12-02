"""Measure ball localisation at the Route A clicked points for a given model.

For each labeled frame: crop a 300px window around the click, upscale 3x, run the
ball model, and report the distance from the best detection to the click. This is
the deployment-style 'zoomed patch' detection.
"""
import json
import sys

import cv2
import numpy as np
from ultralytics import YOLO

weights = sys.argv[1] if len(sys.argv) > 1 else "ball_detector_yolo26m.pt"
sizes = [float(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1024"])]
FG = "annotation_routeA/frames"
LBL = json.load(open("annotation_routeA/ball_gt (2).json"))
ann = {r["frame"]: r["label"] for r in LBL["annotations"]}
pos = [fr for fr, L in ann.items() if L.get("x") is not None]

model = YOLO(weights)
print(f"weights={weights}")


def eval_at(imgsz):
    dists, hits = [], 0
    for fr in pos:
        im = cv2.imread(f"{FG}/f{fr:06d}.jpg")
        H, W = im.shape[:2]
        bx, by = ann[fr]["x"], ann[fr]["y"]
        half = 150
        x0, y0 = int(bx) - half, int(by) - half
        pl, pt = max(0, -x0), max(0, -y0)
        pr, pb = max(0, x0 + 300 - W), max(0, y0 + 300 - H)
        imp = cv2.copyMakeBorder(im, pt, pb, pl, pr, cv2.BORDER_REFLECT)
        crop = imp[y0 + pt:y0 + pt + 300, x0 + pl:x0 + pl + 300]
        up = cv2.resize(crop, (900, 900), interpolation=cv2.INTER_CUBIC)
        r = model.predict(up, imgsz=imgsz, conf=0.05, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            dists.append(300.0); continue
        xywh = r.boxes.xywh.cpu().numpy()
        # detection centre in crop coords = xywh/3 ; click is crop centre (150,150)
        d = np.hypot(xywh[:, 0] / 3 - 150, xywh[:, 1] / 3 - 150).min()
        dists.append(float(d))
        if d <= 20:
            hits += 1
    d = np.array(dists)
    print(f"  imgsz={imgsz}: median {np.median(d):.1f}px  mean {d.mean():.1f}px  "
          f"hits(<=20px) {hits}/{len(pos)}")
    return np.median(d), hits


for s in sizes:
    eval_at(int(s))
