"""Evaluate ball detector weights on the HUMAN ground-truth sets.

  * Route A  (annotation_routeA, 12 clicks)  -> 300px crop x3, imgsz 1024
  * Goal GT  (annotation_goals, 9 far balls) -> 600px crop x3, imgsz 1024
  * Negatives (frames with none=True)         -> full-frame det count @ conf 0.15

  python ft_vr180_ball_eval.py ball_detector_yolo26m.pt ball_detector_yolo26m_vr180.pt
"""
import json
import sys

import cv2
import numpy as np
from ultralytics import YOLO


def routeA(model, fg="annotation_routeA/frames"):
    L = json.load(open("annotation_routeA/ball_gt (2).json"))["annotations"]
    dists, hits = [], 0
    for r in L:
        lab = r["label"]
        if lab.get("x") is None:
            continue
        fr = r["frame"]
        im = cv2.imread(f"{fg}/f{fr:06d}.jpg")
        if im is None:
            continue
        H, W = im.shape[:2]
        bx, by = lab["x"], lab["y"]
        x0, y0 = int(bx) - 150, int(by) - 150
        pl, pt = max(0, -x0), max(0, -y0)
        pr, pb = max(0, x0 + 300 - W), max(0, y0 + 300 - H)
        imp = cv2.copyMakeBorder(im, pt, pb, pl, pr, cv2.BORDER_REFLECT)
        crop = imp[y0 + pt:y0 + pt + 300, x0 + pl:x0 + pl + 300]
        up = cv2.resize(crop, (900, 900), interpolation=cv2.INTER_CUBIC)
        res = model.predict(up, imgsz=1024, conf=0.05, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            dists.append(300.0); continue
        xy = res.boxes.xywh.cpu().numpy()
        d = float(np.hypot(xy[:, 0] / 3 - 150, xy[:, 1] / 3 - 150).min())
        dists.append(d)
        if d <= 20:
            hits += 1
    d = np.array(dists)
    return np.median(d), hits, len(dists)


def goal_gt(model, fg="annotation_goals/frames"):
    L = json.load(open("annotation_goals/ball_gt (2).json"))["annotations"]
    errs = []
    for a in L:
        lab = a.get("label") or {}
        if lab.get("x") is None or lab.get("none"):
            continue
        im = cv2.imread(f"{fg}/f{a['frame']:06d}.jpg")
        if im is None:
            continue
        H, W = im.shape[:2]
        gx, gy = lab["x"], lab["y"]
        x0, y0 = int(max(0, gx - 300)), int(max(0, gy - 300))
        x1, y1 = int(min(W, gx + 300)), int(min(H, gy + 300))
        crop = cv2.resize(im[y0:y1, x0:x1], None, fx=3.0, fy=3.0,
                          interpolation=cv2.INTER_CUBIC)
        r = model.predict(crop, imgsz=1024, conf=0.05, verbose=False)[0]
        best = None
        if r.boxes is not None:
            for s, b in zip(r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
                bx1, by1, bx2, by2 = map(float, b)
                w, h = (bx2 - bx1) / 3, (by2 - by1) / 3
                if not (2 <= w <= 120 and 2 <= h <= 120 and 0.3 <= w / h <= 3.0):
                    continue
                cx = x0 + (bx1 + bx2) / 6.0
                cy = y0 + (by1 + by2) / 6.0
                dd = float(np.hypot(cx - gx, cy - gy))
                if best is None or dd < best:
                    best = dd
        errs.append(300.0 if best is None else best)
    e = np.array(errs)
    return np.median(e), int(np.sum(e <= 20)), len(e)


def neg_fp(model):
    total = 0
    for gt, fg in [("annotation_routeA/ball_gt (2).json", "annotation_routeA/frames"),
                   ("annotation_goals/ball_gt (2).json", "annotation_goals/frames")]:
        for a in json.load(open(gt))["annotations"]:
            lab = a.get("label") or {}
            if lab.get("x") is not None and not lab.get("none"):
                continue
            im = cv2.imread(f"{fg}/f{a['frame']:06d}.jpg")
            if im is None:
                continue
            r = model.predict(im, imgsz=1024, conf=0.15, verbose=False)[0]
            if r.boxes is not None:
                total += len(r.boxes)
    return total


def main():
    ws = sys.argv[1:] or ["ball_detector_yolo26m.pt"]
    for w in ws:
        m = YOLO(w)
        rA = routeA(m)
        gG = goal_gt(m)
        fp = neg_fp(m)
        print(f"== {w}")
        print(f"   RouteA: median {rA[0]:.1f}px  hits<=20 {rA[1]}/{rA[2]}")
        print(f"   GoalGT: median {gG[0]:.1f}px  hits<=20 {gG[1]}/{gG[2]}")
        print(f"   Negatives full-frame dets @0.15: {fp}", flush=True)


if __name__ == "__main__":
    main()
