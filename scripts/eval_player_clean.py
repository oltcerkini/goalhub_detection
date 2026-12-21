"""Head-to-head player detector eval (pipeline setting: imgsz 1280, conf 0.25).

Reports precision/recall/F1 at IoU 0.5 against the tile labels, plus the
false-positive rate on empty-label (bystander / turf) val tiles.

  python scripts/eval_player_clean.py --models yolo26l_vr180.pt yolo26l_vr180_v2.pt \
      --val datasets/vr180_player_ft2/images/val --labels datasets/vr180_player_ft2/labels/val
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(p, w, h):
    if not p.exists():
        return []
    out = []
    for ln in p.read_text().splitlines():
        t = ln.split()
        if len(t) >= 5:
            cx, cy, bw, bh = map(float, t[1:5])
            out.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                        (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def score(model, items, imgsz=1280, conf=0.25, thr=0.5):
    tp = fp = fn = 0
    fp_neg = n_neg = n_pos = 0
    det_on_neg = []
    for imgp, gts in items:
        im = cv2.imread(str(imgp))
        r = model.predict(im, imgsz=imgsz, conf=conf, verbose=False)[0]
        preds = []
        if r.boxes is not None and len(r.boxes):
            for c, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                            r.boxes.xyxy.cpu().numpy()):
                if c == 0:
                    preds.append([float(v) for v in b])
        if not gts:
            n_neg += 1
            if preds:
                fp_neg += len(preds)
                det_on_neg.append((imgp.name, len(preds)))
            continue
        n_pos += 1
        used = set()
        for p in preds:
            bi, bv = -1, thr
            for gi, g in enumerate(gts):
                if gi in used:
                    continue
                v = iou(p, g)
                if v >= bv:
                    bi, bv = gi, v
            if bi >= 0:
                used.add(bi)
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(used)
    return {"tp": tp, "fp": fp, "fn": fn, "pos_tiles": n_pos,
            "neg_tiles": n_neg, "fp_on_neg": fp_neg, "det_on_neg": det_on_neg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--val", default="datasets/vr180_player_ft2/images/val")
    ap.add_argument("--labels", default="datasets/vr180_player_ft2/labels/val")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--include", default=None, help="only files whose name contains this")
    ap.add_argument("--exclude", default=None, help="skip files whose name contains this")
    a = ap.parse_args()
    imgs = sorted(Path(a.val).glob("*.jpg"))
    if a.include:
        imgs = [p for p in imgs if a.include in p.name]
    if a.exclude:
        imgs = [p for p in imgs if a.exclude not in p.name]
    items = []
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        items.append((p, load_gt(Path(a.labels) / (p.stem + ".txt"), w, h)))
    print(f"val: {len(items)} tiles ({sum(1 for _, g in items if not g)} empty-label)")
    for mp in a.models:
        m = YOLO(mp)
        r = score(m, items, imgsz=a.imgsz, conf=a.conf)
        pr = r["tp"] / max(r["tp"] + r["fp"], 1)
        rc = r["tp"] / max(r["tp"] + r["fn"], 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        print(f"{mp}: tp={r['tp']} fp={r['fp']} fn={r['fn']} P={pr:.3f} "
              f"R={rc:.3f} F1={f1:.3f} | neg tiles: {r['neg_tiles']} "
              f"fp_on_neg={r['fp_on_neg']} "
              f"tiles_with_det={len(r['det_on_neg'])}")
        if r["det_on_neg"]:
            print("   worst neg tiles:", sorted(r["det_on_neg"],
                                               key=lambda t: -t[1])[:5])


if __name__ == "__main__":
    main()
