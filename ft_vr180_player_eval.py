"""Evaluate baseline vs fine-tuned player detector on held-out VR180 tiles.

GT = the teacher's native-1920 boxes stored as the val labels. Both models run at
the pipeline's inference setting (imgsz=1280, conf=0.10, tile images 1920x1080).
Reports recall / precision / F1 and recall by GT box height (far/small vs near).

  python ft_vr180_player_eval.py [--student yolo26l_vr180.pt] [--n 400]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("datasets/vr180_player_ft")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(txt, w, h):
    out = []
    if not txt.exists():
        return out
    for ln in txt.read_text().splitlines():
        p = ln.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = map(float, p[1:5])
        out.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                    (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def score(model, items, imgsz=1280, conf=0.10, iou_thr=0.5):
    tp = fp = n_gt = 0
    by_h = {"small<40": [0, 0], "med40-80": [0, 0], "large>=80": [0, 0]}
    for imgp, gts in items:
        im = cv2.imread(str(imgp))
        h, w = im.shape[:2]
        r = model.predict(im, imgsz=imgsz, conf=conf, iou=0.6, verbose=False)[0]
        preds = []
        if r.boxes is not None and len(r.boxes):
            for c, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                            r.boxes.xyxy.cpu().numpy()):
                if c == 0:
                    preds.append([float(v) for v in b])
        used = set()
        for g in gts:
            n_gt += 1
            gh = g[3] - g[1]
            k = "small<40" if gh < 40 else ("med40-80" if gh < 80 else "large>=80")
            by_h[k][1] += 1
            best, bi = 0.0, -1
            for i, p in enumerate(preds):
                if i in used:
                    continue
                v = iou(g, p)
                if v > best:
                    best, bi = v, i
            if best >= iou_thr:
                tp += 1
                used.add(bi)
                by_h[k][0] += 1
        fp += len(preds) - len(used)
    rec = tp / max(1, n_gt)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"gt": n_gt, "tp": tp, "fp": fp, "recall": rec, "precision": prec,
            "f1": f1, "by_h": by_h}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="yolo26l_vr180.pt")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()

    imgs = sorted((ROOT / "images/val").glob("*.jpg"))
    rng = np.random.default_rng(0)
    if len(imgs) > a.n:
        imgs = [imgs[i] for i in sorted(rng.choice(len(imgs), a.n, replace=False))]
    items = []
    for p in imgs:
        lab = ROOT / "labels/val" / (p.stem + ".txt")
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        items.append((p, load_gt(lab, w, h)))
    print(f"val tiles: {len(items)}  gt boxes: {sum(len(g) for _, g in items)}", flush=True)

    for tag, path in [("baseline yolo26l", "yolo26l.pt"),
                      ("student", a.student)]:
        if not Path(path).exists():
            print(f"{tag}: {path} not found")
            continue
        m = YOLO(path)
        s = score(m, items)
        print(f"\n== {tag} ({path}) @1280 conf0.10")
        print(f"  recall={s['recall']:.3f} precision={s['precision']:.3f} "
              f"f1={s['f1']:.3f}  tp={s['tp']} fp={s['fp']} gt={s['gt']}")
        for k, (t, n) in s["by_h"].items():
            print(f"    {k:10s}: {t}/{n} = {t/max(1,n):.3f}")


if __name__ == "__main__":
    main()
