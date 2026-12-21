"""Experiment: second-layer verification/refinement of tile player detections.

Runs the pipeline's layer-1 setting (imgsz=1280, conf=0.25) on held-out VR180
tiles (datasets/vr180_player_ft val, teacher-distilled GT), then re-detects each
box on a zoomed crop (second_layer.refine_tile_detections) and reports how the
cascade changes precision / recall / box quality.

  python scripts/exp_second_layer.py --n 120
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from second_layer import refine_tile_detections   # noqa: E402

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


def score(preds, gts, iou_thr=0.5):
    """preds/gts: lists of boxes. Greedy match by best IoU. Returns tp,fp,fn,matches."""
    used = set()
    tp = 0
    matches = []
    for pi, p in enumerate(preds):
        bi, bv = -1, iou_thr
        for gi, g in enumerate(gts):
            if gi in used:
                continue
            v = iou(p, g)
            if v >= bv:
                bi, bv = gi, v
        if bi >= 0:
            used.add(bi)
            tp += 1
            matches.append((pi, bi, bv))
    fp = len(preds) - tp
    fn = len(gts) - len(used)
    return tp, fp, fn, matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26l_vr180.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--l2-imgsz", type=int, default=640)
    ap.add_argument("--l2-conf", type=float, default=0.20)
    ap.add_argument("--context", type=float, default=2.5)
    ap.add_argument("--min-side", type=int, default=96)
    ap.add_argument("--min-iou", type=float, default=0.25)
    ap.add_argument("--gt-iou", type=float, default=0.5)
    a = ap.parse_args()

    imgs = sorted((ROOT / "images/val").glob("*.jpg"))
    rng = np.random.default_rng(0)
    step = max(1, len(imgs) // a.n)
    sel = imgs[::step][:a.n]
    model = YOLO(a.model)
    model.to(a.device)

    stats = {k: [0, 0, 0] for k in ("L1", "L2_keep", "L2_all", "dropped")}
    drop_tp = drop_fp = 0
    iou_before, iou_after = [], []
    dy_before, dy_after = [], []
    t1 = t2 = 0.0
    nboxes = 0
    for imgp in sel:
        im = cv2.imread(str(imgp))
        h, w = im.shape[:2]
        gt = load_gt((ROOT / "labels/val" / (imgp.stem + ".txt")), w, h)
        ts = time.time()
        r = model.predict(im, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        t1 += time.time() - ts
        dets = []
        if r.boxes is not None and len(r.boxes):
            for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy(),
                               r.boxes.xyxy.cpu().numpy()):
                if c == 0:
                    dets.append({"bbox": tuple(float(v) for v in b),
                                 "conf": float(s), "cls": 0})
        nboxes += len(dets)
        base_boxes = [d["bbox"] for d in dets]
        tp, fp, fn, mbase = score(base_boxes, gt, a.gt_iou)
        stats["L1"][0] += tp; stats["L1"][1] += fp; stats["L1"][2] += fn
        # which base indices matched GT
        matched_base = {pi for pi, _, _ in mbase}
        iou_map = {pi: v for pi, _, v in mbase}

        ts = time.time()
        kept, dropped = refine_tile_detections(
            model, im, dets, conf=a.l2_conf, imgsz=a.l2_imgsz,
            context=a.context, min_side=a.min_side, min_iou=a.min_iou)
        t2 += time.time() - ts

        kboxes = [d["bbox"] for d in kept]
        tp, fp, fn, _ = score(kboxes, gt, a.gt_iou)
        stats["L2_keep"][0] += tp; stats["L2_keep"][1] += fp; stats["L2_keep"][2] += fn
        tp, fp, fn, _ = score(base_boxes, gt, a.gt_iou)     # keep-all control
        stats["L2_all"][0] += tp; stats["L2_all"][1] += fp; stats["L2_all"][2] += fn

        for d in dropped:
            if d["src_index"] in matched_base:
                drop_tp += 1
            else:
                drop_fp += 1
        for d in kept:
            i = d["src_index"]
            if i not in matched_base:
                continue
            best_g, best_v = -1, 0.0
            for gi, g in enumerate(gt):
                v = iou(base_boxes[i], g)
                if v > best_v:
                    best_g, best_v = gi, v
            if best_g >= 0:
                iou_before.append(iou_map[i])
                iou_after.append(iou(d["bbox"], gt[best_g]))
                dy_before.append(abs(base_boxes[i][3] - gt[best_g][3]))
                dy_after.append(abs(d["bbox"][3] - gt[best_g][3]))

    def prf(t):
        tp, fp, fn = t
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f = 2 * p * r / max(p + r, 1e-9)
        return p, r, f

    print(f"tiles={len(sel)} model={a.model} L1 imgsz={a.imgsz} conf={a.conf} "
          f"boxes={nboxes}")
    for k in ("L1", "L2_all", "L2_keep"):
        tp, fp, fn = stats[k]
        p, r, f = prf(stats[k])
        print(f"  {k:8s} tp={tp} fp={fp} fn={fn}  P={p:.3f} R={r:.3f} F1={f:.3f}")
    print(f"  dropped: matched_gt_dropped={drop_tp} fp_dropped={drop_fp}")
    if iou_before:
        print(f"  box IoU vs GT (matched kept): before={np.mean(iou_before):.3f} "
              f"after={np.mean(iou_after):.3f}")
        print(f"  ground-point |dy| px: before={np.mean(dy_before):.1f} "
              f"after={np.mean(dy_after):.1f}")
    print(f"  time/tile: L1={t1/len(sel)*1000:.0f}ms L2={t2/len(sel)*1000:.0f}ms")


if __name__ == "__main__":
    main()
