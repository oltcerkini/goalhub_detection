"""Second-layer verification/refinement of tiled player detections.

Layer 1 runs the player detector on each equirect tile at the pipeline's native
setting. Layer 2 re-crops a context window around every layer-1 box from the
same tile image and re-detects it at a fixed zoom (imgsz=640): a far tiny
player becomes a large crop subject, while a false positive on clutter has no
person to re-confirm.  Confirmed boxes are replaced by the higher-resolution
re-detection (tighter box -> better ground point / metre position); boxes with
no confirmation are dropped.

This is the classic cascade / zoom-in pattern (Cascaded Zoom-in detector,
SAHI) applied to our tile pipeline; the second pass costs one small-res crop
predict per candidate, batched per tile.
"""

import numpy as np


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = ((a[2] - a[0]) * (a[3] - a[1])
          + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def _crop_of(bbox, w, h, context, min_side, max_side):
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    side = context * max(bw, bh)
    side = max(min_side, min(max_side, side))
    side = int(round(side))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x0 = max(0, min(w - side, x0)) if side < w else max(0, (w - side) // 2)
    y0 = max(0, min(h - side, y0)) if side < h else max(0, (h - side) // 2)
    x1c, y1c = max(0, x0), max(0, y0)
    x2c, y2c = min(w, x0 + side), min(h, y0 + side)
    return x1c, y1c, x2c, y2c


def refine_tile_detections(model, tile_img, dets, conf=0.15, imgsz=640,
                           context=2.5, min_side=96, max_side=768,
                           min_iou=0.25, batch=32):
    """Verify/refine layer-1 detections of ONE tile.

    dets: list of dicts with "bbox" in tile pixels (+ any other keys, kept and
    returned). Returns (kept, dropped); kept items get updated:
      bbox    -> re-detected box mapped back to tile pixels (when matched)
      conf_l1 -> original layer-1 confidence
      verified-> True; dropped items carry verified=False.
    """
    if not dets:
        return [], []
    th, tw = tile_img.shape[:2]
    crops, crops_meta = [], []
    for i, d in enumerate(dets):
        box = [float(v) for v in d["bbox"]]
        x1, y1, x2, y2 = _crop_of(box, tw, th, context, min_side, max_side)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crops.append(tile_img[y1:y2, x1:x2])
        crops_meta.append((i, x1, y1))
    best = {}                       # det index -> (iou, bbox, conf)
    for s in range(0, len(crops), batch):
        chunk = crops[s:s + batch]
        results = model.predict(chunk, imgsz=imgsz, conf=conf, verbose=False)
        for (i, ox, oy), r in zip(crops_meta[s:s + batch], results):
            if r.boxes is None or not len(r.boxes):
                continue
            exp = [float(v) for v in dets[i]["bbox"]]
            for c, sc, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                                r.boxes.conf.cpu().numpy(),
                                r.boxes.xyxy.cpu().numpy()):
                if c != 0:
                    continue
                tb = [float(b[0]) + ox, float(b[1]) + oy,
                      float(b[2]) + ox, float(b[3]) + oy]
                iou = _iou(exp, tb)
                if iou >= min_iou and (i not in best or iou > best[i][0]):
                    best[i] = (iou, tb, float(sc))
    kept, dropped = [], []
    for i, d in enumerate(dets):
        out = dict(d)
        out["src_index"] = i
        out["conf_l1"] = float(d["conf"])
        if i in best:
            _, tb, sc = best[i]
            out["bbox"] = tuple(tb)
            out["conf"] = sc
            out["verified"] = True
            kept.append(out)
        else:
            out["verified"] = False
            dropped.append(out)
    return kept, dropped
