"""Experiment: does frame enhancement help ball detection on hard (tiny-ball)
frames? Around a predicted position (as in the guided zoom), compare upscaled
crop variants: raw bicubic vs CLAHE vs gamma+unsharp vs 4x, with the ball model.

Eval frames: PASC pass frames with visually-confirmed ball (from the motion-blob
GT check) + the Barca human-click frames (content px).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
sys.path.insert(0, "scripts")
from equirect import normalize_frame  # noqa: E402
import dual_fisheye as _df  # noqa: E402
from eval_ball_human_gt import (human_clicks, pose_sequence, F0, F1, FPS,  # noqa: E402
                                REGION)
from ultralytics import YOLO  # noqa: E402

PASC_V = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
          "2nd Half - VR180 [M_9XLrqoXdM].mkv")


def variants(patch):
    out = {}
    up3 = cv2.resize(patch, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    out["raw3x"] = up3
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(l)
    cl = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    out["clahe3x"] = cv2.resize(cl, None, fx=3.0, fy=3.0,
                                interpolation=cv2.INTER_CUBIC)
    us = cv2.addWeighted(cl, 1.6, cv2.GaussianBlur(cl, (0, 0), 2.0), -0.6, 0)
    out["clahe_unsharp3x"] = cv2.resize(us, None, fx=3.0, fy=3.0,
                                        interpolation=cv2.INTER_CUBIC)
    out["clahe_unsharp4x"] = cv2.resize(us, None, fx=4.0, fy=4.0,
                                        interpolation=cv2.INTER_CUBIC)
    return out


def eval_center(model, img, cx, cy, win=120, conf=0.08, imgsz=1280):
    H, W = img.shape[:2]
    x0, y0 = int(cx - win // 2), int(cy - win // 2)
    x0 = max(0, min(W - win, x0))
    y0 = max(0, min(H - win, y0))
    patch = img[y0:y0 + win, x0:x0 + win]
    res = {}
    for name, v in variants(patch).items():
        r = model.predict(v, imgsz=imgsz, conf=conf, verbose=False)[0]
        best = 999.0
        if r.boxes is not None:
            for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy(),
                               r.boxes.xyxy.cpu().numpy()):
                if c != 0:
                    continue
                bx1, by1, bx2, by2 = map(float, b)
                w, h = bx2 - bx1, by2 - by1
                if not (3 <= w <= 120 and 3 <= h <= 120):
                    continue
                sc = v.shape[1] / float(win)
                dx = (bx1 + bx2) / 2.0 / sc - (cx - x0)
                dy = (by1 + by2) / 2.0 / sc - (cy - y0)
                best = min(best, float(np.hypot(dx, dy)))
        res[name] = best
    return res


def main():
    model = YOLO("ball_detector_yolo26m_1280.engine")
    agg = {}

    def add(res):
        for k, v in res.items():
            agg.setdefault(k, []).append(v)

    # PASC confirmed frames
    shift = _df.clip_pitch_shift(PASC_V)
    cap = cv2.VideoCapture(PASC_V)
    for fidx, gt in ((20040, (808, 868)), (20080, (1286, 852)),
                     (20120, (1510, 881))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, raw = cap.read()
        if not ok:
            continue
        img, _ = normalize_frame(raw, span=171.32, fisheye_shift=shift)
        add(eval_center(model, img, gt[0], gt[1]))
    cap.release()
    # Barca clicked frames (content px -> window image; use full content frame)
    bj = None
    bfiles = None
    poses = None
    try:
        bj, frames, poses = pose_sequence()
        cap = cv2.VideoCapture(bj["video"])
        for c in human_clicks():
            fidx = int(round(c["t"] * FPS))
            if not (F0 <= fidx <= F1):
                continue
            if c["src"] != "annotation_routeA":
                continue      # clicks on other times are outside this window
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, raw = cap.read()
            if not ok:
                continue
            content, _ = normalize_frame(raw, span=180.0, region=REGION)
            cx = c["x4k"] - REGION[0]
            cy = c["y4k"] - REGION[1]
            H, W = content.shape[:2]
            if not (60 <= cx < W - 60 and 60 <= cy < H - 60):
                continue
            add(eval_center(model, content, cx, cy))
        cap.release()
    except Exception as e:  # noqa: BLE001
        print("barca part error", e)
    for k, v in agg.items():
        ds = np.array(v)
        print(f"{k:18s} n={len(ds)} med {np.median(ds):5.1f}px "
              f"<=8px {np.mean(ds <= 8):.2f} <=15px {np.mean(ds <= 15):.2f}")


if __name__ == "__main__":
    main()
