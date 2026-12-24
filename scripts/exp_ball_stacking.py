"""Experiment: coherent trajectory-aligned stacking for the hard-to-see ball.

Uses the PASC pass window: follows the v6 trail's positions/velocity as the
prediction seed, runs the stacked-crop detector (stack_detect_candidates) each
frame, and compares its candidates to the pb4 reference trail (the earlier
visually-verified pass-following trail).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame  # noqa: E402
import dual_fisheye as _df  # noqa: E402
from ball_zoom import stack_detect_candidates  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from vr180_pipeline import BALL_MODEL, BALL_IMGSZ  # noqa: E402

V = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
     "2nd Half - VR180 [M_9XLrqoXdM].mkv")


def main():
    model = YOLO(BALL_MODEL)
    shift = _df.clip_pitch_shift(V)
    v6 = {int(p[0]): p for p in json.load(
        open("out/_val150_v6.json", encoding="utf-8"))["ball_trail"]}
    pb4 = {int(p[0]): p for p in json.load(
        open("out/_val150_pb4.json", encoding="utf-8"))["ball_trail"]}
    f0, f1 = 20040, 20155
    cap = cv2.VideoCapture(V)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    grays = []
    cur = f0
    hit = tot = 0
    dists = []
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        img, _ = normalize_frame(raw, span=171.32, fisheye_shift=shift)
        grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if len(grays) > 9:
            grays.pop(0)
        if cur in v6 and cur in pb4 and len(grays) >= 5:
            p = v6[cur]
            pv = v6.get(cur - 1)
            vx = (p[1] - pv[1]) if pv else 0.0
            vy = (p[2] - pv[2]) if pv else 0.0
            cands = stack_detect_candidates(model, grays, p[1], p[2], vx, vy,
                                            k=7, win=120, up=3.0, conf=0.10,
                                            imgsz=BALL_IMGSZ, gate=45.0)
            ref = pb4[cur]
            d = min((np.hypot(c["x"] - ref[1], c["y"] - ref[2])
                     for c in cands), default=999.0)
            tot += 1
            dists.append(d)
            if d <= 20:
                hit += 1
        cur += 1
    cap.release()
    ds = np.array(dists) if dists else np.array([999.0])
    print(f"stacked candidates vs pb4 reference: n={tot} hit<=20px {hit}/{tot} "
          f"({hit / max(tot, 1):.2f}) med {np.median(ds):.0f}px")


if __name__ == "__main__":
    main()
