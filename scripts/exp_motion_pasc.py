"""Calibrate/test the motion layer on the saved PASC window: replay frames and
the saved track boxes, collect per-track motion scores, print the static ones."""
import json
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, ".")
from equirect import normalize_frame  # noqa: E402
from motion_layer import MotionLayer  # noqa: E402
import dual_fisheye as _df  # noqa: E402

VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
         "2nd Half - VR180 [M_9XLrqoXdM].mkv")
JSON = "out/_pasc_play.json"


def main():
    d = json.load(open(JSON, encoding="utf-8"))
    frames = {int(f["frame"]): f for f in d["frames"]}
    f0, f1 = min(frames), max(frames)
    shift = _df.clip_pitch_shift(VIDEO)
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    W, H = d["image_size"]
    ml = MotionLayer(W, H)
    per_track = defaultdict(list)
    pos = {}
    cur = f0
    t0 = time.time()
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        img, _ = normalize_frame(raw, span=180.0, fisheye_shift=shift)
        fr = frames.get(cur)
        tracks = fr["players"] if fr else []
        res = ml.update(img, cur, tracks)
        for tid, r in res.items():
            per_track[tid].append(r["motion"])
        for p in tracks:
            x1, y1, x2, y2 = p["bbox"]
            cx, cy = (x1 + x2) / 2.0, y2
            old = pos.get(p["id"])
            if old is None or (y2 - y1) > old[2]:
                pos[p["id"]] = (cx, cy, y2 - y1)
        cur += 1
    cap.release()
    print(f"processed {cur - f0} frames in {time.time() - t0:.0f}s")
    rows = []
    for tid, v in per_track.items():
        if len(v) < 10:
            continue
        rows.append((float(np.median(v)), float(np.mean(v)), len(v),
                     pos.get(tid, (0, 0, 0))))
    rows.sort(key=lambda r: r[0])
    print("lowest-motion tracks (median, mean, n, pos cx,ground_y,box_h):")
    for r in rows[:18]:
        print(f"  med={r[0]:.3f} mean={r[1]:.3f} n={r[2]:>3} "
              f"pos=({r[3][0]:.0f},{r[3][1]:.0f}) h={r[3][2]:.0f}")
    meds = np.array([r[0] for r in rows])
    print("motion quantiles:", np.round(np.percentile(meds, [5, 25, 50, 75, 95]), 3))
    print("count med<0.06:", int((meds < 0.06).sum()),
          "med<0.10:", int((meds < 0.10).sum()), "total tracks", len(rows))


if __name__ == "__main__":
    main()
