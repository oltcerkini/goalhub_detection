"""Experiment: motion-based ball candidates on the PASC pass window.

Camera-compensated frame differencing (tripod camera is nearly static; the
MotionLayer homography handles shake): connected components of changed pixels
outside player boxes -> small moving blobs. Measures whether these blobs land on
the known ball positions (validated trail `out/_val150b.json`) and how many
clutter candidates per frame.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from equirect import normalize_frame  # noqa: E402
from motion_layer import MotionLayer  # noqa: E402
import dual_fisheye as _df  # noqa: E402

VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
         "2nd Half - VR180 [M_9XLrqoXdM].mkv")
JSON = "out/_val150b.json"


def main():
    d = json.load(open(JSON, encoding="utf-8"))
    frames = {int(f["frame"]): f for f in d["frames"]}
    trail = {int(p[0]): (p[1], p[2]) for p in (d.get("ball_trail") or [])}
    f0, f1 = min(frames), max(frames)
    shift = _df.clip_pitch_shift(VIDEO)
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    ml = MotionLayer(2400, 1600, work_w=2400)   # full-res homography
    prev_gray = None
    cur = f0
    thr = 18
    hits = 0
    near_hits = 0
    tested = 0
    cand_counts = []
    dists = []
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        img, _ = normalize_frame(raw, span=180.0, fisheye_shift=shift)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        if prev_gray is not None:
            # camera motion compensation via MotionLayer's homography estimate
            # (use its _estimate_h on work-res copies; here we call update with
            # empty tracks and reuse last_H in equirect coords -> scale)
            ml.update(img, cur, [], fps=d["fps"])
            Hm = ml.last_H  # equirect px mapping prev -> cur
            prev_w = cv2.warpPerspective(prev_gray, Hm, (W, H),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
            diff = cv2.absdiff(gray, prev_w)
            mask = (diff > thr).astype(np.uint8)
            # exclude player boxes (expanded 12%)
            for p in frames.get(cur, {}).get("players", []):
                x1, y1, x2, y2 = p["bbox"]
                w, h = x2 - x1, y2 - y1
                cv2.rectangle(mask, (int(x1 - 0.12 * w), int(y1 - 0.12 * h)),
                              (int(x2 + 0.12 * w), int(y2 + 0.12 * h)), 0, -1)
            n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
            cands = []
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area < 2 or area > 900 or w > 60 or h > 60:
                    continue
                cands.append((float(cents[i][0]), float(cents[i][1]),
                              int(area), int(w), int(h)))
            cand_counts.append(len(cands))
            if cur in trail:
                bx, by = trail[cur]
                tested += 1
                dm = min((np.hypot(c[0] - bx, c[1] - by) for c in cands),
                         default=999.0)
                dists.append(float(dm))
                if dm <= 12:
                    hits += 1
                if dm <= 25:
                    near_hits += 1
            if cur in (20045, 20100, 20130):
                vis = img.copy()
                for (cx, cy, a, w, h) in cands:
                    cv2.circle(vis, (int(cx), int(cy)), max(6, int(np.sqrt(a))),
                               (0, 255, 0), 2)
                if cur in trail:
                    cv2.circle(vis, (int(trail[cur][0]), int(trail[cur][1])),
                               14, (0, 255, 255), 2)
                cv2.imwrite(f"out/_motioncand_{cur}.jpg", vis[650:1150, 300:1700])
        prev_gray = gray
        cur += 1
    cap.release()
    dists = np.array(dists)
    print(f"tested frames (in trail): {tested}")
    print(f"candidates/frame mean {np.mean(cand_counts):.1f} max {max(cand_counts)}")
    print(f"hit<=12px: {hits}/{tested} ({hits/max(tested,1):.2f})  "
          f"near<=25px: {near_hits}/{tested}")
    if tested:
        print("dist quantiles:", np.round(np.percentile(dists, [25, 50, 75, 90]), 1))


if __name__ == "__main__":
    main()
