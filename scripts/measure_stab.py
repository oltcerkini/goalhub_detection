"""Independent check of stabilization: drift of static scenery.

For every frame, tracks good features of the first frame into it with
subpixel Lucas-Kanade (forward-backward checked) and takes the MEDIAN
displacement (dx, dy) — no rotation model involved. Reports std / max / range
of that drift before vs after Stabilizer180, in px and degrees.

    python scripts/measure_stab.py --video clip.mkv --start 268 --frames 90
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stabilize180 import Stabilizer180, _feature_mask
from equirect import normalize_frame
import dual_fisheye as _df


def _clip_shift(video):
    try:
        return _df.clip_pitch_shift(video)
    except Exception:
        return None


def _setup(gray):
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=600, qualityLevel=0.02,
                                  minDistance=14, mask=_feature_mask(gray),
                                  blockSize=7)
    return pts


def _shift(g0, g1, pts):
    if pts is None or len(pts) < 10:
        return None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=crit)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **lk)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    fb = np.linalg.norm((p0r - pts).reshape(-1, 2), axis=1)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb <= 0.5)
    if int(ok.sum()) < 10:
        return None
    d = (p1.reshape(-1, 2) - pts.reshape(-1, 2))[ok]
    return np.median(d, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--span", type=float, default=None)
    ap.add_argument("--vspan", type=float, default=None)
    ap.add_argument("--down", type=int, default=2)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000.0)
    fish = _clip_shift(a.video)
    stab = None
    ref_raw = ref_stab = None       # (small gray, features)
    d_raw, d_stab = [], []
    region0 = None
    for i in range(a.frames):
        ok, raw = cap.read()
        if not ok:
            break
        content, meta = normalize_frame(raw, region=region0, fisheye_shift=fish)
        if region0 is None and not meta.get("fisheye"):
            region0 = meta["region"]
        H, W = content.shape[:2]
        if stab is None:
            first_shape = (H, W)
        elif content.shape[:2] != first_shape:
            content = cv2.resize(content, (first_shape[1], first_shape[0]))
            H, W = first_shape
        span = a.span if a.span is not None else 180.0
        vspan = a.vspan if a.vspan is not None else round(
            min(180.0, max(20.0, 180.0 * H / W)), 2)
        if stab is None:
            stab = Stabilizer180(W, H, span, vspan, down=2)
            stab.anchor(content)
            st, _ = stab.update(content)
        else:
            st, _ = stab.update(content)
        ga = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY)
        if a.down > 1:
            sz = (W // a.down, H // a.down)
            ga = cv2.resize(ga, sz, interpolation=cv2.INTER_AREA)
            gb = cv2.resize(gb, sz, interpolation=cv2.INTER_AREA)
        if ref_raw is None:
            ref_raw = (ga, _setup(ga))
            ref_stab = (gb, _setup(gb))
            continue
        s1 = _shift(ref_stab[0], gb, ref_stab[1])
        s2 = _shift(ref_raw[0], ga, ref_raw[1])
        if s1 is not None and s2 is not None:
            d_stab.append(s1 * a.down)
            d_raw.append(s2 * a.down)
    cap.release()
    if not d_raw:
        print("no frames")
        return
    R = np.array(d_raw)
    S = np.array(d_stab)
    deg_per_px = span / W
    for name, D in (("before", R), ("after ", S)):
        dev = D - D.mean(axis=0)
        mag = np.hypot(dev[:, 0], dev[:, 1])
        print(f"{name}: std dx {D[:,0].std():5.2f} dy {D[:,1].std():5.2f} px | "
              f"max |dev| {mag.max():5.1f} px ({mag.max()*deg_per_px:.2f} deg) | "
              f"range x {D[:,0].min():+.1f}..{D[:,0].max():+.1f} "
              f"y {D[:,1].min():+.1f}..{D[:,1].max():+.1f} px")
    print(f"({len(d_raw)} frames, {W}x{H}, {deg_per_px:.3f} deg/px)")


if __name__ == "__main__":
    main()
