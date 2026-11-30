"""Deterministic test for calib/goal_anchor.GoalAnchor (no video needed).

Builds a synthetic reference frame with two white goal rectangles on a dark
background, a trace whose goal_left/goal_right points lie on those rectangles, and
a dummy calibration (side binding falls back to image halves). Then shifts the
frame by a known amount and checks the anchor recovers the shift, snaps the traced
outline onto the moved goal, and reports high paint coverage.
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from goal_anchor import GoalAnchor                    # noqa: E402


def _rect_pts(x0, y0, x1, y1, n=40):
    pts = []
    for t in np.linspace(0, 1, n):
        pts.append([x0 + (x1 - x0) * t, y0])           # top
    for t in np.linspace(0, 1, n):
        pts.append([x1, y0 + (y1 - y0) * t])           # right
    for t in np.linspace(0, 1, n):
        pts.append([x1 - (x1 - x0) * t, y1])           # bottom
    for t in np.linspace(0, 1, n):
        pts.append([x0, y1 - (y1 - y0) * t])           # left
    return np.array(pts, float)


def build_ref(W=1200, H=600):
    ref = np.full((H, W, 3), 30, np.uint8)
    # image-right goal (model side 'left' via fallback) and image-left goal
    right = (820, 230, 930, 320)      # x0,y0,x1,y1
    left = (210, 230, 320, 320)
    for (x0, y0, x1, y1) in (right, left):
        cv2.rectangle(ref, (x0, y0), (x1, y1), (235, 235, 235), 3)
        # a couple of net bars so the patch has texture
        for yy in range(y0 + 12, y1, 18):
            cv2.line(ref, (x0, yy), (x1, yy), (150, 150, 150), 1)
    trace = {"size": [W, H], "lines": [
        {"label": "goal_right", "points": _rect_pts(*right).tolist()},
        {"label": "goal_left", "points": _rect_pts(*left).tolist()},
    ]}
    cal = {"camera_pose": {"position_m": [0.0, 0.0, 0.0],
                           "rotation_vector": [0.0, 0.0, 0.0]},
           "span_deg": 180.0, "vspan_deg": 180.0}
    return ref, trace, cal, right


def main():
    ref, trace, cal, right = build_ref()
    H, W = ref.shape[:2]
    a = GoalAnchor(cal, trace, W, H, ref=ref)
    assert a.ok, a.reason
    # each model side binds to a distinct traced goal (nearest projected mouth;
    # the exact assignment depends on the cal, which is real-data validated)
    labels = {a.sides["left"]["label"], a.sides["right"]["label"]}
    assert labels == {"goal_left", "goal_right"}, labels

    dx, dy = 14, -9
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(ref, M, (W, H), borderValue=(30, 30, 30))
    a.observe(0.0, moved)
    for side in a.sides:
        d = a.drift(side, 0.0)
        assert d is not None, f"no drift {side}"
        err = np.hypot(d[0] - dx, d[1] - dy)
        g = cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY)
        cov = a.paint_coverage(side, g, d[0], d[1])
        pcs = a.sides[side]["pts"].mean(0)
        spc = a.snapped(side, d[0], d[1]).mean(0)
        print(f"  {side}->{a.sides[side]['label']}: drift {d} err {err:.1f}px "
              f"score {a.last[side][3]:.3f} cov {cov:.2f}")
        assert err <= 2.0, err
        assert cov >= 0.5, cov
        assert np.allclose(spc - pcs, (dx, dy), atol=2.0), (spc - pcs)
    print("test_goal_anchor: ALL PASS")


if __name__ == "__main__":
    main()
