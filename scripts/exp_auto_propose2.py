"""EXPERIMENT (negative) — zero-click calibration, bounded DE + per-curve coverage.

Follow-up to exp_auto_propose.py: uniform-equirect density (vspan = span*H/W),
a realistic sideline camera box (camera 35–65 m from centre, height 1.5–12 m,
yaw/pitch/roll near nominal, span 120–180), and a zero-intolerant objective —
the mean over the 9 model curves of sqrt(fraction of the projected in-frame
curve sitting on dilated white paint).

Result (Barca frame 85 s, 2026-12-17): DE finds score 0.80 in 3 s vs 0.576 for
the real (trace-solved uniform) calibration — the winner is again degenerate:
the pitch is collapsed to a band near the horizon (near touchline ABOVE the far
touchline, centre circle 11 px tall, 37 px wide).  Pixel-coverage objectives
keep rewarding collapsed/overlapping projections; not usable as-is.  Zero-click
calibration stays an open research problem; the trace + auto_snap flow (fast
4-corner trace) stays the method.

    python scripts/exp_auto_propose2.py calib/frame_85s.jpg out/_calib_uniform2.json
"""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, "calib")
sys.path.insert(0, "scripts")
from auto_snap import _pitch_mask, white_line_score                    # noqa: E402
import exp_auto_propose as AP                                          # noqa: E402
from spherical_calib import DEFAULT_PITCH, pitch_geometry              # noqa: E402

SCALE = 2
NEAR_BOX = [(-40, 40), (1.5, 12), (35, 65), (150, 210), (-20, 0), (-12, 12), (120, 180)]
FAR_BOX = [(-40, 40), (1.5, 12), (-65, -35), (-30, 30), (-20, 0), (-12, 12), (120, 180)]


def make_score(img_bgr):
    W0, H0 = img_bgr.shape[1], img_bgr.shape[0]
    im = cv2.resize(img_bgr, (W0 // SCALE, H0 // SCALE), interpolation=cv2.INTER_AREA)
    W, H = im.shape[1], im.shape[0]
    pm = _pitch_mask(im)
    wm = white_line_score(im, pm)
    paint = ((wm > 0.25) & (pm > 0)).astype(np.float32)
    pd = cv2.GaussianBlur(cv2.dilate(paint, np.ones((7, 7), np.uint8)), (0, 0), 1.0)
    curves = {lab: AP._samples_of(spec, 120)
              for lab, spec in pitch_geometry(DEFAULT_PITCH).items()}

    def score(p7):
        span = float(p7[6])
        vspan = span * H / W
        pose = AP.pose_from_params(list(p7) + [vspan])
        vals = []
        for pts in curves.values():
            x, y, ok = AP._project(pts, pose, W, H, span, vspan)
            inb = ok & (x >= 0) & (x < W) & (y >= 0) & (y < H)
            if inb.sum() < 10:
                vals.append(0.0)
                continue
            v, _ = AP._sample_bilinear(pd, x[inb], y[inb])
            vals.append(float((v > 0.5).mean()))
        return float(np.mean(np.sqrt(vals)))
    return score


def main():
    img_p = sys.argv[1] if len(sys.argv) > 1 else "calib/frame_85s.jpg"
    cal_p = sys.argv[2] if len(sys.argv) > 2 else "out/_calib_uniform2.json"
    img = cv2.imread(img_p)
    score = make_score(img)
    cal = json.load(open(cal_p))
    truth = AP.params_from_pose(cal["camera_pose"]["position_m"],
                                cal["camera_pose"]["rotation_vector"],
                                cal["span_deg"], cal["vspan_deg"])
    print("reference (trace-solved) score:", round(score(truth[:7]), 3))
    best = None
    for name, bounds in (("near", NEAR_BOX), ("far", FAR_BOX)):
        r = differential_evolution(lambda p: -score(p), bounds, maxiter=60,
                                   popsize=10, tol=1e-4, mutation=(0.5, 1.0),
                                   recombination=0.7, polish=False, seed=0,
                                   workers=1)
        print(f"  {name}: DE best {-r.fun:.3f}  {[round(float(v), 2) for v in r.x]}")
        if best is None or -r.fun > best[0]:
            best = (-r.fun, r.x)
    print("best", round(best[0], 3), [round(float(v), 2) for v in best[1]])
    W, H = img.shape[1], img.shape[0]
    p = list(best[1])
    c = AP.calibration_dict(p + [p[6] * H / W], (W, H))
    from calib_overlay import render_overlay
    render_overlay(c, img_p, None, "out/_dp_best_ov.jpg", scale=0.5)
    print("wrote out/_dp_best_ov.jpg")


if __name__ == "__main__":
    main()
