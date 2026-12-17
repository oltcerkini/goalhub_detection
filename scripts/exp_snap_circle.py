"""EXPERIMENT — auto-detect the painted centre circle near the model prediction.

Motivation: the trace-only calibration solve is under-determined in the mid/far
field (boundary curves are dominated by near-field pixels).  The earlier manual
interior-point refit (refit_calibration2.py, 7 clicked points) matches the paint
(far line 744 vs 741 px, circle bbox within ~10 px), i.e. interior landmarks pin
the depth.  This script tries to detect the painted centre circle automatically:
search a small translation + scale of the model's projected circle maximising
the mean white-paint score along it (works on the Barca frame: dy=+50 px,
s=1.09, lands on the painted circle).

Finding (2026-12-17, measured): feeding the detected circle back into fit_pixel
as a `centre_circle` trace line does NOT pull the solve (the optimizer keeps the
trace-only geometry and leaves the circle 30-45 px off, from every init
including the manual refit).  The painted features disagree by ~10-20 px under
the equirect model, and the boundary curves dominate the loss.  Not adopted.

    python scripts/exp_snap_circle.py <cal.json> <frame.jpg> [--save out.json]
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, "calib")
from auto_snap import _pitch_mask, white_line_score, _sample          # noqa: E402
from calib_overlay import geometry_polylines                           # noqa: E402
from spherical_calib import pitch_to_equirect                          # noqa: E402


def detect_circle(cal, img, scale_range=(0.88, 1.13, 0.03),
                  dx_range=(-60, 61, 4), dy_range=(-70, 71, 4)):
    """Translate/scale the projected model circle onto the paint map."""
    wmap = white_line_score(img, _pitch_mask(img))
    pts = np.array(geometry_polylines(cal, n=160)["centre_circle"], float)
    W, H = int(cal["image_size"][0]), int(cal["image_size"][1])
    pose = {"P": cal["camera_pose"]["position_m"],
            "rvec": cal["camera_pose"]["rotation_vector"]}
    ex0, ey0 = pitch_to_equirect(np.array([0.0]), np.array([0.0]), pose,
                                 W, H, float(cal["span_deg"]), float(cal["vspan_deg"]))
    cx, cy = float(np.ravel(ex0)[0]), float(np.ravel(ey0)[0])
    rel = pts - np.array([cx, cy])
    best = (-1.0, None)
    for s in np.arange(*scale_range):
        for dx in range(*dx_range):
            for dy in range(*dy_range):
                v = float(_sample(wmap, cx + dx + s * rel[:, 0],
                                  cy + dy + s * rel[:, 1]).mean())
                if v > best[0]:
                    best = (v, (float(s), dx, dy))
    s, dx, dy = best[1]
    xs = cx + dx + s * rel[:, 0]
    ys = cy + dy + s * rel[:, 1]
    pts_out = [[round(float(x), 1), round(float(y), 1)] for x, y in zip(xs, ys)][::2]
    return {"points": pts_out, "score": best[0], "scale": s, "dx": dx, "dy": dy}


def main():
    cal_p = sys.argv[1] if len(sys.argv) > 1 else "out/_calib_uniform2.json"
    img_p = sys.argv[2] if len(sys.argv) > 2 else "calib/frame_85s.jpg"
    cal = json.load(open(cal_p))
    img = cv2.imread(img_p)
    out = detect_circle(cal, img)
    print(f"circle detect: score={out['score']:.3f} s={out['scale']:.2f} "
          f"dx={out['dx']} dy={out['dy']}")
    vis = img.copy()
    for x, y in out["points"]:
        cv2.circle(vis, (int(x), int(y)), 4, (0, 0, 255), -1)
    cv2.imwrite("out/_auto_circle_detect.jpg",
                cv2.resize(vis, None, fx=0.5, fy=0.5))
    if "--save" in sys.argv:
        p = sys.argv[sys.argv.index("--save") + 1]
        json.dump(out, open(p, "w"))
        print("wrote", p)


if __name__ == "__main__":
    main()
