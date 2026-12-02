"""Refit the camera pose/spans so the projected pitch boundary lands on the
user's TRACED painted lines (chamfer fit). Writes out/_calib_refit.json and an
overlay image (before=orange, after=green) on the reference frame.

The calibration is 'fitted to the ground lines' in a sense that leaves the
forward 3-D projection off the paint; here we optimise the SAME pose model the
overlay/render uses (pitch3d_to_equirect) directly against the traced paint
points, so what you project is what you see.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from goal_detect import pitch3d_to_equirect  # noqa: E402

CAL = Path("out/_calib_v2_anchor.json")
TRACE = Path("calib/calib_equirect.json")
cal = json.loads(CAL.read_text())
trace = json.loads(TRACE.read_text())
W, H = trace.get("size") or (3401, 1586)
pd = cal.get("pitch") or {}
L2 = float(pd.get("length", 105.0)) / 2.0
Wp2 = float(pd.get("width", 68.0)) / 2.0

# traced paint points on the pitch boundary (touchlines + goal lines)
BOUNDARY_LABELS = {"touchline_far", "touchline_near", "goal_line_left", "goal_line_right"}
T = []
for ln in trace.get("lines", []):
    if ln.get("label") in BOUNDARY_LABELS and ln.get("points"):
        T.extend(ln["points"])
T = np.asarray(T, float)
print(f"trace boundary points: {len(T)}  (canvas {W}x{H})")

# model rectangle perimeter sampled on the ground (y=0)
def perimeter(n=30):
    xs = np.linspace(-L2, L2, n)
    zs = np.linspace(-Wp2, Wp2, n)
    pts = []
    pts += [(x, 0, -Wp2) for x in xs]         # far touchline
    pts += [(L2, 0, z) for z in zs]           # right goal line
    pts += [(x, 0, Wp2) for x in xs[::-1]]    # near touchline
    pts += [(-L2, 0, z) for z in zs[::-1]]    # left goal line
    return np.array(pts, float)


M0 = perimeter()
Ttree = cKDTree(T)

P0 = np.array(cal["camera_pose"]["position_m"], float)
R0 = np.array(cal["camera_pose"]["rotation_vector"], float)
S0 = float(cal.get("span_deg", 180.0))
V0 = float(cal.get("vspan_deg", 180.0))


def project(params):
    P = params[0:3]
    rvec = params[3:6]
    span, vspan = params[6], params[7]
    pose = {"P": P, "rvec": rvec}
    xs, ys = pitch3d_to_equirect(M0, pose, W, H, span, vspan)
    return np.stack([np.ravel(xs), np.ravel(ys)], 1)


def objective(params):
    M = project(params)
    ok = np.isfinite(M).all(1)
    if ok.sum() < len(M) * 0.6:      # projection degenerated
        return 1e6
    M = M[ok]
    d_mt, _ = Ttree.query(M)                  # model -> trace
    Mtree = cKDTree(M)
    d_tm, _ = Mtree.query(T)                  # trace -> model
    return float(d_mt.mean() + d_tm.mean())


x0 = np.concatenate([P0, R0, [S0, V0]])
before = objective(x0)
M_before = project(x0)
print(f"before: chamfer {before:.1f}px  (model->{'?'})")

lb = np.concatenate([P0 - 25, R0 - np.radians(25), [S0 - 25, V0 - 30]])
ub = np.concatenate([P0 + 25, R0 + np.radians(25), [S0 + 25, V0 + 30]])
res = minimize(objective, x0, method="Powell",
               bounds=list(zip(lb, ub)),
               options={"maxiter": 4000, "xtol": 1e-3, "ftol": 1e-3})
after = res.fun
params = res.x
print(f"after : chamfer {after:.1f}px  (Powell ok={res.success})")
print(f"  dP={np.round(params[0:3]-P0,2)}  dRvec_deg={np.round(np.degrees(params[3:6]-R0),2)}"
      f"  span {S0:.1f}->{params[6]:.1f}  vspan {V0:.1f}->{params[7]:.1f}")

# write refit calibration
cal2 = json.loads(CAL.read_text())
cal2["camera_pose"]["position_m"] = [round(float(v), 4) for v in params[0:3]]
cal2["camera_pose"]["rotation_vector"] = [round(float(v), 6) for v in params[3:6]]
cal2["span_deg"] = round(float(params[6]), 4)
cal2["vspan_deg"] = round(float(params[7]), 4)
cal2["refit"] = {"before_chamfer_px": round(before, 2),
                 "after_chamfer_px": round(after, 2)}
Path("out/_calib_refit.json").write_text(json.dumps(cal2, indent=1))
print("wrote out/_calib_refit.json")

# overlay: reference frame (resized to canvas) with before/after projected rect
try:
    from goal_anchor import resolve_reference
    ref, refp = resolve_reference(cal, str(CAL))
    if ref is not None:
        img = cv2.resize(ref, (W, H))
        for M, col in [(M_before, (0, 165, 255)), (project(params), (0, 235, 0))]:
            ok = np.isfinite(M).all(1)
            pl = M[ok].astype(np.int32)
            for k in range(4):     # 4 edges of 30-pt segments
                seg = pl[k * 30:(k + 1) * 30]
                if len(seg) >= 2:
                    cv2.polylines(img, [seg], False, col, 3)
        cv2.imwrite("out/_calib_refit_overlay.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote out/_calib_refit_overlay.jpg (orange=before, green=after)")
except Exception as e:
    print("overlay skipped:", e)
