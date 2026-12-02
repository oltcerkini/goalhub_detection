"""Refit pose/spans to boundary trace + interior clicked points (centre spot,
centre circle, penalty spots). Interior points pin the depth/scale that the
boundary-only fit couldn't. Writes out/_calib_refit2.json + overlay."""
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

cal = json.loads(Path("out/_calib_v2_anchor.json").read_text())
trace = json.loads(Path("calib/calib_equirect.json").read_text())
cp = json.loads(Path("out/calib_points.json").read_text())["points"]
W, H = trace["size"]
pd = cal.get("pitch") or {}
L2 = float(pd.get("length", 105.0)) / 2.0
Wp2 = float(pd.get("width", 68.0)) / 2.0

# boundary trace points
T = []
for ln in trace.get("lines", []):
    if ln.get("label") in {"touchline_far", "touchline_near",
                            "goal_line_left", "goal_line_right"} and ln.get("points"):
        T.extend(ln["points"])
T = np.asarray(T, float)

P0 = np.array(cal["camera_pose"]["position_m"], float)
R0 = np.array(cal["camera_pose"]["rotation_vector"], float)
S0, V0 = float(cal.get("span_deg", 180.0)), float(cal.get("vspan_deg", 180.0))
x0 = np.concatenate([P0, R0, [S0, V0]])


def proj(pts3, params):
    pose = {"P": params[0:3], "rvec": params[3:6]}
    xs, ys = pitch3d_to_equirect(np.asarray(pts3, float), pose, W, H, params[6], params[7])
    return np.stack([np.ravel(xs), np.ravel(ys)], 1)


# ---- assign model features to clicked points (nearest initial projection) ----
cclick = {p["label"]: np.array([p["x"], p["y"]]) for p in cp}
circle_models = np.array([(9.15, 0, 0), (-9.15, 0, 0), (0, 0, 9.15), (0, 0, -9.15)])
pen_models = np.array([(-41.5, 0, 0), (41.5, 0, 0)])
circ_proj = proj(circle_models, x0)
pen_proj = proj(pen_models, x0)
pairs = [(cclick["center_spot"], np.array([0.0, 0, 0]))]
used = set()
for lab in ["circle_top", "circle_right", "circle_bottom", "circle_left"]:
    q = cclick[lab]
    cand = [(np.hypot(*(circ_proj[i] - q)), i) for i in range(4) if i not in used]
    _, i = min(cand)
    used.add(i)
    pairs.append((q, circle_models[i]))
used = set()
for lab in ["penalty_left", "penalty_right"]:
    q = cclick[lab]
    cand = [(np.hypot(*(pen_proj[i] - q)), i) for i in range(2) if i not in used]
    _, i = min(cand)
    used.add(i)
    pairs.append((q, pen_models[i]))
C_q = np.array([p[0] for p in pairs])
C_m = np.array([p[1] for p in pairs])
print("interior assignments:")
for (q, m), p in zip(pairs, cp):
    print(f"  {p['label']:13s} click=({q[0]:.0f},{q[1]:.0f}) -> pitch=({m[0]}, {m[2]})")

# model perimeter for boundary chamfer
def perimeter(n=30):
    xs, zs = np.linspace(-L2, L2, n), np.linspace(-Wp2, Wp2, n)
    out = [(x, 0, -Wp2) for x in xs] + [(L2, 0, z) for z in zs]
    out += [(x, 0, Wp2) for x in xs[::-1]] + [(-L2, 0, z) for z in zs[::-1]]
    return np.array(out, float)


Mper = perimeter()
Ttree = cKDTree(T)


def objective(params):
    Pi = proj(C_m, params)
    if not np.isfinite(Pi).all():
        return 1e6
    err_int = float(np.mean(np.linalg.norm(Pi - C_q, axis=1) ** 2))
    Pb = proj(Mper, params)
    ok = np.isfinite(Pb).all(1)
    if ok.sum() < 0.7 * len(Pb):
        return 1e6
    d, _ = Ttree.query(Pb[ok])
    cham = float(d.mean())
    return err_int + 0.5 * cham


before = objective(x0)
res = minimize(objective, x0, method="Powell",
               bounds=list(zip(P0 - 20, P0 + 20)) +
                      list(zip(R0 - np.radians(20), R0 + np.radians(20))) +
                      [(S0 - 25, S0 + 25), (V0 - 30, V0 + 30)],
               options={"maxiter": 6000, "xtol": 1e-4, "ftol": 1e-4})
x = res.x
Pi = proj(C_m, x)
int_px = float(np.mean(np.linalg.norm(Pi - C_q, axis=1)))
print(f"objective {before:.1f} -> {res.fun:.1f}   interior-pt mean err {int_px:.1f}px")
print(f"  dP={np.round(x[0:3]-P0,2)} dRvec_deg={np.round(np.degrees(x[3:6]-R0),2)} "
      f"span {S0:.1f}->{x[6]:.1f} vspan {V0:.1f}->{x[7]:.1f}")

cal2 = json.loads(Path("out/_calib_v2_anchor.json").read_text())
cal2["camera_pose"]["position_m"] = [round(float(v), 4) for v in x[0:3]]
cal2["camera_pose"]["rotation_vector"] = [round(float(v), 6) for v in x[3:6]]
cal2["span_deg"] = round(float(x[6]), 4)
cal2["vspan_deg"] = round(float(x[7]), 4)
cal2["refit"] = {"interior_px": round(int_px, 2), "objective": round(float(res.fun), 1)}
Path("out/_calib_refit2.json").write_text(json.dumps(cal2, indent=1))
print("wrote out/_calib_refit2.json")

# overlay on reference frame
try:
    from goal_anchor import resolve_reference
    ref, _ = resolve_reference(cal, "out/_calib_v2_anchor.json")
    img = cv2.resize(ref, (W, H))
    for M, col in [(proj(Mper, x0), (0, 165, 255)), (proj(Mper, x), (0, 235, 0))]:
        ok = np.isfinite(M).all(1)
        pl = M[ok].astype(np.int32)
        for k in range(4):
            seg = pl[k * 30:(k + 1) * 30]
            if len(seg) >= 2:
                cv2.polylines(img, [seg], False, col, 3)
    for q in C_q:                                  # clicked interior points
        cv2.drawMarker(img, (int(q[0]), int(q[1])), (0, 0, 255), cv2.MARKER_CROSS, 26, 3)
    for p in proj(C_m, x):                         # refit projection of those
        cv2.circle(img, (int(p[0]), int(p[1])), 12, (0, 255, 255), 3)
    cv2.imwrite("out/_calib_refit2_overlay.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote out/_calib_refit2_overlay.jpg (orange=before-green=after boundary; red crosses=clicked, yellow=refit)")
except Exception as e:
    print("overlay skipped:", e)
