"""EXPERIMENT (negative) — automatic interior-point refit of the calibration.

Idea: the trace-only solve is under-determined in the mid/far field; add the
detected painted centre circle (translate+scale grid search, see
exp_snap_circle.py) as 5 interior correspondences and re-run the
refit_calibration2.py-style Powell refit (interior squared error + 0.5 *
boundary chamfer).

Result on the Barca 85 s trace (2026-12-17): the refit converges (interior
0.9 px, far touchline 744 vs 741 px, circle on the painted circle) BUT it
breaks the near touchline by 103 px and the goal lines by ~16 px — the painted
interior and boundary features conflict under the equirect model, and the
interior term wins.  The earlier manual refit2 was the same failure (its near
touchline is ~730 px off the trace, which is why swapping it in broke goal
detection).  The trace solve's compromise (near 8.8, goals 4.3/4.4, halfway
1.8 px, far 34 px) is the honest balance.  Not adopted.

    python scripts/exp_auto_refit.py <cal.json> <trace.json> <frame.jpg> <out.json>
"""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path.insert(0, "calib")
sys.path.insert(0, ".")
from exp_snap_circle import detect_circle                              # noqa: E402
from calib_overlay import geometry_polylines                           # noqa: E402
from spherical_calib import pitch_to_equirect, pitch_geometry          # noqa: E402


def _proj(pose, W, H, span, vspan, xm, zm):
    ex, ey = pitch_to_equirect(np.asarray(xm, float), np.asarray(zm, float),
                               pose, W, H, span, vspan)
    return np.stack([np.ravel(ex), np.ravel(ey)], 1)


def auto_refit(cal, trace, img, r_circle=None, verbose=True):
    """cal: traced calibration dict; trace: snapped trace dict; img: frame."""
    W, H = int(cal["image_size"][0]), int(cal["image_size"][1])
    dims = cal.get("pitch") or {}
    R = float(r_circle if r_circle is not None else dims.get("circle_r", 9.15))
    # keep the search window tight: a wide window lets the flattened top arc
    # slide onto the parallel far-touchline band and score higher than the circle
    det = detect_circle(cal, img, dx_range=(-60, 61, 4), dy_range=(-70, 71, 4))
    # model compass features; the detected painted circle is the model circle
    # shifted by (dx, dy) and scaled by s about the projected centre spot, so
    # each compass correspondence is the transformed model projection
    models = {"spot": (0.0, 0.0), "cx+": (R, 0.0), "cx-": (-R, 0.0),
              "cz+": (0.0, R), "cz-": (0.0, -R)}
    pose0 = {"P": np.array(cal["camera_pose"]["position_m"], float),
             "rvec": np.array(cal["camera_pose"]["rotation_vector"], float)}
    S0, V0 = float(cal["span_deg"]), float(cal["vspan_deg"])
    proj0 = {k: _proj(pose0, W, H, S0, V0, xm, zm)[0] for k, (xm, zm) in models.items()}
    c0 = proj0["spot"]
    s, dx, dy = det["scale"], det["dx"], det["dy"]
    pairs = []
    for k, m in models.items():
        q = c0 + np.array([dx, dy]) + s * (proj0[k] - c0)
        pairs.append((q, m))
    if verbose:
        for (q, m), nm in zip(pairs, models):
            print(f"  {nm:5s} ({q[0]:7.1f},{q[1]:6.1f}) -> ({m[0]:.2f},{m[1]:.2f})")
    C_q = np.array([p[0] for p in pairs])
    C_m = np.array([p[1] for p in pairs])

    # boundary trace points (outer rectangle + halfway)
    T = []
    for ln in trace.get("lines", []):
        if ln.get("label") in ("touchline_far", "touchline_near",
                               "goal_line_left", "goal_line_right", "halfway"):
            T.extend([[p[0], p[1]] for p in ln.get("points", [])
                      if 0 <= p[0] < W and 0 <= p[1] < H])
    T = np.asarray(T, float)
    Ttree = cKDTree(T)

    geom = pitch_geometry(dims)
    L2 = float(dims.get("length", 105.0)) / 2.0
    Wp2 = float(dims.get("width", 68.0)) / 2.0

    def perimeter(n=30):
        xs, zs = np.linspace(-L2, L2, n), np.linspace(-Wp2, Wp2, n)
        out = [(x, Wp2) for x in xs] + [(L2, z) for z in zs]
        out += [(x, -Wp2) for x in xs[::-1]] + [(-L2, z) for z in zs[::-1]]
        return np.array(out, float)

    Mper = perimeter()

    def objective(p):
        pose = {"P": p[:3], "rvec": p[3:6]}
        sp, vs = float(p[6]), float(p[7])
        Pi = _proj(pose, W, H, sp, vs, C_m[:, 0], C_m[:, 1])
        if not np.isfinite(Pi).all():
            return 1e6
        err_int = float(np.mean(np.linalg.norm(Pi - C_q, axis=1) ** 2))
        Pb = _proj(pose, W, H, sp, vs, Mper[:, 0], Mper[:, 1])
        ok = np.isfinite(Pb).all(1)
        if ok.sum() < 0.7 * len(Pb):
            return 1e6
        d, _ = Ttree.query(Pb[ok])
        return err_int + 0.5 * float(d.mean())

    x0 = np.concatenate([pose0["P"], pose0["rvec"], [S0, V0]])
    bnd = (list(zip(pose0["P"] - 20, pose0["P"] + 20))
           + list(zip(pose0["rvec"] - np.radians(20), pose0["rvec"] + np.radians(20)))
           + [(S0 - 25, S0 + 25), (V0 - 30, V0 + 30)])
    res = minimize(objective, x0, method="Powell", bounds=bnd,
                   options={"maxiter": 6000, "xtol": 1e-4, "ftol": 1e-4})
    x = res.x
    Pi = _proj({"P": x[:3], "rvec": x[3:6]}, W, H, x[6], x[7], C_m[:, 0], C_m[:, 1])
    int_px = float(np.mean(np.linalg.norm(Pi - C_q, axis=1)))
    out = json.loads(json.dumps(cal))
    out["camera_pose"]["position_m"] = [float(v) for v in x[:3]]
    out["camera_pose"]["rotation_vector"] = [float(v) for v in x[3:6]]
    out["span_deg"] = float(x[6])
    out["vspan_deg"] = float(x[7])
    out["auto_refit"] = {"interior_px": round(int_px, 2),
                         "objective": round(float(res.fun), 1),
                         "circle_score": round(float(det["score"]), 3)}
    if verbose:
        print(f"  refit: objective {objective(x0):.1f} -> {res.fun:.1f}  "
              f"interior {int_px:.1f} px  span {x[6]:.1f} vspan {x[7]:.1f}")
    return out


def main():
    cal_p, tr_p, img_p, out_p = sys.argv[1:5]
    cal = json.load(open(cal_p))
    trace = json.load(open(tr_p))
    img = cv2.imread(img_p)
    out = auto_refit(cal, trace, img)
    json.dump(out, open(out_p, "w"), indent=1)
    print("wrote", out_p)


if __name__ == "__main__":
    main()
