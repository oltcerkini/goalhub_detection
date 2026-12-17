"""EXPERIMENT (negative) — zero-click calibration by photometric fit.

Fit the projected pitch (pose + spans) directly to the white-paint map +
turf mask. Measured on the Barca frame (2026-12-17):
  * differential evolution over 8 params collapses into degenerate
    "compressed-pitch" poses (camera grazing the horizon, pitch squashed
    into a band along the white track edge) that outscore plausible
    calibrations under every objective tried: mean paint along curves,
    turf coverage / hull area, mask-F1, tangent-aligned paint score;
  * local refinement (Nelder-Mead/Powell) from canonical sideline seeds
    stays near the seed and cannot fix misaligned circles;
  * seed ranking picked an off-pitch solution on a later frame (100s).
The traced + auto_snap path stays the calibration method. A future
zero-click attempt should extract the lines first (DP/snake tracking of
the painted curves) and hand them to the existing solver.

    python scripts/exp_auto_propose.py --image calib/frame_85s.jpg --out out/_auto.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "calib"))
from auto_snap import _pitch_mask, white_line_score          # noqa: E402
from spherical_calib import (DEFAULT_PITCH, pitch_geometry,  # noqa: E402
                             rvec_from_matrix, rotmat)

# params: x, h, z (m), yaw, pitch, roll (deg), span, vspan (deg)
BOUNDS = [(-70, 70), (1.2, 30.0), (-70, 70),
          (-180, 180), (-55, 10), (-35, 35),
          (90, 180), (25, 105)]


def _dir(yaw_deg, pit_deg):
    y, p = np.radians(yaw_deg), np.radians(pit_deg)
    return np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])


def pose_from_params(prm):
    x, h, z, yaw, pit, roll, _span, _vspan = prm
    f = _dir(yaw, pit)
    r = np.cross([0.0, 1.0, 0.0], f)
    r /= max(np.linalg.norm(r), 1e-9)
    u = np.cross(f, r)
    R = np.stack([r, u, f], axis=1) @ rotmat([0.0, 0.0, np.radians(roll)])
    return {"P": np.array([x, h, z], float), "rvec": rvec_from_matrix(R)}


def params_from_pose(P, rvec, span, vspan):
    R = rotmat(rvec)
    f = R[:, 2]
    yaw = np.degrees(np.arctan2(f[0], f[2]))
    pit = np.degrees(np.arcsin(np.clip(f[1], -1, 1)))
    r0 = np.cross([0.0, 1.0, 0.0], f)
    r0 /= max(np.linalg.norm(r0), 1e-9)
    u0 = np.cross(f, r0)
    R0 = np.stack([r0, u0, f], axis=1)
    roll = np.degrees(np.arctan2((R0.T @ R)[1, 0], (R0.T @ R)[0, 0]))
    return [float(P[0]), float(P[1]), float(P[2]), float(yaw), float(pit),
            float(roll), float(span), float(vspan)]


def _samples_of(spec, n):
    if spec[0] == "segment":
        a, b = np.asarray(spec[1], float), np.asarray(spec[2], float)
        return a + np.linspace(0, 1, n)[:, None] * (b - a)
    if spec[0] == "circle":
        c, r = np.asarray(spec[1], float), float(spec[2])
        ang = np.linspace(0, 2 * np.pi, n)
        return np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)], 1)
    pts = np.asarray(spec[1], float)
    per = max(2, n // len(pts))
    segs = [pts[i:i + 2] for i in range(len(pts) - 1)]
    return np.vstack([a + np.linspace(0, 1, per)[:, None] * (b - a)
                      for a, b in segs])


def _sample_bilinear(m, xs, ys):
    h, w = m.shape[:2]
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    ok = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    fx = np.clip(xs - x0, 0, 1)
    fy = np.clip(ys - y0, 0, 1)
    x0c = np.clip(x0, 0, w - 2)
    y0c = np.clip(y0, 0, h - 2)
    a = m[y0c, x0c]; b = m[y0c, x0c + 1]
    c = m[y0c + 1, x0c]; d = m[y0c + 1, x0c + 1]
    v = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    return v, ok


def _project(pts_m, pose, W, H, span, vspan):
    """pitch ground (N,2) -> equirect px + in-frame mask."""
    P = pose["P"]
    R = rotmat(pose["rvec"])
    g = np.zeros((len(pts_m), 3))
    g[:, 0] = pts_m[:, 0]
    g[:, 2] = pts_m[:, 1]
    d = g - P
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    de = d @ R                                   # row-vector form of R^T d
    yaw = np.degrees(np.arctan2(de[:, 0], de[:, 2]))
    pit = np.degrees(np.arcsin(np.clip(de[:, 1], -1, 1)))
    x = (yaw / span + 0.5) * W
    y = (0.5 - pit / vspan) * H
    ok = (np.abs(yaw) <= span * 0.5) & (np.abs(pit) <= vspan * 0.5)
    return x, y, ok


class PitchFitter:
    def __init__(self, img_bgr, dims=None, scale=2, thr=0.25, tol=5):
        self.W0, self.H0 = img_bgr.shape[1], img_bgr.shape[0]
        img = img_bgr
        if scale != 1:
            img = cv2.resize(img_bgr, (self.W0 // scale, self.H0 // scale),
                             interpolation=cv2.INTER_AREA)
        self.W, self.H = img.shape[1], img.shape[0]
        self.dims = dict(DEFAULT_PITCH)
        self.dims.update(dims or {})
        pm = _pitch_mask(img)
        wmap = white_line_score(img, pm)
        self.paint = ((wmap > thr) & (pm > 0)).astype(np.uint8)
        self.paint_total = int(self.paint.sum())
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (tol, tol))
        self.k = k
        self.paint_d = cv2.dilate(self.paint, k)
        self.turf = cv2.GaussianBlur((pm > 0).astype(np.float32), (0, 0), 2.0)
        geom = pitch_geometry(self.dims)
        self.curves = {lab: _samples_of(spec, 140) for lab, spec in geom.items()}
        hl, hw = self.dims["length"] / 2, self.dims["width"] / 2
        gx, gz = np.meshgrid(np.linspace(-hl, hl, 43), np.linspace(-hw, hw, 29))
        self.grid = np.stack([gx.ravel(), gz.ravel()], 1)

    def _line_mask(self, prm):
        pose = pose_from_params(prm)
        span, vspan = prm[6], prm[7]
        W, H = self.W, self.H
        M = np.zeros((H, W), np.uint8)
        gap = 0.04 * W
        for pts in self.curves.values():
            x, y, ok = _project(pts, pose, W, H, span, vspan)
            run = []
            prev = None
            for xx, yy, good in zip(x, y, ok):
                if not good or not (0 <= xx < W and 0 <= yy < H):
                    prev = None
                    continue
                q = (int(round(xx)), int(round(yy)))
                if prev is not None and abs(q[0] - prev[0]) < gap and abs(q[1] - prev[1]) < gap:
                    run.append(q)
                else:
                    if len(run) > 1:
                        cv2.polylines(M, [np.array(run, np.int32)], False, 1, 1)
                    run = [q]
                prev = q
            if len(run) > 1:
                cv2.polylines(M, [np.array(run, np.int32)], False, 1, 1)
        return M

    def terms(self, prm):
        """-> (F1, precision, recall, turf_in). F1 compares the projected line
        mask with the paint mask in BOTH directions: the lines must lie on
        paint (precision) and the painted lines must be explained (recall)."""
        M = self._line_mask(prm)
        Mp = int(M.sum())
        if Mp < 20 or self.paint_total < 20:
            return 0.0, 0.0, 0.0, 0.0
        prec = float((M & self.paint_d).sum()) / Mp
        rec = float((self.paint & cv2.dilate(M, self.k)).sum()) / self.paint_total
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        pose = pose_from_params(prm)
        gx, gy, gok = _project(self.grid, pose, self.W, self.H, prm[6], prm[7])
        tv, tin = _sample_bilinear(self.turf, gx, gy)
        cin = float(tv[gok & tin].mean()) if (gok & tin).any() else 0.0
        return f1, prec, rec, cin

    def score(self, prm):
        f1, _p, _r, cin = self.terms(prm)
        return f1 * (0.5 + 0.5 * cin)


def fit(img_bgr, dims=None, scale=2, bounds=None, maxiter=120, popsize=12,
        seed=0, verbose=True):
    from scipy.optimize import differential_evolution, minimize
    ft = PitchFitter(img_bgr, dims=dims, scale=scale)
    bounds = bounds or BOUNDS

    def cost(p):
        return -ft.score(p)

    res = differential_evolution(cost, bounds, maxiter=maxiter, popsize=popsize,
                                 seed=seed, tol=1e-4, mutation=(0.5, 1.0),
                                 recombination=0.7, polish=False, init="sobol")
    best = res.x
    # local polished re-search in a shrinking box around the DE winner
    for frac in (0.15, 0.05):
        box = [(max(lo, b - frac * (hi - lo)), min(hi, b + frac * (hi - lo)))
               for b, (lo, hi) in zip(best, bounds)]
        r2 = minimize(cost, best, method="Nelder-Mead",
                      options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-4})
        cand = np.clip(r2.x, [b[0] for b in bounds], [b[1] for b in bounds])
        if cost(cand) < cost(best):
            best = cand
        bounds = box
    if verbose:
        f1, prec, rec, cin = ft.terms(best)
        print(f"  auto-propose: F1={f1:.3f} prec={prec:.3f} rec={rec:.3f} "
              f"turf_in={cin:.3f} score={-cost(best):.3f}")
    return best, ft


def calibration_dict(prm, img_size, dims=None, source_image=None):
    pose = pose_from_params(prm)
    d = dict(DEFAULT_PITCH)
    d.update(dims or {})
    R = rotmat(pose["rvec"])
    return {
        "version": 2,
        "projection": "equirect",
        "span_deg": float(prm[6]),
        "vspan_deg": float(prm[7]),
        "image_size": [int(img_size[0]), int(img_size[1])],
        "content_region": None,
        "source_image": source_image,
        "pitch": d,
        "camera_pose": {"position_m": [float(v) for v in pose["P"]],
                        "rotation_vector": [float(v) for v in pose["rvec"]],
                        "R": [[float(v) for v in row] for row in R]},
        "traced_features": {"labels": ["auto_proposed"], "points_per_label": {}},
        "quality": {"med_px": None, "valid": True, "corners_in_frame": None,
                    "source": "auto_propose"},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="out/_auto_cal.json")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--maxiter", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    img = cv2.imread(a.image)
    best, _ = fit(img, scale=a.scale, maxiter=a.maxiter, seed=a.seed)
    cal = calibration_dict(best, (img.shape[1], img.shape[0]),
                           source_image=Path(a.image).name)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(cal, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
