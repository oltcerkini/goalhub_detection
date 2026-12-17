"""Robustness test: does snapping rescue a SLOPPY trace?

Take the Barca trace, degrade it (per-point jitter + smooth drift), solve the
calibration with and without auto_snap, and score how well the projected pitch
sits on the painted lines (paint coverage within +-3 px).
"""
import copy
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from auto_snap import snap_trace, white_line_score, _pitch_mask, _sample
from calib_overlay import geometry_polylines
from spherical_calib import calibration_from_traces

img = cv2.imread("calib/frame_85s.jpg")
wmap = white_line_score(img, _pitch_mask(img))
H, W = img.shape[:2]
wcov = cv2.dilate((wmap > 0.30).astype(np.float32), np.ones((7, 7), np.uint8))

trace = json.load(open("calib/calib_equirect.json", encoding="utf-8"))


def jitter_trace(tr, sigma=6.0, drift=4.0, seed=0):
    """Sloppy hand-drawing: random per-point jitter + slow smooth drift."""
    rng = np.random.default_rng(int(seed))
    out = copy.deepcopy(tr)
    for ln in out["lines"]:
        pts = np.asarray(ln.get("points", []), float)
        if len(pts) < 3 or ln["label"] in ("goal_left", "goal_right"):
            continue
        # smooth drift: low-frequency sinusoids over the curve index
        idx = np.arange(len(pts)) / max(len(pts) - 1, 1)
        ph = rng.uniform(0, 2 * np.pi, 4)
        dx = drift * (np.sin(2 * np.pi * idx + ph[0]) + 0.5 * np.sin(5 * np.pi * idx + ph[1]))
        dy = drift * (np.sin(2 * np.pi * idx + ph[2]) + 0.5 * np.sin(5 * np.pi * idx + ph[3]))
        pts[:, 0] += dx + rng.normal(0, sigma, len(pts))
        pts[:, 1] += dy + rng.normal(0, sigma, len(pts))
        ln["points"] = pts.tolist()
    return out


def trace_on_paint(tr):
    """Fraction of ground-curve trace points that sit on paint (within +-3 px)."""
    vals = []
    for ln in tr["lines"]:
        if ln["label"] not in ("touchline_far", "touchline_near", "goal_line_left",
                               "goal_line_right", "halfway", "centre_circle",
                               "penalty_box_left", "penalty_box_right"):
            continue
        for x, y in ln["points"]:
            if 0 <= x < W and 0 <= y < H:
                v = _sample(wcov, np.array([float(x)]), np.array([float(y)]))
                vals.append(float(v[0]))
    return float(np.mean(np.array(vals) > 0.5)) if vals else 0.0


def paint_coverage(cal):
    polys = geometry_polylines(cal, n=120)
    vals = []
    for lab, pts in polys.items():
        if not pts:
            continue
        arr = np.array(pts, float)
        x, y = arr[:, 0], arr[:, 1]
        m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if m.sum() >= 10:
            vals.append(float(_sample(wcov, x[m], y[m]).mean()))
    return float(np.mean(vals))


def solve(tr, name):
    p = f"out/_rob_{name}.json"
    json.dump(tr, open(p, "w"), indent=1)
    cfg = calibration_from_traces(p)
    json.dump(cfg, open(f"out/_rob_{name}_cal.json", "w"), indent=1)
    return cfg, paint_coverage(cfg)


base_cfg, base_cov = solve(trace, "clean_raw")
print(f"clean raw trace      coverage {base_cov:.3f}  on-paint {trace_on_paint(trace):.2f}")
snapped_clean = snap_trace(trace, img)
cfg, cov = solve(snapped_clean, "clean_snapped")
print(f"clean snapped        coverage {cov:.3f}  on-paint {trace_on_paint(snapped_clean):.2f}  snap {snapped_clean['snapped']}")

for sigma, drift in ((4.0, 3.0), (8.0, 5.0)):
    noisy = jitter_trace(trace, sigma=sigma, drift=drift, seed=sigma)
    cfg_n, cov_n = solve(noisy, f"noisy_{int(sigma)}")
    print(f"noisy(s={sigma},d={drift}) raw     coverage {cov_n:.3f}  on-paint {trace_on_paint(noisy):.2f} valid={cfg_n['quality'].get('valid')}")
    snapped = snap_trace(noisy, img)
    cfg_s, cov_s = solve(snapped, f"noisy_{int(sigma)}_snapped")
    print(f"noisy(s={sigma},d={drift}) snapped coverage {cov_s:.3f}  on-paint {trace_on_paint(snapped):.2f} valid={cfg_s['quality'].get('valid')} snap {snapped['snapped']}")
