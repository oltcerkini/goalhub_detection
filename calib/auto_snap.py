"""Snap a traced calibration curve onto the painted white pitch lines.

Makes calibration easier: the user's pencil trace only has to be roughly on
the line — each sampled trace point is moved along the local curve normal onto
the bright white paint (searched within +-max_shift px), with robust smoothing
so outliers (players' white kits, shoes) are ignored. Goal-frame labels are
never touched (they are 3D objects, not ground paint).

    python calib/auto_snap.py --trace calib/calib_equirect.json \
        --image calib/frame_85s.jpg --out calib/calib_equirect_snapped.json
"""
import argparse
import json

import cv2
import numpy as np

SNAP_LABELS = {"touchline_near", "touchline_far", "goal_line_left",
               "goal_line_right", "halfway", "penalty_box_left",
               "penalty_box_right", "centre_circle"}


def _pitch_mask(img_bgr):
    """Interior of the turf pitch (fills lines/players/holes), sky excluded.

    Turf rule is colour-dominance based so it survives night floodlights and
    dry/yellow grass: G >= B+8 and R >= B+2 (white paint and bright low-sat sky
    fail it), then morphological close + largest region + hole fill."""
    b, g, r = [img_bgr[..., i].astype(np.int16) for i in range(3)]
    v = img_bgr.max(axis=2).astype(np.float32)
    s = 255.0 * (img_bgr.max(axis=2).astype(np.float32)
                 - img_bgr.min(axis=2).astype(np.float32)) / np.maximum(1.0, v)
    turf = ((g >= b + 8) & (r >= b + 2) & (v > 8)
            & ~((v > 170) & (s < 60))).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    closed = cv2.morphologyEx(turf, cv2.MORPH_CLOSE, k)
    # keep the largest connected region, then fill its holes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    if n < 2:
        return np.zeros(turf.shape, np.uint8)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (lab == big).astype(np.uint8) * 255
    # hole fill: flood from border on the inverted image
    ff = region.copy()
    hh, ww = region.shape
    mask = np.zeros((hh + 2, ww + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    return cv2.bitwise_or(region, holes)


def white_line_score(img_bgr, pitch_mask=None):
    """Continuous 'white paint' score in [0,1] (bright vs local grass, low sat)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s, v = hsv[..., 1], hsv[..., 2]
    loc = cv2.medianBlur(hsv[..., 2].astype(np.uint8), 31).astype(np.float32)
    rel = np.clip((v - loc - 10.0) / 40.0, 0.0, 1.0)          # brighter than grass
    desat = np.clip((140.0 - s) / 90.0, 0.0, 1.0)             # white, not turf
    w = rel * desat
    if pitch_mask is not None:
        w = w * (cv2.dilate(pitch_mask, np.ones((9, 9), np.uint8)) > 0)
    return w.astype(np.float32)


def _sample(wmap, xs, ys):
    """Bilinear sample of wmap at float coords (out-of-bounds -> 0)."""
    h, w = wmap.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = xs - x0
    fy = ys - y0
    ok = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    out = np.zeros(len(xs), np.float32)
    x0c = np.clip(x0, 0, w - 2)
    y0c = np.clip(y0, 0, h - 2)
    a = wmap[y0c, x0c]
    b = wmap[y0c, x0c + 1]
    c = wmap[y0c + 1, x0c]
    d = wmap[y0c + 1, x0c + 1]
    val = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    out[ok] = val[ok]
    return out


def snap_points(points, wmap, max_shift=12.0, step=0.5, min_peak=0.35):
    """Move each point along the local normal onto the white paint.

    Returns (new_points, offsets) — offsets are px along the normal (nan when
    no paint was found within max_shift)."""
    pts = np.asarray(points, float)
    n = len(pts)
    if n < 3:
        return pts.copy(), np.full(n, np.nan)
    # tangents from a lightly smoothed curve
    tang = np.gradient(pts, axis=0)
    ln = np.hypot(tang[:, 0], tang[:, 1]) + 1e-6
    tx, ty = tang[:, 0] / ln, tang[:, 1] / ln
    nx, ny = -ty, tx                                   # normal
    ts = np.arange(-max_shift, max_shift + 1e-9, step)
    offs = np.full(n, np.nan)
    for i in range(n):
        xs = pts[i, 0] + ts * nx[i]
        ys = pts[i, 1] + ts * ny[i]
        w = _sample(wmap, xs, ys)
        if w.max() < min_peak:
            continue
        hi = w >= 0.5 * w.max()
        # contiguous group of 'hi' nearest t=0
        groups = []
        j = 0
        while j < len(ts):
            if hi[j]:
                k = j
                while k + 1 < len(ts) and hi[k + 1]:
                    k += 1
                groups.append((j, k))
                j = k + 1
            else:
                j += 1
        if not groups:
            continue
        # prefer a group close to the trace; a group completely within +-3px wins
        def gdist(g):
            a, b = ts[g[0]], ts[g[1]]
            if a <= 0 <= b:
                return 0.0
            return min(abs(a), abs(b))
        g = min(groups, key=gdist)
        a, b = g
        ww = w[a:b + 1]
        offs[i] = float((ts[a:b + 1] * ww).sum() / max(ww.sum(), 1e-6))
    # robust smoothing of offsets along the curve (reject outliers)
    good = np.isfinite(offs)
    if good.sum() >= 3:
        med = float(np.nanmedian(offs))
        # rolling median (window 9) over finite values
        sm = offs.copy()
        for i in range(n):
            lo, hi_ = max(0, i - 4), min(n, i + 5)
            seg = offs[lo:hi_]
            seg = seg[np.isfinite(seg)]
            if len(seg):
                sm[i] = float(np.median(seg))
        out_bad = np.isfinite(offs) & (np.abs(offs - sm) > 4.0)
        offs[out_bad] = sm[out_bad]
        # fill gaps: use the smoothed median so the curve stays near the paint
        # where detection failed only if the median is meaningful (within 4 px)
        offs[~np.isfinite(offs)] = np.where(np.abs(sm[~np.isfinite(offs)]) <= 4.0,
                                            sm[~np.isfinite(offs)], 0.0)
        del med
    offs = np.where(np.isfinite(offs), offs, 0.0)
    new = pts.copy()
    new[:, 0] += offs * nx
    new[:, 1] += offs * ny
    return new, offs


def snap_trace(trace, img_bgr, labels=None, max_shift=12.0):
    """Snap all ground-line curves of a trace dict (in place copy)."""
    labels = SNAP_LABELS if labels is None else labels
    pm = _pitch_mask(img_bgr)
    wmap = white_line_score(img_bgr, pm)
    out = dict(trace)
    out["lines"] = []
    stats = {"snapped_lines": 0, "total_moved": 0, "mean_abs_px": 0.0}
    all_abs = []
    for ln in trace.get("lines", []):
        lab = ln.get("label")
        if lab in labels and len(ln.get("points", [])) >= 3:
            pts = np.asarray(ln["points"], float)
            new, offs = snap_points(pts, wmap, max_shift=max_shift)
            moved = np.hypot(new[:, 0] - pts[:, 0], new[:, 1] - pts[:, 1])
            all_abs.extend(moved.tolist())
            stats["snapped_lines"] += 1
            stats["total_moved"] += int((moved > 0.5).sum())
            out["lines"].append({"label": lab,
                                 "points": [[round(float(x), 1), round(float(y), 1)]
                                            for x, y in new]})
        else:
            out["lines"].append(ln)
    if all_abs:
        stats["mean_abs_px"] = round(float(np.mean(all_abs)), 2)
    out["snapped"] = stats
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="calib/calib_equirect.json")
    ap.add_argument("--image", default="calib/frame_85s.jpg")
    ap.add_argument("--out", default="calib/calib_equirect_snapped.json")
    ap.add_argument("--max-shift", type=float, default=12.0)
    a = ap.parse_args()
    trace = json.load(open(a.trace, encoding="utf-8"))
    img = cv2.imread(a.image)
    res = snap_trace(trace, img, max_shift=a.max_shift)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {res['snapped']}")


if __name__ == "__main__":
    main()
