"""Phase D — goal detection from calibration geometry + ball detections.

No new model: the goal is a vertical plane at the goal line, and the ball's
per-frame ray is intersected with it. "In the mouth" = the intersection lies
within the posts (|z| <= 3.66 m) and under the bar (0 <= y <= 2.44 m). This uses
the ray directly, so it needs NO ground-plane assumption and gives the ball's
height at the goal plane for free.

A goal = the ball transitions from OUTSIDE the mouth to INSIDE it and stays in
for >= `consecutive` sampled frames.
"""

import cv2
import numpy as np

try:                                        # imported as calib.goal_detect
    from .spherical_calib import (GOAL_HALF_WIDTH, GOAL_HEIGHT, PITCH_LEN,
                                  equirect_dir, equirect_to_pitch, rotmat)
except ImportError:                         # run as a script / calib on sys.path
    from spherical_calib import (GOAL_HALF_WIDTH, GOAL_HEIGHT, PITCH_LEN,
                                 equirect_dir, equirect_to_pitch, rotmat)


def pitch3d_to_equirect(pts, pose, W, H, span=180.0, vspan=180.0):
    """3D pitch points (N,3) metres -> equirect pixels (x_eq, y_eq)."""
    P = np.asarray(pose["P"], float)
    R = rotmat(pose["rvec"])
    pts = np.asarray(pts, float).reshape(-1, 3)
    d_p = pts - P[None, :]
    d_p = d_p / np.linalg.norm(d_p, axis=-1, keepdims=True)
    d_e = d_p @ R
    yaw = np.degrees(np.arctan2(d_e[..., 0], d_e[..., 2]))
    pit = np.degrees(np.arcsin(np.clip(d_e[..., 1], -1, 1)))
    return (yaw / span + 0.5) * W, (0.5 - pit / vspan) * H


def goal_line_x(side, length=PITCH_LEN):
    return (-length / 2) if side == "left" else (length / 2)


def goal_frame_3d(side, length=PITCH_LEN):
    """4 goal-frame corners (post bases + post tops) in metres."""
    x = goal_line_x(side, length)
    hw, h = GOAL_HALF_WIDTH, GOAL_HEIGHT
    return np.array([[x, 0, -hw], [x, 0, hw], [x, h, -hw], [x, h, hw]], float)


def goal_frame_equirect(pose, side, W, H, span=180.0, vspan=180.0):
    """Project the goal frame into equirect pixels: bases, tops, crossbar."""
    base_l, base_r, top_l, top_r = goal_frame_3d(side)
    b_l = pitch3d_to_equirect(base_l, pose, W, H, span, vspan)
    b_r = pitch3d_to_equirect(base_r, pose, W, H, span, vspan)
    t_l = pitch3d_to_equirect(top_l, pose, W, H, span, vspan)
    t_r = pitch3d_to_equirect(top_r, pose, W, H, span, vspan)
    cross = []
    for f in np.linspace(0, 1, 24):
        p = (1 - f) * np.array([goal_line_x(side), GOAL_HEIGHT, -GOAL_HALF_WIDTH]) \
            + f * np.array([goal_line_x(side), GOAL_HEIGHT, GOAL_HALF_WIDTH])
        cross.append(pitch3d_to_equirect(p, pose, W, H, span, vspan))
    return {"base_left": b_l, "base_right": b_r, "top_left": t_l, "top_right": t_r,
            "crossbar": np.array(cross)}


def ray_plane_point(x_eq, y_eq, pose, plane_x, W, H, span=180.0, vspan=180.0):
    """Intersect the pixel's ray with the vertical plane x = plane_x.

    Returns (y_m, z_m) on the plane, or (nan, nan) if the ray is parallel or
    the plane is behind the camera."""
    P = np.asarray(pose["P"], float)
    R = rotmat(pose["rvec"])
    d = equirect_dir(x_eq, y_eq, W, H, span, vspan) @ R.T
    dx = d[..., 0]
    ok = np.abs(dx) > 1e-9
    t = np.where(ok, (plane_x - P[0]) / np.where(ok, dx, 1.0), np.nan)
    t = np.where(t > 1e-6, t, np.nan)
    y = P[1] + t * d[..., 1]
    z = P[2] + t * d[..., 2]
    return y, z


def in_mouth(y, z, hw=GOAL_HALF_WIDTH, h=GOAL_HEIGHT):
    return (np.abs(z) <= hw) & (y >= 0.0) & (y <= h)


def detect_goals(trail, pose, side, W, H, span=180.0, vspan=180.0, consecutive=3):
    """trail: list of (x_eq, y_eq, frame_idx, conf) in equirect pixels (any order).

    Returns a list of events: dicts with the run's start/end frame, peak conf,
    the mean (y,z) at the goal plane, and the ball's equirect position.
    """
    px = goal_line_x(side)
    seq = sorted(trail, key=lambda t: t[2])
    states = []
    for x, y_, f, c in seq:
        # crossing + width from the GROUND position (valid for a grounded ball)
        xm, zm = equirect_to_pitch(x, y_, pose, W, H, span, vspan)
        xm, zm = float(np.ravel(xm)[0]), float(np.ravel(zm)[0])
        near = np.isfinite(xm) and abs(xm - px) <= 3.0
        # lateral width from the GROUND position (correct for a grounded ball on
        # either side of the line); ray-plane lateral is only valid ON the plane.
        wide = (not np.isfinite(zm)) or abs(zm) > GOAL_HALF_WIDTH
        # height from the ray's intersection with the goal plane
        yapp, zapp = ray_plane_point(x, y_, pose, px, W, H, span, vspan)
        yapp = float(np.ravel(yapp)[0])
        high = (not np.isfinite(yapp)) or not (0.0 <= yapp <= GOAL_HEIGHT)
        inside = near and not wide and not high
        states.append((f, bool(inside), yapp, zm, float(c), x, y_))

    events, run = [], []
    for st in states:
        if st[1]:
            run.append(st)
        elif run:
            if len(run) >= consecutive:
                events.append(_event(run))
            run = []
    if len(run) >= consecutive:
        events.append(_event(run))
    return events


def goal_mouth_polygon(pose, side, W, H, span=180.0, vspan=180.0):
    """Projected goal mouth (posts + crossbar) as a 4-gon in pixel space."""
    gf = goal_frame_equirect(pose, side, W, H, span, vspan)
    return np.array([np.ravel(gf["base_left"]), np.ravel(gf["base_right"]),
                     np.ravel(gf["top_right"]), np.ravel(gf["top_left"])], float)


def in_goal_mouth_px(x, y, poly, inset_frac=0.10):
    """Is (x, y) inside the goal mouth, shrunk 10% toward its centre?"""
    c = poly.mean(0)
    p = (c + (poly - c) * (1.0 - inset_frac)).astype(np.float32)
    return cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0


def detect_goals_px(trail, pose, side, W, H, span=180.0, vspan=180.0,
                    consecutive=6, depth_gate_m=15.0, inset_frac=0.10):
    """Pixel-space goal rule: the ball enters the projected mouth and stays.

    Lateral position and height come from the goal-mouth POLYGON (robust at the
    far goal, where ground-metre projections graze the pitch). A loose depth gate
    stops a far ball that merely lines up with the mouth. trail: detected points
    only, as (x_eq, y_eq, frame_idx, conf).
    """
    poly = goal_mouth_polygon(pose, side, W, H, span, vspan)
    px = goal_line_x(side)
    seq = sorted(trail, key=lambda z: z[2])
    states = []
    for x, y, f, c in seq:
        xm, zm = equirect_to_pitch(x, y, pose, W, H, span, vspan)
        xm = float(np.ravel(xm)[0])
        near = np.isfinite(xm) and abs(xm - px) <= depth_gate_m
        inside = near and in_goal_mouth_px(x, y, poly, inset_frac)
        yapp, zapp = ray_plane_point(x, y, pose, px, W, H, span, vspan)
        states.append((f, bool(inside), float(np.ravel(yapp)[0]),
                       float(np.ravel(zapp)[0]), float(c), x, y))
    events, run = [], []
    for st in states:
        if st[1]:
            run.append(st)
        elif run:
            if len(run) >= consecutive:
                events.append(_event(run))
            run = []
    if len(run) >= consecutive:
        events.append(_event(run))
    return events


def detect_goal_entries(trail, pose, side, W, H, span=180.0, vspan=180.0, fps=24.0,
                        crossing_band_m=8.0, max_gap_s=0.6, max_cross_px_s=1200.0,
                        min_approach_px_s=20.0, dedupe_s=6.0, height_m=None,
                        ground_tol_m=0.25):
    """Goal = the ball CROSSES the goal-line plane, judged AT the crossing.

    The ball's lateral/height are only correct via the ray-plane intersection
    exactly where the ball is at the plane; before/behind, that intersection is a
    projection and can sit inside the mouth for a wide ball (or outside for a
    real goal). So bracket each sign change of (ground x - goal line) with two
    near-line samples (within `crossing_band_m`), interpolate the ray-plane (y, z)
    to the crossing instant, and accept it as a goal iff that point is inside the
    posts and under the bar. Requiring a plausible approach speed rejects a
    stationary false positive drifting across the line due to pixel noise.
    trail: detected points only, as (x_eq, y_eq, frame_idx, conf).
    """
    px = goal_line_x(side)
    hgt = GOAL_HEIGHT if height_m is None else height_m
    P = []
    for x, y, f, c in sorted(trail, key=lambda z: z[2]):
        xm, _ = equirect_to_pitch(x, y, pose, W, H, span, vspan)
        ya, za = ray_plane_point(x, y, pose, px, W, H, span, vspan)
        P.append({"t": f / fps, "x": float(x), "y": float(y), "c": float(c),
                  "xm": float(np.ravel(xm)[0]), "ya": float(np.ravel(ya)[0]),
                  "za": float(np.ravel(za)[0])})

    raw = []
    for a, b in zip(P, P[1:]):
        da, db = a["xm"] - px, b["xm"] - px
        if not (np.isfinite(da) and np.isfinite(db)
                and abs(da) <= crossing_band_m and abs(db) <= crossing_band_m):
            continue
        if da == 0 or da * db > 0:          # no sign change between them
            continue
        # only count a crossing INTO the goal (pitch -> behind), not a ball coming
        # back out. Left goal sits at -x (pitch on +x); right goal at +x.
        inward = (da > 0 > db) if side == "left" else (da < 0 < db)
        if not inward:
            continue
        fr = (px - a["xm"]) / (b["xm"] - a["xm"])
        if not (0.0 <= fr <= 1.0):
            continue
        z = a["za"] + fr * (b["za"] - a["za"])
        yv = a["ya"] + fr * (b["ya"] - a["ya"])
        tc = a["t"] + fr * (b["t"] - a["t"])
        # a grounded ball's ray-plane height floats around 0; allow a little
        # below-ground slack so rounding does not reject it
        if not (np.isfinite(z) and np.isfinite(yv)
                and abs(z) <= GOAL_HALF_WIDTH and -ground_tol_m <= yv <= hgt):
            continue
        # motion is judged on the crossing BRACKET itself: a re-acquire jump can
        # put two samples either side of the line with a huge gap/speed — that is
        # not a ball crossing. A real crossing must be a smooth, plausible step.
        gap = b["t"] - a["t"]
        if gap <= 1e-3 or gap > max_gap_s:
            continue
        cross_speed = np.hypot(b["x"] - a["x"], b["y"] - a["y"]) / gap
        if cross_speed > max_cross_px_s or cross_speed < min_approach_px_s:
            continue
        raw.append({"side": side, "t_start": tc, "t_end": tc, "n_frames": 1,
                    "inside_frac": 1.0, "approach_px_s": cross_speed,
                    "max_conf": max(a["c"], b["c"]),
                    "mean_y_m": yv, "mean_z_m": z, "ball_eq": (a["x"], a["y"])})

    raw.sort(key=lambda e: e["t_start"])
    events = []
    for e in raw:                            # the FIRST inward crossing is the goal
        if events and e["t_start"] - events[-1]["t_start"] < dedupe_s:
            continue
        events.append(e)
    return events


def predict_occluded_goal(trail, pose, side, W, H, span=180.0, vspan=180.0, fps=24.0,
                          fit_window_s=1.0, max_predict_s=3.5, min_pts=5,
                          min_speed_px_s=15.0, max_speed_px_s=1500.0,
                          max_fit_resid_px=22.0, width_margin_m=0.30,
                          max_gap_m=14.0, ground_tol_m=0.30, dt=0.04):
    """Goal by TRAJECTORY when the ball vanishes into the crowd before the line.

    `trail` must be the CLEAN detected points only (the ball is not sitting on a
    player), i.e. the segment that ends when the ball becomes occluded in the
    goal-mouth scrum. A constant-velocity fit in PIXEL space (robust, since far
    pixels are measured directly) is extrapolated forward; the instant the ball's
    GROUND x reaches the goal line is the crossing. The ray-plane (y, z) is read
    AT that instant — the only place that intersection is geometrically valid —
    so the mouth test is done exactly at the plane.

    Returns 0 or 1 events (same shape as detect_goal_entries, plus method/gap
    fields). The caller is responsible for the occlusion context and the verified
    goal box: this function only answers 'if it kept going, would it score?'.
    """
    px = goal_line_x(side)
    good = []
    for x, y, f, c in sorted(trail, key=lambda z: z[2]):
        xm, zm = equirect_to_pitch(x, y, pose, W, H, span, vspan)
        if np.isfinite(xm) and np.isfinite(zm):
            good.append({"t": f / fps, "x": float(x), "y": float(y), "c": float(c),
                         "xm": float(np.ravel(xm)[0])})
    if len(good) < min_pts:
        return []

    # the last clean sample must still be on the PITCH side of the line, and not
    # so far away that the extrapolation is pure guesswork.
    xm_last = good[-1]["xm"]
    on_pitch_side = xm_last < px if side == "right" else xm_last > px
    if not on_pitch_side or abs(xm_last - px) > max_gap_m:
        return []

    t_last = good[-1]["t"]
    win = [p for p in good if p["t"] >= t_last - fit_window_s]
    if len(win) < min_pts:
        win = good[-min_pts:]
    t = np.array([p["t"] for p in win])
    X = np.array([p["x"] for p in win])
    Y = np.array([p["y"] for p in win])
    tmean, tc = t.mean(), t - t.mean()
    A = np.vstack([np.ones_like(tc), tc]).T
    (ax, bx), *_ = np.linalg.lstsq(A, X, rcond=None)
    (ay, by), *_ = np.linalg.lstsq(A, Y, rcond=None)
    resid = float(np.sqrt(np.mean((X - (ax + bx * tc)) ** 2 + (Y - (ay + by * tc)) ** 2)))
    if not np.isfinite(resid) or resid > max_fit_resid_px:
        return []
    speed = float(np.hypot(bx, by))                      # pixel/s
    if not (min_speed_px_s <= speed <= max_speed_px_s):
        return []

    def at(tt):
        return ax + bx * (tt - tmean), ay + by * (tt - tmean)

    def ground_x(tt):
        xx, yy = at(tt)
        xm, _ = equirect_to_pitch(xx, yy, pose, W, H, span, vspan)
        return float(np.ravel(xm)[0])

    # sweep forward for the inward crossing of ground-x across the goal line
    prev_t = prev_d = None
    cross = None
    for tt in np.arange(t_last, t_last + max_predict_s + 1e-9, dt):
        xm = ground_x(tt)
        if not np.isfinite(xm):
            prev_t = prev_d = None
            continue
        d = xm - px
        if prev_d is not None and prev_d != 0.0 and prev_d * d < 0:
            inward = (prev_d < 0 < d) if side == "right" else (prev_d > 0 > d)
            if inward:
                fr = -prev_d / (d - prev_d)              # fraction to d==0
                cross = prev_t + fr * (tt - prev_t)
                break
        prev_t, prev_d = tt, d
    if cross is None:
        return []

    xx, yy = at(cross)
    ya, za = ray_plane_point(xx, yy, pose, px, W, H, span, vspan)
    ya, za = float(np.ravel(ya)[0]), float(np.ravel(za)[0])
    if not (np.isfinite(za) and abs(za) <= GOAL_HALF_WIDTH - width_margin_m):
        return []
    if not (np.isfinite(ya) and -ground_tol_m <= ya <= GOAL_HEIGHT):
        return []
    return [{"side": side, "method": "trajectory",
             "t_start": float(cross), "t_end": float(cross), "n_frames": len(win),
             "inside_frac": 1.0, "approach_px_s": speed,
             "max_conf": float(max(p["c"] for p in win)),
             "mean_y_m": ya, "mean_z_m": za,
             "ball_eq": (good[-1]["x"], good[-1]["y"]),
             "predict_gap_s": round(float(cross - t_last), 3),
             "predict_gap_m": round(float(abs(xm_last - px)), 2),
             "fit_resid_px": round(resid, 2)}]


def predict_occluded_goal_px(trail, mouth_poly, side=None, fps=24.0, fit_window_s=1.0,
                             max_predict_s=1.6, min_pts=5, min_speed_px_s=40.0,
                             max_speed_px_s=1500.0, max_fit_resid_px=6.0,
                             max_accel_px_s2=6000.0, tol_px=14.0, dt=0.02):
    """Goal by TRAJECTORY in PIXEL space against the goal-mouth polygon.

    Use this at the far goal, where metre-space geometry is ill-conditioned: a
    grazing fisheye ray makes the ground/plane lateral position swing by metres
    for a few-pixel shift. The measured pixel path of a clean, fast, coherent
    ball approach is reliable, so we fit its motion, extrapolate a short horizon,
    and confirm the moment it reaches the goal-mouth polygon — i.e. the ball
    arriving at the mouth, after which the crowd occludes it.

    Motion model: constant-velocity by default, upgraded to constant-ACCELERATION
    (physics) when the trajectory is clearly curved and the acceleration is
    physically plausible — this carries looping / bouncing / airborne shots that a
    straight line would miss, while still refusing nonsense accelerations.

    `trail` must be CLEAN high-confidence detections only (not on a player), the
    approach segment ending when the ball becomes occluded. `mouth_poly` is the
    projected goal-mouth quad (calibration or paint-anchored). Returns 0/1 events.
    """
    P = [{"t": f / fps, "x": float(x), "y": float(y), "c": float(c)}
         for x, y, f, c in sorted(trail, key=lambda z: z[2])]
    if len(P) < min_pts:
        return []
    t_last = P[-1]["t"]
    win = [p for p in P if p["t"] >= t_last - fit_window_s]
    if len(win) < min_pts:
        win = P[-min_pts:]
    t = np.array([p["t"] for p in win])
    X = np.array([p["x"] for p in win])
    Y = np.array([p["y"] for p in win])
    tmean = t.mean()
    tc = t - tmean

    def _fit(vals, deg):
        M = np.vstack([tc ** k for k in range(deg + 1)]).T
        coef, *_ = np.linalg.lstsq(M, vals, rcond=None)
        res = float(np.sqrt(np.mean((vals - M @ coef) ** 2)))
        return coef, res

    # constant-velocity first; upgrade to constant-ACCELERATION (physics) only for
    # a real curve with a plausible acceleration (curved / looping / airborne shot).
    cx, rx = _fit(X, 1)
    cy, ry = _fit(Y, 1)
    deg = 1
    if len(win) >= 7:
        cx2, rx2 = _fit(X, 2)
        cy2, ry2 = _fit(Y, 2)
        accel = float(np.hypot(2 * cx2[2], 2 * cy2[2]))     # px/s^2
        if accel <= max_accel_px_s2 and np.hypot(rx2, ry2) < 0.95 * np.hypot(rx, ry):
            cx, cy, rx, ry, deg = cx2, cy2, rx2, ry2, 2
    resid = float(np.hypot(rx, ry))
    if not np.isfinite(resid) or resid > max_fit_resid_px:
        return []
    speed = float(np.hypot(cx[1], cy[1]))                   # initial pixel/s
    if not (min_speed_px_s <= speed <= max_speed_px_s):
        return []

    def at(tt):
        dtm = tt - tmean
        return (sum(cx[k] * dtm ** k for k in range(deg + 1)),
                sum(cy[k] * dtm ** k for k in range(deg + 1)))

    poly = np.asarray(mouth_poly, np.float32)
    for tt in np.arange(t_last + dt, t_last + max_predict_s + 1e-9, dt):
        xx, yy = at(tt)
        sd = cv2.pointPolygonTest(poly, (float(xx), float(yy)), True)
        if sd >= -tol_px:                 # inside, or within the calibration tolerance
            bx_l, by_l = at(t_last)
            return [{"side": side, "method": "trajectory_px", "motion_deg": deg,
                     "t_start": float(tt), "t_end": float(tt), "n_frames": len(win),
                     "inside_frac": 1.0, "approach_px_s": speed,
                     "max_conf": float(max(p["c"] for p in win)),
                     "mean_y_m": None, "mean_z_m": None,
                     "ball_eq": (float(bx_l), float(by_l)),
                     "predict_gap_s": round(float(tt - t_last), 3),
                     "fit_resid_px": round(resid, 2),
                     "mouth_signed_px": round(float(sd), 1),
                     "entry_px": (float(xx), float(yy))}]
    return []


def fast_approach_segment(pts, fps=24.0, vmin_px_s=80.0, min_run=4,
                          max_gap_s=0.5, max_speed_px_s=1500.0):
    """Trailing FAST, coherent run of clean detections toward the goal mouth.

    `pts`: clean high-confidence detections only, as (t, x, y, conf). The ball's
    approach is fast; once it reaches the crowd the trail collapses to slow drift
    near the box (still confidently detected, so confidence alone won't stop it).
    So an approach is the run of consecutive-frame steps >= `vmin_px_s`; we take
    the LAST such run of at least `min_run` steps. Its end is the occlusion onset
    — feed it to predict_occluded_goal_px to test the mouth entry. Returns the
    segment as a list of (t, x, y, conf), or None.
    """
    P = sorted([(float(t), float(x), float(y), float(c)) for (t, x, y, c) in pts],
               key=lambda z: z[0])
    if len(P) < min_run + 1:
        return None
    runs, cur = [], []
    for i in range(len(P) - 1):
        dt = P[i + 1][0] - P[i][0]
        dpx = float(np.hypot(P[i + 1][1] - P[i][1], P[i + 1][2] - P[i][2]))
        s = dpx / dt if dt > 1e-3 else 0.0
        if dt <= max_gap_s and vmin_px_s <= s <= max_speed_px_s:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    for r in reversed(runs):
        if len(r) >= min_run:
            return [P[i] for i in range(r[0], r[-1] + 2)]
    return None


def _event(run):
    ys = np.array([r[2] for r in run]); zs = np.array([r[3] for r in run])
    cf = np.array([r[4] for r in run])
    return {"frame_start": run[0][0], "frame_end": run[-1][0], "n_frames": len(run),
            "mean_y_m": float(ys.mean()), "mean_z_m": float(zs.mean()),
            "max_conf": float(cf.max()),
            "ball_eq": (run[len(run) // 2][5], run[len(run) // 2][6])}


def detect_shots_px(trail, pose, side, W, H, span=180.0, vspan=180.0, fps=24.0,
                    clean_conf=0.5, vmin_px_s=80.0, min_run=4, max_gap_s=0.5,
                    max_speed_px_s=1500.0, max_predict_s=1.6):
    """Shot on target = any fast coherent ball run whose extrapolated path
    reaches the goal mouth (saved, scored, or beaten by the keeper alike).

    Unlike fast_approach_segment (last run only, used by the goal rule), this
    enumerates EVERY fast run in the trail and asks predict_occluded_goal_px
    whether the path reaches the mouth polygon.  trail: (x, y, frame, conf).
    """
    clean = sorted([(f / fps, float(x), float(y), float(c))
                    for x, y, f, c in trail if c >= clean_conf],
                   key=lambda z: z[0])
    if len(clean) < min_run + 1:
        return []
    runs, cur = [], []
    for i in range(len(clean) - 1):
        dt = clean[i + 1][0] - clean[i][0]
        dpx = float(np.hypot(clean[i + 1][1] - clean[i][1],
                             clean[i + 1][2] - clean[i][2]))
        s = dpx / dt if dt > 1e-3 else 0.0
        if dt <= max_gap_s and vmin_px_s <= s <= max_speed_px_s:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    if not runs:
        return []
    poly = goal_mouth_polygon(pose, side, W, H, span, vspan)
    events = []
    for r in runs:
        if len(r) < min_run:
            continue
        seg = clean[r[0]: r[-1] + 2]
        tr = [(x, y, int(round(t * fps)), c) for (t, x, y, c) in seg]
        ev = predict_occluded_goal_px(tr, poly, side=side, fps=fps,
                                      max_predict_s=max_predict_s)
        if not ev:
            continue
        e = ev[0]
        e["run_start_s"] = float(seg[0][0])
        e["run_end_s"] = float(seg[-1][0])
        events.append(e)
    return events


# ---- synthetic self-test -------------------------------------------------- #
def _trail_from_3d(pts, pose, W, H, span, frames, noise=0.0, seed=0, vspan=180.0):
    rng = np.random.default_rng(seed)
    xs, ys = pitch3d_to_equirect(np.asarray(pts, float), pose, W, H, span, vspan)
    out = []
    for x, y, f in zip(np.ravel(xs), np.ravel(ys), frames):
        if np.isfinite(x) and 0 <= x < W and 0 <= y < H:
            out.append((float(x + rng.normal(0, noise)), float(y + rng.normal(0, noise)),
                        int(f), 0.3))
    return out


def synthetic_test(W=3401, H=1586, span=180.0, verbose=True):
    P = np.array([26.0, 9.5, -58.0])
    pose = {"P": P, "rvec": np.radians([18.0, 62.0, 7.0])}
    side = "right"
    xg = goal_line_x(side)
    f = np.arange(0, 40)

    cases = {}
    # 1) rolling into the goal mouth (z=0, on the ground)
    cases["roll-in (z=0)"] = np.stack([np.linspace(xg - 12, xg + 6, len(f)),
                                       np.zeros(len(f)), np.zeros(len(f))], 1)
    # 2) wide: crosses the line but outside the posts (z=8)
    cases["wide (z=8m)"] = np.stack([np.linspace(xg - 12, xg + 6, len(f)),
                                     np.zeros(len(f)), np.full(len(f), 8.0)], 1)
    # 3) over the bar: airborne at 3.5 m when crossing
    cases["over bar (y=3.5m)"] = np.stack([np.linspace(xg - 12, xg + 6, len(f)),
                                           np.full(len(f), 3.5), np.zeros(len(f))], 1)
    # 4) far away on the pitch, never near the goal
    cases["far away"] = np.stack([np.linspace(-10, 5, len(f)), np.zeros(len(f)),
                                  np.zeros(len(f))], 1)

    if verbose:
        print("Phase D synthetic goal detection (right goal, 3.66m half-width, 2.44m bar):")
    results = {}
    for name, pts in cases.items():
        trail = _trail_from_3d(pts, pose, W, H, span, f)
        ev = detect_goals(trail, pose, side, W, H, span, consecutive=3)
        results[name] = len(ev)
        if verbose:
            detail = ""
            if ev:
                e = ev[0]
                detail = (f"  frames {e['frame_start']}-{e['frame_end']} "
                          f"(n={e['n_frames']}, y={e['mean_y_m']:.2f}m z={e['mean_z_m']:.2f}m)")
            print(f"  {name:18s} -> {len(ev)} goal event(s){detail}")
    want = {"roll-in (z=0)": True, "wide (z=8m)": False,
            "over bar (y=3.5m)": False, "far away": False}
    ok = all((results[k] > 0) == want[k] for k in want)
    if verbose:
        print(f"  {'PASS' if ok else 'FAIL'}  (expected: roll-in yes, others no)")
    return {"results": results, "pass": ok}


if __name__ == "__main__":
    synthetic_test()
