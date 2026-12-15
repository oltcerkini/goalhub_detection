"""Convert raw dual-fisheye SBS 180 video (e.g. PASC "VR180" uploads) to equirect.

Each eye of an SBS file is a circular fisheye covering the forward hemisphere
(180 deg). We unproject one eye (left) to a 180x180 equirect (square: equal deg/px
horizontally and vertically), assuming an equidistant fisheye (r ~ theta). The
output matches the pipeline's convention: x = (yaw/180+0.5)*W, y = (0.5-pitch/180)*H.

  maps = fisheye_maps(eye_bgr, out_w=1600)      # precompute once per clip
  eq   = cv2.remap(eye, maps[0], maps[1], cv2.INTER_LINEAR)
"""
import cv2
import numpy as np


def eye_from_raw(raw, layout=None):
    from equirect import detect_layout, de_stereo
    layout = layout or detect_layout(raw)
    return de_stereo(raw, layout), layout


def is_dual_fisheye(raw):
    """True for a fisheye 180 file: SBS stereo or mono single eye whose eye image
    is near-square/portrait (equirect SBS/VR180 eyes are ~2:1)."""
    try:
        eye, layout = eye_from_raw(raw)
    except Exception:
        return False
    if layout not in ("sbs", "mono"):
        return False
    return (eye.shape[1] / max(1, eye.shape[0])) < 1.2


def detect_circle(eye_bgr):
    g = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2GRAY)
    m = (g > 12).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8),
                         iterations=2)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        h, w = eye_bgr.shape[:2]
        return w / 2.0, h / 2.0, min(w, h) / 2.0 * 0.97
    c = max(cnts, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    return float(cx), float(cy), float(r)


def fisheye_maps(eye_bgr, out_w=1600, circle=None):
    """Build remap coordinates from one fisheye eye to a square 180x180 equirect."""
    h, w = eye_bgr.shape[:2]
    cx, cy, R = circle or detect_circle(eye_bgr)
    out_h = out_w
    u = (np.arange(out_w, dtype=np.float32) + 0.5) / out_w * np.pi - np.pi / 2
    v = np.pi / 2 - (np.arange(out_h, dtype=np.float32) + 0.5) / out_h * np.pi
    yaw = u[None, :]           # (1, W)  radians, -pi/2..pi/2
    pit = v[:, None]           # (H, 1)  radians, +pi/2..-pi/2
    cp = np.cos(pit)
    X = cp * np.sin(yaw)       # right
    Y = np.broadcast_to(np.sin(pit), (out_h, out_w))   # up
    Z = cp * np.cos(yaw)       # forward
    theta = np.arccos(np.clip(Z, -1.0, 1.0))
    r = R * (theta / (np.pi / 2.0))
    s = np.hypot(X, Y)
    s = np.where(s < 1e-6, 1.0, s)
    ud, vd = X / s, -Y / s
    mx = (cx + r * ud).astype(np.float32)
    my = (cy + r * vd).astype(np.float32)
    return mx, my, out_w, circle or (cx, cy, R)


def convert_frame(raw, maps, layout=None):
    eye, _ = eye_from_raw(raw, layout)
    mx, my = maps[0], maps[1]
    out_w = maps[2]
    return cv2.remap(eye, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# ---------------------------------------------------------------------------
# Perspective tiles from a full-frame (anamorphic) fisheye eye.
# Model: eye covers the forward hemisphere; ray angle theta -> normalized radius
# theta/(pi/2) scaled to half-width (x) / half-height (y).  A tile looking at
# world (yaw0, pitch0) is rendered with a pinhole camera (fov_h) exactly the
# same way the equirect pipeline's tile_equirect builds its 1920x1080 tiles.
# ---------------------------------------------------------------------------
def fisheye_tile_maps(eye_shape, yaw0, pitch0, fov_h=60.0, out_w=1920, out_h=1080):
    h, w = eye_shape[:2]
    cx, cy, rx, ry = w / 2.0, h / 2.0, w / 2.0, h / 2.0
    f = (out_w / 2.0) / np.tan(np.radians(fov_h / 2.0))
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    xc = (xx - (out_w - 1) / 2.0) / f
    yc = -(yy - (out_h - 1) / 2.0) / f
    zc = np.ones_like(xc)
    n = np.sqrt(xc * xc + yc * yc + zc * zc)
    xc, yc, zc = xc / n, yc / n, zc / n
    y0, p0 = np.radians(yaw0), np.radians(pitch0)
    F = np.array([np.cos(p0) * np.sin(y0), np.sin(p0), np.cos(p0) * np.cos(y0)],
                 np.float32)
    R = np.array([np.cos(y0), 0.0, -np.sin(y0)], np.float32)
    U = np.cross(F, R)
    X = xc * R[0] + yc * U[0] + zc * F[0]
    Y = xc * R[1] + yc * U[1] + zc * F[1]
    Z = xc * R[2] + yc * U[2] + zc * F[2]
    theta = np.arccos(np.clip(Z, -1.0, 1.0))
    s = np.hypot(X, Y)
    s = np.where(s < 1e-6, 1.0, s)
    rho = theta / (np.pi / 2.0)
    mx = (cx + rx * rho * (X / s)).astype(np.float32)
    my = (cy + ry * rho * (-Y / s)).astype(np.float32)
    return mx, my


def tile_grid_dirs(yaws=(-55.0, 0.0, 55.0), pitches=(-45.0, -15.0, 15.0, 45.0)):
    return [(y, p) for p in pitches for y in yaws]


def render_tile(eye, maps):
    return cv2.remap(eye, maps[0], maps[1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# ---------------------------------------------------------------------------
# Full equirect conversion (for running the pipeline/app on fisheye clips).
# Produces a square 180x180 equirect (equal deg/px both axes) using the same
# anamorphic equidistant fisheye model as the tile renderer.
# ---------------------------------------------------------------------------
_EQ_CACHE = {}


def equirect_maps(eye_shape, out_w=2400, vspan_deg=120.0, pitch_shift_deg=0.0):
    """Output equirect: yaw spans the full 180 deg over out_w, pitch spans
    vspan_deg (centred on the horizon) over out_h = out_w*vspan/180. Matches the
    pipeline convention x=(yaw/180+.5)W, y=(.5-pitch/vspan)H (vspan=_auto_vspan).
    pitch_shift_deg rotates the sampled scene vertically (camera tilt)."""
    key = (int(eye_shape[0]), int(eye_shape[1]), int(out_w), float(vspan_deg),
           round(float(pitch_shift_deg), 3))
    if key in _EQ_CACHE:
        return _EQ_CACHE[key]
    h, w = eye_shape[:2]
    cx, cy, rx, ry = w / 2.0, h / 2.0, w / 2.0, h / 2.0
    out_h = int(round(out_w * vspan_deg / 180.0))
    yaw = (((np.arange(out_w, dtype=np.float32) + 0.5) / out_w - 0.5)
           * np.pi)[None, :]
    vs = np.radians(vspan_deg)
    pit = (vs / 2.0 - (np.arange(out_h, dtype=np.float32) + 0.5)
           / out_h * vs + np.radians(pitch_shift_deg))[:, None]
    cp = np.cos(pit)
    X = cp * np.sin(yaw)
    Y = np.broadcast_to(np.sin(pit), (out_h, out_w))
    Z = cp * np.cos(yaw)
    theta = np.arccos(np.clip(Z, -1.0, 1.0))
    s = np.hypot(X, Y)
    s = np.where(s < 1e-6, 1.0, s)
    rho = theta / (np.pi / 2.0)
    mx = (cx + rx * rho * (X / s)).astype(np.float32)
    my = (cy + ry * rho * (-Y / s)).astype(np.float32)
    _EQ_CACHE[key] = (mx, my)
    return mx, my


def to_equirect(eye_bgr, out_w=2400, vspan_deg=120.0, pitch_shift_deg=0.0):
    mx, my = equirect_maps(eye_bgr.shape, out_w, vspan_deg, pitch_shift_deg)
    return cv2.remap(eye_bgr, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


_AUTO_SHIFT = {}
_CLIP_SHIFT_CACHE = {}


def _turf_top_row(eq):
    hsv = cv2.cvtColor(eq, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    H, W = h.shape
    band = slice(W // 2 - 300, W // 2 + 300)
    turf = (h[:, band] >= 18) & (h[:, band] <= 100) &            (s[:, band] > 25) & (v[:, band] > 70)
    frac = turf.mean(axis=1)
    win = 25
    sm = np.convolve(frac, np.ones(win) / win, mode="valid")
    rows = np.where(sm >= 0.9)[0]
    return int(rows.min()) if len(rows) else int(H * 0.4)


def estimate_shift_eye(eye_bgr, out_w=2400, vspan_deg=120.0, target_top_deg=2.0):
    """Vertical shift so the field's top row sits at target_top_deg (per frame)."""
    eq = to_equirect(eye_bgr, out_w, vspan_deg, 0.0)
    y = _turf_top_row(eq)
    H = eq.shape[0]
    p_top = (0.5 - y / H) * vspan_deg
    return float(np.clip(p_top - target_top_deg, -20.0, 35.0))


def clip_pitch_shift(video_path, out_w=2400, vspan_deg=120.0, n_frames=10,
                     target_top_deg=2.0):
    """Deterministic clip-level vertical shift (median over n_frames evenly
    spread through the file). The app's trace frame and every pipeline frame
    must use the SAME shift, so compute it from the file, not the frame."""
    key = (str(video_path), int(out_w), float(vspan_deg))
    if key in _CLIP_SHIFT_CACHE:
        return _CLIP_SHIFT_CACHE[key]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if N <= 0:
        cap.release()
        return None
    ys, H = [], None
    for k in range(n_frames):
        fi = int(N * (k + 0.5) / n_frames)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, raw = cap.read()
        if not ok:
            continue
        try:
            eye, _ = eye_from_raw(raw)
        except Exception:
            continue
        if eye.shape[1] / max(1, eye.shape[0]) >= 1.2:
            continue
        eq = to_equirect(eye, out_w, vspan_deg, 0.0)
        ys.append(_turf_top_row(eq))
        H = eq.shape[0]
    cap.release()
    if not ys or H is None:
        return None
    p_top = (0.5 - float(np.median(ys)) / H) * vspan_deg
    sh = float(np.clip(p_top - target_top_deg, -20.0, 35.0))
    _CLIP_SHIFT_CACHE[key] = sh
    return sh


def to_equirect_auto(eye_bgr, out_w=2400, vspan_deg=120.0, target_top_deg=2.0,
                     shift_deg=None):
    """Convert with vertical re-centering. Pass the clip-level shift when known
    (preferred); otherwise estimate from this frame (cached per eye shape)."""
    if shift_deg is None:
        key = (int(eye_bgr.shape[0]), int(eye_bgr.shape[1]), int(out_w),
               float(vspan_deg))
        shift = _AUTO_SHIFT.get(key)
        if shift is None:
            shift = estimate_shift_eye(eye_bgr, out_w, vspan_deg, target_top_deg)
            _AUTO_SHIFT[key] = shift
    else:
        shift = float(shift_deg)
    return to_equirect(eye_bgr, out_w, vspan_deg, shift)
