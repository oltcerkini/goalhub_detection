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
