"""Spherical (equirect / VR180) video stabilization — a "visual gyroscope".

Estimates the per-frame 3-DoF camera rotation (yaw / pitch / roll) from ORB
feature matches between consecutive equirect frames (RANSAC over unit-ray
Procrustes), chains it into an orientation trajectory, and re-projects each
frame back onto the reference orientation with a spherical remap. Used so a
calibration traced once on a reference frame stays valid on shaky clips.

Conventions match spherical_projection.equirect_to_perspective:
  equirect centre (W/2, H/2) = yaw 0, pitch 0; +x = +yaw (right); +pitch = up.
  direction(yaw, pitch) = (sin(yaw)cos(pitch), sin(pitch), cos(yaw)cos(pitch)).
"""

import numpy as np
import cv2


def _dirs_from_pixels(xs, ys, W, H, span, vspan):
    yaw = np.radians((xs / W - 0.5) * span)
    pitch = np.radians((0.5 - ys / H) * vspan)
    cp = np.cos(pitch)
    return np.stack([np.sin(yaw) * cp, np.sin(pitch), np.cos(yaw) * cp], axis=-1)


def _pixels_from_dirs(d, W, H, span, vspan):
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    yaw = np.degrees(np.arctan2(d[..., 0], d[..., 2]))
    pitch = np.degrees(np.arcsin(np.clip(d[..., 1], -1.0, 1.0)))
    return (yaw / span + 0.5) * W, (0.5 - pitch / vspan) * H


def _procrustes(A, B):
    """Rotation R minimising sum ||b_i - R a_i||^2 (rows are unit vectors)."""
    S = A.T @ B
    U, _, Vt = np.linalg.svd(S)
    V = Vt.T
    d = np.sign(np.linalg.det(V @ U.T))
    D = np.diag([1.0, 1.0, d if d != 0 else 1.0])
    return V @ D @ U.T


def euler_from_R(R):
    """(yaw, pitch, roll) degrees of a rotation: yaw +right, pitch +up, roll CW."""
    yaw = np.degrees(np.arctan2(R[0, 2], R[2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(R[1, 2], -1.0, 1.0)))
    roll = np.degrees(np.arctan2(R[1, 0], R[1, 1]))
    return float(yaw), float(pitch), float(roll)


def R_from_euler(yaw_deg, pitch_deg, roll_deg):
    """R with R e_z = direction(yaw, pitch); inverse of euler_from_R."""
    y = np.radians(yaw_deg)
    p = np.radians(-pitch_deg)        # elevation -> internal pitch sign
    r = np.radians(roll_deg)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0],
                   [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)],
                   [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0],
                   [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def _feature_mask(gray, edge_frac=0.04, v_lo=15, v_hi=245):
    """Exclude saturated blobs (floodlights/glare), crushed blacks and the
    degenerate side borders of cropped/fisheye-warped equirect content."""
    h, w = gray.shape[:2]
    m = ((gray > v_lo) & (gray < v_hi)).astype(np.uint8) * 255
    ex = int(w * edge_frac)
    if ex > 0:
        m[:, :ex] = 0
        m[:, w - ex:] = 0
    return m


def estimate_rotation(gray_a, gray_b, span, vspan, down=2, max_corners=1500,
                      fb_max_err=0.5, tol_deg=0.20, refine_tol_deg=0.05,
                      iters=500, seed=0,
                      min_matches=12, min_inliers=10, mask_features=True,
                      **_ignored):
    """Rotation R (b = R a) between two equirect frames (gray or BGR), or None.

    Tracks good corners A->B with subpixel Lucas-Kanade (forward-backward
    checked) — ORB's integer keypoints quantise to ~0.5 px and bias slow drift
    estimates — then RANSAC over unit-ray Procrustes.
    """
    if gray_a.ndim == 3:
        gray_a = cv2.cvtColor(gray_a, cv2.COLOR_BGR2GRAY)
    if gray_b.ndim == 3:
        gray_b = cv2.cvtColor(gray_b, cv2.COLOR_BGR2GRAY)
    h, w = gray_a.shape[:2]
    sa = cv2.resize(gray_a, (w // down, h // down),
                    interpolation=cv2.INTER_AREA) if down > 1 else gray_a
    sb = cv2.resize(gray_b, (w // down, h // down),
                    interpolation=cv2.INTER_AREA) if down > 1 else gray_b
    ma = _feature_mask(sa) if mask_features else None
    pts = cv2.goodFeaturesToTrack(sa, maxCorners=max_corners, qualityLevel=0.01,
                                  minDistance=8, mask=ma, blockSize=7)
    if pts is None or len(pts) < min_matches:
        return None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=crit)
    pb, st, _ = cv2.calcOpticalFlowPyrLK(sa, sb, pts, None, **lk)
    pa2, st2, _ = cv2.calcOpticalFlowPyrLK(sb, sa, pb, None, **lk)
    fb = np.linalg.norm((pa2 - pts).reshape(-1, 2), axis=1)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb <= fb_max_err)
    if int(ok.sum()) < min_matches:
        return None
    pa = pts.reshape(-1, 2)[ok].astype(float)
    pb = pb.reshape(-1, 2)[ok].astype(float)
    if down > 1:                    # downsampled pixel -> full-res coordinate
        pa = (pa + 0.5) * down - 0.5
        pb = (pb + 0.5) * down - 0.5
    A = _dirs_from_pixels(pa[:, 0], pa[:, 1], w, h, span, vspan)
    B = _dirs_from_pixels(pb[:, 0], pb[:, 1], w, h, span, vspan)

    rng = np.random.default_rng(seed)
    tol = np.radians(tol_deg)
    tight = np.radians(refine_tol_deg)
    n = len(A)
    best_inl, best_cnt = None, -1
    for _ in range(iters):
        idx = rng.choice(n, 2, replace=False)
        R = _procrustes(A[idx], B[idx])
        err = np.arccos(np.clip(np.einsum("ij,ij->i", A @ R.T, B), -1.0, 1.0))
        inl = err < tol
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt, best_inl = cnt, inl
    if best_cnt < min_inliers:
        return None
    R = _procrustes(A[best_inl], B[best_inl])
    # tighten: re-fit on the tight cluster around R so slowly moving objects
    # (players) inside the coarse tolerance can't bias the estimate
    for _ in range(3):
        err = np.arccos(np.clip(np.einsum("ij,ij->i", A @ R.T, B), -1.0, 1.0))
        inl = err < tight
        if int(inl.sum()) < min_inliers:
            break
        R = _procrustes(A[inl], B[inl])
    err = np.arccos(np.clip(np.einsum("ij,ij->i", A @ R.T, B), -1.0, 1.0))
    return {"R": R, "inliers": int((err < tight).sum()), "matches": n}


class Stabilizer180:
    """Online stabilizer: feed frames in order, get stabilized frames out.

    mode="anchored": every frame is reprojected onto the reference orientation
    (the first frame passed, or the frame given to anchor()).
    """

    def __init__(self, W, H, span, vspan, down=2, orb_features=4000,
                 tol_deg=0.35, max_step_deg=6.0, interp=cv2.INTER_LINEAR):
        self.W, self.H = int(W), int(H)
        self.span, self.vspan = float(span), float(vspan)
        self.down = int(down)
        self.orb_features = int(orb_features)
        self.tol_deg = float(tol_deg)
        self.max_step_deg = float(max_step_deg)
        self.interp = interp
        self.R_abs = np.eye(3)
        self.prev_gray = None
        self.n_ok = 0
        self.n_fail = 0
        # cached output-pixel rays (continuous coords: integer = pixel centre,
        # same convention as cv2.remap / equirect_to_perspective)
        xs = np.arange(self.W, dtype=np.float32)
        ys = np.arange(self.H, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        d = _dirs_from_pixels(gx, gy, self.W, self.H, self.span, self.vspan)
        self._d_out = d.reshape(-1, 3).astype(np.float32)

    def anchor(self, frame_bgr):
        """Set the reference orientation to this frame (no output)."""
        self.prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.R_abs = np.eye(3)

    def update(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        info = {"ok": True, "inliers": 0, "matches": 0}
        if self.prev_gray is not None:
            res = estimate_rotation(self.prev_gray, gray, self.span, self.vspan,
                                    down=self.down, orb_features=self.orb_features,
                                    tol_deg=self.tol_deg)
            if res is None:
                info["ok"] = False
            else:
                R_step = res["R"]
                info["inliers"], info["matches"] = res["inliers"], res["matches"]
                # sanity: reject implausible single-frame jumps
                v = cv2.Rodrigues(R_step)[0].ravel()
                if np.degrees(np.linalg.norm(v)) > self.max_step_deg:
                    info["ok"] = False
                else:
                    self.R_abs = R_step @ self.R_abs
        if info["ok"]:
            self.n_ok += 1
        else:
            self.n_fail += 1
        self.prev_gray = gray
        yaw, pitch, roll = euler_from_R(self.R_abs)
        info.update({"yaw": yaw, "pitch": pitch, "roll": roll})
        out = self.warp(frame_bgr) if (abs(yaw) + abs(pitch) + abs(roll)) > 1e-4 \
            else frame_bgr
        return out, info

    def warp(self, frame_bgr):
        """Reproject frame onto the reference orientation using R_abs."""
        Rt = self.R_abs.astype(np.float32)
        d_src = self._d_out @ Rt.T                      # R_abs @ u (rows)
        mx, my = _pixels_from_dirs(d_src.astype(np.float64), self.W, self.H,
                                   self.span, self.vspan)
        map_x = mx.reshape(self.H, self.W).astype(np.float32)
        map_y = my.reshape(self.H, self.W).astype(np.float32)
        return cv2.remap(frame_bgr, map_x, map_y, self.interp,
                         borderMode=cv2.BORDER_REPLICATE)


def measure_shake(video_path, span=None, vspan=None, region=None,
                  fisheye_shift=None, start_s=0.0, frames=None, dur_s=None,
                  n_windows=3, frames_per_window=45, down=3,
                  std_thresh=0.08, step_thresh=0.5):
    """Quick jitter probe: estimate frame-to-frame rotation in a few short
    windows and decide whether the clip (or the requested range) is shaky.

    Thresholds from the full-library shake scan: steady clips sit at
    std <= 0.04 deg / max step <= 0.3 deg; real shake >= 0.08 / >= 0.5.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"shaky": False, "error": "cannot open video"}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if frames:
        dur_s = float(frames) / fps
    if dur_s is None:
        dur_s = (total / fps) if total > 0 else 60.0
    from equirect import normalize_frame
    span = float(span) if span is not None else 180.0
    win_std = []
    max_step = 0.0
    n_steps = n_fails = 0
    win = frames_per_window / fps
    hi = start_s + max(0.0, dur_s - win)
    starts = list(np.linspace(start_s, hi, n_windows)) if hi > start_s else [start_s]
    for st in starts:
        cap.set(cv2.CAP_PROP_POS_MSEC, st * 1000.0)
        prev = None
        steps = []
        for _ in range(frames_per_window):
            ok, raw = cap.read()
            if not ok:
                break
            c, _m = normalize_frame(raw, span=span, region=region,
                                    fisheye_shift=fisheye_shift)
            if vspan is None:
                h, w = c.shape[:2]
                vspan = round(min(180.0, max(20.0, 180.0 * h / w)), 2)
            g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                res = estimate_rotation(prev, g, span, vspan, down=down)
                if res is None:
                    n_fails += 1
                else:
                    steps.append(euler_from_R(res["R"]))
            prev = g
        if steps:
            sa = np.asarray(steps)
            win_std.append(float(sa.std(axis=0).max()))
            max_step = max(max_step, float(np.abs(sa).max()))
            n_steps += len(sa)
    cap.release()
    jit = max(win_std) if win_std else 0.0
    shaky = bool(jit > std_thresh or max_step > step_thresh)
    return {"shaky": shaky, "jitter_std": round(jit, 4),
            "max_step": round(max_step, 4), "steps": n_steps,
            "fails": n_fails, "windows": len(win_std),
            "span": span, "vspan": vspan}

