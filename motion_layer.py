"""Motion layer — camera-motion compensation + per-track motion score + play hull.

No calibration needed. Per frame:
  1. Estimate the background homography (prev -> cur) with GoodFeaturesToTrack +
     Lucas-Kanade optical flow + RANSAC (BoT-SORT GMC pattern).
  2. Per tracked player box:
       - `diff`: fraction of changed pixels in the body region after warping the
         previous frame into the current one (strong for near/large players);
       - `speed`: ground-point speed (px/s) over the last ~0.5 s in a
         camera-compensated (anchor) coordinate frame (works for far/tiny boxes
         where per-frame frame-diff is sub-pixel).
     A seated spectator / standing staff member scores ~0 on both; a running
     player scores high on at least one.
  3. `play_hull(fidx)`: convex hull (equirect px) of the ground points of the
     recently moving tracks — the active play region. A static track outside the
     hull (+ margin) is off-pitch (seats, bench, corner staff, assistant refs)
     and can be dropped without a pitch trace.
"""

from collections import defaultdict, deque

import cv2
import numpy as np


class MotionLayer:
    def __init__(self, W, H, work_w=1200, diff_thr=14, history=45,
                 min_inliers=25, speed_static=4.0, diff_static=0.05,
                 min_hist=12, min_span_s=0.4, hull_history=30,
                 hull_margin_frac=0.06, anchor_reset_frames=150):
        self.W, self.H = int(W), int(H)
        self.ww = int(work_w)
        self.wh = int(round(work_w * H / max(W, 1)))
        self.sx = self.ww / float(W)
        self.sy = self.wh / float(H)
        self.diff_thr = diff_thr
        self.min_inliers = min_inliers
        self.speed_static = speed_static
        self.diff_static = diff_static
        self.min_hist = min_hist
        self.min_span_s = min_span_s
        self.hull_margin_frac = hull_margin_frac
        self.anchor_reset_frames = anchor_reset_frames
        self.prev_gray = None
        self.last_H = np.eye(3)        # equipx coords, prev -> cur
        self.last_cam_shift = (0.0, 0.0)
        self._H_acc = np.eye(3)        # anchor -> cur (equirect px)
        self._anchor_fidx = None
        self._traj = {}                # tid -> deque[(fidx, x_anchor, y_anchor)]
        self._diff = defaultdict(lambda: deque(maxlen=history))
        self._static_hist = defaultdict(lambda: deque(maxlen=30))
        self._ever_moved = {}
        self.ever_move_speed = 25.0
        self.ever_move_diff = 0.08
        self.confirm_frac = 0.7
        self._moving_pts = deque(maxlen=hull_history)
        self._hull = None
        self._hull_fidx = None

    # ---- camera motion ------------------------------------------------------ #
    def _gray_work(self, frame_bgr):
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if g.shape[1] != self.ww or g.shape[0] != self.wh:
            g = cv2.resize(g, (self.ww, self.wh), interpolation=cv2.INTER_AREA)
        return g

    def _estimate_h(self, prev, cur):
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=300, qualityLevel=0.01,
                                      minDistance=12, blockSize=7)
        if pts is None or len(pts) < self.min_inliers:
            return np.eye(3)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None,
                                              winSize=(21, 21), maxLevel=3)
        if nxt is None or st is None:
            return np.eye(3)
        ok = st.reshape(-1) == 1
        if int(ok.sum()) < self.min_inliers:
            return np.eye(3)
        p0 = pts.reshape(-1, 2)[ok]
        p1 = nxt.reshape(-1, 2)[ok]
        H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
        if H is None or inl is None or int(inl.sum()) < self.min_inliers:
            return np.eye(3)
        return H

    # ---- per-frame update --------------------------------------------------- #
    def update(self, frame_bgr, fidx, tracks, fps=30.0):
        """tracks: list of {"id", "bbox"} in equirect px.
        Returns {tid: {"diff": frac, "speed": px/s, "static": bool, "n": n}}.
        """
        cur = self._gray_work(frame_bgr)
        out = {}
        if self.prev_gray is None:
            self.prev_gray = cur
            self._anchor_fidx = fidx
            return out
        Hw = self._estimate_h(self.prev_gray, cur)          # work coords
        S = np.array([[self.sx, 0, 0], [0, self.sy, 0], [0, 0, 1]], float)
        H = np.linalg.inv(S) @ Hw @ S                       # equirect coords
        self.last_H = H
        self.last_cam_shift = (float(H[0, 2]), float(H[1, 2]))
        if fidx - self._anchor_fidx > self.anchor_reset_frames:
            # re-anchor: old history is in the old anchor frame; drop it
            self._traj.clear()
            self._anchor_fidx = fidx
            self._H_acc = np.eye(3)
        self._H_acc = H @ self._H_acc
        try:
            Hinv = np.linalg.inv(self._H_acc)
        except np.linalg.LinAlgError:
            Hinv = np.eye(3)
            self._H_acc = np.eye(3)
            self._anchor_fidx = fidx

        prev_w = cv2.warpPerspective(self.prev_gray, Hw,
                                     (self.ww, self.wh),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        diff = cv2.absdiff(cur, prev_w)
        diff = cv2.GaussianBlur(diff, (5, 5), 0)
        moved = (diff > self.diff_thr).astype(np.uint8)
        moved = cv2.dilate(moved, np.ones((3, 3), np.uint8))

        moving_pts_now = []
        for p in tracks:
            tid = p["id"]
            x1, y1, x2, y2 = p["bbox"]
            h = y2 - y1
            bx1 = int((x1 + 0.15 * (x2 - x1)) * self.sx)
            bx2 = int((x2 - 0.15 * (x2 - x1)) * self.sx)
            by1 = int((y1 + 0.30 * h) * self.sy)
            by2 = int(y2 * self.sy)
            bx1, bx2 = max(0, bx1), min(self.ww, bx2)
            by1, by2 = max(0, by1), min(self.wh, by2)
            if bx2 - bx1 >= 2 and by2 - by1 >= 2:
                frac = float(moved[by1:by2, bx1:bx2].mean())
            else:
                frac = 0.0
            self._diff[tid].append(frac)
            dm = float(np.median(self._diff[tid]))

            # ground point -> anchor coordinates
            gx, gy = (x1 + x2) / 2.0, y2
            v = Hinv @ np.array([gx, gy, 1.0])
            ax, ay = float(v[0] / v[2]), float(v[1] / v[2])
            tr = self._traj.setdefault(tid, deque(maxlen=200))
            tr.append((fidx, ax, ay))
            speed = 0.0
            vx_c = vy_c = 0.0
            if len(tr) >= 5:
                # compare the median position ~0.5 s ago vs ~now (denoised: box
                # jitter of 1-2 px over a few frames must not read as motion)
                t_now = tr[-1][0]
                hist_list = list(tr)
                back = [e for e in hist_list if t_now - e[0] >= 12]
                if back:
                    # take the block around the 0.5 s reference
                    t_ref = back[-1][0]
                    ref_blk = [e for e in hist_list if abs(e[0] - t_ref) <= 2]
                    now_blk = hist_list[-3:]
                    rx_ = float(np.median([e[1] for e in ref_blk]))
                    ry_ = float(np.median([e[2] for e in ref_blk]))
                    nx_ = float(np.median([e[1] for e in now_blk]))
                    ny_ = float(np.median([e[2] for e in now_blk]))
                    dt = max((t_now - t_ref) / max(fps, 1.0), 1e-3)
                    speed = float(np.hypot(nx_ - rx_, ny_ - ry_) / dt)
                    vx_a = (nx_ - rx_) / dt
                    vy_a = (ny_ - ry_) / dt
                    try:
                        vv = self._H_acc[:2, :2] @ np.array([vx_a, vy_a])
                        vx_c, vy_c = float(vv[0]), float(vv[1])
                    except Exception:
                        vx_c, vy_c = vx_a, vy_a
            span_s = ((tr[-1][0] - tr[0][0]) / max(fps, 1.0)) if tr else 0.0
            large = h >= 60
            static = (len(tr) >= self.min_hist and span_s >= self.min_span_s
                      and speed < self.speed_static and dm < self.diff_static)
            # large near boxes: box-jitter shows up as a few px of ground-point
            # speed, while the frame diff stays 0 — trust the diff for them
            if (large and len(tr) >= self.min_hist
                    and span_s >= self.min_span_s and dm < self.diff_static):
                static = True
            self._static_hist[tid].append(1 if static else 0)
            # "ever moved" (permanently disqualifies the static-confirmed flag):
            # large boxes use the diff only (their ground-point jitter spikes the
            # speed); small boxes use a clearly-above-noise speed
            if dm >= self.ever_move_diff or (not large and speed >= self.ever_move_speed):
                self._ever_moved[tid] = True
            hist = self._static_hist[tid]
            confirmed = (len(tr) >= self.min_hist
                         and float(np.mean(hist)) >= self.confirm_frac
                         and not self._ever_moved.get(tid, False))
            out[tid] = {"diff": round(dm, 4), "speed": round(speed, 2),
                        "vx": round(vx_c, 2), "vy": round(vy_c, 2),
                        "static": bool(static),
                        "static_confirmed": bool(confirmed), "n": len(tr)}
            if not static and (speed >= 2.0 * self.speed_static
                               or dm >= 2.0 * self.diff_static):
                moving_pts_now.append((ax, ay))

        # play hull from recently moving ground points (anchor coords -> cur)
        for ax, ay in moving_pts_now:
            v = self._H_acc @ np.array([ax, ay, 1.0])
            self._moving_pts.append((float(v[0] / v[2]), float(v[1] / v[2])))
        pts = list(self._moving_pts)
        if len(pts) >= 3:
            arr = np.array(pts, np.float32)
            try:
                hull = cv2.convexHull(arr)
            except cv2.error:
                hull = None
            if hull is not None and len(hull) >= 3:
                # smooth with the previous hull (centre averaged) for stability
                if self._hull is not None and len(self._hull) >= 3:
                    hull = cv2.convexHull(
                        np.vstack([hull.reshape(-1, 2), self._hull.reshape(-1, 2)])
                        .astype(np.float32))
                self._hull = hull
                self._hull_fidx = fidx
        self.prev_gray = cur
        return out

    def play_hull(self, margin_px=None):
        """Current play polygon (Nx2 int32) expanded by a margin, or None."""
        if self._hull is None or len(self._hull) < 3:
            return None
        poly = self._hull.reshape(-1, 2).astype(np.float32)
        if margin_px is None:
            margin_px = self.hull_margin_frac * self.W
        c = poly.mean(axis=0)
        v = poly - c
        n = np.linalg.norm(v, axis=1, keepdims=True)
        poly = poly + v / np.maximum(n, 1e-6) * margin_px
        return np.round(poly).astype(np.int32)

    def in_play(self, x, y, margin_px=None):
        """True if (x, y) is inside the play hull (+margin); None if no hull."""
        poly = self.play_hull(margin_px)
        if poly is None:
            return None
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    def reset(self):
        self.prev_gray = None
        self._H_acc = np.eye(3)
        self._anchor_fidx = None
        self._traj.clear()
        self._diff.clear()
        self._moving_pts.clear()
        self._hull = None
