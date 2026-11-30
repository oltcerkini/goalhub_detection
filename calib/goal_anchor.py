"""Paint-anchored goal mouth: put the drawn goal box ON the real white goal.

Why not project the calibration?  The equirect calibration is fitted to the traced
GROUND lines, and its 3D goal-frame projection is a slightly rotated/sheared quad
that misses the painted goal by 15-30 px even on the calibration frame (the fit is
ground-line dominated; the far goal-frame corners are weakly constrained).  So a
box drawn from the calibration pose is unreliable.

The user's traced goal-frame points, in contrast, sit on the paint.  The camera is
essentially static for a match (measured <3 px global drift), but the goal does
creep a few px over ~20 min, so the traced outline must be tracked from the
reference frame (the frame the trace was drawn on) to the current frame.  A padded
crop of the goal is a strong, distinctive template; template matching gives the
(dx, dy) drift and a score we use as a self-check (refuse when it stops matching).

This module never invents a goal location: it re-places the user's trace and
reports how well it still sits on bright paint.
"""

import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:                                    # imported as calib.goal_anchor
    from .goal_detect import goal_mouth_polygon
except ImportError:                     # calib/ on sys.path
    from goal_detect import goal_mouth_polygon

FRAME_LABELS = ("goal_left", "goal_right")


def resolve_reference(cal, cal_path=None, extra_dirs=("calib", ".", "app_data180")):
    """Load the BGR image the trace was drawn on (the calibration's source frame).

    The goal is static, so this frame is a valid template source for later frames.
    Returns (image, path) or (None, None).
    """
    src = (cal or {}).get("source_image")
    if not src:
        return None, None
    cands = []
    if os.path.isabs(src):
        cands.append(Path(src))
    if cal_path:
        cands.append(Path(cal_path).parent / src)
        cands.append(Path(cal_path).parent / Path(src).name)
    for d in extra_dirs:
        cands.append(Path(d) / src)
        cands.append(Path(d) / Path(src).name)
    for c in cands:
        try:
            if c.exists():
                im = cv2.imread(str(c))
                if im is not None:
                    return im, str(c)
        except OSError:
            continue
    return None, None


def _trace_goal_pts(trace):
    """label -> (N,2) traced points in the trace-canvas pixel space."""
    out = {}
    for ln in (trace or {}).get("lines", []):
        lab = ln.get("label")
        if lab in FRAME_LABELS and ln.get("points"):
            pts = np.asarray(ln["points"], float).reshape(-1, 2)
            if len(pts) >= 8:
                out[lab] = pts
    return out


class GoalAnchor:
    """Track the traced goal frames onto live frames and report alignment.

    side ('left'/'right') is the MODEL side (sign of pitch x). The traced goals
    are image-side labelled, so each model side is bound to the traced goal whose
    image position is nearest that side's projected mouth — this sidesteps the
    goal-label parity ambiguity entirely.
    """

    def __init__(self, cal, trace, W, H, cal_path=None, ref=None,
                 pad_frac=0.15, search_pad=90, history_s=12.0):
        self.W, self.H = int(W), int(H)
        self.ok = False
        self.reason = ""
        self.sides = {}                 # side -> dict(pts_content, patch, origin, ref_pts)
        self.samples = {"left": deque(maxlen=400), "right": deque(maxlen=400)}
        self.stats = {"left": {"best_score": 0.0, "best_cov": 0.0},
                      "right": {"best_score": 0.0, "best_cov": 0.0}}
        self.history_s = history_s
        self.last = {"left": None, "right": None}

        if ref is None:
            ref, ref_path = resolve_reference(cal, cal_path)
        else:
            ref_path = "<given>"
        if ref is None:
            self.reason = "no reference frame"
            return
        traced = _trace_goal_pts(trace)
        if not traced:
            self.reason = "trace has no goal frames"
            return

        trace_w, trace_h = (trace or {}).get("size") or (ref.shape[1], ref.shape[0])
        sx_ref = ref.shape[1] / float(trace_w)
        sy_ref = ref.shape[0] / float(trace_h)
        sx_c = self.W / float(ref.shape[1])
        sy_c = self.H / float(ref.shape[0])

        pose = {"P": np.array(cal["camera_pose"]["position_m"], float),
                "rvec": np.array(cal["camera_pose"]["rotation_vector"], float)}
        span, vspan = self._spans(cal)

        # centroids of the traced goals in CONTENT coords (for side binding)
        ref_pts, content_pts, cx = {}, {}, {}
        for lab, pts_t in traced.items():
            pr = pts_t * [sx_ref, sy_ref]                 # trace -> ref
            ref_pts[lab] = pr
            pc = pr * [sx_c, sy_c]                        # ref -> content
            content_pts[lab] = pc
            cx[lab] = float(pc[:, 0].mean())

        for side in ("left", "right"):
            try:
                m = goal_mouth_polygon(pose, side, self.W, self.H, span, vspan)
                mx = float(np.nanmean(m[:, 0]))
            except Exception:
                mx = None
            if mx is None or not np.isfinite(mx):
                mx = None
            if mx is None:
                # fallback: model left (-x) renders on the image RIGHT
                mx = self.W * (0.75 if side == "left" else 0.25)
            lab = min(cx, key=lambda k: abs(cx[k] - mx))
            pts_ref = ref_pts[lab]
            x0, y0 = pts_ref.min(0); x1, y1 = pts_ref.max(0)
            mxp = pad_frac * max(x1 - x0, y1 - y0)
            rx0 = int(max(0, x0 - mxp)); ry0 = int(max(0, y0 - mxp))
            rx1 = int(min(ref.shape[1], x1 + mxp)); ry1 = int(min(ref.shape[0], y1 + mxp))
            patch = ref[ry0:ry1, rx0:rx1]
            if patch.size == 0:
                continue
            # resize patch to CONTENT scale so it matches live content directly
            pw = max(8, int(round(patch.shape[1] * sx_c)))
            ph = max(8, int(round(patch.shape[0] * sy_c)))
            patch_c = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_AREA)
            ox_c = int(round(rx0 * sx_c)); oy_c = int(round(ry0 * sy_c))
            self.sides[side] = {"label": lab, "pts": content_pts[lab],
                                "patch": cv2.cvtColor(patch_c, cv2.COLOR_BGR2GRAY),
                                "origin": (ox_c, oy_c), "search_pad": search_pad}
        if not self.sides:
            self.reason = "could not build a goal patch"
            return
        self.ok = True
        self.reason = f"ref={Path(ref_path).name}"

    @staticmethod
    def _spans(cal):
        span = float(cal.get("span_deg", 180.0))
        vspan = float(cal.get("vspan_deg", 180.0))
        return span, vspan

    def _track_one(self, side, gray):
        s = self.sides[side]
        patch = s["patch"]; ph, pw = patch.shape
        ox, oy = s["origin"]; pad = s["search_pad"]
        x0 = max(0, ox - pad); y0 = max(0, oy - pad)
        x1 = min(gray.shape[1], ox + pw + pad); y1 = min(gray.shape[0], oy + ph + pad)
        if x1 - x0 < pw or y1 - y0 < ph:
            return None
        win = gray[y0:y1, x0:x1]
        res = cv2.matchTemplate(win, patch, cv2.TM_CCOEFF_NORMED)
        _, sc, _, loc = cv2.minMaxLoc(res)
        dx = (loc[0] + x0) - ox
        dy = (loc[1] + y0) - oy
        return float(dx), float(dy), float(sc)

    def drift(self, side, t=None, score_min=0.60, max_shift_frac=0.15):
        """Robust (dx,dy) from recent high-score samples; None if untrustworthy.

        Robustness matters: single-frame matches jitter by a few px, and at the
        goal the box is partly occluded. Median of the last ~history seconds of
        confident matches is stable while still tracking the slow drift.
        """
        dq = self.samples[side]
        if t is not None:
            vals = [(dx, dy) for (tt, dx, dy, sc) in dq
                    if sc >= score_min and abs(tt - t) <= self.history_s]
            if not vals:
                vals = [(dx, dy) for (tt, dx, dy, sc) in dq if sc >= score_min]
        else:
            vals = [(dx, dy) for (_, dx, dy, sc) in dq if sc >= score_min]
        if not vals:
            return None
        m = np.median(np.array(vals), axis=0)
        lim = max_shift_frac * max(self.W, self.H)
        if abs(m[0]) > lim or abs(m[1]) > lim:
            return None
        return float(m[0]), float(m[1])

    def observe(self, t, content):
        """Match every side on this frame; record samples. Returns per-side score."""
        gray = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY) if content.ndim == 3 else content
        out = {}
        for side in self.sides:
            r = self._track_one(side, gray)
            if r is None:
                out[side] = None
                continue
            dx, dy, sc = r
            self.samples[side].append((float(t), dx, dy, sc))
            out[side] = {"dx": dx, "dy": dy, "score": sc}
            self.last[side] = (t, dx, dy, sc)
            cov = self.paint_coverage(side, gray, dx, dy)
            if sc >= self.stats[side]["best_score"]:
                self.stats[side]["best_score"] = float(sc)
                self.stats[side]["best_cov"] = float(cov)
        return out

    def snapped(self, side, dx, dy):
        return self.sides[side]["pts"] + np.asarray([dx, dy], float)

    def paint_coverage(self, side, gray, dx, dy, radius=2, thr=125):
        """Fraction of traced-outline points that have a bright pixel nearby.

        High when the (drifted) outline sits on the white goal; drops when the
        box is off the paint or the goal is occluded.
        """
        pts = self.snapped(side, dx, dy)
        h, w = gray.shape[:2]
        hit = tot = 0
        for x, y in pts:
            xi, yi = int(round(x)), int(round(y))
            if xi < radius or yi < radius or xi >= w - radius or yi >= h - radius:
                continue
            tot += 1
            patch = gray[yi - radius:yi + radius + 1, xi - radius:xi + radius + 1]
            if patch.size and int(patch.max()) >= thr:
                hit += 1
        return float(hit) / tot if tot else 0.0
