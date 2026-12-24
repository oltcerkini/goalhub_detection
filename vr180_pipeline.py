#!/usr/bin/env python3
"""VR180 end-to-end pipeline (equirect mode).

    python vr180_pipeline.py --video assets/180Videos/<clip>.mkv \
        [--calibration calib/calibration.json] [--start 85] [--frames 120] \
        [--out out/track.json]

Per frame:
    normalize (equirect.normalize_frame)  -> canonical equirect content
    FOV-60 spherical tiling + YOLO + merge -> player detections in equirect px
    full-frame ball detector (low conf)    -> ball in equirect px
    ByteTrack (+ Re-ID) on equirect coords -> stable player ids
    optional calibration                   -> metric pitch (x, z) in metres

Writes a versioned tracking JSON. The flat pipeline is NOT touched.

Coordinate spaces:
    raw video px  --(region)-->  content px (canonical equirect)  --(calib)-->  metres
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "calib"))

from equirect import normalize_frame                       # noqa: E402
from spherical_tiling import (build_grid, tile_equirect, merge_to_equirect,   # noqa: E402
                              grass_roi_polygon, roi_filter,
                              pitch_polygon_from_trace, trace_roi_filter)
from player_tracker import PlayerTracker                    # noqa: E402
from ball_trail import BallTrailTracker                     # noqa: E402
from ball_lockon import (BallLockOn, pitch_polygon as calib_pitch_polygon,  # noqa: E402
                         pitch_roi_filter)
from ball_zoom import (guided_zoom_candidates, motion_blob_near_prediction,  # noqa: E402
                       merge_candidates)
from goal_detect import (detect_goal_entries, goal_mouth_polygon,      # noqa: E402
                         predict_occluded_goal_px, fast_approach_segment,
                         detect_shots_px, pitch3d_to_equirect)
from goal_anchor import GoalAnchor                          # noqa: E402
from team_classifier import TeamClassifier                  # noqa: E402
from team_structure import TeamStructure, frame_labels      # noqa: E402
from spherical_projection import (equirect_to_perspective,       # noqa: E402
                                  perspective_px_to_equirect)

# Player box colours (BGR): red = Team A, blue = Team B, yellow = Other
# (referee/keeper/staff), orange = goalkeeper, grey = unknown/unclassified.
TEAM_BGR = {"Team A": (60, 60, 255), "Team B": (255, 110, 40),
            "Other": (0, 220, 255), "Unknown": (185, 185, 185),
            "GK": (0, 165, 255), "Referee": (0, 220, 255)}
from virtual_camera import compute_camera_pose              # noqa: E402
from stabilize180 import Stabilizer180                      # noqa: E402
from motion_layer import MotionLayer                        # noqa: E402

MODE = "equirect"
TRACK_VERSION = 1
BALL_CAND_CONF = 0.03
PLAYER_CONF = 0.10
DISPLAY_BALL_CONF = 0.30     # only show a "ball" marker above this local conf
# Guided local re-detection (open play): while a track is live, re-find the ball
# in a zoomed crop / motion blob around its predicted position instead of only
# trusting the full-frame pass. Ported from the flat detector's predictive-zoom.
BALL_ZOOM_WIN = 180
BALL_ZOOM_UP = 3.0
BALL_ZOOM_CONF = 0.10        # tuned: 0.03 let a clutter frame through >40px off
BALL_ZOOM_GATE = 60          # = tracker match gate (<= gate_px=100)
BALL_ZOOM_MAX_STREAK = 25    # zoom may sustain at most N frames after a full-frame hit
BALL_FULL_CONF = 0.10        # a full-frame hit must be >= this conf to re-arm zoom
# Zoom-first ball detection: detect the ball on a zoomed perspective view of the
# action (ball ~20px, the model's training scale); the wide pass stays as awareness.
BALL_ZOOMVIEW_FOV = float(__import__("os").environ.get("VR180_ZOOMVIEW_FOV", "50"))
BALL_ZOOMVIEW_W, BALL_ZOOMVIEW_H = 1920, 1080
BALL_ZOOMVIEW_CONF = 0.20
BALL_ZOOMVIEW_ALPHA = 0.12
# Default OFF until validated (the validation run was interrupted by a terminal close):
# enable with env VR180_ZOOMVIEW_BALL=1, then flip to default once it passes.
BALL_ZOOMVIEW_ENABLED = __import__("os").environ.get("VR180_ZOOMVIEW_BALL", "0") == "1"
# Play-view detection pass (2026-12-20): render a zoomed perspective crop of the
# play area (same virtual-camera idea as the follow-cam) where far players are
# ~2.4x bigger and the ball is broadcast-sized, detect players + ball there, and
# map the boxes back to equirect px. Merged with the wide tile pass (zoom boxes
# win on duplicates). Team-colour samples are taken from the zoom view too.
PLAY_ZOOM_FOV = float(os.environ.get("GH_PLAY_ZOOM_FOV", "42"))
PLAY_ZOOM_W, PLAY_ZOOM_H = 1280, 720
PLAY_ZOOM_IMGSZ = 1280
PLAY_ZOOM_ALPHA = 0.18
PLAY_ZOOM_BALL_CONF = 0.20
PLAY_ZOOM_BALL_CONF_SCALE = 0.5   # zoom-view ball conf -> wide-pass scale (< 0.5)
# Play-view ball injection: ON by default since 2026-12-21 with the crop-domain
# model (crop2, blob-snapped labels): human-click GT on the Barca goal play view
# median 8.5 px (<=10 px .69) vs baseline engine 188 px; PASC pass trail 83->104
# frames and follows the pass smoothly (x 689->1526, old stalled at 1139);
# Barca goal regression unchanged (GOAL 1284.35 + shot). Set GH_PLAY_ZOOM_BALL=0
# to disable (old wide-only behaviour).
PLAY_ZOOM_BALL_ENABLED = os.environ.get("GH_PLAY_ZOOM_BALL", "1") == "1"
# Bright-blob candidates: on the 5 PASC clicks the blob hit the ball 4/5, but
# injected into the trail tracker they caused drift onto white shirts (click-GT
# trail median 39 -> 178 px). Env-gated OFF; keep as a potential guided-confirm
# signal only.
PLAY_ZOOM_BLOB_ENABLED = os.environ.get("GH_PLAY_ZOOM_BLOB", "0") == "1"
PLAY_WASB_ENABLED = os.environ.get("GH_PLAY_WASB", "1") == "1"
PLAY_WASB_MIN_PROB = 0.30       # heatmap peak prob to emit a candidate
PLAY_WASB_CONF_SCALE = 0.5      # wide-pass conf range (trail needs motion)
# Motion-blob ball candidates: static-camera background subtraction (rolling
# median of past gray frames) -> small compact moving blobs not inside player
# bodies. Verified on PASC: hits the visually-confirmed ball within 4-6 px.
BALL_MOTION_BLOB_ENABLED = os.environ.get("GH_BALL_MOTION_BLOB", "1") == "1"
BALL_MOTION_BLOB_CONF = 0.15
# Team-colour prescan: sample K frames across the video first, fit the 2-team
# colour model, and keep it FIXED for the whole run (labels stick to players).
TEAM_PRESCAN_ENABLED = os.environ.get("GH_TEAM_PRESCAN", "1") == "1"
PLAY_ZOOM_BLOB_CONF = 0.12      # low conf: trail tracker still needs motion
# The crop-domain ball fine-tune (datasets/ball_crop_ft) is far more precise on the
# 42-deg play view (P .94 vs .33, 0 FP on negative crops) but loses confidence on
# the tiny full-frame ball (PASC wide trail conf>=0.5: 51 -> 0), so it is used ONLY
# for the play-view ball pass — the wide pass keeps the shared BALL_MODEL.
PLAY_ZOOM_BALL_MODEL = os.environ.get("GH_PLAY_BALL_MODEL") or (
    "ball_detector_yolo26m_1280_crop2.pt"
    if Path(__file__).with_name("ball_detector_yolo26m_1280_crop2.pt").exists()
    else ("ball_detector_yolo26m_1280_crop.pt"
          if Path(__file__).with_name("ball_detector_yolo26m_1280_crop.pt").exists()
          else None))
PLAY_ZOOM_ENABLED = os.environ.get("GH_PLAY_ZOOM", "1") == "1"
# Motion layer (2026-12-20): camera-compensated per-track motion. A track that
# never moved AND sits far from the moving players (outside the play region) is
# an off-pitch person (seated spectator / standing staff) -> dropped without
# needing a calibration trace.
MOTION_FILTER_ENABLED = os.environ.get("GH_MOTION_FILTER", "1") == "1"
OFF_PITCH_DIST_FRAC = 0.125     # x image width (300 px on 2400-wide content)
# ByteTrack's default activation (0.25) drops far players that the tiled
# detector finds at 0.10-0.25. Activating at 0 -> det_thresh 0.10, so every
# kept detection can start a track; the hit filter below removes one-frame noise.
TRACK_ACTIVATION = 0.0
TRACK_MIN_HITS = 1
MIN_BOX_H = 8.0
BOX_ASPECT = (0.6, 8.0)      # height / width allowed for a standing player
_HAS_BALL1280 = Path(__file__).with_name("ball_detector_yolo26m_1280.engine").exists()
BALL_MODEL = ("ball_detector_yolo26m_1280.engine" if _HAS_BALL1280
              else "ball_detector_yolo26m.engine")
BALL_IMGSZ = 1280 if _HAS_BALL1280 else 1024   # open-play ball detection
# goal lock-on stays on the validated 1024 model: switching it to 1280 changed the
# lock trail near the goal and broke the Route-C approach confirmation
BALL_LOCK_MODEL = "ball_detector_yolo26m.engine"
BALL_LOCK_IMGSZ = 1024
PLAYER_MODEL = ("yolo26l_vr180.pt"
                if Path(__file__).with_name("yolo26l_vr180.pt").exists()
                else "yolo26l.pt")
PLAYER_CONF = 0.25 if PLAYER_MODEL == "yolo26l_vr180.pt" else 0.10


def _plausible_player_box(b):
    w, h = b[2] - b[0], b[3] - b[1]
    if w <= 1.0 or h < MIN_BOX_H:
        return False
    return BOX_ASPECT[0] <= (h / w) <= BOX_ASPECT[1]


def _zoom_view_map_box(box, yaw, pitch, fov, vw, vh, W, H, span, vspan):
    """View-space box -> equirect {bbox (4-corner AABB), center}."""
    x1, y1, x2, y2 = box
    pts = [perspective_px_to_equirect(u, v, yaw, pitch, fov, vw, vh, W, H,
                                      h_span_deg=span, v_span_deg=vspan)
           for (u, v) in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx, cy = perspective_px_to_equirect((x1 + x2) / 2.0, (y1 + y2) / 2.0,
                                        yaw, pitch, fov, vw, vh, W, H,
                                        h_span_deg=span, v_span_deg=vspan)
    return [min(xs), min(ys), max(xs), max(ys)], (float(cx), float(cy))


def _same_center(a, b, frac=0.5):
    """Duplicate test in equirect px: centre distance <= frac * smaller box dim."""
    (ax, ay), (bx, by) = a["center"], b["center"]
    wa, ha = a["bbox"][2] - a["bbox"][0], a["bbox"][3] - a["bbox"][1]
    wb, hb = b["bbox"][2] - b["bbox"][0], b["bbox"][3] - b["bbox"][1]
    return float(np.hypot(ax - bx, ay - by)) <= frac * min(wa, wb, ha, hb)


def _in_player_body(x, y, bbox, top_frac=0.10, bottom_frac=0.22):
    """Is (x, y) inside the torso/head of a player box? (not the feet band, where
    a grounded ball legitimately sits). A visible ball cannot be inside a player,
    so a 'ball' detection there is really the player (or the ball is occluded)."""
    x1, y1, x2, y2 = bbox
    if not (x1 <= x <= x2):
        return False
    h = y2 - y1
    return (y1 + h * top_frac) <= y <= (y2 - h * bottom_frac)


def _ball_in_player_body(x, y, tracks):
    """Player-body rejection of ball candidates. DISABLED by default (12-24):
    with the r6 player model the filter rejected the true ball during far
    passes (tiny far-player boxes on the pass line) — PASC pass trail vs pb4
    reference 15.8 -> 3.6 px median with it off (r6), while r4 preferred it on
    (16 -> 138 px off). Opt in with GH_BALL_BODY_FILTER=1 (GH_BALL_BODY_MIN_H =
    skip boxes shorter than this, px)."""
    if os.environ.get("GH_BALL_BODY_FILTER", "0") != "1":
        return False
    mh = float(os.environ.get("GH_BALL_BODY_MIN_H", "0") or 0)
    for p in tracks:
        b = p["bbox"]
        if mh > 0.0 and (b[3] - b[1]) < mh:
            continue
        if _in_player_body(x, y, b):
            return True
    return False


def _map_trail_raw_to_stab(trail, stab_R, fps, W, H, span, vspan):
    """Map a raw-frame pixel trail into the stabilized (trace-aligned) pixel
    space: lock-on detects on raw frames; players/calibration live stabilized.
    A raw direction d equals R d_u in the stabilized frame => d_u = R^T d."""
    from stabilize180 import _dirs_from_pixels, _pixels_from_dirs
    keys = sorted(stab_R)
    out = []
    for (t, x, y, c) in trail:
        k = min(keys, key=lambda q: abs(q - int(round(t * fps))))
        d = _dirs_from_pixels(np.array([x], float), np.array([y], float),
                              W, H, span, vspan)
        du = d @ stab_R[k]
        mx, my = _pixels_from_dirs(du, W, H, span, vspan)
        out.append([t, round(float(mx[0]), 1), round(float(my[0]), 1), c])
    return out


def _ball_identity(event, src_pts, players_by_idx, fps, window=1.2):
    """Is the trail that produced this crossing actually on the ball, or a player?

    Near the goal the ball enters a scrum and the tracker can ride a player. If
    most trail points around the crossing sit inside a player body, the crossing
    is not trustworthy on ball identity — report it as 'lost-in-crowd'.
    """
    pts = [p for p in src_pts if abs(p[2] / fps - event["t_start"]) <= window]
    if not pts:
        return "unknown", 0.0
    onp = 0
    for x, y, fidx, _c in pts:
        pl = players_by_idx.get(int(fidx)) or []
        if any(_in_player_body(x, y, q["bbox"]) for q in pl):
            onp += 1
    frac = onp / len(pts)
    return ("lost-in-crowd" if frac >= 0.5 else "ok"), frac


def _trajectory_goal(lock_trail, players_by_idx, goal_pose, side, W, H, span, vspan,
                     fps, box_verified):
    """Route C: confirm a goal from the ball's clean approach into the goal mouth.

    When the ball is occluded by the crowd exactly at the line, the per-frame
    identity checks fail and a real goal is demoted to a 'candidate'. Here we take
    the CLEAN, high-confidence, fast approach, extrapolate it in pixel space
    (metre-space is ill-conditioned at the far goal), and confirm when it reaches
    the mouth polygon AND the ball is then lost (low conf / on a player) — i.e.
    it went into the goal, not across it. Uses the projected mouth polygon.
    Returns an event dict (same shape as detect_goal_entries) or None.
    """
    if goal_pose is None or not lock_trail:
        return None
    poly = goal_mouth_polygon(goal_pose, side, W, H, span, vspan)

    def onp(x, y, t):
        pl = players_by_idx.get(int(round(t * fps))) or []
        return any(_in_player_body(x, y, q["bbox"]) for q in pl)

    clean = [(t, x, y, c) for (t, x, y, c) in lock_trail if c >= 0.5 and not onp(x, y, t)]
    seg = fast_approach_segment(clean, fps=fps)
    if not seg:
        return None
    tr = [(x, y, int(round(t * fps)), c) for (t, x, y, c) in seg]
    ev = predict_occluded_goal_px(tr, poly, side=side, fps=fps)
    if not ev:
        return None
    e = ev[0]
    t_end = seg[-1][0]
    # the ball must then be occluded at the mouth — that is what makes it a goal
    # 'lost into the net' rather than an open pass across the goal area.
    occluded_after = any(t_end < t <= t_end + 1.5 and (c < 0.4 or onp(x, y, t))
                         for (t, x, y, c) in lock_trail)
    e["source"] = "trajectory"
    e["ball_identity"] = "occluded-at-mouth" if occluded_after else "trajectory-only"
    e["on_player_frac"] = None
    e["box_verified"] = bool(box_verified)
    e["trusted"] = bool(box_verified and occluded_after)
    e["approach_t"] = float(seg[-1][0])
    return e


# Enhancement measured NEGATIVE (12-22): on night clips raw beats CLAHE
# (players/f 29.4 vs 27.9, ball 11 vs 0) and on the predicted ball crop raw 3x
# upscale is best (12/12 <=8 px vs 0.92 for CLAHE/unsharp). Default = none;
# --enhance auto/clahe remain selectable.
ENHANCE = "none"
ENHANCE_DARK_MEAN = 70.0      # night clip content ~52; overcast day ~92
ENHANCE_DARK_FRAC = 0.45

# Vertical span from content aspect (square-pixel prior). A 180-wide clip whose
# content is twice as tall as wide is NOT 180 tall: assuming it is stretches
# players tall-and-thin in the tile projection and the detector misses most of
# them (measured: 3 -> 29 players/frame on Barca-Challenger at vspan 180 vs 108).
VSPAN_MIN, VSPAN_MAX = 20.0, 180.0
GRASS_ROI_MIN_KEEP = 0.15     # auto-ROI keeping less than this share of detections is broken


def _auto_vspan(eq_w, eq_h):
    return round(float(min(VSPAN_MAX, max(VSPAN_MIN, 180.0 * eq_h / eq_w))), 2)


def _enhance_frame(frame, mode):
    """CLAHE on the luminance channel. 'auto' only fires on dark frames."""
    if mode == "none":
        return frame, "none"
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if mode == "auto":
        dark = (float(gray.mean()) < ENHANCE_DARK_MEAN
                or float((gray < 32).mean()) > ENHANCE_DARK_FRAC)
        if not dark:
            return frame, "none"
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR), "clahe"


def load_calibration(path):
    if not path or not Path(path).exists():
        return None
    cal = json.loads(Path(path).read_text())
    if not cal.get("quality", {}).get("valid", False):
        print("[calib] calibration_valid = false -> metric output will be omitted")
    return cal


def make_metric(cal, W, H, roi_margin_m=3.0):
    """Bind the calibration to the frame size.

    Returns None when there is no calibration. Otherwise a mapping:
        {valid, to_pitch(x,y)->[x_m,z_m]|None, on_pitch(x,y)->bool}
    `to_pitch` returns None for pixels that do not meet the ground (above the
    horizon) or when the calibration is not valid — so metric analytics are
    withheld rather than silently wrong. `on_pitch` is the calibration-derived
    ROI test (None when the calibration is not valid -> caller falls back).
    """
    if not cal:
        return None
    from spherical_calib import equirect_to_ground, pitch_contains
    pose = {"P": cal["camera_pose"]["position_m"], "rvec": cal["camera_pose"]["rotation_vector"]}
    span = float(cal.get("span_deg", 180.0))
    vspan = float(cal.get("vspan_deg", 180.0))
    dims = cal.get("pitch") or {}
    valid = bool(cal.get("quality", {}).get("valid", False))

    def to_pitch(x_eq, y_eq):
        if not valid:
            return None
        x, z, ok = equirect_to_ground(x_eq, y_eq, pose, W, H, span, vspan)
        x, z, ok = float(np.ravel(x)[0]), float(np.ravel(z)[0]), bool(np.ravel(ok)[0])
        if not (ok and np.isfinite(x) and np.isfinite(z)):
            return None
        return [round(x, 2), round(z, 2)]

    def on_pitch(x_eq, y_eq):
        if not valid:
            return None
        m = pitch_contains(x_eq, y_eq, pose, W, H, span, dims, vspan, roi_margin_m)
        return bool(np.ravel(m)[0])

    return {"valid": valid, "to_pitch": to_pitch, "on_pitch": on_pitch}


def _transcode_h264(path, verbose=True):
    """cv2 writes mp4v, which browsers won't play. Remux to h264 when ffmpeg exists."""
    import os
    import shutil
    import subprocess
    if shutil.which("ffmpeg") is None:
        return path
    src = str(path) + ".src.mp4"
    os.replace(str(path), src)
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(path)], check=True, timeout=3600)
    except Exception:                                 # noqa: BLE001
        os.replace(src, str(path))                    # keep the mp4v file if ffmpeg fails
    else:
        try:
            os.remove(src)
        except OSError:
            pass
    if verbose:
        print(f"rendered {path}")
    return path


def run(video, calibration=None, span=None, fov=60.0, start_s=0.0, max_frames=None,
        step=1, ball=True, roi=True, region=None, render=None, follow=None, trace=None,
        roi_margin_frac=0.08, track_activation=TRACK_ACTIVATION,
        track_min_hits=TRACK_MIN_HITS, vspan=None, enhance=ENHANCE, verbose=True,
        goals=False, ball_zoom=True, ball_blob=False, overlay_calibration=None,
        player_weights=None, player_conf=None, ball_weights=None,
        follow_fov=50.0, follow_w=1920, follow_h=1080, follow_clean=True,
        stabilize=False, stabilize_anchor=None, zoom_play=None,
        motion_filter=None):
    # region: pin the content crop [x,y,w,h]. The auto-detector can drift a few px
    # between frames; when the calibration trace was drawn on one frame, every
    # frame must be cropped identically or the pose is applied to a shifted space.
    cal = load_calibration(calibration)
    # Optional paint-refit calibration used ONLY for the drawn pitch overlay, so
    # the overlay can sit on the paint while detection/metrics keep `cal`.
    ov_cal = None
    if overlay_calibration:
        ov_cal = load_calibration(overlay_calibration)
    elif calibration:
        _refit = Path(calibration).with_name(Path(calibration).stem + "_refit.json")
        if _refit.exists():
            ov_cal = load_calibration(str(_refit))
    if trace is None and calibration:
        # app180 saves <video_id>_trace.json next to <video_id>.json
        cand = Path(calibration).with_name(Path(calibration).stem + "_trace.json")
        if cand.exists():
            trace = cand
    if trace and not isinstance(trace, dict):
        trace = json.loads(Path(trace).read_text())
    # Projection spans: a valid calibration has solved them from the traced
    # pitch (the content is a cropped window, not reliably 180x180). Explicit
    # arguments win; otherwise prefer the calibration, then a 180 span and the
    # content-aspect vspan. Detection is very sensitive to vspan (wrong values
    # stretch players tall-and-thin in the tiles).
    cal_valid = bool(cal and cal.get("quality", {}).get("valid"))
    # Only v2+ calibrations solved the spans from the pitch; v1 stored a vspan
    # of 180, which is wrong for these cropped clips and hurts detection.
    cal_spans = cal_valid and int(cal.get("version", 1)) >= 2
    if span is not None:
        span = float(span)
        span_source = "explicit"
    elif cal_spans:
        span = float(cal.get("span_deg", 180.0))
        span_source = "calibration"
    else:
        span = 180.0
        span_source = "default"
    if vspan is not None:
        vspan = float(vspan)
        vspan_source = "explicit"
    elif cal_spans and cal.get("vspan_deg") is not None:
        vspan = float(cal["vspan_deg"])
        vspan_source = "calibration"
    else:
        vspan = None                 # resolved from the first frame's content aspect
        vspan_source = "auto"
    player_weights = player_weights or PLAYER_MODEL
    player_conf = PLAYER_CONF if player_conf is None else float(player_conf)
    player_model = __import__("ultralytics").YOLO(player_weights)
    ball_model = (__import__("ultralytics").YOLO(ball_weights or BALL_MODEL)
                  if ball else None)
    play_ball_model = None
    if (ball and PLAY_ZOOM_BALL_ENABLED and PLAY_ZOOM_BALL_MODEL
            and not ball_weights):
        play_ball_model = __import__("ultralytics").YOLO(PLAY_ZOOM_BALL_MODEL)
    if play_ball_model is None:
        play_ball_model = ball_model
    lock_ball_model = ball_model
    if ball and goals and BALL_MODEL != BALL_LOCK_MODEL:
        try:
            lock_ball_model = __import__("ultralytics").YOLO(BALL_LOCK_MODEL)
        except Exception:
            lock_ball_model = ball_model
    ball_tracker = (BallTrailTracker(gate_px=100.0, min_hits=3, max_missed=10)
                    if ball_model is not None else None)
    tracker = PlayerTracker(max_missed=90, proximity_px=250,
                            appearance_threshold=0.4, match_distance_weight=0.5,
                            track_activation_threshold=track_activation)
    track_hits = {}
    track_agree = {}           # tid -> [agree_hits, total] (wide+zoom cross-confirm)
    track_moving = {}          # tid -> frames with motion_speed >= 8 (cap priority)
    track_final_label = {}     # tid -> sticky "Team A"/"Team B" (cap membership)
    enh_counts = {"none": 0, "clahe": 0}

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    # clip-level vertical shift for dual-fisheye clips (must match the app's
    # trace frame: prefer the upload meta sidecar, else compute from the file)
    fisheye_shift = None
    try:
        _mp = Path(video).with_suffix(".meta.json")
        if _mp.exists():
            fisheye_shift = json.loads(_mp.read_text()).get("fisheye_shift")
        if fisheye_shift is None:
            import dual_fisheye as _df
            fisheye_shift = _df.clip_pitch_shift(video)
    except Exception:
        fisheye_shift = None

    grid = None
    # optional spherical stabilization (visual gyro): every frame is reprojected
    # onto the reference orientation so a calibration traced on one frame stays
    # valid on shaky clips. The anchor defaults to the calibration trace frame.
    stab = None
    stab_anchor_s = stabilize_anchor
    if stabilize and stab_anchor_s is None and cal:
        import re as _re
        _m = _re.search(r"frame_(\d+(?:\.\d+)?)s", str(cal.get("source_image", "")))
        if _m:
            stab_anchor_s = float(_m.group(1))
    stab_ok = stab_fail = 0
    stab_R = {}                    # fidx -> R_abs (raw->stabilized mapping)
    frames, ball_trail = [], []
    prev_ball_xy = None        # last emitted ball pos (content px) — guided re-detection
    prev_ball_fidx = -(10 ** 9)
    prev_ball_vel = (0.0, 0.0)   # last emitted ball velocity (px/frame)
    guided_only_streak = 0     # frames a trail was sustained ONLY by guided zoom
    last_full_ball_fidx = -(10 ** 9)   # last frame a confident FULL-FRAME hit backed the track
    zv_yaw, zv_pitch, zv_init = 0.0, -25.0, False   # zoom-view camera for ball detection
    zoom_play = PLAY_ZOOM_ENABLED if zoom_play is None else bool(zoom_play)
    zp_yaw, zp_pitch, zp_init = 0.0, -12.0, False   # play-view camera (layer A)
    zp_target = None           # last player ground centroid (aim fallback)
    # experiment: GH_ZP_AIM_JSON=<frame->[x,y]> pins the play-view aim to a
    # recorded aim sequence (used to decouple the ball path from the player model)
    _aim_fix = None
    _af = os.environ.get("GH_ZP_AIM_JSON")
    if _af and Path(_af).exists():
        _aim_fix = {int(k): tuple(v)
                    for k, v in json.loads(Path(_af).read_text()).items()}
    # WASB play-view heatmap model (MIT, fine-tuned on our play-view data; human-
    # click GT median 7.3 px) as a second play-view ball candidate source.
    wasb_model = None
    wasb_buf = []              # last 3 preprocessed play views (512x288 tensors)
    if ball and zoom_play and PLAY_WASB_ENABLED:
        try:
            _torch = __import__("torch")
            _yaml = __import__("yaml")
            _OC = __import__("omegaconf").OmegaConf
            _vdir = Path(__file__).parent / "vendor" / "WASB-SBDT" / "src"
            _wpt = Path(__file__).with_name("wasb_playview.pt")
            if _wpt.exists() and _vdir.exists():
                sys.path.insert(0, str(_vdir))
                from models.hrnet import HRNet as _HRNet
                _cfg = _OC.create(_yaml.safe_load(
                    open(_vdir / "configs" / "model" / "wasb.yaml",
                         encoding="utf-8")))
                wasb_model = _HRNet(_cfg)
                _ck = _torch.load(str(_wpt), map_location="cpu",
                                  weights_only=False)
                wasb_model.load_state_dict(_ck["model_state_dict"])
                wasb_model.eval().cuda()
        except Exception as _e:                     # noqa: BLE001
            wasb_model = None
            if verbose:
                print(f"  wasb play-view model unavailable: {_e}")
    motion_filter = (MOTION_FILTER_ENABLED if motion_filter is None
                     else bool(motion_filter))
    motion_layer = None        # created once W, H are known
    moving_pts = []            # recent ground points of moving players [deque]
    bg_buf = []                # recent content gray frames (ball motion-blob bg)
    cap_weight = {}            # tid -> frozen cap priority (stable team labels)
    prev_gray = None           # previous content gray (motion-blob fallback)
    # goal detection (optional; needs a valid calibration with traced goal frames)
    lock = None
    lock_trail = []            # [t, x, y, conf] content-pixel detections
    goal_pose = None
    goal_events = []
    shot_events = []
    scan_buf, scan_times = [], []
    acq_attempts = 0
    scan_pause_until = -1e9
    lock_draw = None           # current lock-on ball (content px) for the render
    lock_last_xy = None        # last trustworthy ball position (for "lost" label)
    anchor = None              # paint-anchored goal mouth (traced goal frames)
    anchor_draw = None         # {side: snapped pts} for the render this frame
    # per-team box colouring: sample jersey colours, cluster into 2 teams once,
    # then freeze (teams are constant for a match) — avoids colour flicker.
    team_clf = TeamClassifier()
    # structural priors (pitch metres): goalkeepers by penalty-box occupancy,
    # assistant referees by touchline occupancy, <=10 outfield per team per frame
    team_struct = (TeamStructure((cal or {}).get("pitch"))
                   if (cal and cal.get("quality", {}).get("valid", False)) else None)
    last_cluster_fidx = -(10 ** 9)

    # ---- team-colour prescan: learn the 2 jersey colours across the whole
    # video BEFORE the main pass, then freeze that model (user idea: colours
    # must stick to each player for the whole video) --------------------------
    if TEAM_PRESCAN_ENABLED and team_clf is not None:
        try:
            _pc = cv2.VideoCapture(video)
            _fps0 = _pc.get(cv2.CAP_PROP_FPS) or fps
            _n0 = int(_pc.get(cv2.CAP_PROP_FRAME_COUNT))
            _sf = int(round(start_s * _fps0))
            _rng = max_frames if max_frames else (_n0 - _sf)
            _rng = max(1, min(int(_rng), _n0 - _sf))
            _vs = float(vspan) if vspan is not None else None
            _grid0 = None
            for _i in range(16):
                _f = _sf + int((_i + 0.5) * _rng / 16)
                _pc.set(cv2.CAP_PROP_POS_FRAMES, _f)
                _ok, _raw = _pc.read()
                if not _ok:
                    continue
                _content, _meta = normalize_frame(_raw, span=span, region=region,
                                                  fisheye_shift=fisheye_shift)
                _h, _w = _content.shape[:2]
                if _vs is None:
                    _vs = _auto_vspan(_w, _h)
                if _grid0 is None:
                    _grid0 = build_grid(span, 60.0, _vs)
                _dets0 = []
                for _timg, _tyaw, _tpitch, _tfov, _ttid in tile_equirect(
                        _content, _grid0, span, vspan=_vs):
                    _r = player_model.predict(_timg, imgsz=1280,
                                              conf=player_conf, verbose=False)[0]
                    if _r.boxes is None:
                        continue
                    for _c2, _s2, _b2 in zip(
                            _r.boxes.cls.cpu().numpy().astype(int),
                            _r.boxes.conf.cpu().numpy(),
                            _r.boxes.xyxy.cpu().numpy()):
                        if _c2 == 0:
                            _dets0.append({"tile_id": _ttid, "yaw": _tyaw,
                                           "pitch": _tpitch, "fov": _tfov,
                                           "bbox": tuple(map(float, _b2)),
                                           "conf": float(_s2), "cls": 0})
                if _dets0:
                    _merged0, _ = merge_to_equirect(_dets0, span, _w, _h,
                                                    criterion="center",
                                                    vspan=_vs)
                    for _m0 in _merged0:
                        team_clf.prescan_sample(_content, _m0["bbox"])
            _pc.release()
            team_clf.prescan_fit()
        except Exception as _e:                     # noqa: BLE001
            if verbose:
                print(f"  team prescan failed: {_e}")
    writer = None
    fwriter = None
    cam_yaw, cam_pitch = 0.0, -30.0      # virtual follow-camera state (deg)
    cam_init = False
    FOLLOW_FOV, FW, FH = float(follow_fov), int(follow_w), int(follow_h)
    W = H = None
    metric = None
    roi_poly = None
    trace_poly = None
    roi_mode = None
    # off-pitch metre bounds (half pitch length/width) + calibrated pitch-line
    # overlay (project the real pitch lines onto frames so the fit is verifiable
    # on the paint, like the goal box).
    pitch_half = None
    pitch_overlay = None
    if cal:
        _pd = cal.get("pitch") or {}
        pitch_half = (float(_pd.get("length", 105.0)) / 2.0,
                      float(_pd.get("width", 68.0)) / 2.0)
    t0 = time.time()
    n = 0
    while True:
        ok, raw = cap.read()
        if not ok:
            break
        if n % step:
            n += 1; continue
        content, meta = normalize_frame(raw, span=span, region=region,
                                         fisheye_shift=fisheye_shift)
        _content_raw = content
        if stabilize:
            if stab is None:
                _h0, _w0 = content.shape[:2]
                if vspan is None:
                    vspan = _auto_vspan(_w0, _h0)
                stab = Stabilizer180(_w0, _h0, span, vspan)
                anc = content
                if stab_anchor_s is not None and float(stab_anchor_s) != start_s:
                    try:
                        _cap2 = cv2.VideoCapture(video)
                        _cap2.set(cv2.CAP_PROP_POS_MSEC, float(stab_anchor_s) * 1000.0)
                        _ok2, _raw2 = _cap2.read()
                        _cap2.release()
                        if _ok2:
                            _anc, _ = normalize_frame(_raw2, span=span,
                                                      region=list(meta["region"]),
                                                      fisheye_shift=fisheye_shift)
                            if _anc.shape[:2] == (content.shape[0], content.shape[1]):
                                anc = _anc
                    except Exception:
                        anc = content
                stab.anchor(anc)
            content, _sinfo = stab.update(content)
            if _sinfo["ok"]:
                stab_ok += 1
            else:
                stab_fail += 1
        proc, enh = _enhance_frame(content, enhance)
        enh_counts[enh] = enh_counts.get(enh, 0) + 1
        if W is None:
            H, W = content.shape[:2]
            if vspan is None:
                vspan = _auto_vspan(W, H)
            grid = build_grid(span, fov, vspan)
            metric = make_metric(cal, W, H)
            if motion_filter:
                motion_layer = MotionLayer(W, H)
            # Pitch-line overlay for the render (drawn at W,H, so it must be built
            # here, after W,H are known). Prefers a separate paint-refit overlay
            # calibration so the drawn pitch sits on the paint; detection/metrics
            # still use `cal`.
            _ovc = ov_cal
            if _ovc and (_ovc.get("quality", {}) or {}).get("valid", False):
                try:
                    _op = _ovc.get("pitch") or {}
                    _po = {"P": np.array(_ovc["camera_pose"]["position_m"], float),
                           "rvec": np.array(_ovc["camera_pose"]["rotation_vector"],
                                            float)}
                    _osp = float(_ovc.get("span_deg", span))
                    _ovs = float(_ovc.get("vspan_deg", vspan))
                    _L2 = float(_op.get("length", 105.0)) / 2.0
                    _W2 = float(_op.get("width", 68.0)) / 2.0
                    _t = np.linspace(0, 1, 24)
                    _th = np.linspace(0, 2 * np.pi, 64)

                    def _seg(x0, z0, x1, z1):
                        return np.stack([x0 + (x1 - x0) * _t, np.zeros(24),
                                         z0 + (z1 - z0) * _t], 1)
                    _lines = [_seg(-_L2, -_W2, _L2, -_W2), _seg(_L2, -_W2, _L2, _W2),
                              _seg(_L2, _W2, -_L2, _W2), _seg(-_L2, _W2, -_L2, -_W2),
                              _seg(-_L2, 0, _L2, 0),
                              np.stack([9.15 * np.cos(_th), np.zeros(64),
                                        9.15 * np.sin(_th)], 1)]
                    pitch_overlay = []
                    for _ln in _lines:
                        _xs, _ys = pitch3d_to_equirect(_ln, _po, W, H, _osp, _ovs)
                        _xs, _ys = np.ravel(_xs), np.ravel(_ys)
                        _ok = np.isfinite(_xs) & np.isfinite(_ys)
                        if int(_ok.sum()) >= 2:
                            pitch_overlay.append(
                                np.stack([_xs[_ok], _ys[_ok]], 1).astype(np.int32))
                except Exception:
                    pitch_overlay = None
            if (goals and cal_valid and ball_model is not None
                    and int(cal.get("version", 1)) >= 2):
                try:
                    gp = calib_pitch_polygon(cal, W, H)
                except Exception:
                    gp = None
                goal_pose = {"P": np.array(cal["camera_pose"]["position_m"], float),
                             "rvec": np.array(cal["camera_pose"]["rotation_vector"], float)}
                lock = BallLockOn(lock_ball_model, W, H, pitch_poly=gp,
                                  imgsz=BALL_LOCK_IMGSZ,
                                  candidate_filter=pitch_roi_filter(cal, W, H))
            # The calibration's projected goal box is off the paint (ground-line
            # dominated, far corners ill-conditioned). Anchor the BOX to the user's
            # traced goal frames instead, tracked from their reference frame.
            if goals and cal_valid and int(cal.get("version", 1)) >= 2 and trace:
                try:
                    anchor = GoalAnchor(cal, trace, W, H, cal_path=calibration)
                    if verbose:
                        print(f"  [goal] anchor: {anchor.reason}; "
                              f"sides={sorted(anchor.sides)}")
                except Exception as e:                        # noqa: BLE001
                    anchor = None
                    if verbose:
                        print(f"  [goal] anchor unavailable: {e}")
            # The traced outline sits on the paint, so prefer it over the fitted
            # pose (ill-conditioned on touchline cameras). Grass is the last resort.
            trace_poly = pitch_polygon_from_trace(trace, W, H) if trace else None
            if roi and trace_poly is None and not (metric and metric["valid"]):
                roi_poly = grass_roi_polygon(proc)
        fidx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        if stabilize and stab is not None:
            stab_R[fidx] = stab.R_abs.copy()

        # goal ball lock-on + goal-box anchor (optional). Scans are expensive
        # (~2 s each) so only run a few, and only while searching.
        if goals and (lock is not None or (anchor is not None and anchor.ok)):
            t = fidx / fps
            if stabilize:
                # the goal subsystem (lock-on ball + paint-anchored box + calib
                # polygons) stays in the raw, unstabilized pixel space it was
                # validated in — warping it dropped the fast ball during a shot
                _src, _ = _enhance_frame(_content_raw, enhance)
            else:
                _src = proc
            lf = _src if _src.shape[:2] == (H, W) else cv2.resize(_src, (W, H))
            if anchor is not None and anchor.ok:
                anchor.observe(t, lf)
                anchor_draw = {}
                for _side in anchor.sides:
                    _d = anchor.drift(_side, t)
                    if _d is not None:
                        anchor_draw[_side] = anchor.snapped(_side, _d[0], _d[1])
            if lock is not None and lock.state == "locked":
                rec = lock.update(t, lf)
                if rec is not None and rec[4]:
                    lock_trail.append([round(t, 3), round(rec[1], 1),
                                       round(rec[2], 1), round(rec[3], 3)])
                    if rec[3] >= DISPLAY_BALL_CONF:
                        lock_draw = (rec[1], rec[2])
                        lock_last_xy = lock_draw
                    else:
                        lock_draw = None        # weak detection -> don't claim ball
                else:
                    lock_draw = None
            elif lock is not None and acq_attempts < 12 and t >= scan_pause_until:
                # retry after loss as well as at the start; each acquisition is
                # ~10 s of scanning, so keep a global cap on attempts.
                if not scan_times or t - scan_times[-1] >= 0.4:
                    scan_buf.append(lf)
                    scan_times.append(t)
                if len(scan_buf) >= 5:
                    seed = lock.acquire(scan_buf, scan_times)
                    acq_attempts += 1
                    scan_buf, scan_times = [], []
                    if seed is not None:
                        if verbose:
                            print(f"  [goal] lock-on acquired at {t:.1f}s "
                                  f"({seed['x']:.0f},{seed['y']:.0f}) n={seed['n']}")
                        for tt, xx, yy, cc, _ok in lock.trail:
                            lock_trail.append([round(tt, 3), round(xx, 1),
                                               round(yy, 1), round(cc, 3)])
                    else:
                        scan_pause_until = t + 5.0
                        if verbose:
                            print(f"  [goal] acquisition failed at {t:.1f}s; retry later")

        # players: tile -> detect -> merge (equirect px)
        dets = []
        for img, yaw, pitch, f, tid in tile_equirect(proc, grid, span, vspan=vspan):
            r = player_model.predict(img, imgsz=1280, conf=player_conf, verbose=False)[0]
            if r.boxes is None or not len(r.boxes):
                continue
            for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
                if c == 0:
                    dets.append({"tile_id": tid, "yaw": yaw, "pitch": pitch, "fov": f,
                                 "bbox": tuple(map(float, b)), "conf": float(s), "cls": 0})
        merged, _ = merge_to_equirect(dets, span, W, H, criterion="center", vspan=vspan)

        # Play-view pass (layer A): zoomed perspective crop of the play area, where
        # far players are ~2.4x bigger. Boxes mapped back to equirect px and merged
        # with the wide tile detections (zoom boxes win on duplicates).
        zp_view = None
        zp_vboxes = []
        if zoom_play and proc.shape[:2] == (H, W):
            if prev_ball_xy is not None and 0 <= fidx - prev_ball_fidx <= 8:
                ztgt = prev_ball_xy
            elif zp_target is not None:
                ztgt = zp_target
            else:
                ztgt = (W * 0.5, H * 0.55)
            tyaw = (ztgt[0] / W - 0.5) * span
            tvspan = vspan if vspan else 180.0
            tpitch = (0.5 - ztgt[1] / H) * tvspan - 4.0
            if not zp_init:
                zp_yaw, zp_pitch, zp_init = tyaw, tpitch, True
            else:
                _a = 1.0 - (1.0 - PLAY_ZOOM_ALPHA) ** (
                    max(step, 1) * 30.0 / max(fps, 1.0))
                zp_yaw += _a * (tyaw - zp_yaw)
                zp_pitch += _a * (tpitch - zp_pitch)
            zp_yaw = float(np.clip(zp_yaw, -span / 2.0, span / 2.0))
            zp_pitch = float(np.clip(zp_pitch, -58.0, 8.0))
            zp_view = equirect_to_perspective(proc, zp_yaw, zp_pitch, PLAY_ZOOM_FOV,
                                              PLAY_ZOOM_W, PLAY_ZOOM_H,
                                              h_span_deg=span, v_span_deg=tvspan)
            rz = player_model.predict(zp_view, imgsz=PLAY_ZOOM_IMGSZ,
                                      conf=player_conf, verbose=False)[0]
            zdets = []
            if rz.boxes is not None:
                for c, s, b in zip(rz.boxes.cls.cpu().numpy().astype(int),
                                   rz.boxes.conf.cpu().numpy(),
                                   rz.boxes.xyxy.cpu().numpy()):
                    if c != 0:
                        continue
                    bb, ctr = _zoom_view_map_box(
                        tuple(map(float, b)), zp_yaw, zp_pitch, PLAY_ZOOM_FOV,
                        PLAY_ZOOM_W, PLAY_ZOOM_H, W, H, span, tvspan)
                    zdets.append({"tile_id": "zoom", "yaw": zp_yaw,
                                  "pitch": zp_pitch, "conf": float(s), "cls": 0,
                                  "bbox": bb, "bbox_linear": bb, "center": ctr})
                    zp_vboxes.append({"view": tuple(map(float, b)),
                                      "eq_center": ctr, "conf": float(s)})
            if zdets:
                # second-layer seed: a detection seen by BOTH the wide tiles and
                # the zoom view is cross-confirmed (`agree`), one seen by only one
                # pass is not. Propagated to the track as an agreement ratio.
                for z in zdets:
                    z["agree"] = any(_same_center(m, z) for m in merged)
                for m in merged:
                    m["agree"] = any(_same_center(m, z) for z in zdets)
                merged = [m for m in merged if not m["agree"]] + zdets

        merged = [m for m in merged if _plausible_player_box(m["bbox"])]
        roi_mode = None
        if roi and trace_poly is not None:
            # ROI from the user's traced pitch outline (ground-contact point)
            merged, _ = trace_roi_filter(merged, trace_poly,
                                         margin_frac=roi_margin_frac)
            roi_mode = "trace"
        elif roi and metric and metric["valid"]:
            # fallback: calibration-derived ground rectangle
            merged = [m for m in merged
                      if metric["on_pitch"]((m["bbox"][0] + m["bbox"][2]) / 2.0,
                                            m["bbox"][3])]
            roi_mode = "pose"
        elif roi_poly is not None:
            kept, _ = roi_filter(merged, roi_poly)
            if len(merged) >= 8 and len(kept) < max(3, GRASS_ROI_MIN_KEEP * len(merged)):
                # The colour-derived hull missed most of the pitch (night/floodlit
                # frames segment only the lit patches). Dropping real players is
                # worse than keeping a few off-pitch ones.
                roi_mode = "grass-rejected"
            else:
                merged = kept
                roi_mode = "grass"

        # hard off-pitch reject (calibration metres): drop anyone whose ground
        # point is clearly beyond the touchlines/goal lines — catches people behind
        # the goal or on the sidelines that slip the pixel ROI.
        if metric and metric["valid"]:
            _pd = (cal.get("pitch") or {}) if cal else {}
            _hl = float(_pd.get("length", 105.0)) / 2.0 + 1.0
            _hw = float(_pd.get("width", 68.0)) / 2.0 + 1.0
            _keep = []
            for _m in merged:
                _mp = metric["to_pitch"]((_m["bbox"][0] + _m["bbox"][2]) / 2.0,
                                         _m["bbox"][3])
                if _mp and abs(_mp[0]) <= _hl and abs(_mp[1]) <= _hw:
                    _keep.append(_m)
            merged = _keep

        # track
        tracks = []
        if merged:
            d = sv.Detections(xyxy=np.array([m["bbox"] for m in merged], float),
                              confidence=np.array([m["conf"] for m in merged], float),
                              class_id=np.zeros(len(merged), int))
            # Pass the content frame so the tracker's appearance Re-ID (jersey HSV)
            # runs — without it, re-identification is position-only and far players
            # fragment into new ids whenever the detector blinks.
            _tframe = proc if proc.shape[:2] == (H, W) else cv2.resize(proc, (W, H))
            tr = tracker.update(d, frame=_tframe, strict_iou=False)
            if tr is not None and tr.tracker_id is not None:
                # match tracker outputs to the input merged detections to recover
                # per-detection metadata (agree flag)
                _det_c = np.array([[(m["bbox"][0] + m["bbox"][2]) / 2.0,
                                    (m["bbox"][1] + m["bbox"][3]) / 2.0]
                                   for m in merged], float)
                _has_agree = any("agree" in m for m in merged)
                for i in range(len(tr)):
                    tid = int(tr.tracker_id[i])
                    track_hits[tid] = track_hits.get(tid, 0) + 1
                    # First frame: emit everything so a 1-frame run still shows
                    # players. After that, a track needs `track_min_hits` frames.
                    if frames and track_hits[tid] < track_min_hits:
                        continue
                    x1, y1, x2, y2 = map(float, tr.xyxy[i])
                    gx, gy = (x1 + x2) / 2, y2            # GROUND CONTACT (bottom-centre)
                    rec = {"id": tid, "bbox": [round(v, 1) for v in (x1, y1, x2, y2)],
                           "conf": round(float(tr.confidence[i]), 3),
                           "eq_ground": [round(gx, 1), round(gy, 1)]}
                    if len(_det_c) and _has_agree:
                        _cx, _cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                        _di = int(np.argmin(np.hypot(_det_c[:, 0] - _cx,
                                                     _det_c[:, 1] - _cy)))
                        _ta = track_agree.setdefault(tid, [0, 0])
                        _ta[1] += 1
                        _ta[0] += int(bool(merged[_di].get("agree", False)))
                        rec["agreement"] = round(_ta[0] / max(_ta[1], 1), 2)
                    if metric:
                        m = metric["to_pitch"](gx, gy)
                        if m:
                            rec["pitch_m"] = m
                    # per-track off-pitch reject: a far-field ground point that
                    # projects well beyond the touchlines/goal lines is a bystander
                    # or a projection blow-up -> drop it before it is drawn/counted.
                    if pitch_half is not None and rec.get("pitch_m"):
                        _x, _z = rec["pitch_m"]
                        if abs(_x) > pitch_half[0] + 1.0 or abs(_z) > pitch_half[1] + 1.0:
                            continue
                    tracks.append(rec)
        # duplicate-box suppression: two track ids on the same person (IoU>=0.55)
        # rendered as doubled/ghost boxes -> keep the higher-confidence box
        if len(tracks) > 1:
            _kept = []
            for p in sorted(tracks, key=lambda q: (-float(q.get("conf", 0.0)),
                                                   int(q["id"]))):
                b = p["bbox"]
                dup = False
                for k in _kept:
                    c = k["bbox"]
                    xi1, yi1 = max(b[0], c[0]), max(b[1], c[1])
                    xi2, yi2 = min(b[2], c[2]), min(b[3], c[3])
                    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
                    ua = (b[2] - b[0]) * (b[3] - b[1]) \
                        + (c[2] - c[0]) * (c[3] - c[1]) - inter
                    if ua > 0 and inter / ua >= 0.55:
                        dup = True
                        break
                if not dup:
                    _kept.append(p)
            tracks = sorted(_kept, key=lambda q: int(q["id"]))
        # motion layer (layer C): drop people who never moved and sit far from
        # the moving players (seated spectators / standing staff) — zero-trace
        # off-pitch filter; moving players feed the play-point cloud.
        if motion_layer is not None and tracks:
            mres = motion_layer.update(proc, fidx, tracks, fps=fps)
            _off_dist = OFF_PITCH_DIST_FRAC * W
            keep = []
            for p in tracks:
                r = mres.get(p["id"], {})
                p["motion_speed"] = r.get("speed")
                p["motion_vel"] = [r.get("vx", 0.0), r.get("vy", 0.0)]
                if (r.get("speed") or 0.0) >= 8.0:
                    track_moving[p["id"]] = track_moving.get(p["id"], 0) + 1
                if r.get("static_confirmed"):
                    if moving_pts:
                        gx, gy = p["eq_ground"]
                        dmin = min(float(np.hypot(gx - mx, gy - my))
                                   for mx, my in moving_pts)
                        if dmin > _off_dist:
                            continue                    # off-pitch static person
                elif r and ((r.get("speed") or 0.0) >= 8.0
                            or (r.get("diff") or 0.0) >= 0.15):
                    # only clearly moving players define the play region (a noisy
                    # near-static track next to the seats must not shrink the
                    # distance of the seated people to the play cloud)
                    moving_pts.append((p["eq_ground"][0], p["eq_ground"][1]))
                keep.append(p)
            if len(moving_pts) > 240:
                moving_pts = moving_pts[-240:]
            tracks = keep
        if tracks:
            zp_target = (float(np.median([p["eq_ground"][0] for p in tracks])),
                         float(np.median([p["eq_ground"][1] for p in tracks])))
        if _aim_fix is not None and fidx in _aim_fix:
            zp_target = _aim_fix[fidx]
        if team_struct is not None:
            for p in tracks:
                if p.get("pitch_m"):
                    team_struct.observe(p["id"], p["pitch_m"][0], p["pitch_m"][1])

        # ball: low-confidence full-frame candidates -> temporal trail tracker
        ball_rec = None

        def _ball_conf_cap(cx_, cy_, cf):
            """A static white object far BEYOND the pitch (ground-ray position
            >4 m past the lines, e.g. a far-sideline white shirt) read high conf
            from the wide model and parked the trail. Cap its conf below the
            tracker's high-conf bypass so only something that MOVES there can
            become the trail (an airborne ball also moves)."""
            if metric and metric["valid"] and pitch_half is not None:
                try:
                    _mp = metric["to_pitch"](cx_, cy_)
                    if _mp and (abs(_mp[0]) > pitch_half[0] + 4.0
                                or abs(_mp[1]) > pitch_half[1] + 4.0):
                        return min(float(cf), 0.45)
                except Exception:
                    pass
            return float(cf)

        if ball_model is not None:
            # For converted dual-fisheye clips the raw frame is not in the same
            # (linear) space as the content, so run the ball model on content.
            fisheye_conv = bool(meta.get("fisheye"))
            ball_frame = content if fisheye_conv else raw
            if enh == "clahe":
                ball_frame, _ = _enhance_frame(ball_frame, "clahe")
            r = ball_model.predict(ball_frame, imgsz=BALL_IMGSZ, conf=BALL_CAND_CONF,
                                   verbose=False)[0]
            cands = []
            if r.boxes is not None:
                rx, ry = ((0, 0) if fisheye_conv
                          else (meta["region"][0], meta["region"][1]))
                for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                                   r.boxes.conf.cpu().numpy(),
                                   r.boxes.xyxy.cpu().numpy()):
                    if c != 0:
                        continue
                    x1, y1, x2, y2 = map(float, b)
                    w, h = x2 - x1, y2 - y1
                    if not (3.0 <= w <= 100.0 and 3.0 <= h <= 100.0
                            and 0.4 <= (w / h) <= 2.5):
                        continue
                    cx = (x1 + x2) / 2.0 - rx
                    cy = (y1 + y2) / 2.0 - ry
                    if trace_poly is not None:
                        if cv2.pointPolygonTest(trace_poly, (float(cx), float(cy)),
                                                True) < -20.0:
                            continue
                    elif metric and metric["valid"]:
                        if metric["on_pitch"](cx, cy) is False:
                            continue
                    cands.append({"x": cx, "y": cy, "w": w, "h": h,
                                  "conf": _ball_conf_cap(cx, cy, s)})
            # motion-blob ball candidates: static-camera background subtraction
            # (rolling median of past content frames) -> bright compact moving
            # blobs. SUSTAIN-ONLY: a global spray (~25/frame) fragmented the
            # tracker and triggered wrong locks — blobs are only injected within
            # 90 px of a live trail (acquisition stays with the models).
            if BALL_MOTION_BLOB_ENABLED:
                try:
                    _g = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
                    if fidx % 2 == 0:
                        bg_buf.append(_g)
                        if len(bg_buf) > 16:
                            bg_buf.pop(0)
                    if (len(bg_buf) >= 8 and prev_ball_xy is not None
                            and 0 <= fidx - prev_ball_fidx <= 6):
                        _bg = np.median(np.stack(bg_buf, 0), axis=0).astype(np.int16)
                        _gb = _g.astype(np.int16)
                        _mb = ((_gb - _bg) > 22).astype(np.uint8)   # brighter only
                        if trace_poly is not None:
                            _pm = np.zeros((H, W), np.uint8)
                            cv2.fillPoly(_pm, [np.asarray(trace_poly, np.int32)], 1)
                            _pm = cv2.dilate(_pm, np.ones((25, 25), np.uint8))
                            _mb &= _pm
                        else:
                            _mb[:int(H * 0.40), :] = 0
                        _pbx, _pby = prev_ball_xy
                        _nb, _lb, _sb, _cb = cv2.connectedComponentsWithStats(_mb, 8)
                        for _i in range(1, _nb):
                            _x, _y, _w, _h, _a = _sb[_i]
                            if not (3 <= _a <= 120 and 2 <= _w <= 16
                                    and 2 <= _h <= 16):
                                continue
                            if not (0.55 <= _w / max(_h, 1) <= 1.8):
                                continue
                            if _a / max(_w * _h, 1) < 0.5:
                                continue
                            _cx, _cy = _cb[_i]
                            if np.hypot(_cx - _pbx, _cy - _pby) > 90.0:
                                continue
                            _inb = False
                            for p in tracks:
                                bx1, by1, bx2, by2 = p["bbox"]
                                bw, bh = bx2 - bx1, by2 - by1
                                if (bx1 + 0.15 * bw) <= _cx <= (bx2 - 0.15 * bw) \
                                        and by1 <= _cy <= (by1 + 0.85 * bh):
                                    _inb = True
                                    break
                            if _inb:
                                continue
                            cands.append({"x": float(_cx), "y": float(_cy),
                                          "w": float(_w), "h": float(_h),
                                          "conf": BALL_MOTION_BLOB_CONF})
                except Exception:
                    pass
            # play-view ball (layer A): the zoomed play crop makes the ball
            # broadcast-sized; candidates mapped back to content px.
            if zoom_play and zp_view is not None and PLAY_ZOOM_BALL_ENABLED:
                tvspan = vspan if vspan else 180.0
                zc = []

                def _accept_pv(ex, ey, ew, eh, conf_v):
                    if not (2.0 <= ew <= 100.0 and 2.0 <= eh <= 100.0):
                        return
                    if trace_poly is not None:
                        if cv2.pointPolygonTest(trace_poly, (float(ex), float(ey)),
                                                True) < -20.0:
                            return
                    elif metric and metric["valid"]:
                        if metric["on_pitch"](ex, ey) is False:
                            return
                    if _ball_in_player_body(ex, ey, tracks):
                        return
                    zc.append({"x": float(ex), "y": float(ey), "w": ew, "h": eh,
                               "conf": _ball_conf_cap(ex, ey, conf_v)})

                rzb = play_ball_model.predict(zp_view, imgsz=BALL_IMGSZ,
                                              conf=PLAY_ZOOM_BALL_CONF,
                                              verbose=False)[0]
                if rzb.boxes is not None and len(rzb.boxes):
                    for c, sc, bb in zip(rzb.boxes.cls.cpu().numpy().astype(int),
                                         rzb.boxes.conf.cpu().numpy(),
                                         rzb.boxes.xyxy.cpu().numpy()):
                        if c != 0:
                            continue
                        zx1, zy1, zx2, zy2 = map(float, bb)
                        zw, zh = zx2 - zx1, zy2 - zy1
                        if not (4.0 <= zw <= 120.0 and 4.0 <= zh <= 120.0
                                and 0.4 <= zw / zh <= 2.5):
                            continue
                        zcx, zcy = (zx1 + zx2) / 2.0, (zy1 + zy2) / 2.0
                        ex, ey = perspective_px_to_equirect(
                            zcx, zcy, zp_yaw, zp_pitch, PLAY_ZOOM_FOV,
                            PLAY_ZOOM_W, PLAY_ZOOM_H, W, H,
                            h_span_deg=span, v_span_deg=tvspan)
                        ex2, ey2 = perspective_px_to_equirect(
                            zcx + zw / 2.0, zcy + zh / 2.0, zp_yaw, zp_pitch,
                            PLAY_ZOOM_FOV, PLAY_ZOOM_W, PLAY_ZOOM_H, W, H,
                            h_span_deg=span, v_span_deg=tvspan)
                        ew, eh = 2.0 * abs(ex2 - ex), 2.0 * abs(ey2 - ey)
                        # The zoom view inflates ball confidence (a white shirt or
                        # sock at the far sideline reads 0.7-0.8): scale to the
                        # wide-pass range so a static zoom detection still needs
                        # motion to become the emitted trail.
                        _accept_pv(ex, ey, ew, eh, sc * PLAY_ZOOM_BALL_CONF_SCALE)

                # bright-blob candidates on the play view: on the PASC click GT the
                # ball is a bright round blob (V>150, S<110, area 12-1500 px) found
                # within 10 px in 4/5 clicks where crop2 saw it in 1/5. Low conf so
                # the trail tracker still requires motion; player-body filter drops
                # socks/shoes as above.
                if PLAY_ZOOM_BLOB_ENABLED:
                    try:
                        hsv_v = cv2.cvtColor(zp_view, cv2.COLOR_BGR2HSV)
                        m_b = ((hsv_v[..., 2] > 150) & (hsv_v[..., 1] < 110)
                               ).astype(np.uint8)
                        nb, _lab, stats_b, cents_b = cv2.connectedComponentsWithStats(
                            m_b, 8)
                        for i in range(1, nb):
                            xb, yb, wb, hb, areab = stats_b[i]
                            if not (12 <= areab <= 1500
                                    and 0.4 <= wb / max(hb, 1) <= 2.5):
                                continue
                            bcx, bcy = cents_b[i]
                            ex, ey = perspective_px_to_equirect(
                                float(bcx), float(bcy), zp_yaw, zp_pitch,
                                PLAY_ZOOM_FOV, PLAY_ZOOM_W, PLAY_ZOOM_H, W, H,
                                h_span_deg=span, v_span_deg=tvspan)
                            _accept_pv(ex, ey, 8.0, 8.0, PLAY_ZOOM_BLOB_CONF)
                    except Exception:
                        pass

                # WASB heatmap candidate: 3-frame stack of the play view, peak of
                # the last frame's heatmap (the model was trained on our rendered
                # play-view sequences; human-click GT median 7.3 px).
                if wasb_model is not None:
                    try:
                        _im = cv2.resize(zp_view, (512, 288),
                                         interpolation=cv2.INTER_AREA)
                        _im = cv2.cvtColor(_im, cv2.COLOR_BGR2RGB).astype(
                            np.float32) / 255.0
                        _im = ((_im - np.array([0.485, 0.456, 0.406], np.float32))
                               / np.array([0.229, 0.224, 0.225], np.float32))
                        wasb_buf.append(_im.transpose(2, 0, 1))
                        if len(wasb_buf) > 3:
                            wasb_buf.pop(0)
                        if len(wasb_buf) == 3:
                            _x = np.concatenate(wasb_buf, 0)[None]
                            with _torch.no_grad():
                                _out = wasb_model(
                                    _torch.from_numpy(_x).cuda())[0]
                            _hm = _torch.sigmoid(_out[0, 2]).cpu().numpy()
                            _v, _u = np.unravel_index(np.argmax(_hm), _hm.shape)
                            _prob = float(_hm[_v, _u])
                            if _prob >= PLAY_WASB_MIN_PROB:
                                _vx = _u / (512.0 / 1280.0)
                                _vy = _v / (512.0 / 1280.0)
                                _ex, _ey = perspective_px_to_equirect(
                                    float(_vx), float(_vy), zp_yaw, zp_pitch,
                                    PLAY_ZOOM_FOV, PLAY_ZOOM_W, PLAY_ZOOM_H,
                                    W, H, h_span_deg=span, v_span_deg=tvspan)
                                _accept_pv(_ex, _ey, 8.0, 8.0,
                                           _prob * PLAY_WASB_CONF_SCALE)
                    except Exception:
                        pass
                if zc:
                    cands = merge_candidates(cands + zc, radius=14.0)

            # Zoom-first ball detection: aim a zoomed perspective camera at the action
            # (ball prediction if tracked, else the players' centroid) and detect the
            # ball on that view where it is ~20 px (the model's training scale).
            # Mapped back to content px and fed to the same tracker; the wide pass above
            # keeps global awareness so nothing outside the zoom is lost.
            if BALL_ZOOMVIEW_ENABLED and proc.shape[:2] == (H, W):
                if prev_ball_xy is not None and 0 <= fidx - prev_ball_fidx <= 8:
                    ztgt = prev_ball_xy
                elif tracks:
                    ztgt = (float(np.median([p["eq_ground"][0] for p in tracks])),
                            float(np.median([p["eq_ground"][1] for p in tracks])))
                else:
                    ztgt = (W * 0.5, H * 0.55)
                tyaw = (ztgt[0] / W - 0.5) * span
                tvspan = vspan if vspan else 180.0
                tpitch = (0.5 - ztgt[1] / H) * tvspan
                if not zv_init:
                    zv_yaw, zv_pitch, zv_init = tyaw, tpitch, True
                else:
                    _a = 1.0 - (1.0 - BALL_ZOOMVIEW_ALPHA) ** (max(step, 1) * 30.0 / max(fps, 1.0))
                    zv_yaw += _a * (tyaw - zv_yaw)
                    zv_pitch += _a * (tpitch - zv_pitch)
                zv_pitch = float(np.clip(zv_pitch, -70.0, 15.0))
                zv = equirect_to_perspective(proc, zv_yaw, zv_pitch,
                                             BALL_ZOOMVIEW_FOV, BALL_ZOOMVIEW_W,
                                             BALL_ZOOMVIEW_H, h_span_deg=span,
                                             v_span_deg=tvspan)
                rz = ball_model.predict(zv, imgsz=BALL_IMGSZ, conf=BALL_ZOOMVIEW_CONF,
                                        verbose=False)[0]
                zc = []
                if rz.boxes is not None:
                    for c, sc, bb in zip(rz.boxes.cls.cpu().numpy().astype(int),
                                         rz.boxes.conf.cpu().numpy(),
                                         rz.boxes.xyxy.cpu().numpy()):
                        if c != 0:
                            continue
                        zx1, zy1, zx2, zy2 = map(float, bb)
                        zw, zh = zx2 - zx1, zy2 - zy1
                        if not (4.0 <= zw <= 120.0 and 4.0 <= zh <= 120.0
                                and 0.4 <= zw / zh <= 2.5):
                            continue
                        zcx, zcy = (zx1 + zx2) / 2.0, (zy1 + zy2) / 2.0
                        ex, ey = perspective_px_to_equirect(
                            zcx, zcy, zv_yaw, zv_pitch, BALL_ZOOMVIEW_FOV,
                            BALL_ZOOMVIEW_W, BALL_ZOOMVIEW_H, W, H,
                            h_span_deg=span, v_span_deg=tvspan)
                        ex2, ey2 = perspective_px_to_equirect(
                            zcx + zw / 2.0, zcy + zh / 2.0, zv_yaw, zv_pitch,
                            BALL_ZOOMVIEW_FOV, BALL_ZOOMVIEW_W, BALL_ZOOMVIEW_H,
                            W, H, h_span_deg=span, v_span_deg=tvspan)
                        ew, eh = 2.0 * abs(ex2 - ex), 2.0 * abs(ey2 - ey)
                        if not (2.0 <= ew <= 100.0 and 2.0 <= eh <= 100.0):
                            continue
                        if trace_poly is not None:
                            if cv2.pointPolygonTest(trace_poly, (float(ex), float(ey)),
                                                    True) < -20.0:
                                continue
                        elif metric and metric["valid"]:
                            if metric["on_pitch"](ex, ey) is False:
                                continue
                        # an honest ball cannot sit inside a player's body
                        if _ball_in_player_body(ex, ey, tracks):
                            continue
                        zc.append({"x": float(ex), "y": float(ey), "w": ew, "h": eh,
                                   "conf": float(sc)})
                if zc:
                    cands = merge_candidates(cands + zc, radius=14.0)

            # Guided local re-detection while a track is live: if the full-frame
            # pass didn't find the ball near its predicted position, zoom into that
            # spot (and optionally search a motion blob) so a small ball isn't lost.
            cands_full = list(cands)   # snapshot before zoom injection
            if (ball_zoom and prev_ball_xy is not None
                    and 0 <= fidx - prev_ball_fidx <= 3
                    and fidx - last_full_ball_fidx <= BALL_ZOOM_MAX_STREAK
                    and proc.shape[:2] == (H, W)):
                # velocity-extrapolated widened zoom was tried 12-22 and measured
                # WORSE (v7: trail vs verified reference median 49 vs 16 px) →
                # reverted to the fixed last-position window
                px, py = prev_ball_xy
                if not any(np.hypot(c["x"] - px, c["y"] - py) <= BALL_ZOOM_GATE
                           for c in cands):
                    extra = guided_zoom_candidates(
                        ball_model, proc, px, py, win=BALL_ZOOM_WIN,
                        up=BALL_ZOOM_UP, conf=BALL_ZOOM_CONF,
                        gate=BALL_ZOOM_GATE, imgsz=BALL_IMGSZ)
                    if ball_blob:
                        blob = motion_blob_near_prediction(
                            prev_gray, cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY),
                            proc, px, py)
                        if blob is not None:
                            extra.append(blob)
                    if extra:
                        # same verification as the other ball sources: the zoom
                        # re-detector returns RAW conf (0.8+) and bypassed both
                        # the trace ROI and the beyond-pitch conf cap — a white
                        # object past the far line got locked onto (parked trail)
                        _ex2 = []
                        for c in extra:
                            if trace_poly is not None\
                                    and cv2.pointPolygonTest(
                                        trace_poly,
                                        (float(c["x"]), float(c["y"])),
                                        True) < -20.0:
                                continue
                            if _ball_in_player_body(c["x"], c["y"], tracks):
                                continue
                            c = dict(c)
                            c["conf"] = _ball_conf_cap(c["x"], c["y"], c["conf"])
                            _ex2.append(c)
                        if _ex2:
                            cands = merge_candidates(cands + _ex2, radius=14.0)
            best = ball_tracker.update(fidx, cands)
            if os.environ.get("GH_BALL_DEBUG") == "1":
                _top = sorted(cands, key=lambda c: -c["conf"])[:6]
                print(f"  [balldbg f{fidx}] n={len(cands)} top="
                      f"{[(round(c['x']), round(c['y']), round(c['conf'], 2)) for c in _top]}",
                      flush=True)
                if best is not None:
                    print(f"      -> best ({round(best['x'])},{round(best['y'])}) "
                          f"c{round(best['conf'], 2)} hits {best['hits']}", flush=True)
            if best is not None:
                bx, by = float(best["x"]), float(best["y"])
                # self-confirmation guard: guided zoom only re-detects around the
                # previous ball, so a wrong lock can sustain itself forever. If a
                # track has had NO primary-source (wide / play-view / blob / WASB)
                # candidate within 20 px for >1.5 s, drop the lock and re-acquire.
                _prim = any(np.hypot(c["x"] - bx, c["y"] - by) <= 20.0
                            and float(c.get("conf", 0)) >= 0.10
                            for c in cands_full)
                if _prim:
                    guided_only_streak = 0
                else:
                    guided_only_streak += 1
                if guided_only_streak > 45:
                    ball_tracker.reset()
                    guided_only_streak = 0
                    prev_ball_xy = None
                    prev_ball_fidx = -(10 ** 9)
                    prev_ball_vel = (0.0, 0.0)
                    last_full_ball_fidx = -(10 ** 9)
                    best = None
            if best is not None:
                bx, by = float(best["x"]), float(best["y"])
                prev_ball_xy = (bx, by)
                prev_ball_fidx = fidx
                prev_ball_vel = (float(best.get("vx", 0.0)),
                                 float(best.get("vy", 0.0)))
                if any(np.hypot(c["x"] - bx, c["y"] - by) <= BALL_ZOOM_GATE
                       and float(c.get("conf", 0)) >= BALL_FULL_CONF
                       for c in cands_full):
                    last_full_ball_fidx = fidx
                rec = {"eq": [round(bx, 1), round(by, 1)],
                       "conf": round(float(best["conf"]), 3),
                       "id": int(best["id"])}
                if int(best["last"]) != fidx:
                    rec["predicted"] = True
                if metric:
                    m = metric["to_pitch"](bx, by)
                    if m:
                        rec["pitch_m"] = m
                ball_rec = rec
                ball_trail.append([fidx, round(bx, 1), round(by, 1),
                                   round(float(best["conf"]), 3)])
            if ball_blob:
                prev_gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)

        frames.append({"frame": fidx, "t": round(fidx / fps, 2),
                       "players": tracks, "ball": ball_rec})

        # team labels every run (not just when rendering): sample kit colour from
        # the clean content frame or the play-view crop (torso ~2.4x bigger),
        # cluster, then apply the <=10 outfield/team cap. Cap priority: tracks
        # that moved (motion_speed>=8 on >=5 frames) first — far-sideline people
        # standing still lose to real players; then by sample count.
        if team_clf is not None:
            for p in tracks:
                vb = None
                if zp_view is not None and zp_vboxes:
                    tx = (p["bbox"][0] + p["bbox"][2]) / 2.0
                    ty = (p["bbox"][1] + p["bbox"][3]) / 2.0
                    tol = 0.6 * max(8.0, p["bbox"][3] - p["bbox"][1])
                    bd = 1e9
                    for _zb in zp_vboxes:
                        d = float(np.hypot(_zb["eq_center"][0] - tx,
                                           _zb["eq_center"][1] - ty))
                        if d < bd:
                            bd, vb = d, _zb
                    if vb is not None and bd > tol:
                        vb = None
                if vb is not None:
                    team_clf.sample(zp_view, p["id"], vb["view"], fidx)
                else:
                    team_clf.sample(proc, p["id"], p["bbox"], fidx)
            if (not getattr(team_clf, "_prescan_done", False)
                    and team_clf.n_ready_tracks >= 8
                    and fidx - last_cluster_fidx >= 96):
                team_clf.cluster()          # only when no frozen prescan model
                last_cluster_fidx = fidx
        _roles = team_struct.roles() if team_struct is not None else {}
        _gk_team = (team_struct.gk_teams(team_clf.get_team)
                    if (team_struct is not None and team_clf is not None) else {})

        def _cap_weight(tid):
            # verification layer + STABILITY: the priority is computed once per
            # track (when it reaches 10 samples) and then frozen, so the <=10 cap
            # keeps the same tracks labelled across frames (no Team<->Unknown
            # flicker). Priority: wide x zoom confirmed > moving > sample count.
            tid = int(tid)
            if tid in cap_weight:
                return cap_weight[tid]
            if team_clf is None or team_clf.sample_count(tid) < 10:
                return -1
            ag = track_agree.get(tid)
            agr = (ag[0] / max(ag[1], 1)) if ag else 0.0
            w = 0
            if agr >= 0.4:
                w += 200000
            if track_moving.get(tid, 0) >= 5:
                w += 100000
            w += team_clf.sample_count(tid)
            cap_weight[tid] = w
            return w

        # <=10 outfield/team per frame (11 incl. a goalkeeper; refs/GKs are Other)
        _flabels = (frame_labels(tracks, team_clf.get_team, _roles,
                                 max_outfield=10, weight=_cap_weight)
                    if team_clf is not None else {})
        for p in tracks:
            _tid = p["id"]
            _lab = _flabels.get(_tid, "Unknown")
            _prev = track_final_label.get(_tid)
            # cap membership sticks: an already-coloured track must not grey out
            # (Unknown) just because another team-mate enters the frame — that
            # was the residual Unknown<->Team flicker at the <=10 cap boundary
            if _prev in ("Team A", "Team B") and _lab == "Unknown":
                _lab = _prev
            if _lab in ("Team A", "Team B"):
                track_final_label[_tid] = _lab
            p["team"] = _lab

        if render is not None or follow is not None:
            # annotated content (drawn on the equirect, then optionally reprojected)
            vis = proc.copy()
            # The auto content region drifts a few px per frame; the writer is a
            # fixed size, and cv2 silently drops frames whose size differs.
            if vis.shape[1] != W or vis.shape[0] != H:
                vis = cv2.resize(vis, (W, H), interpolation=cv2.INTER_AREA)
            if pitch_overlay:                       # calibrated pitch lines on the paint
                for _pl in pitch_overlay:
                    cv2.polylines(vis, [_pl], False, (0, 165, 255), 2, cv2.LINE_AA)
            for p in tracks:
                x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
                team = p.get("team", "Unknown")
                col = TEAM_BGR.get(team, TEAM_BGR["Unknown"])
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                tag = f'#{p["id"]} {team}' if team != "Unknown" else f'#{p["id"]}'
                if team == "GK" and p["id"] in _gk_team:
                    tag = f'#{p["id"]} GK ({_gk_team[p["id"]]})'
                if p.get("pitch_m"):
                    tag += f'  {p["pitch_m"][0]:.1f},{p["pitch_m"][1]:.1f} m'
                org = (x1, max(16, y1 - 6))
                cv2.putText(vis, tag, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, tag, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
                # motion layer made visible: cyan arrow = ground-point velocity
                # (camera-compensated, px/s * 0.35 s) for clearly moving tracks
                _mv = p.get("motion_vel")
                if _mv and (p.get("motion_speed") or 0.0) >= 8.0:
                    _gx, _gy = (x1 + x2) // 2, y2
                    _ex = int(_gx + float(_mv[0]) * 0.35)
                    _ey = int(_gy + float(_mv[1]) * 0.35)
                    if abs(_ex - _gx) + abs(_ey - _gy) >= 4:
                        cv2.arrowedLine(vis, (_gx, _gy), (_ex, _ey),
                                        (255, 255, 0), 2, cv2.LINE_AA,
                                        tipLength=0.25)
            if anchor_draw:
                # goal mouth anchored to the real painted goal (tracked trace),
                # drawn ON TOP of the player boxes in a distinct colour so it reads.
                for _side, _pts in anchor_draw.items():
                    _p = np.asarray(_pts, np.int32)
                    cv2.polylines(vis, [_p], True, (0, 0, 255), 3)
                    _tx, _ty = int(np.mean(_p[:, 0])) - 34, max(16, int(np.min(_p[:, 1])) - 8)
                    cv2.putText(vis, f"goal:{_side}", (_tx, _ty),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(vis, f"goal:{_side}", (_tx, _ty),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            if (ball_rec and ball_rec.get("conf", 0) >= DISPLAY_BALL_CONF
                    and not ball_rec.get("predicted")):
                cv2.circle(vis, tuple(int(v) for v in ball_rec["eq"]), 12, (0, 215, 255), 2)
            # Honest ball marker: a real ball cannot be inside a player. When the
            # lock-on point lands on a body in a crowd, say "ball lost" rather than
            # drawing a person as the ball.
            _ball_on_player = (lock_draw is not None and any(
                _in_player_body(lock_draw[0], lock_draw[1], p["bbox"]) for p in tracks))
            if lock_draw is not None and not _ball_on_player:
                lx, ly = int(lock_draw[0]), int(lock_draw[1])
                cv2.circle(vis, (lx, ly), 12, (255, 200, 0), 2)      # cyan: locked far ball
                cv2.putText(vis, "ball", (lx + 14, ly + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, "ball", (lx + 14, ly + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 200, 0), 1, cv2.LINE_AA)
            elif lock is not None and lock.state == "locked" and lock_last_xy is not None:
                lx, ly = int(lock_last_xy[0]), int(lock_last_xy[1])
                cv2.putText(vis, "ball lost", (lx + 14, ly + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, "ball lost", (lx + 14, ly + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1, cv2.LINE_AA)
            elif lock is not None and lock.state != "locked" and goals:
                cv2.putText(vis, "ball: searching...", (14, 64),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, "ball: searching...", (14, 64),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
            hdr = f'{fidx / fps:6.1f}s   players {len(tracks)}'
            if not (cal and cal.get("quality", {}).get("valid", False)):
                hdr += "   (no calibration — positions unavailable)"
            cv2.putText(vis, hdr, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, hdr, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            if render is not None:
                if writer is None:
                    writer = cv2.VideoWriter(render, cv2.VideoWriter_fourcc(*"mp4v"),
                                             max(fps / max(step, 1), 1.0), (W, H))
                writer.write(vis)
            if follow is not None:
                # target a CONFIDENT measured ball, else the players' ground centroid
                tgt = None
                _ball_ok = bool(ball_rec and ball_rec.get("conf", 0) >= DISPLAY_BALL_CONF
                                and not ball_rec.get("predicted"))
                if _ball_ok:
                    tgt = (ball_rec["eq"][0], ball_rec["eq"][1])
                elif tracks:
                    tgt = (float(np.median([p["eq_ground"][0] for p in tracks])),
                           float(np.median([p["eq_ground"][1] for p in tracks])))
                if tgt is not None:
                    # snap onto the first target, then ease for a jitter-free follow
                    cam_yaw, cam_pitch = compute_camera_pose(
                        tgt, cam_yaw, cam_pitch,
                        dt=max(step, 1) / max(fps, 1.0), span=span, eq_w=W, eq_h=H,
                        alpha=(1.0 if not cam_init else 0.1),
                        v_span=float(vspan) if vspan else 180.0)
                    cam_init = True
                # clean normal-looking camera: render from the un-annotated frame
                fsrc = proc if follow_clean else vis
                if fsrc.shape[1] != W or fsrc.shape[0] != H:
                    fsrc = cv2.resize(fsrc, (W, H), interpolation=cv2.INTER_AREA)
                view = equirect_to_perspective(fsrc, cam_yaw, cam_pitch, FOLLOW_FOV,
                                               FW, FH, h_span_deg=span, v_span_deg=vspan)
                if fwriter is None:
                    fwriter = cv2.VideoWriter(follow, cv2.VideoWriter_fourcc(*"mp4v"),
                                              max(fps / max(step, 1), 1.0), (FW, FH))
                fwriter.write(view)
        n += 1
        if max_frames and len(frames) >= max_frames:
            break
        if verbose and len(frames) % 20 == 0:
            print(f"  {len(frames)} frames, {len(tracks)} tracks this frame, "
                  f"{time.time()-t0:.0f}s")
    cap.release()
    if writer is not None:
        writer.release()
        _transcode_h264(render, verbose)
    if fwriter is not None:
        fwriter.release()
        _transcode_h264(follow, verbose)

    anchor_info = {}
    goal_candidates = []
    if stabilize and stab_R and lock_trail:
        # lock-on ran on raw frames; bring its trail into the stabilized space
        # of the players/calibration so identity checks and goal geometry agree
        lock_trail = _map_trail_raw_to_stab(lock_trail, stab_R, fps, W, H,
                                            span, vspan)
    if goals and goal_pose is not None and W is not None:
        players_by_idx = {fr["frame"]: (fr.get("players") or []) for fr in frames}

        # --- self-check 1: is the goal BOX on the real painted goal? ----------
        if anchor is not None and anchor.ok:
            for _side in anchor.sides:
                st = anchor.stats[_side]
                dq = [s[3] for s in anchor.samples[_side]]
                anchor_info[_side] = {
                    "label": anchor.sides[_side]["label"],
                    "best_score": round(st["best_score"], 3),
                    "best_paint_cov": round(st["best_cov"], 3),
                    "median_score": round(float(np.median(dq)), 3) if dq else 0.0,
                    "n_frames": len(dq),
                    "verified": bool(st["best_score"] >= 0.70
                                     and st["best_cov"] >= 0.35),
                }
            verified_sides = {s for s, v in anchor_info.items() if v["verified"]}
        else:
            verified_sides = set()
            if verbose:
                why = anchor.reason if anchor is not None else "no anchor"
                print(f"  [goal] no goal-box anchor ({why}); no goal can be confirmed")

        srcs = [("lockon", [(x, y, int(round(t * fps)), c) for t, x, y, c in lock_trail]),
                ("fullframe", [(x, y, int(f), c) for f, x, y, c in ball_trail])]
        by_name = dict(srcs)
        for side in ("left", "right"):
            side_ev = []
            for name, pts in srcs:
                if not pts:
                    continue
                for e in detect_goal_entries(pts, goal_pose, side, W, H,
                                             span, vspan, fps=fps):
                    e["source"] = name
                    # --- self-check 2: is the ball trail on the BALL, not a player?
                    ident, frac = _ball_identity(e, by_name[name], players_by_idx, fps)
                    e["ball_identity"] = ident
                    e["on_player_frac"] = round(frac, 2)
                    e["box_verified"] = side in verified_sides
                    e["trusted"] = bool(e["box_verified"] and ident == "ok")
                    side_ev.append(e)
            # --- Route C: confirm a goal the crowd occludes at the line --------
            tev = _trajectory_goal(lock_trail, players_by_idx, goal_pose, side,
                                   W, H, span, vspan, fps,
                                   box_verified=side in verified_sides)
            if tev is not None:
                side_ev.append(tev)
            side_ev.sort(key=lambda e: e["t_start"])
            kept = []
            for e in side_ev:                  # one event per side per ~5 s
                if kept and abs(e["t_start"] - kept[-1]["t_start"]) < 5.0:
                    # keep the more trustworthy event; on a tie prefer the
                    # trajectory confirmation (it survives the crowd occlusion).
                    if (e["trusted"] and not kept[-1]["trusted"]) or (
                            e["trusted"] == kept[-1]["trusted"]
                            and e["source"] == "trajectory"
                            and kept[-1]["source"] != "trajectory"):
                        kept[-1] = e
                    continue
                kept.append(e)
            goal_candidates.extend(kept)
        # A goal is only reported as a GOAL when box AND ball identity both check
        # out. Candidates that fail either are kept (honestly) but not claimed.
        goal_events = [e for e in goal_candidates if e["trusted"]]

        # shot events: any fast coherent ball run whose extrapolated path reaches
        # a goal mouth (scored, saved or wide-of-the-keeper alike). Informational.
        shot_events = []
        for name, pts in srcs:
            if not pts:
                continue
            for side in ("left", "right"):
                for e in detect_shots_px(pts, goal_pose, side, W, H, span, vspan,
                                         fps=fps):
                    e["source"] = name
                    shot_events.append(e)
        shot_events.sort(key=lambda e: (e["side"], e["t_start"]))
        _shots = []
        for e in shot_events:
            if (_shots and e["side"] == _shots[-1]["side"]
                    and abs(e["t_start"] - _shots[-1]["t_start"]) < 5.0):
                if e["approach_px_s"] > _shots[-1]["approach_px_s"]:
                    _shots[-1] = e
                continue
            _shots.append(e)
        for e in _shots:
            g = next((g for g in goal_events if g["side"] == e["side"]
                      and abs(g["t_start"] - e["t_start"]) < 6.0), None)
            e["goal_t"] = float(g["t_start"]) if g is not None else None
        shot_events = _shots
        if verbose:
            for e in shot_events:
                print(f"  [shot] {e['side']} t={e['t_start']:.2f}s "
                      f"approach={e['approach_px_s']:.0f}px/s "
                      f"goal={'yes' if e['goal_t'] is not None else 'no'}")
        if verbose:
            for s, v in anchor_info.items():
                print(f"  [goal] anchor {s} ({v['label']}): score={v['best_score']:.2f} "
                      f"paint={v['best_paint_cov']:.2f} n={v['n_frames']} "
                      f"verified={v['verified']}")
            for e in goal_candidates:
                tag = "GOAL" if e["trusted"] else "candidate (unconfirmed)"
                print(f"  [goal] {tag}: {e['side']} t={e['t_start']:.2f}s "
                      f"src={e['source']} box_ok={e['box_verified']} "
                      f"ball={e['ball_identity']}(on_player={e['on_player_frac']}) "
                      f"approach={e['approach_px_s']:.0f}px/s")

    out = {
        "version": TRACK_VERSION, "mode": MODE, "video": str(video),
        "image_size": [W, H], "span_deg": span, "vspan_deg": vspan,
        "span_source": span_source, "vspan_source": vspan_source,
        "enhance": enhance, "enhance_counts": enh_counts,
        "layout": meta["layout"], "region": meta["region"],
        "calibration_valid": bool(cal and cal.get("quality", {}).get("valid", False)),
        "roi_mode": roi_mode, "roi_margin_frac": roi_margin_frac,
        "track_activation": track_activation, "track_min_hits": track_min_hits,
        "tracker_strict_iou": False,
        "fps": fps, "frames": frames, "ball_trail": ball_trail,
        "goals_enabled": bool(goals), "goal_events": goal_events,
        "goal_candidates": goal_candidates, "goal_anchor": anchor_info,
        "shot_events": shot_events,
        "ball_lockon_trail": lock_trail,
        "stabilize": ({"anchor_s": stab_anchor_s, "frames_ok": stab_ok,
                       "frames_fail": stab_fail} if stabilize else None),
        "team_labels": (team_clf.all_labels if team_clf is not None else None),
        "team_roles": ({str(k): list(v) for k, v in team_struct.roles().items()}
                       if team_struct is not None else None),
        "gk_teams": ({str(k): v for k, v in team_struct.gk_teams(team_clf.get_team).items()}
                     if (team_struct is not None and team_clf is not None) else None),
    }
    if verbose:
        print(f"done: {len(frames)} frames in {time.time()-t0:.0f}s; "
              f"ball detections {len(ball_trail)}; calibration_valid={out['calibration_valid']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--span", type=float, default=None,
                    help="horizontal span (default: calibration span, else 180)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--no-ball", action="store_true")
    ap.add_argument("--region", type=int, nargs=4, default=None,
                    help="pin the content crop [x y w h] (must match the calibration frame)")
    ap.add_argument("--trace", default=None,
                    help="calibration trace JSON; its pitch outline becomes the ROI")
    ap.add_argument("--roi-margin-frac", type=float, default=0.08,
                    help="ground-contact margin as a fraction of bbox height")
    ap.add_argument("--track-activation", type=float, default=TRACK_ACTIVATION,
                    help="ByteTrack activation threshold (0 = track all kept detections)")
    ap.add_argument("--track-min-hits", type=int, default=TRACK_MIN_HITS,
                    help="frames a track must appear before it is emitted")
    ap.add_argument("--vspan", type=float, default=None,
                    help="vertical span of the content (default: calibration vspan_deg, "
                         "else inferred from the content aspect)")
    ap.add_argument("--enhance", choices=["none", "clahe", "auto"], default=ENHANCE,
                    help="low-light enhancement (auto = CLAHE only on dark frames)")
    ap.add_argument("--render", default=None, help="write an annotated mp4 here")
    ap.add_argument("--render-follow", default=None,
                    help="write a virtual follow-camera mp4 here")
    ap.add_argument("--out", default="out/track.json")
    ap.add_argument("--goals", action="store_true",
                    help="run goal-ball lock-on and emit goal_events (needs a valid "
                         "calibration whose trace includes the goal frames)")
    ap.add_argument("--no-ball-zoom", action="store_true",
                    help="disable guided zoomed re-detection around the predicted "
                         "ball (on by default)")
    ap.add_argument("--ball-blob", action="store_true",
                    help="also search a motion blob near the prediction "
                         "(experimental; hurt accuracy on the eval clip)")
    ap.add_argument("--overlay-calibration", default=None,
                    help="separate calibration used ONLY to draw the pitch-line "
                         "overlay (e.g. the paint-refit); detection/metrics keep "
                         "--calibration. If <cal>_refit.json exists next to the "
                         "calibration it is used automatically.")
    ap.add_argument("--player-model", default=None,
                    help="player detector weights (default: PLAYER_MODEL)")
    ap.add_argument("--player-conf", type=float, default=None,
                    help="player detection confidence on tiles (default: PLAYER_CONF)")
    ap.add_argument("--ball-model", default=None,
                    help="ball detector weights (default: BALL_MODEL engine)")
    ap.add_argument("--follow-fov", type=float, default=50.0,
                    help="horizontal FOV (deg) of the virtual follow camera (smaller=more zoomed)")
    ap.add_argument("--follow-overlay", action="store_true",
                    help="draw player boxes/labels on the follow video (default: clean)")
    ap.add_argument("--stabilize", action="store_true",
                    help="spherical camera stabilization (visual gyro) anchored to the "
                         "reference frame so the calibration stays valid on shaky clips")
    ap.add_argument("--stabilize-anchor", type=float, default=None,
                    help="anchor time in seconds (default: the calibration trace frame,"
                         " else the first processed frame)")
    ap.add_argument("--no-zoom-play", action="store_true",
                    help="disable the zoomed play-view detection pass (players+ball "
                         "on a 42-deg perspective crop; on by default)")
    ap.add_argument("--no-motion-filter", action="store_true",
                    help="disable the motion-based off-pitch filter (static people "
                         "far from the moving players are dropped; on by default)")
    a = ap.parse_args()
    res = run(a.video, a.calibration, a.span, start_s=a.start, max_frames=a.frames,
              step=a.step, ball=not a.no_ball, region=a.region, render=a.render,
              follow=a.render_follow,
              trace=a.trace, roi_margin_frac=a.roi_margin_frac,
              track_activation=a.track_activation, track_min_hits=a.track_min_hits,
              vspan=a.vspan, enhance=a.enhance, goals=a.goals,
              ball_zoom=not a.no_ball_zoom, ball_blob=a.ball_blob,
              overlay_calibration=a.overlay_calibration,
              player_weights=a.player_model, player_conf=a.player_conf,
              ball_weights=a.ball_model,
              follow_fov=a.follow_fov, follow_clean=not a.follow_overlay,
              stabilize=a.stabilize, stabilize_anchor=a.stabilize_anchor,
              zoom_play=not a.no_zoom_play, motion_filter=not a.no_motion_filter)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
