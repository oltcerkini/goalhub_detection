"""Render more play-view background sequences from all library clips (for the
synthetic moving-ball WASB data). Each clip contributes several windows; the
crop pose is fixed per window, aimed at the turf-mask centroid of a sample frame
(works for any clip without calibration)."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame  # noqa: E402
from spherical_projection import equirect_to_perspective  # noqa: E402
from team_classifier import _turf_mask  # noqa: E402
import dual_fisheye as _df  # noqa: E402

OUT = Path("datasets/wasb_playview")
ZFOV, ZW, ZH = 42.0, 1280, 720
CLIP_KEYS = ["llQXdpryFjI", "qZiuleQYujQ", "4HSjuJZR3p8", "A1WwetUCZoA",
             "9MzVv9Aq9sk", "j2iM3LCEjK0", "M_9XLrqoXdM", "japek9W5QmQ",
             "2wFRbvCNTYg"]


def find_clip(key):
    for base in ("assets/180Videos", "assets/yt_downloads"):
        for p in Path(base).glob("*.mkv"):
            if key in p.name:
                return str(p)
    return None


def turf_center(frame):
    small = cv2.resize(frame, (640, int(640 * frame.shape[0] / frame.shape[1])))
    bgr = small.reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    m = _turf_mask(bgr, hsv)
    if m.sum() < 500:
        return None
    ys, xs = np.nonzero(m.reshape(small.shape[:2]))
    W, H = frame.shape[1], frame.shape[0]
    cx = float(np.median(xs)) / small.shape[1] * W
    cy = float(np.median(ys)) / small.shape[0] * H
    return cx, cy


def render_window(video, start_s, n_frames, seq, key):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dual = key not in ("llQXdpryFjI", "qZiuleQYujQ", "4HSjuJZR3p8")  # fisheye clips
    shift = _df.clip_pitch_shift(video) if dual else None
    f0 = int(start_s * fps)
    if f0 + n_frames >= n_total:
        f0 = max(0, n_total - n_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    d = OUT / "frames" / seq
    d.mkdir(parents=True, exist_ok=True)
    pose = None
    saved = 0
    for i in range(n_frames):
        ok, raw = cap.read()
        if not ok:
            break
        if dual:
            content, _ = normalize_frame(raw, span=180.0, fisheye_shift=shift)
            span, vspan = 180.0, 120.0
        else:
            content, meta = normalize_frame(raw, span=180.0)
            span = 180.0
            vspan = span * content.shape[0] / content.shape[1]
        H, W = content.shape[:2]
        if pose is None:
            c = turf_center(content)
            if c is None:
                c = (W * 0.5, H * 0.55)
            yaw = (c[0] / W - 0.5) * span
            pitch = float(np.clip((0.5 - c[1] / H) * vspan, -58.0, 8.0))
            pose = (yaw, pitch)
        view = equirect_to_perspective(content, pose[0], pose[1], ZFOV, ZW, ZH,
                                       h_span_deg=span, v_span_deg=vspan)
        cv2.imwrite(str(d / f"{i:05d}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved += 1
    cap.release()
    print(seq, "saved", saved, "pose", pose, flush=True)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--windows", type=int, default=2,
                    help="windows per clip")
    a = ap.parse_args()
    gt_all = json.load(open(OUT / "gt.json", encoding="utf-8"))
    for key in CLIP_KEYS:
        clip = find_clip(key)
        if clip is None:
            print("missing clip", key)
            continue
        cap = cv2.VideoCapture(clip)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = n_total / max(fps, 1e-6)
        cap.release()
        for w in range(a.windows):
            seq = f"bg_{key}_{w}"
            if (OUT / "frames" / seq).exists():
                print("exists", seq)
                continue
            start_s = dur * (0.12 + 0.55 * w / max(a.windows - 1, 1)) \
                if a.windows > 1 else dur * 0.2
            n = render_window(clip, start_s, a.frames, seq, key)
            gt_all[seq] = {"gt": {}, "n": n}
            (OUT / "gt.json").write_text(json.dumps(gt_all, indent=1))
    print("DONE", sum(1 for k in gt_all if k.startswith("bg_")), "bg seqs")


if __name__ == "__main__":
    main()
