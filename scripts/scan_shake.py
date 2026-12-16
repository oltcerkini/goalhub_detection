"""Scan VR180 clips for camera shake: per-frame rotation trajectory stats.

    python scripts/scan_shake.py [clip.mkv ...] [--every-sec 60] [--frames 45]

Windows of `--frames` consecutive frames are sampled every `--every-sec`
seconds: estimate the frame-to-frame 3-DoF rotation (visual gyro,
stabilize180.estimate_rotation) and report per-axis jitter (std / max step)
and drift over the window.
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stabilize180 import estimate_rotation, euler_from_R
from equirect import normalize_frame
from spherical_tiling import detect_span


def _safe(s):
    return s.encode("ascii", "replace").decode()


def scan(path, every_sec=60.0, n_frames=45, down=3, max_windows=60):
    cap = cv2.VideoCapture(path)
    try:
        import dual_fisheye as _df
        fish = _df.clip_pitch_shift(path)
    except Exception:
        fish = None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    name = _safe(os.path.basename(path)[:60])
    if n <= 0:
        print(f"{name}: cannot read")
        return
    dur = n / fps
    print(f"\n=== {name}  dur={dur:.0f}s")
    starts = [int(s * fps) for s in np.arange(every_sec / 2, dur, every_sec)]
    if len(starts) > max_windows:
        starts = [starts[int(i)] for i in np.linspace(0, len(starts) - 1, max_windows)]
    rows = []
    for start in starts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        prev = None
        R_abs = np.eye(3)
        steps = []
        fails = 0
        span = vspan = None
        for i in range(n_frames):
            ok, raw = cap.read()
            if not ok:
                break
            content, meta = normalize_frame(raw, fisheye_shift=fish)
            if span is None and content.size:
                h, w = content.shape[:2]
                span = detect_span(w, h, 180.0)
                vspan = round(min(180.0, max(20.0, 180.0 * h / w)), 2)
            gray = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                res = estimate_rotation(prev, gray, span, vspan, down=down,
                                        orb_features=3000)
                if res is None:
                    fails += 1
                else:
                    R_abs = res["R"] @ R_abs
                    steps.append(euler_from_R(res["R"]))
            prev = gray
        if not steps:
            rows.append((start / fps, None))
            continue
        st = np.array(steps)
        y, p, r = euler_from_R(R_abs)
        rows.append((start / fps, (st.std(axis=0), np.abs(st).max(), (y, p, r), fails,
                                   len(steps))))
    for t, r in rows:
        if r is None:
            print(f"  t={t:6.0f}s  no estimates")
            continue
        std, mx, drift, fails, ns = r
        flag = "  <-- SHAKY" if (std.max() > 0.08 or mx > 0.5) else ""
        print(f"  t={t:6.0f}s  jitter yaw/pitch/roll "
              f"{std[0]:.3f}/{std[1]:.3f}/{std[2]:.3f}  maxstep {mx:.2f}  "
              f"drift {drift[0]:+.2f}/{drift[1]:+.2f}/{drift[2]:+.2f}  "
              f"fails {fails}/{ns + fails}{flag}")
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--every-sec", type=float, default=60.0)
    ap.add_argument("--frames", type=int, default=45)
    ap.add_argument("--down", type=int, default=3)
    ap.add_argument("--max-windows", type=int, default=60)
    a = ap.parse_args()
    vids = a.videos or [
        "assets/180Videos/Barca Academy Austin 04B Blue vs FC DallasAlamo 4K 180VR [llQXdpryFjI].mkv",
        "assets/180Videos/Barca Academy Austin 04B vs Challenger United 04B Predators 4k 180VR [qZiuleQYujQ].mkv",
        "assets/180Videos/Barca Academy Austin 11B Garnet vs Titans 4K 180VR [4HSjuJZR3p8].mkv",
        "assets/180Videos/D.D.WOLVES FC - 19th January 2026 4K - Full View (VR-180) [A1WwetUCZoA].mkv",
        "assets/180Videos/PASC Fire vs Lower Mac Impact - 2nd Half VR180 [9MzVv9Aq9sk].mkv",
        "assets/180Videos/Sports Football -- Viewpt Nano [j2iM3LCEjK0].mkv",
        "assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - 2nd Half - VR180 [M_9XLrqoXdM].mkv",
        "assets/yt_downloads/PASC U11 Red Dragons vs Nether⧸VSA Skyline FC - 2nd Half - VR180 [japek9W5QmQ].mkv",
        "assets/yt_downloads/PASC U12 Red Dragons vs Henlopen Sharks - 2nd Half VR180 [2wFRbvCNTYg].mkv",
    ]
    for v in vids:
        try:
            scan(v, a.every_sec, a.frames, a.down, a.max_windows)
        except Exception as e:
            print(f"{_safe(os.path.basename(v)[:50])}: ERROR {e}")


if __name__ == "__main__":
    main()
