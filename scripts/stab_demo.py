"""Side-by-side stabilization demo clip: raw | stabilized, with fixed guide lines.

    python scripts/stab_demo.py --video clip.mkv --start 268 --frames 150 \
        --out out/_stab_demo_sbs.mp4
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stabilize180 import Stabilizer180
from equirect import normalize_frame
import dual_fisheye as _df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, default=268.0)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--out", default="out/_stab_demo_sbs.mp4")
    ap.add_argument("--width", type=int, default=800)
    a = ap.parse_args()
    try:
        fish = _df.clip_pitch_shift(a.video)
    except Exception:
        fish = None
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000.0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stab = None
    writer = None
    for i in range(a.frames):
        ok, raw = cap.read()
        if not ok:
            break
        content, _ = normalize_frame(raw, fisheye_shift=fish)
        H, W = content.shape[:2]
        if stab is None:
            stab = Stabilizer180(W, H, 180.0, round(180.0 * H / W, 2))
            stab.anchor(content)
            st, _ = stab.update(content)
        else:
            st, _ = stab.update(content)
        w2 = a.width
        h2 = int(round(H * w2 / W))
        ra = cv2.resize(content, (w2, h2), interpolation=cv2.INTER_AREA)
        sb = cv2.resize(st, (w2, h2), interpolation=cv2.INTER_AREA)
        # fixed guide lines drawn on BOTH (horizon-ish bands) so drift is visible
        for frac, col in ((0.30, (0, 255, 255)), (0.42, (0, 255, 0))):
            yy = int(h2 * frac)
            cv2.line(ra, (0, yy), (w2, yy), col, 1)
            cv2.line(sb, (0, yy), (w2, yy), col, 1)
        cv2.putText(ra, f"RAW  t={a.start + i / fps:.1f}s", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(sb, "STABILIZED", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2, cv2.LINE_AA)
        frame = np.hstack([ra, sb])
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    cap.release()
    if writer is not None:
        writer.release()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
