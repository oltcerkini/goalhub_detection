#!/usr/bin/env python3
"""Mine HARD-NEGATIVE and POSITIVE ball crops from video automatically.

Principle: the ball MOVES; the things that fool the detector (ad-board glyphs,
line marks, scoreboards, static white blobs) stay put. So cluster detector
candidates across time:
  - a blob at ~the same pixel over ~1 s  -> STATIC -> hard NEGATIVE crop;
  - the tracker's moving path            -> POSITIVE crop.
Crops are saved (empty label txt = background) so a YOLO fine-tune learns
"ball != board/line/foot".

    python mine_ball_crops.py --video <f> --start 300 --dur 15 --kind tactical \
        --tag tacA --out ball_mined [--neg_per_seg 120]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
import ultralytics                                  # noqa: E402
from ball_zoom import detect_patches               # noqa: E402
from equirect import normalize_frame               # noqa: E402

CROP = 128          # saved crop size (px)


def ball_sized(z):
    w, h = z.get("w", 0), z.get("h", 0)
    return 6 <= w <= 45 and 6 <= h <= 45 and 0.5 <= w / max(h, 1) <= 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=15.0)
    ap.add_argument("--kind", choices=["tactical", "180"], default="tactical")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="ball_mined")
    ap.add_argument("--neg_per_seg", type=int, default=120)
    ap.add_argument("--nframes", type=int, default=9, help="frames ~1 s apart")
    a = ap.parse_args()

    model = ultralytics.YOLO("ball_detector_yolo26m.pt")
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if a.kind == "180":
        cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
        ok, raw = cap.read(); c0, _ = normalize_frame(raw); H, W = c0.shape[:2]
    else:
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    out_neg = Path(a.out) / "images" / "neg"
    out_neg.mkdir(parents=True, exist_ok=True)

    # sample ~1 s apart frames; collect ball-sized candidates per frame
    per_frame = []
    step = a.dur / max(1, a.nframes - 1)
    wins = [(x, y, 200) for y in range(int(H * 0.30), H - 200, 170)
            for x in range(0, W - 200, 170)]
    cap = cv2.VideoCapture(a.video)
    for k in range(a.nframes):
        t = a.start + k * step
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, raw = cap.read()
        if not ok:
            continue
        frame = normalize_frame(raw)[0] if a.kind == "180" else raw
        cands = [z for z in detect_patches(model, frame, wins, up=3.0, conf=0.22, imgsz=1024)
                 if ball_sized(z)]
        per_frame.append((frame, cands))
    cap.release()

    # cluster candidates across frames by position (a static blob recurs at the
    # same spot). Use all candidates and a 10 px radius.
    clusters = []          # {x,y,pts:[(fi,cx,cy)], frame_ref}
    for fi, (frame, cands) in enumerate(per_frame):
        for z in sorted(cands, key=lambda z: -z["conf"])[:8]:
            for cl in clusters:
                if np.hypot(cl["x"] - z["x"], cl["y"] - z["y"]) <= 10:
                    cl["pts"].append((fi, z["x"], z["y"]));
                    cl["x"] = np.mean([p[1] for p in cl["pts"]])
                    cl["y"] = np.mean([p[2] for p in cl["pts"]])
                    break
            else:
                clusters.append({"x": z["x"], "y": z["y"], "pts": [(fi, z["x"], z["y"])]})

    # static cluster: present in many distinct frames, low spread -> NEGATIVE
    nframes = len(per_frame)
    saved = 0
    static_docs = []
    for cl in clusters:
        frames_hit = {p[0] for p in cl["pts"]}
        xs = np.std([p[1] for p in cl["pts"]]); ys = np.std([p[2] for p in cl["pts"]])
        if len(frames_hit) >= max(3, nframes - 2) and xs < 5 and ys < 5:
            fi = cl["pts"][0][0]; frame = per_frame[fi][0]
            x, y = int(cl["x"]), int(cl["y"])
            if x < CROP//2 or y < CROP//2 or x >= W-CROP//2 or y >= H-CROP//2:
                continue
            crop = frame[y-CROP//2:y+CROP//2, x-CROP//2:x+CROP//2]
            name = f"{a.tag}_neg_{saved:04d}.jpg"
            cv2.imwrite(str(out_neg / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (Path(a.out) / "labels" / "neg").mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "labels" / "neg" / (name[:-4] + ".txt")).write_text("")
            saved += 1
            if len(static_docs) < 8:
                static_docs.append(crop.copy())
            if saved >= a.neg_per_seg:
                break
    print(f"{a.tag}: {len(per_frame)} frames, {len(clusters)} clusters, "
          f"saved {saved} static NEGATIVE crops")
    if static_docs:
        cv2.imwrite(str(Path(a.out) / f"_neg_check_{a.tag}.jpg"),
                    np.hstack([cv2.resize(c, (128, 128)) for c in static_docs]),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
