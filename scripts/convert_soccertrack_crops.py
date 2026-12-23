"""Rebuild the SoccerTrack v2 training set at NATIVE resolution: 1280x720 crops
around the play from the 3840x1906 panoramic frames, boxes at native scale
(34-74 px players = our zoom-crop domain). The earlier 1280-wide resize shrank
players to 11-25 px (bad for far-player training).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path("datasets_ext/soccertrack_v2")
OUT = Path("datasets_ext/player_r6_st")     # soccertrack native crops
CW, CH = 1280, 720
SAMPLE_S = 2.0


def main():
    boxes = pd.read_parquet(ROOT / "annotations" / "boxes.parquet")
    for s in ("images/train", "images/val", "labels/train", "labels/val"):
        (OUT / s).mkdir(parents=True, exist_ok=True)
    videos = sorted((ROOT / "videos").glob("*.mp4"))
    print("videos", len(videos), flush=True)
    tot_tr = tot_va = 0
    for si, vp in enumerate(videos):
        seq = int(vp.stem)
        sub = boxes[boxes["sequence"] == seq]
        if not len(sub):
            sub = boxes[boxes["sequence"].astype(str) == vp.stem]
        if not len(sub):
            print("seq", seq, "no boxes"); continue
        split = "train" if si < 8 else "val"
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, int(round(SAMPLE_S * fps)))
        maxf = int(sub["frame"].max())
        frames_want = list(range(0, min(n_total, maxf) + 1, stride))
        got = 0
        for f in frames_want:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, raw = cap.read()
            if not ok:
                break
            fb = sub[sub["frame"] == f]
            if not len(fb):
                continue
            H, W = raw.shape[:2]
            cx = float(np.median(fb["x"] + fb["w"] / 2.0))
            cy = float(np.median(fb["y"] + fb["h"] / 2.0))
            x0 = int(np.clip(cx - CW / 2, 0, max(0, W - CW)))
            y0 = int(np.clip(cy - CH / 2, 0, max(0, H - CH)))
            crop = raw[y0:y0 + CH, x0:x0 + CW]
            if crop.shape[0] < CH or crop.shape[1] < CW:
                continue
            lines = []
            for _, r in fb.iterrows():
                x, y, w, h = float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])
                bx1, by1, bx2, by2 = x - x0, y - y0, x - x0 + w, y - y0 + h
                # require the box mostly inside the crop
                ix = min(bx2, CW) - max(bx1, 0)
                iy = min(by2, CH) - max(by1, 0)
                if ix < 0.6 * w or iy < 0.6 * h:
                    continue
                bx1, by1 = max(0.0, bx1), max(0.0, by1)
                bx2, by2 = min(float(CW), bx2), min(float(CH), by2)
                if bx2 - bx1 < 3 or by2 - by1 < 8:
                    continue
                lines.append(f"0 {(bx1 + bx2) / 2 / CW:.6f} "
                             f"{(by1 + by2) / 2 / CH:.6f} "
                             f"{(bx2 - bx1) / CW:.6f} {(by2 - by1) / CH:.6f}")
            if not lines:
                continue
            stem = f"stc_{seq}_{f:05d}"
            cv2.imwrite(str(OUT / "images" / split / f"{stem}.jpg"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            got += 1
            if split == "train":
                tot_tr += 1
            else:
                tot_va += 1
        cap.release()
        print(f"seq {seq}: {got} crops ({split})", flush=True)
    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: player\n")
    print("TOTAL crops train", tot_tr, "val", tot_va)


if __name__ == "__main__":
    main()
