"""Mine hard negatives for the crop2 play-view ball model.

Runs the crop2 model on the ball-free play-view sequences
(datasets/wasb_playview/frames bg_* — 20 sequences, 4,040 frames) and takes
frames with false detections into a new training set `datasets/ball_crop_ft3`
= hardlinks of ball_crop_ft2 (1142/43) + the mined negative frames (empty
labels).
"""
import glob
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SRC = Path("datasets/ball_crop_ft2")
DST = Path("datasets/ball_crop_ft3")
FRAMES = Path("datasets/wasb_playview/frames")
GTJ = "datasets/wasb_playview/gt.json"
MODEL = "ball_detector_yolo26m_1280_crop2.pt"
STRIDE = 8
CONF = 0.15


def link_tree():
    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f in sorted((SRC / "images" / split).glob("*.jpg")):
            t = DST / "images" / split / f.name
            if not t.exists():
                os.link(f, t)
        for f in sorted((SRC / "labels" / split).glob("*.txt")):
            t = DST / "labels" / split / f.name
            if not t.exists():
                shutil.copyfile(f, t)
    (DST / "data.yaml").write_text(
        f"path: {DST.resolve().as_posix()}\ntrain: images/train\n"
        f"val: images/val\nnames:\n  0: ball\n")


def main():
    g = json.load(open(GTJ))
    nb = [k for k, v in g.items() if not v.get("gt")]
    m = YOLO(MODEL)
    mined = []
    for seq in nb:
        fs = sorted(glob.glob(str(FRAMES / seq / "*.jpg")))
        sel = fs[::STRIDE]
        ims = [cv2.imread(f) for f in sel]
        rs = m.predict(ims, imgsz=1280, conf=CONF, verbose=False)
        n = 0
        for f, r in zip(sel, rs):
            if r.boxes is not None and len(r.boxes):
                mined.append((seq, f))
                n += 1
        print(f"{seq:22s} {n}/{len(sel)} FP frames", flush=True)
    print("mined negatives:", len(mined), Counter(s for s, _ in mined).most_common(5))

    link_tree()
    for seq, f in mined:
        name = f"Neg_{seq}_{Path(f).stem}.jpg"
        t = DST / "images" / "train" / name
        if not t.exists():
            os.link(f, t)
        lab = DST / "labels" / "train" / (Path(name).stem + ".txt")
        if not lab.exists():
            lab.write_text("")
    print("ft3 train images:", len(list((DST / "images" / "train").glob("*.jpg"))),
          "val:", len(list((DST / "images" / "val").glob("*.jpg"))))


if __name__ == "__main__":
    main()
