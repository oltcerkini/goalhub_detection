"""Build a small ball fine-tune dataset from Route A clicks + SoccerNet.

Patch-based (like the deployed upscaled-patch detector). Each positive ball is
placed at a RANDOM position inside a PATCH crop (so the model learns to localise,
not predict-centre). Negatives are ball-free crops. Writes YOLO train/val split.

  out/ball_ft/images/{train,val}/  labels/{train,val}/  data.yaml
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np

random.seed(0)
PATCH = 384
FISHEYE_BALL = 16.0
FG = Path("annotation_routeA/frames")
LBL = json.load(open("annotation_routeA/ball_gt (2).json"))
SN_IMG = Path("out/soccernet_ds/images")
SN_LBL = Path("out/soccernet_ds/labels")
OUT = Path("out/ball_ft")
for sub in ("images/train", "images/val", "labels/train", "labels/val"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)


def place_crop(im, bx, by):
    """Crop PATCH around ball at a RANDOM position; return (patch, px, py)."""
    H, W = im.shape[:2]
    m = PATCH // 6
    rx = random.randint(m, PATCH - m)
    ry = random.randint(m, PATCH - m)
    x0 = int(round(bx)) - rx
    y0 = int(round(by)) - ry
    pl, pt = max(0, -x0), max(0, -y0)
    pr = max(0, x0 + PATCH - W)
    pb = max(0, y0 + PATCH - H)
    imp = cv2.copyMakeBorder(im, pt, pb, pl, pr, cv2.BORDER_REFLECT)
    crop = imp[y0 + pt:y0 + pt + PATCH, x0 + pl:x0 + pl + PATCH]
    return crop, rx, ry


def write(split, name, crop, boxes):
    cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), crop,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(OUT / "labels" / split / f"{name}.txt", "w") as f:
        for cx, cy, w, h in boxes:
            f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def yolo_box(px, py, size):
    return (px / PATCH, py / PATCH, size / PATCH, size / PATCH)


# ---- fisheye positives (from clicks) -------------------------------------
ann = {r["frame"]: r["label"] for r in LBL["annotations"]}
pos_frames = [fr for fr, L in ann.items() if L.get("x") is not None]
neg_frames = [fr for fr, L in ann.items() if L.get("x") is None]
for fr in pos_frames:
    im = cv2.imread(str(FG / f"f{fr:06d}.jpg"))
    bx, by = ann[fr]["x"], ann[fr]["y"]
    crop, px, py = place_crop(im, bx, by)
    split = "train"
    write(split, f"fish_pos_{fr}", crop, [yolo_box(px, py, FISHEYE_BALL)])

# fisheye negatives (frames the user marked no-ball) -> empty labels
for fr in neg_frames:
    im = cv2.imread(str(FG / f"f{fr:06d}.jpg"))
    H, W = im.shape[:2]
    x0 = random.randint(0, max(0, W - PATCH)); y0 = random.randint(0, max(0, H - PATCH))
    write("val", f"fish_neg_{fr}", im[y0:y0 + PATCH, x0:x0 + PATCH], [])

# ---- SoccerNet positives + negatives -------------------------------------
sn_files = sorted(SN_LBL.glob("*.txt"))
random.shuffle(sn_files)
n_pos = 0
for i, lf in enumerate(sn_files):
    im = cv2.imread(str(SN_IMG / f"{lf.stem}.jpg"))
    if im is None:
        continue
    H, W = im.shape[:2]
    rows = [ln.split() for ln in lf.read_text().splitlines() if ln.strip()]
    if not rows:
        continue
    _, cx, cy, w, h = map(float, rows[0])   # dataset labels: '0 cx cy w h'
    bx, by = cx * W, cy * H
    bw, bh = max(8.0, w * W), max(8.0, h * H)
    crop, px, py = place_crop(im, bx, by)
    split = "val" if i % 7 == 0 else "train"
    write(split, f"sn_pos_{lf.stem}", crop, [yolo_box(px, py, max(bw, bh))])
    n_pos += 1
    # a ball-free negative crop from the same image (offset far from the ball)
    if i % 3 == 0:
        nx = (bx + PATCH) % max(1, W - PATCH)
        ny = (by + PATCH) % max(1, H - PATCH)
        write(split, f"sn_neg_{lf.stem}",
              im[int(ny):int(ny) + PATCH, int(nx):int(nx) + PATCH], [])

(OUT / "data.yaml").write_text(
    f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
    "names:\n  0: ball\n")
tr = len(list((OUT / "images/train").glob("*.jpg")))
va = len(list((OUT / "images/val").glob("*.jpg")))
print(f"fisheye pos={len(pos_frames)} neg={len(neg_frames)}  soccernet pos={n_pos}")
print(f"dataset: {tr} train, {va} val -> {OUT}/")
