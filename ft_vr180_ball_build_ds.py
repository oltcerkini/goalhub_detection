"""Build the ball fine-tune dataset (VR180 ROI-mined labels + optional SoccerNet).

Sources:
  * VR180 label dirs (ft_vr180_ball_extract output: images/{train,val}, labels/...)
    -> positives (copy) + ball-free negatives (crops from same frame avoiding ball)
  * optional SoccerNet_v3_H250 (YOLO: 0=ball, 1=person) -> keep class-0 ball images
    (single class) + ball-free negatives, capped, added to TRAIN only

  python ft_vr180_ball_build_ds.py [--out datasets/vr180_ball_ft3]
       [--vr-dirs datasets/vr180_ball_ft_roi datasets/vr180_ball_ft_roi2]
       [--soccernet datasets/soccernet_v3_h250/YOLO --soccernet-max 3000]
"""
import argparse
import os
import random
import shutil
import zlib
from pathlib import Path

import cv2
import numpy as np


def _save(im, path):
    if _XRAY[0]:
        from ball_xray import xray3
        im = xray3(im)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 90])


_XRAY = [False]


def split_of(stem):
    return "val" if zlib.crc32(stem.encode()) % 7 == 0 else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vr-dirs", nargs="*",
                    default=["datasets/vr180_ball_ft_roi",
                             "datasets/vr180_ball_ft_roi2"])
    ap.add_argument("--soccernet", default=None)
    ap.add_argument("--soccernet-max", type=int, default=3000)
    ap.add_argument("--out", default="datasets/vr180_ball_ft3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--xray", action="store_true",
                    help="save every image through the x-ray 3-channel transform")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    _XRAY[0] = bool(a.xray)
    out = Path(a.out)
    for s in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / s).mkdir(parents=True, exist_ok=True)

    npos = nneg = 0
    seen = set()
    for vdir in a.vr_dirs:
        vdir = Path(vdir)
        for sp in ("train", "val"):
            for p in sorted((vdir / "images" / sp).glob("*.jpg")):
                lp = vdir / "labels" / sp / (p.stem + ".txt")
                if not lp.exists() or os.path.getsize(lp) == 0:
                    continue
                if p.name in seen:
                    continue
                seen.add(p.name)
                sp2 = split_of(p.stem)
                im = cv2.imread(str(p))
                if im is None:
                    continue
                H, W = im.shape[:2]
                _save(im, out / "images" / sp2 / p.name)
                txt = lp.read_text()
                (out / "labels" / sp2 / (p.stem + ".txt")).write_text(txt)
                npos += 1
                # ball-free negative crop from the same frame
                parts = txt.split()
                bx, by = float(parts[1]) * W, float(parts[2]) * H
                cw, ch = min(1024, W), min(576, H)
                for _ in range(20):
                    x0 = rng.randint(0, max(0, W - cw))
                    y0 = rng.randint(0, max(0, H - ch))
                    if not (x0 - 50 <= bx <= x0 + cw + 50 and
                            y0 - 50 <= by <= y0 + ch + 50):
                        crop = im[y0:y0 + ch, x0:x0 + cw]
                        _save(crop, out / "images" / sp2 / (p.stem + "_neg.jpg"))
                        (out / "labels" / sp2 / (p.stem + "_neg.txt")).write_text("")
                        nneg += 1
                        break
        print(f"  {vdir}: running pos={npos} neg={nneg}", flush=True)

    nsn_pos = nsn_neg = 0
    if a.soccernet:
        root = Path(a.soccernet)
        # map stem -> image path, and label txt files
        img = {}
        for dp, _, fs in os.walk(root):
            if "images" not in Path(dp).parts:
                continue
            for f in fs:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    img[Path(f).stem] = Path(dp) / f
        lbls = []
        for dp, _, fs in os.walk(root):
            if "labels" not in Path(dp).parts:
                continue
            for f in fs:
                if f.endswith(".txt"):
                    lbls.append(Path(dp) / f)
        pos_l, neg_l = [], []
        for lp in lbls:
            stem = lp.stem
            if stem not in img:
                continue
            lines = [ln.split() for ln in lp.read_text().splitlines() if ln.strip()]
            ball = []
            for q in lines:
                if len(q) >= 5 and q[0] == "0":
                    ball.append(f"0 {q[1]} {q[2]} {q[3]} {q[4]}")
            (pos_l if ball else neg_l).append((img[stem], ball))
        rng.shuffle(pos_l); rng.shuffle(neg_l)
        pos_l = pos_l[:a.soccernet_max]
        neg_l = neg_l[:a.soccernet_max]
        for tag, items, kind in (("pos", pos_l, "pos"), ("neg", neg_l, "neg")):
            for i, (ip, boxes) in enumerate(items):
                im = cv2.imread(str(ip))
                if im is None:
                    continue
                stem = f"sn_{kind}_{i:05d}"
                _save(im, out / "images/train" / (stem + ".jpg"))
                (out / "labels/train" / (stem + ".txt")).write_text(
                    "\n".join(boxes) if boxes else "")
                if kind == "pos":
                    nsn_pos += 1
                else:
                    nsn_neg += 1
        print(f"  soccernet: {nsn_pos} pos, {nsn_neg} neg", flush=True)

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: ball\n")
    print(f"DONE vr180 pos={npos} neg={nneg}  soccernet pos={nsn_pos} neg={nsn_neg}",
          flush=True)


if __name__ == "__main__":
    main()
