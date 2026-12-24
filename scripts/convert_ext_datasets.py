"""Convert the downloaded permissive datasets into two consolidated YOLO sets:
  datasets_ext/player_r5_ext/{images,labels}/{train,val}
  datasets_ext/ball_r5_ext/{images,labels}/{train,val}
Single classes: player=0, ball=0.
Sources: football_player_det (YOLO 4-class), football_ball_det (YOLO ball),
keremberke (COCO zips: football/player), box2boxcam (YOLO ball), SoccerTrack v2
(panoramic parquet boxes -> sampled resized frames).
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

EXT = Path("datasets_ext")
OUT_P = EXT / "player_r5_ext"
OUT_B = EXT / "ball_r5_ext"


def ensure(d):
    for s in ("images/train", "images/val", "labels/train", "labels/val"):
        (d / s).mkdir(parents=True, exist_ok=True)


def copy_yolo_split(src_img_dir, src_lbl_dir, dst, split, map_cls,
                    prefix, max_n=None):
    n = 0
    for lp in sorted(Path(src_lbl_dir).glob("*.txt")):
        img = Path(src_img_dir) / (lp.stem + ".jpg")
        if not img.exists():
            cands = list(Path(src_img_dir).glob(lp.stem + ".*"))
            if not cands:
                continue
            img = cands[0]
        lines = []
        for ln in lp.read_text().splitlines():
            t = ln.split()
            if len(t) < 5:
                continue
            try:
                ci = int(float(t[0]))
            except ValueError:
                continue
            if ci not in map_cls:
                continue
            lines.append("0 " + " ".join(t[1:5]))
        if not lines:
            continue          # keep only images with target-class boxes
        shutil.copyfile(img, dst / "images" / split / f"{prefix}_{img.name}")
        (dst / "labels" / split / f"{prefix}_{img.stem}.txt").write_text(
            "\n".join(lines))
        n += 1
        if max_n and n >= max_n:
            break
    return n


def coco_to_yolo(coco_json, img_dir, dst, split, want_cat, prefix):
    d = json.loads(Path(coco_json).read_text())
    cat_ids = {c["id"] for c in d["categories"]
               if c["name"].lower() == want_cat}
    by_img = {}
    for a in d["annotations"]:
        if a["category_id"] in cat_ids:
            by_img.setdefault(a["image_id"], []).append(a)
    n = 0
    for im in d["images"]:
        anns = by_img.get(im["id"])
        if not anns:
            continue
        src = Path(img_dir) / im["file_name"]
        if not src.exists():
            continue
        W, H = im.get("width"), im.get("height")
        if not W or not H:
            img = cv2.imread(str(src))
            if img is None:
                continue
            H, W = img.shape[:2]
        lines = []
        for a in anns:
            x, y, w, h = a["bbox"]
            cx = (x + w / 2) / W
            cy = (y + h / 2) / H
            if w <= 1 or h <= 1:
                continue
            lines.append(f"0 {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
        if not lines:
            continue
        shutil.copyfile(src, dst / "images" / split / f"{prefix}_{src.name}")
        (dst / "labels" / split / f"{prefix}_{src.stem}.txt").write_text(
            "\n".join(lines))
        n += 1
    return n


def convert_soccertrack(out, stride_s=2.0, seqs_per_split=8):
    import pandas as pd
    root = EXT / "soccertrack_v2"
    boxes = pd.read_parquet(root / "annotations" / "boxes.parquet")
    print("soccertrack boxes columns:", list(boxes.columns)[:10])
    seqs = sorted(root.joinpath("videos").glob("*.mp4"))
    print("soccertrack videos", len(seqs))
    # tracks may be globally id'ed; compute boxes per (seq, frame) from x,y,w,h
    total = 0
    for si, vp in enumerate(seqs):
        seq = int(vp.stem)
        sub = boxes[boxes["sequence"] == seq]
        if not len(sub):
            # try other key name (sequence could be str)
            sub = boxes[boxes["sequence"].astype(str) == vp.stem]
        if not len(sub):
            print("  seq", seq, "no boxes"); continue
        split = "train" if si < seqs_per_split else "val"
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, int(round(stride_s * fps)))
        frames_want = set(range(0, min(n_total, int(sub["frame"].max()) + 1),
                                stride))
        W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        tw = 1280
        th = int(round(H0 * tw / W0))
        sx = tw / W0
        sy = th / H0
        cur = 0
        got = 0
        while cur < n_total:
            ok, raw = cap.read()
            if not ok:
                break
            if cur in frames_want:
                fb = sub[sub["frame"] == cur]
                if len(fb):
                    img = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_AREA)
                    lines = []
                    for _, r in fb.iterrows():
                        x, y, w, h = r["x"] * sx, r["y"] * sy, r["w"] * sx, r["h"] * sy
                        cx = (x + w / 2) / tw
                        cy = (y + h / 2) / th
                        if w < 2 or h < 4:
                            continue
                        lines.append(f"0 {cx:.6f} {cy:.6f} {w / tw:.6f} {h / th:.6f}")
                    if lines:
                        stem = f"st_{seq}_{cur:05d}"
                        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"),
                                    img, [cv2.IMWRITE_JPEG_QUALITY, 86])
                        (out / "labels" / split / f"{stem}.txt").write_text(
                            "\n".join(lines))
                        got += 1
            cur += 1
        cap.release()
        total += got
        print(f"  seq {seq}: {got} frames ({split})", flush=True)
    print("soccertrack frames", total)


def main():
    ensure(OUT_P)
    ensure(OUT_B)
    # 1) football_player_det (classes: ball, goalkeeper, player, referee)
    src = EXT / "football_player_det" / "data"
    n = copy_yolo_split(src / "train/images", src / "train/labels", OUT_P,
                        "train", {1, 2, 3}, "fpd")
    n += copy_yolo_split(src / "valid/images", src / "valid/labels", OUT_P,
                         "val", {1, 2, 3}, "fpd")
    print("football_player_det ->", n)
    # 2) football_ball_det (YOLO ball)
    src = EXT / "football_ball_det" / "data"
    n = copy_yolo_split(src / "train/images", src / "train/labels", OUT_B,
                        "train", {0}, "fbd")
    n += copy_yolo_split(src / "valid/images", src / "valid/labels", OUT_B,
                         "val", {0}, "fbd")
    print("football_ball_det ->", n)
    # 3) keremberke (COCO zips: football=ba, player)
    uz = EXT / "_keremberke_unz"
    if not uz.exists():
        uz.mkdir(parents=True)
        for z in ("train", "valid", "test"):
            zp = EXT / "keremberke" / "data" / f"{z}.zip"
            if zp.exists():
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(uz / z)
    tot_p = tot_b = 0
    for z in ("train", "valid", "test"):
        d = uz / z
        cj = d / "_annotations.coco.json"
        if not cj.exists():
            continue
        split = "train" if z == "train" else "val"
        tot_p += coco_to_yolo(cj, d, OUT_P, split, "player", "ker")
        tot_b += coco_to_yolo(cj, d, OUT_B, split, "football", "ker")
    print("keremberke player/ball ->", tot_p, tot_b)
    # 4) box2boxcam (YOLO ball dataset with train/val/test)
    bsrc = EXT / "box2boxcam"
    n = 0
    for z in ("train", "val", "test"):
        iv, lv = bsrc / "images" / z, bsrc / "labels" / z
        if iv.exists():
            split = "train" if z == "train" else "val"
            n += copy_yolo_split(iv, lv, OUT_B, split, {0, 1}, "b2b")
    print("box2boxcam ->", n)
    # 5) SoccerTrack v2 frames
    convert_soccertrack(OUT_P, stride_s=2.0, seqs_per_split=8)
    for d, name in ((OUT_P, "player"), (OUT_B, "ball")):
        (d / "data.yaml").write_text(
            f"path: {d.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
            f"names:\n  0: {name}\n")
    for d in (OUT_P, OUT_B):
        for s in ("train", "val"):
            print(d.name, s, len(list((d / "images" / s).glob("*.jpg"))))


if __name__ == "__main__":
    main()
