"""Synthetic ball augmentation for datasets/ball_crop_ft: paste real ball patches
(cut from the labelled positives) at random positions/sizes/brightness onto
ball-free and existing crops -> more positives without circular teacher labels."""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

DS = Path("datasets/ball_crop_ft")
ZW, ZH = 1280, 720
N_SYNTH = 900


def read_boxes(p):
    out = []
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        t = ln.split()
        if len(t) >= 5:
            cx, cy, w, h = map(float, t[1:5])
            out.append([(cx - w / 2) * ZW, (cy - h / 2) * ZH,
                        (cx + w / 2) * ZW, (cy + h / 2) * ZH])
    return out


def main():
    rng = random.Random(7)
    np.random.seed(7)
    img_dir = DS / "images" / "train"
    lab_dir = DS / "labels" / "train"
    imgs = sorted(img_dir.glob("*.jpg"))
    imgs = [p for p in imgs if not p.name.startswith("Syn_")]
    positives = []
    bgs = []
    for p in imgs:
        b = read_boxes(lab_dir / (p.stem + ".txt"))
        if b:
            positives.append((p, b))
        else:
            bgs.append((p, []))
    bgs += positives                     # backgrounds can be anything
    print(f"{len(positives)} positive, {len(bgs)} potential backgrounds")

    patches = []
    for p, b in positives:
        im = cv2.imread(str(p))
        for (x1, y1, x2, y2) in b:
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            # a little context around the ball
            pad = max(1, int(0.10 * max(x2 - x1, y2 - y1)))
            px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
            px2, py2 = min(ZW, x2 + pad), min(ZH, y2 + pad)
            if px2 - px1 >= 6 and py2 - py1 >= 6:
                patches.append(im[py1:py2, px1:px2].copy())
    print(f"{len(patches)} ball patches")

    n_made = 0
    for k in range(N_SYNTH):
        bgp, boxes = rng.choice(bgs)
        im = cv2.imread(str(bgp)).copy()
        new_boxes = [list(b) for b in boxes]
        n_paste = 1 if rng.random() < 0.75 else rng.randint(2, 3)
        ok = True
        for _ in range(n_paste):
            pat = rng.choice(patches)
            target = rng.randint(12, 46)          # ball box size in px
            s = target / float(max(pat.shape[0], pat.shape[1]))
            pw, ph = max(4, int(pat.shape[1] * s)), max(4, int(pat.shape[0] * s))
            patr = cv2.resize(pat, (pw, ph), interpolation=cv2.INTER_AREA)
            # brightness/contrast jitter
            alpha = rng.uniform(0.8, 1.2)
            beta = rng.uniform(-15, 15)
            patr = np.clip(patr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            x0 = rng.randint(8, ZW - pw - 8)
            # keep pasted balls on the pitch band (not sky/buildings)
            y0 = rng.randint(int(0.35 * ZH), ZH - ph - 8)
            # circular feather mask (ball-like blob)
            yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
            rr = np.sqrt(((xx - pw / 2) / (pw / 2)) ** 2 +
                         ((yy - ph / 2) / (ph / 2)) ** 2)
            mask = np.clip(1.4 - rr * 1.4, 0.0, 1.0).astype(np.float32)
            roi = im[y0:y0 + ph, x0:x0 + pw].astype(np.float32)
            im[y0:y0 + ph, x0:x0 + pw] = (
                roi * (1 - mask[..., None]) + patr.astype(np.float32) * mask[..., None]
            ).astype(np.uint8)
            # label box ~ inner 70% of the patch (the patch includes padding)
            m = int(0.15 * max(pw, ph))
            new_boxes.append([x0 + m, y0 + m, x0 + pw - m, y0 + ph - m])
        stem = f"Syn_{k:05d}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        lines = []
        for (x1, y1, x2, y2) in new_boxes:
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(ZW), x2), min(float(ZH), y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            lines.append(f"0 {(x1 + x2) / 2 / ZW:.6f} {(y1 + y2) / 2 / ZH:.6f} "
                         f"{(x2 - x1) / ZW:.6f} {(y2 - y1) / ZH:.6f}")
        (lab_dir / f"{stem}.txt").write_text("\n".join(lines))
        n_made += 1
    print(f"wrote {n_made} synthetic train images")


if __name__ == "__main__":
    main()
