"""Synthetic WASB training sequences: paste a real ball patch (cut from the
ball_crop_ft positives) moving along a smooth trajectory onto play-view
background sequences, with motion blur + circular feather blending."""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, "calib")
from build_wasb_data import render_seq, PASC_VIDEO, ZW, ZH  # noqa: E402

OUT = Path("datasets/wasb_playview")
K_PER_BG = 4


def extract_ball_blob(window):
    """Tight crop of the brightest compact blob near the centre (the ball)."""
    hsv = cv2.cvtColor(window, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32)
    h, w = v.shape
    cy, cx = h / 2.0, w / 2.0
    med = float(np.median(v))
    for k in (2.2, 1.8, 1.4):
        thr = med + k * max(float(v.std()), 6.0)
        m = (v > thr).astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 3 or area > 400:
                continue
            if not (0.5 <= bw / max(bh, 1) <= 2.0 and 0.5 <= bh / max(bw, 1) <= 2.0):
                continue
            d = np.hypot(cents[i][0] - cx, cents[i][1] - cy)
            score = d - 0.15 * np.sqrt(area)
            if best is None or score < best[0]:
                best = (score, d, x, y, bw, bh)
        if best is not None and best[1] <= 0.45 * max(h, w):
            _, _, x, y, bw, bh = best
            pad = max(1, int(0.35 * max(bw, bh)))
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
            blob = window[y1:y2, x1:x2]
            if blob.size and blob.shape[0] >= 5 and blob.shape[1] >= 5:
                return blob.copy()
    return None


def load_ball_patches():
    patches = []
    for split in ("train", "val"):
        for lp in Path("datasets/ball_crop_ft/labels", split).glob("*.txt"):
            stem = lp.stem
            if stem.startswith("Syn_"):
                continue
            im = cv2.imread(str(Path("datasets/ball_crop_ft/images", split,
                                     stem + ".jpg")))
            if im is None:
                continue
            for ln in lp.read_text().splitlines():
                t = ln.split()
                if len(t) < 5:
                    continue
                cx, cy, w, h = [float(v) for v in t[1:5]]
                cx, cy, w, h = cx * ZW, cy * ZH, w * ZW, h * ZH
                hal = max(28.0, 1.4 * max(w, h))
                x1, y1 = int(max(0, cx - hal)), int(max(0, cy - hal))
                x2, y2 = int(min(ZW, cx + hal)), int(min(ZH, cy + hal))
                if x2 - x1 < 16 or y2 - y1 < 16:
                    continue
                blob = extract_ball_blob(im[y1:y2, x1:x2])
                if blob is not None:
                    patches.append(blob)
    return patches


def make_traj(rng, n):
    x, y = rng.uniform(120, ZW - 120), rng.uniform(140, ZH - 120)
    ang = rng.uniform(0, 2 * np.pi)
    spd = rng.uniform(2.5, 26.0)
    vx, vy = spd * np.cos(ang), spd * np.sin(ang) * 0.7
    ay = rng.choice([0.0, 0.0, rng.uniform(0.1, 0.45)])
    pts = []
    for _ in range(n):
        pts.append((float(x), float(y)))
        x += vx
        y += vy
        vy += ay
        if x < 30 or x > ZW - 30:
            vx = -vx
            x = float(np.clip(x, 30, ZW - 30))
        if y > 660:
            vy = -abs(vy) * 0.55
            y = 660.0
            ay = 0.0
        if y < 30:
            vy = abs(vy)
            y = 30.0
    return pts


def paste_ball(img, patch, cx, cy, size, vx, vy, rng):
    s = int(round(size))
    if s < 6:
        s = 6
    pat = cv2.resize(patch, (s, s), interpolation=cv2.INTER_AREA)
    # brightness jitter
    a = rng.uniform(0.85, 1.15)
    b = rng.uniform(-12, 12)
    pat = np.clip(pat.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    # directional motion blur
    spd = float(np.hypot(vx, vy))
    k = int(min(9, max(1, round(spd * 0.5))))
    if k >= 3:
        ker = np.zeros((k, k), np.float32)
        cc = k // 2
        dx, dy = vx / max(spd, 1e-6), vy / max(spd, 1e-6)
        for t in np.linspace(-1, 1, k):
            xx = int(round(cc + t * cc * dx))
            yy = int(round(cc + t * cc * dy))
            if 0 <= xx < k and 0 <= yy < k:
                ker[yy, xx] = 1.0
        ker /= max(ker.sum(), 1.0)
        pat = cv2.filter2D(pat, -1, ker)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x1, y1 = x0 + s, y0 + s
    if x0 < 0 or y0 < 0 or x1 > ZW or y1 > ZH:
        return
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    rr = np.sqrt(((xx - s / 2) / (s / 2)) ** 2 + ((yy - s / 2) / (s / 2)) ** 2)
    mask = np.clip(1.6 - rr * 1.3, 0.0, 1.0).astype(np.float32)
    mask = np.clip(mask + (rr < 0.78) * 1.0, 0, 1)   # solid inner disc, soft rim
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - mask[..., None])
                         + pat.astype(np.float32) * mask[..., None]).astype(np.uint8)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=K_PER_BG, help="trajectories per bg")
    a = ap.parse_args()
    rng = random.Random(2026)
    np.random.seed(2026)
    gt_all = json.load(open(OUT / "gt.json", encoding="utf-8"))
    # background sequences: the two original ones + every bg_* rendered by
    # scripts/render_bg_sequences.py
    if not (OUT / "frames" / "pasc_bg").exists():
        gt_all["pasc_bg"] = render_seq(
            OUT, "pasc_bg", PASC_VIDEO, list(range(19700, 19900)), {}, 180.0, 120.0,
            None, __import__("dual_fisheye").clip_pitch_shift(PASC_VIDEO), {})
        (OUT / "gt.json").write_text(json.dumps(gt_all, indent=1))
    if not (OUT / "frames" / "barca_bg").exists():
        bj = json.load(open("out/_reg_goal_zoom.json", encoding="utf-8"))
        cal = json.loads(Path("out/_calib_v2_anchor.json").read_text())
        gt_all["barca_bg"] = render_seq(
            OUT, "barca_bg", bj["video"], list(range(30000, 30240)), {},
            float(cal.get("span_deg", 180.0)), float(cal.get("vspan_deg", 180.0)),
            bj.get("region"), None, {})
        (OUT / "gt.json").write_text(json.dumps(gt_all, indent=1))
    bgs = [s for s in gt_all if s == "pasc_bg" or s == "barca_bg"
           or (s.startswith("bg_") and (OUT / "frames" / s).exists())]
    patches = load_ball_patches()
    print("bg seqs", len(bgs), "ball patches", len(patches), flush=True)
    for bg in bgs:
        files = sorted((OUT / "frames" / bg).glob("*.jpg"))
        for k in range(a.k):
            seq = f"syn_{bg}_{k}"
            d = OUT / "frames" / seq
            if seq in gt_all and d.exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            pts = make_traj(rng, len(files))
            size = rng.uniform(9, 32)
            for i, fp in enumerate(files):
                img = cv2.imread(str(fp))
                if img is None:
                    continue
                x, y = pts[i]
                x2, y2 = pts[min(i + 1, len(pts) - 1)]
                paste_ball(img, rng.choice(patches), x, y, size, x2 - x, y2 - y, rng)
                cv2.imwrite(str(d / f"{i:05d}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
            gt_all[seq] = {"gt": {str(i): [round(p[0], 1), round(p[1], 1)]
                                  for i, p in enumerate(pts)},
                           "n": len(files)}
            print("made", seq, len(files), "frames size %.0f" % size, flush=True)
    (OUT / "gt.json").write_text(json.dumps(gt_all, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
