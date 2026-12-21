"""Jersey-band sweep: sample the torso at several vertical bands of the player box
(user: colours must come from the jersey TOP only, never shorts/socks) and score
the team classifier on the 3 Barca GT windows + PASC pseudo-GT in one video pass."""
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from equirect import normalize_frame  # noqa: E402
from team_classifier import is_other_kit, _turf_mask  # noqa: E402
from exp_team_features import run_candidate, score, build_cache  # noqa: E402
import dual_fisheye as _df  # noqa: E402

BANDS = [(0.16, 0.52), (0.15, 0.50), (0.14, 0.50), (0.14, 0.48), (0.13, 0.50),
         (0.15, 0.48)]
CACHE = "out/_team_band_cache.pkl"
PASC_JSON = "out/_pasc_play2.json"
PASC_VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
              "2nd Half - VR180 [M_9XLrqoXdM].mkv")


def sample_band(img, bbox, band):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    H, W = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 2 or y2 - y1 < 4:
        return None
    tt = y1 + int((y2 - y1) * band[0])
    tb = y1 + int((y2 - y1) * band[1])
    torso = img[tt:tb, x1:x2]
    if torso.size == 0:
        return None
    bgr = torso.reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    grass = _turf_mask(bgr, hsv)
    skin = (h <= 25) & (s > 40) & (s < 160) & (v > 95)
    keep = (~grass) & (~skin) & (v > 45) & (lab[:, 0] > 25)
    if int(keep.sum()) < 4:
        return None
    idx = np.flatnonzero(keep)
    if len(idx) > 200:
        idx = idx[np.linspace(0, len(idx) - 1, 200).astype(int)]
    labm = np.median(lab[idx], 0)
    lum = bgr[idx] @ np.array([0.114, 0.587, 0.299], np.float32)
    p15, p85 = float(np.percentile(lum, 15)), float(np.percentile(lum, 85))
    inv = 1.0 / 1.4
    tbl = np.array([(i / 255.0) ** inv * 255 for i in range(256)], np.uint8)
    gtorso = cv2.LUT(torso, tbl)
    ghsv = cv2.cvtColor(gtorso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    gk = ~((ghsv[:, 0] >= 30) & (ghsv[:, 0] <= 95) & (ghsv[:, 1] > 45)) \
        & (ghsv[:, 2] > 45)
    gidx = np.flatnonzero(gk)
    if len(gidx) > 200:
        gidx = gidx[np.linspace(0, len(gidx) - 1, 200).astype(int)]
    obgr = (gtorso.reshape(-1, 3).astype(np.float32)[gidx].mean(axis=0)
            if len(gidx) else np.zeros(3, np.float32))
    out = {"lab": labm, "p15": p15, "p85": p85, "obgr": obgr}
    rkeep = ~((h >= 30) & (h <= 95) & (s > 45)) & (v > 45)
    if int(rkeep.sum()) >= 5:
        out["med_bgr"] = np.median(bgr[rkeep], 0)
    return out


def build():
    cache = {}
    for lf in sorted(glob.glob("annotation_teams/*_labels.json")):
        j = json.load(open(lf, encoding="utf-8"))
        tr = json.load(open(j["track"], encoding="utf-8"))
        rx, ry, rw, rh = tr.get("region") or [0, 0, *tr["image_size"]]
        frames = {int(f["frame"]): f for f in tr["frames"]}
        f0, f1 = min(frames), max(frames)
        cap = cv2.VideoCapture(tr["video"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        cur = f0
        per_band = {b: {} for b in BANDS}
        while cur <= f1:
            ok, raw = cap.read()
            if not ok:
                break
            if cur in frames and cur % 5 == 0:
                img = raw[ry:ry + rh, rx:rx + rw]
                pls = frames[cur].get("players", [])
                for b in BANDS:
                    d = {}
                    for p in pls:
                        s = sample_band(img, p["bbox"], b)
                        if s is not None:
                            d[p["id"]] = s
                    per_band[b][cur] = d
            cur += 1
        cap.release()
        for b in BANDS:
            cache[(os.path.basename(lf), b)] = {
                "per_frame": per_band[b], "labels": j["labels"], "pasc": False}
        print("collected", os.path.basename(lf), flush=True)

    d = json.load(open(PASC_JSON, encoding="utf-8"))
    frames = {int(f["frame"]): f for f in d["frames"]}
    shift = _df.clip_pitch_shift(PASC_VIDEO)
    f0, f1 = min(frames), max(frames)
    cap = cv2.VideoCapture(PASC_VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    per_band = {b: {} for b in BANDS}
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        if cur in frames and cur % 5 == 0:
            img, _ = normalize_frame(raw, span=180.0, fisheye_shift=shift)
            pls = frames[cur].get("players", [])
            for b in BANDS:
                dd = {}
                for p in pls:
                    s = sample_band(img, p["bbox"], b)
                    if s is not None:
                        dd[p["id"]] = s
                per_band[b][cur] = dd
        cur += 1
    cap.release()
    for b in BANDS:
        lab_by = defaultdict(list)
        for fidx, dd in per_band[b].items():
            for t, s in dd.items():
                lab_by[t].append(s["lab"])
        gt = {}
        for t, v in lab_by.items():
            if len(v) < 2:
                continue
            L = float(np.median(np.array(v), 0)[0])
            if L >= 120:
                gt[t] = "W"
            elif L <= 90:
                gt[t] = "D"
        cache[("PASC", b)] = {"per_frame": per_band[b], "labels": gt, "pasc": True}
    with open(CACHE, "wb") as fh:
        pickle.dump(cache, fh)
    return cache


def feat(s):
    lab = s["lab"]
    ob = s["obgr"] if s["obgr"] is not None else np.zeros(3)
    return np.concatenate([[lab[0], 1.5 * lab[1], 1.5 * lab[2]], ob])


def main():
    if os.path.exists(CACHE):
        cache = pickle.load(open(CACHE, "rb"))
    else:
        cache = build()
    for b in BANDS:
        tot = [0, 0, 0, 0, 0, 0]
        for (name, band), clip in cache.items():
            if band != b or clip["pasc"]:
                continue
            pred = run_candidate(clip, feat)
            s = score(clip, pred)
            for i in range(6):
                tot[i] += s[i]
        pc = cache[("PASC", b)]
        ps = score(pc, run_candidate(pc, feat))
        print(f"band {b}: Barca {tot[0]}/{tot[1]}={tot[0]/tot[1]:.3f} "
              f"team {tot[2]}/{tot[3]} other {tot[4]}/{tot[5]} | "
              f"PASC {ps[0]}/{ps[1]}={ps[0]/ps[1]:.3f}")


if __name__ == "__main__":
    main()
