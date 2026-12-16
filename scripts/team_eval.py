"""Evaluate team-classifier candidates against hand-labeled tracks.

    python scripts/team_eval.py annotation_teams/barca_1274_labels.json ...

Labels: {"A": [...ids], "B": [...ids], "O": [referee/GK ids]}
Candidates are unsupervised per-clip (Team A/B/Other/Unknown); the A/B <->
label permutation is chosen to maximise agreement on labeled tracks.
"""

import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from team_classifier import TeamClassifier


def collect(label_file, use_cache=True):
    cache = os.path.join("out", "_team_cache",
                         os.path.splitext(os.path.basename(label_file))[0] + ".pkl")
    if use_cache and os.path.exists(cache):
        import pickle
        with open(cache, "rb") as fh:
            d = pickle.load(fh)
        j, tc, crops = d["j"], TeamClassifier(), d["crops"]
        tc._labels = d["tc_labels"]
        tc._colour_feats = d["colour_feats"]
        return j, tc, crops
    j = json.load(open(label_file, encoding="utf-8"))
    tr = json.load(open(j["track"], encoding="utf-8"))
    rx, ry, rw, rh = tr.get("region") or [0, 0, tr["image_size"][0], tr["image_size"][1]]
    frames = tr["frames"]
    tc = TeamClassifier()
    crops = defaultdict(list)      # tid -> [crop_bgr]
    cap = cv2.VideoCapture(tr["video"])
    img, cur = None, None
    for i, fr in enumerate(frames):
        fidx = fr["frame"]
        if fidx % 5 != 0:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, raw = cap.read()
        if not ok:
            continue
        img = raw[ry:ry + rh, rx:rx + rw]
        for p in fr.get("players", []):
            tc.sample(img, p["id"], p["bbox"], fidx)
            c = _torso(img, p["bbox"])
            if c is not None:
                crops[p["id"]].append(c)
    cap.release()
    tc.cluster()
    tc._colour_feats = _colour_mean_feats(tc)
    if use_cache:
        import pickle
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump({"j": j, "crops": dict(crops), "tc_labels": tc.all_labels,
                         "colour_feats": tc._colour_feats}, fh)
    return j, tc, crops


def _torso(img, bbox, top=0.15, bot=0.55):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    h, w = img.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    if x2 <= x1 or y2 <= y1:
        return None
    tt, tb = y1 + int((y2 - y1) * top), y1 + int((y2 - y1) * bot)
    tt, tb = max(0, tt), min(h, tb)
    if tb <= tt or x2 - x1 < 2:
        return None
    return img[tt:tb, x1:x2]


def _kit_pixels(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    bgr = crop.reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    grass = (h >= 30) & (h <= 95) & (s > 45)
    keep = (~grass) & (v > 45)
    return bgr[keep], hsv[keep]


def _kmeans2(feats, dist_thr=None, outlier_k=2.6, sim=False, min_thr=0.0):
    tids = [t for t in feats]
    if len(tids) < 2:
        return {t: None for t in tids}
    X = np.array([feats[t] for t in tids], float)
    if sim:
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
        km = KMeans(2, random_state=0, n_init=5).fit(Xn)
        d = 1.0 - (Xn * km.cluster_centers_[km.labels_]).sum(axis=1)
    else:
        km = KMeans(2, random_state=0, n_init=5).fit(X)
        d = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    names = {0: "Team A", 1: "Team B"}
    out = {}
    for c in (0, 1):
        dc = d[km.labels_ == c]
        if dist_thr is None:
            thr = max(1e-6, (float(np.median(dc)) * outlier_k) if len(dc) else 0.0)
        else:
            thr = dist_thr
        thr = max(thr, min_thr)
        for i, t in enumerate(tids):
            if km.labels_[i] == c:
                out[t] = "Other" if d[i] > thr else names[c]
    return out


def cand_colour(j, tc, crops):
    return dict(tc.all_labels)


def _per_track_median(crops, space="bgr", pct=50):
    feats = {}
    for tid, cs in crops.items():
        vals = []
        for c in cs:
            bgr, _ = _kit_pixels(c)
            if len(bgr) < 5:
                continue
            if space == "lab":
                px = cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8),
                                  cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
            else:
                px = bgr
            vals.append(np.percentile(px, pct, axis=0))
        if vals:
            feats[tid] = np.median(np.array(vals), axis=0)
    return feats


def cand_median_bgr(j, tc, crops):
    return _kmeans2(_per_track_median(crops, "bgr"), outlier_k=2.6, min_thr=55.0)


def cand_median_bgr_hi(j, tc, crops):
    return _kmeans2(_per_track_median(crops, "bgr"), outlier_k=2.6, min_thr=75.0)


def cand_median_lab(j, tc, crops):
    return _kmeans2(_per_track_median(crops, "lab"), outlier_k=2.6, min_thr=35.0)


def cand_median_lab_hi(j, tc, crops):
    return _kmeans2(_per_track_median(crops, "lab"), outlier_k=2.2, min_thr=48.0)


def cand_lab(j, tc, crops):
    feats = {}
    for tid, cs in crops.items():
        vals = []
        for c in cs:
            bgr, _ = _kit_pixels(c)
            if len(bgr) < 5:
                continue
            lab = cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8),
                               cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
            vals.append(lab.mean(axis=0))
        if vals:
            feats[tid] = np.median(np.array(vals), axis=0)
    return _kmeans2(feats, outlier_k=2.6)


def cand_hsvhist(j, tc, crops):
    feats = {}
    for tid, cs in crops.items():
        hs = []
        for c in cs:
            _, hsv = _kit_pixels(c)
            if len(hsv) < 5:
                continue
            hist, _, _ = np.histogram2d(hsv[:, 0], hsv[:, 1],
                                        bins=(18, 8), range=((0, 180), (0, 256)))
            hist = hist.astype(np.float64).ravel()
            hist /= max(hist.sum(), 1.0)
            hs.append(hist)
        if hs:
            feats[tid] = np.mean(np.array(hs), axis=0)
    return _kmeans2(feats, outlier_k=2.6, sim=True)


def cand_multi(j, tc, crops):
    feats = {}
    for tid, cs in crops.items():
        vals = []
        for c in cs:
            ch = c.shape[0]
            parts = []
            for a, b in ((0.0, 0.45), (0.45, 1.0)):
                sub = c[int(ch * a):max(int(ch * a) + 1, int(ch * b))]
                bgr, _ = _kit_pixels(sub)
                if len(bgr) < 3:
                    parts.append(np.array([np.nan] * 3))
                else:
                    parts.append(bgr.mean(axis=0))
            v = np.concatenate(parts)
            if np.isfinite(v).all():
                vals.append(v)
        if vals:
            feats[tid] = np.median(np.array(vals), axis=0)
    return _kmeans2(feats, outlier_k=2.6)


def _is_other_hue(h, s, v=255):
    yellow = 14 <= h <= 42 and s >= 55 and v >= 75
    cyan = 82 <= h <= 102 and s >= 75 and v >= 70
    red = ((h <= 12 or h >= 165) and s >= 65 and v >= 65) or \
          (12 < h <= 22 and s >= 120 and v < 80)
    return bool(yellow or cyan or red)


def _colour_mean_feats(tc):
    feats = {}
    for tracks in tc._frame_data.values():
        for tid, colour in tracks.items():
            feats.setdefault(tid, []).append(colour)
    return {tid: np.median(np.array(v), axis=0) for tid, v in feats.items()}


def cand_hue_colour(j, tc, crops):
    """Chromatic Other rule (median colour hue) + teams clustered on the
    existing mean-BGR kit colour (TeamClassifier features)."""
    med = _per_track_median(crops, "bgr")
    other = set()
    for t, c in med.items():
        hsv = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_BGR2HSV)[0][0]
        if _is_other_hue(int(hsv[0]), int(hsv[1]), int(hsv[2])):
            other.add(t)
    feats = {t: c for t, c in tc._colour_feats.items() if t not in other}
    pred = _kmeans2(feats, outlier_k=99.0)
    for t in other:
        pred[t] = "Other"
    return pred


def cand_hue_colour_ratio(j, tc, crops):
    """hue_colour + luminance-contrast feature (the shipped TeamClassifier)."""
    med = _per_track_median(crops, "bgr")
    other = set()
    for t, c in med.items():
        hsv = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_BGR2HSV)[0][0]
        if _is_other_hue(int(hsv[0]), int(hsv[1]), int(hsv[2])):
            other.add(t)
    feats = {}
    for t, c in tc._colour_feats.items():
        if t in other:
            continue
        rr = []
        for crop in crops.get(t, []):
            bgr, _ = _kit_pixels(crop)
            if len(bgr) >= 5:
                lum = bgr @ np.array([0.114, 0.587, 0.299])
                rr.append(np.percentile(lum, 85) / max(np.percentile(lum, 15), 1.0))
        ratio = float(np.median(rr)) if rr else 1.0
        feats[t] = np.concatenate([c, [50.0 * ratio]])
    pred = _kmeans2(feats, outlier_k=99.0)
    for t in other:
        pred[t] = "Other"
    return pred


def cand_med_hue(j, tc, crops):
    """Median-colour teams + chromatic rule for referees/GKs ('Other')."""
    feats = _per_track_median(crops, "bgr")
    other = set()
    rest = {}
    for t, c in feats.items():
        hsv = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_BGR2HSV)[0][0]
        if _is_other_hue(int(hsv[0]), int(hsv[1]), int(hsv[2])):
            other.add(t)
        else:
            rest[t] = c
    pred = _kmeans2(rest, outlier_k=99.0)
    for t in other:
        pred[t] = "Other"
    return pred


def _lum_pctls(crops):
    feats = {}
    for tid, cs in crops.items():
        vals = []
        for c in cs:
            bgr, _ = _kit_pixels(c)
            if len(bgr) < 5:
                continue
            lum = bgr @ np.array([0.114, 0.587, 0.299])
            vals.append([np.percentile(lum, 15), np.percentile(lum, 50),
                         np.percentile(lum, 85)])
        if vals:
            feats[tid] = np.median(np.array(vals), axis=0)
    return feats


def cand_pctls(j, tc, crops):
    return _kmeans2(_lum_pctls(crops), outlier_k=99.0)


def cand_med_hue_pctls(j, tc, crops):
    """Hue rule for Other; teams cluster on [lum p15, p50, p85] percentiles."""
    feats = _per_track_median(crops, "bgr")
    other = set()
    for t, c in feats.items():
        hsv = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_BGR2HSV)[0][0]
        if _is_other_hue(int(hsv[0]), int(hsv[1]), int(hsv[2])):
            other.add(t)
    lf = _lum_pctls(crops)
    rest = {t: v for t, v in lf.items() if t not in other}
    pred = _kmeans2(rest, outlier_k=99.0)
    for t in other:
        pred[t] = "Other"
    return pred


CANDS = [
    ("colour", cand_colour),
    ("lab", cand_lab),
    ("hsvhist", cand_hsvhist),
    ("multi", cand_multi),
    ("med_bgr", cand_median_bgr),
    ("med_bgr75", cand_median_bgr_hi),
    ("med_lab", cand_median_lab),
    ("med_lab48", cand_median_lab_hi),
    ("med_hue", cand_med_hue),
    ("pctls", cand_pctls),
    ("hue_pctls", cand_med_hue_pctls),
    ("hue_colour", cand_hue_colour),
    ("hue_col_rat", cand_hue_colour_ratio),
]


def score(labels, pred):
    gt = {}
    for k in ("A", "B", "O"):
        for t in labels[k]:
            gt[t] = k
    tids = list(gt)
    predicted = {t: pred.get(t, "Unknown") for t in tids}
    # permutation A/B
    best = None
    for swap in (False, True):
        m = {"Team A": "B" if swap else "A", "Team B": "A" if swap else "B",
             "Other": "O", "Unknown": "?"}
        correct = sum(m.get(predicted[t], "?") == gt[t] for t in tids)
        if best is None or correct > best[0]:
            best = (correct, swap, m)
    correct, swap, m = best
    team_tracks = [t for t in tids if gt[t] in ("A", "B")]
    team_ok = sum(m.get(predicted[t], "?") == gt[t] for t in team_tracks)
    other_tracks = [t for t in tids if gt[t] == "O"]
    other_ok = sum(predicted[t] == "Other" for t in other_tracks)
    unknown = sum(predicted[t] == "Unknown" for t in tids)
    return {"n": len(tids), "acc": correct / len(tids), "team": f"{team_ok}/{len(team_tracks)}",
            "other": f"{other_ok}/{len(other_tracks)}", "unk": unknown,
            "conf": {f"{gt[t]}:{predicted[t]}": 0 for t in tids} and
            _conf(gt, predicted, m)}


def _conf(gt, predicted, m):
    c = defaultdict(int)
    for t in gt:
        c[f"{gt[t]}->{m.get(predicted[t], '?')}"] += 1
    return dict(sorted(c.items()))


def main():
    files = sys.argv[1:] or ["annotation_teams/barca_1274_labels.json",
                             "annotation_teams/barca_855_labels.json",
                             "annotation_teams/barca_1080_labels.json"]
    tot = {name: [0, 0] for name, _ in CANDS}
    per_clip = {}
    for f in files:
        j, tc, crops = collect(f)
        labels = j["labels"]
        per_clip[f] = {}
        print(f"\n== {j['clip']} ==")
        for name, fn in CANDS:
            pred = fn(j, tc, crops)
            s = score(labels, pred)
            per_clip[f][name] = s
            tot[name][0] += round(s["acc"] * s["n"])
            tot[name][1] += s["n"]
            print(f"  {name:9s} acc {s['acc']:.2f} ({round(s['acc']*s['n'])}/{s['n']})"
                  f"  team {s['team']}  other {s['other']}  unk {s['unk']}")
            print(f"            {s['conf']}")
    print("\n== overall ==")
    for name, (c, n) in tot.items():
        print(f"  {name:9s} acc {c/n:.3f} ({c}/{n})")
    json.dump(per_clip, open("out/_team_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
