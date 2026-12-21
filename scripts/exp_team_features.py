"""Feature sweep for the team classifier on all 4 eval clips (3 Barca labelled
windows + PASC pseudo-GT window). Collects per-sample Lab + luminance
percentiles once (cached), then runs the online classifier sequence for each
candidate feature/rule and scores team + Other accuracy."""
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from equirect import normalize_frame  # noqa: E402
from team_classifier import is_other_kit, _turf_mask  # noqa: E402
import dual_fisheye as _df  # noqa: E402

CACHE = "out/_team_feat_cache.pkl"
PASC_JSON = "out/_pasc_play.json"
PASC_VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
              "2nd Half - VR180 [M_9XLrqoXdM].mkv")


def torso_sample(img, bbox, use_dry=True, use_skin=True, need_hue=False):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    H, W = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 2 or y2 - y1 < 4:
        return None
    tt = y1 + int((y2 - y1) * 0.15)
    tb = y1 + int((y2 - y1) * 0.55)
    torso = img[tt:tb, x1:x2]
    if torso.size == 0:
        return None
    bgr = torso.reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    if use_dry:
        grass = _turf_mask(bgr, hsv)
    else:
        grass = (h >= 30) & (h <= 95) & (s > 45)
    skin = (h <= 25) & (s > 40) & (s < 160) & (v > 95)
    keep = (~grass) & (v > 45) & (lab[:, 0] > 25)
    if use_skin:
        keep &= ~skin
    if int(keep.sum()) < 4:
        return None
    idx = np.flatnonzero(keep)
    if len(idx) > 200:
        idx = idx[np.linspace(0, len(idx) - 1, 200).astype(int)]
    labm = np.median(lab[idx], 0)
    lum = bgr[idx] @ np.array([0.114, 0.587, 0.299], np.float32)
    p15, p85 = float(np.percentile(lum, 15)), float(np.percentile(lum, 85))
    # old-classifier feature: mean of gamma-corrected BGR over the green-only mask
    gg = (h >= 30) & (h <= 95) & (s > 45)
    kk = (~gg) & (v > 45)
    obgr = None
    if int(kk.sum()) >= 5:
        inv = 1.0 / 1.4
        tbl = np.array([(i / 255.0) ** inv * 255 for i in range(256)], np.uint8)
        gtorso = cv2.LUT(torso, tbl).reshape(-1, 3).astype(np.float32)
        ghsv = cv2.cvtColor(cv2.LUT(torso, tbl), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        gk = ~((ghsv[:, 0] >= 30) & (ghsv[:, 0] <= 95) & (ghsv[:, 1] > 45)) & (ghsv[:, 2] > 45)
        gidx = np.flatnonzero(gk)
        if len(gidx) > 200:
            gidx = gidx[np.linspace(0, len(gidx) - 1, 200).astype(int)]
        if len(gidx):
            obgr = gtorso[gidx].mean(axis=0)
    out = {"lab": labm, "p15": p15, "p85": p85, "obgr": obgr}
    if need_hue:
        rkeep = ~((h >= 30) & (h <= 95) & (s > 45)) & (v > 45)
        if int(rkeep.sum()) >= 5:
            out["med_bgr"] = np.median(bgr[rkeep], 0)
    return out


def collect_clip(video, frames_dict, sample_every=5, fisheye=False, shift=None):
    f0, f1 = min(frames_dict), max(frames_dict)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    per_frame = {}   # fidx -> {tid -> sample dict}
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        if cur in frames_dict and cur % sample_every == 0:
            if fisheye:
                img, _ = normalize_frame(raw, span=180.0, fisheye_shift=shift)
            else:
                img = raw
            d = {}
            for p in frames_dict[cur].get("players", []):
                s = torso_sample(img, p["bbox"], need_hue=True)
                if s is not None:
                    d[p["id"]] = s
            per_frame[cur] = d
        cur += 1
    cap.release()
    return per_frame


def build_cache():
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
        per_frame = {}
        while cur <= f1:
            ok, raw = cap.read()
            if not ok:
                break
            if cur in frames and cur % 5 == 0:
                img = raw[ry:ry + rh, rx:rx + rw]
                d = {}
                for p in frames[cur].get("players", []):
                    s = torso_sample(img, p["bbox"], need_hue=True)
                    if s is not None:
                        d[p["id"]] = s
                per_frame[cur] = d
            cur += 1
        cap.release()
        cache[os.path.basename(lf)] = {"per_frame": per_frame,
                                       "labels": j["labels"], "pasc": False}
        print("collected", lf, len(per_frame), "frames")

    d = json.load(open(PASC_JSON, encoding="utf-8"))
    frames = {int(f["frame"]): f for f in d["frames"]}
    shift = _df.clip_pitch_shift(PASC_VIDEO)
    per_frame = collect_clip(PASC_VIDEO, frames, fisheye=True, shift=shift)
    # pseudo-GT for PASC: white/dark from track median Lab; Other-hue excluded
    lab_by, hue_by = defaultdict(list), defaultdict(list)
    for fidx, dd in per_frame.items():
        for t, s in dd.items():
            lab_by[t].append(s["lab"])
            if "med_bgr" in s:
                hue_by[t].append(s["med_bgr"])
    gt = {}
    for t, v in lab_by.items():
        if len(v) < 2:
            continue
        L = float(np.median(np.array(v), 0)[0])
        if L >= 120:
            gt[t] = "W"
        elif L <= 90:
            gt[t] = "D"
    cache["PASC"] = {"per_frame": per_frame, "labels": gt, "pasc": True}
    print("collected PASC", len(per_frame), "frames,", len(gt), "pseudo-GT")
    with open(CACHE, "wb") as fh:
        pickle.dump(cache, fh)
    return cache


def run_candidate(clip, feat_fn, thr_min=20.0, thr_frac=0.65, common_frac=0.5,
                  k3_other=False, trim_iter=0, hyst=False):
    """Online replay: sample per frame, cluster when n_ready>=8 and every 96."""
    per_frame = clip["per_frame"]
    f0, f1 = min(per_frame), max(per_frame)
    frames = sorted(per_frame)
    fd = {}          # fidx -> {tid -> feature}
    med = {}         # fidx -> {tid -> med_bgr}
    labels, locked, votes = {}, {}, defaultdict(lambda: defaultdict(int))
    centers = names = sep = None
    n_clusters = 0
    n_ready = 0
    last = -(10 ** 9)

    def feat_of(t):
        cols = [d[t] for d in fd.values() if t in d]
        return np.median(np.array(cols, float), axis=0) if cols else None

    def is_other_t(t):
        ms = [d[t] for d in med.values() if t in d]
        if not ms:
            return False
        med_bgr = np.median(np.array(ms), 0)
        hsv = cv2.cvtColor(np.uint8([[np.clip(med_bgr, 0, 255)]]),
                           cv2.COLOR_BGR2HSV)[0][0]
        if not is_other_kit(hsv):
            return False
        hits = sum(int(is_other_kit(cv2.cvtColor(
            np.uint8([[np.clip(m, 0, 255)]]), cv2.COLOR_BGR2HSV)[0][0]))
            for m in ms)
        return hits >= 0.6 * len(ms)

    def classify(f):
        d = np.linalg.norm(centers - f[None, :], axis=1)
        i = int(np.argmin(d))
        if sep and d[i] > max(thr_min, thr_frac * sep):
            return "Other"
        return names[i]

    def cluster():
        nonlocal centers, names, sep, n_clusters, labels
        tf = defaultdict(list)
        for d in fd.values():
            for t, c in d.items():
                tf[t].append(c)
        tids = [t for t in tf if len(tf[t]) >= 2] or list(tf)
        if len(tids) < 2:
            return
        feats = {t: np.median(np.array(tf[t], float), axis=0) for t in tids}
        other, loose = set(), 0
        for t in tids:
            ms = [d[t] for d in med.values() if t in d]
            if not ms:
                continue
            mb = np.median(np.array(ms), 0)
            hsv = cv2.cvtColor(np.uint8([[np.clip(mb, 0, 255)]]),
                               cv2.COLOR_BGR2HSV)[0][0]
            if not is_other_kit(hsv):
                continue
            loose += 1
            hits = sum(int(is_other_kit(cv2.cvtColor(
                np.uint8([[np.clip(m, 0, 255)]]), cv2.COLOR_BGR2HSV)[0][0]))
                for m in ms)
            if hits >= 0.6 * len(ms):
                other.add(t)
        data_tids = [t for t in tids if t not in other]
        if loose > common_frac * max(len(tids), 1):
            other = set()
            data_tids = list(tids)
            for t in [t for t, l in locked.items() if l == "Other"]:
                del locked[t]
                votes.pop(t, None)
        new_labels = {t: "Other" for t in other}
        if len(data_tids) >= 2:
            X = np.array([feats[t] for t in data_tids])
            if k3_other and len(X) >= 8:
                km3 = KMeans(3, random_state=0, n_init=5).fit(X)
                sizes = np.bincount(km3.labels_, minlength=3)
                order = np.argsort(-sizes)
                big2 = order[:2]
                out_c = order[2]
                out_tids = {data_tids[i] for i in range(len(data_tids))
                            if km3.labels_[i] == out_c}
                keep_tids = [t for t in data_tids if t not in out_tids]
                for t in out_tids:
                    new_labels[t] = "Other"
                data_tids = keep_tids
                X = np.array([feats[t] for t in data_tids])
            km = KMeans(2, random_state=0, n_init=5).fit(X)
            c = km.cluster_centers_
            sp = float(np.linalg.norm(c[0] - c[1]))
            dd = np.linalg.norm(X[:, None, :] - c[None, :, :], axis=2)
            li = np.argmin(dd, 1)
            dmin = dd[np.arange(len(X)), li]
            rej = dmin > max(thr_min, thr_frac * sp)
            for _ in range(trim_iter):
                inl = ~rej
                if inl.sum() < 4:
                    break
                km = KMeans(2, random_state=0, n_init=5).fit(X[inl])
                c = km.cluster_centers_
                sp = float(np.linalg.norm(c[0] - c[1]))
                dd = np.linalg.norm(X[:, None, :] - c[None, :, :], axis=2)
                li = np.argmin(dd, 1)
                dmin = dd[np.arange(len(X)), li]
                rej = dmin > max(thr_min, thr_frac * sp)
            inl = ~rej
            if rej.any() and inl.sum() >= 4:
                km = KMeans(2, random_state=0, n_init=5).fit(X[inl])
                c = km.cluster_centers_
                sp = float(np.linalg.norm(c[0] - c[1]))
                dd = np.linalg.norm(X[:, None, :] - c[None, :, :], axis=2)
                li = np.argmin(dd, 1)
                dmin = dd[np.arange(len(X)), li]
                rej = dmin > max(thr_min, thr_frac * sp)
            nm = None
            if centers is not None and names is not None:
                old = np.asarray(centers)
                ddc = ((c[:, None, :] - old[None, :, :]) ** 2).sum(-1)
                a, b = int(np.argmin(ddc[0])), int(np.argmin(ddc[1]))
                if a != b:
                    nm = {0: names[a], 1: names[b]}
            if nm is None:
                order = np.argsort(c[:, 0])
                nm = {int(order[0]): "Team A", int(order[1]): "Team B"}
            for i, t in enumerate(data_tids):
                if t in locked:
                    new_labels[t] = locked[t]
                elif rej[i]:
                    new_labels[t] = "Other"
                else:
                    pick = nm[int(li[i])]
                    if hyst:
                        prev = labels.get(t)
                        if prev in ("Team A", "Team B") and prev != pick:
                            v = votes.get(t) or {}
                            if v.get(pick, 0) < 2 * max(v.get(prev, 0), 1):
                                pick = prev
                    new_labels[t] = pick
            centers, names, sep = c, nm, sp
            n_clusters += 1
            for t in list(votes):
                if n_clusters < 2:
                    continue
                v = votes[t]
                ranked = sorted(v.values(), reverse=True)
                tot = sum(ranked)
                second = ranked[1] if len(ranked) > 1 else 0
                if (tot >= 3 and second == 0) or (tot >= 4 and ranked[0] >= 0.8 * tot):
                    locked[t] = max(v.items(), key=lambda kv: kv[1])[0]
        labels = new_labels

    for fi in frames:
        for t, s in per_frame[fi].items():
            fd.setdefault(fi, {})[t] = feat_fn(s)
            if "med_bgr" in s:
                med.setdefault(fi, {})[t] = s["med_bgr"]
            if centers is not None:
                f = feat_of(t)
                if f is not None:
                    if t not in locked:
                        if is_other_t(t):
                            votes[t]["Other"] += 1
                        else:
                            votes[t][classify(f)] += 1
        n_ready = sum(1 for t in {t for d in fd.values() for t in d}
                      if sum(1 for d in fd.values() if t in d) >= 2)
        if n_ready >= 8 and fi - last >= 96:
            cluster()
            last = fi
    out = dict(labels)
    out.update(locked)
    for t in votes:
        if t not in out:
            v = votes[t]
            if sum(v.values()) >= 2:
                out[t] = max(v.items(), key=lambda kv: kv[1])[0]
    return out


def score(clip, pred):
    labs = clip["labels"]
    gt = {}
    if clip["pasc"]:
        gt = dict(labs)
        best = None
        for swap in (False, True):
            m = {"Team A": "D" if swap else "W", "Team B": "W" if swap else "D",
                 "Other": "O"}
            ok = sum(m.get(pred.get(t), "?") == g for t, g in gt.items())
            if best is None or ok > best[0]:
                best = (ok, swap, m)
        ok, swap, m = best
        return ok, len(gt), ok, len(gt), 0, 0, []
    for k in ("A", "B", "O"):
        for t in labs[k]:
            gt[t] = k
    best = None
    for swap in (False, True):
        m = {"Team A": "B" if swap else "A", "Team B": "A" if swap else "B",
             "Other": "O"}
        ok = sum(m.get(pred.get(t), "?") == gt[t] for t in gt)
        if best is None or ok > best[0]:
            best = (ok, swap, m)
    ok, swap, m = best
    team_ok = sum(m.get(pred.get(t), "?") == gt[t] for t in gt if gt[t] in "AB")
    team_n = sum(1 for t in gt if gt[t] in "AB")
    oth_ok = sum(pred.get(t) == "Other" for t in gt if gt[t] == "O")
    oth_n = sum(1 for t in gt if gt[t] == "O")
    wrong = [(t, gt[t], pred.get(t)) for t in gt if m.get(pred.get(t), "?") != gt[t]]
    return ok, len(gt), team_ok, team_n, oth_ok, oth_n, wrong


CANDS = {
    "lab": lambda s: s["lab"],
    "lab+ratio25": lambda s: np.concatenate([s["lab"], [25.0 * s["p85"] / max(s["p15"], 1.0)]]),
    "lab+ratio50": lambda s: np.concatenate([s["lab"], [50.0 * s["p85"] / max(s["p15"], 1.0)]]),
    "labL15+ratio25": lambda s: np.concatenate([[1.5 * s["lab"][0], s["lab"][1], s["lab"][2]],
                                               [25.0 * s["p85"] / max(s["p15"], 1.0)]]),
    "lab25": lambda s: np.array([1.25 * s["lab"][0], s["lab"][1], s["lab"][2]]),
    "lab_chroma15": lambda s: np.array([s["lab"][0], 1.5 * s["lab"][1], 1.5 * s["lab"][2]]),
}


def main():
    if os.path.exists(CACHE):
        cache = pickle.load(open(CACHE, "rb"))
    else:
        cache = build_cache()
    for name, fn in CANDS.items():
        tot_b = [0, 0, 0, 0, 0, 0]
        pasc_res = None
        for clip_name, clip in cache.items():
            pred = run_candidate(clip, fn)
            s = score(clip, pred)
            if clip["pasc"]:
                pasc_res = s
            else:
                for i in range(6):
                    tot_b[i] += s[i]
        print(f"{name:16s} Barca acc {tot_b[0]}/{tot_b[1]}={tot_b[0]/tot_b[1]:.3f} "
              f"team {tot_b[2]}/{tot_b[3]} other {tot_b[4]}/{tot_b[5]} | "
              f"PASC {pasc_res[0]}/{pasc_res[1]}={pasc_res[0]/pasc_res[1]:.3f}")


if __name__ == "__main__":
    main()
