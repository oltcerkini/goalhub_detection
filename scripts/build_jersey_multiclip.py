"""Build the multi-clip jersey torso-crop dataset for a cross-clip team model.

Sources (clip-relative labels, canonicalised to 3 classes by measured kit
luminance: 0 = dimmer kit (pipeline "Team A"), 1 = brighter kit ("Team B"),
2 = Other (referee/GK)):
  - barca_*  : 3 hand-labelled windows (annotation_teams/*_labels.json)
  - pasc     : out/_val150_r5fix.json (validated fixed labels; GK -> Other)
  - clip_*   : the 8 other library-clip smoke runs (out/_clip_*.json, pseudo)

Torso crop = TeamClassifier band (0.15, 0.50) of the player bbox, resized to
64x64, saved with per-track metadata to out/_jersey_multiclip.pkl.
"""
import glob
import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame  # noqa: E402
from team_classifier import _turf_mask  # noqa: E402
import dual_fisheye as _df  # noqa: E402

EVERY = 1
TOP, BOT = 0.15, 0.50


def torso_crop(img, bbox):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 6:
        return None
    tt = y1 + int((y2 - y1) * TOP)
    tb = y1 + int((y2 - y1) * BOT)
    if tb <= tt:
        return None
    c = img[tt:tb, x1:x2]
    if c.size == 0:
        return None
    return cv2.resize(c, (64, 64), interpolation=cv2.INTER_AREA)


def kit_L(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    bgr = crop.reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    skin = (h <= 25) & (s > 40) & (s < 160) & (v > 95)
    keep = (~_turf_mask(bgr, hsv)) & (~skin) & (v > 45) & (lab[:, 0] > 25)
    if int(keep.sum()) < 4:
        return None
    return float(np.median(lab[keep, 0]))


def collect_run(run_json, clip_tag, video=None, region=None, fisheye_shift=None):
    """Collect crops per tid for a saved pipeline run json."""
    d = json.load(open(run_json, encoding="utf-8"))
    video = video or d["video"]
    frames = {int(f["frame"]): f for f in d.get("frames", [])}
    if not frames:
        return None
    span = float(d.get("span_deg", 180.0))
    f0, f1 = min(frames), max(frames)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    by_tid = defaultdict(list)   # tid -> [(frame, crop64)]
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        if cur in frames and cur % EVERY == 0:
            img, _ = normalize_frame(raw, span=span, region=region,
                                     fisheye_shift=fisheye_shift)
            for p in frames[cur].get("players", []):
                c = torso_crop(img, p["bbox"])
                if c is not None:
                    by_tid[p["id"]].append((cur, c))
        cur += 1
    cap.release()
    return d, by_tid


def canonicalise(clip_tag, d, by_tid, team_labels, other_tids, gk_tids=None):
    """Assign canonical classes: 0=dim kit, 1=bright kit, 2=Other.

    Returns records [(clip, tid, orig_label, cls, Ls, crops)].
    """
    team_L = {}
    for tid, items in by_tid.items():
        if tid in other_tids:
            continue
        lab = team_labels.get(tid) or team_labels.get(str(tid))
        if lab not in ("Team A", "Team B", "A", "B"):
            continue
        ls = [kit_L(c) for _, c in items]
        ls = [x for x in ls if x is not None]
        if not ls:
            continue
        team_L.setdefault(lab, []).append(float(np.median(ls)))
    meds = {k: float(np.median(v)) for k, v in team_L.items()}
    if len(meds) == 2:
        dim = min(meds, key=meds.get)
        mapping = {dim: 0, [k for k in meds if k != dim][0]: 1}
    else:
        mapping = {}
    print(f"  {clip_tag}: team L { {k: round(v, 1) for k, v in meds.items()} } "
          f"-> {mapping}")
    recs = []
    for tid, items in by_tid.items():
        lab = team_labels.get(tid) or team_labels.get(str(tid))
        if tid in other_tids or (gk_tids and tid in gk_tids):
            cls, orig = 2, "Other"
        elif lab in mapping:
            cls, orig = mapping[lab], lab
        else:
            continue
        crops = [c for _, c in items]
        if not crops:
            continue
        recs.append({"clip": clip_tag, "tid": int(tid), "orig": orig,
                     "cls": int(cls), "crops": crops})
    return recs


def main():
    all_recs = []
    # ---- Barca hand-labelled windows --------------------------------
    for lf in sorted(glob.glob("annotation_teams/*_labels.json")):
        j = json.load(open(lf, encoding="utf-8"))
        tr = json.load(open(j["track"], encoding="utf-8"))
        region = tr.get("region")
        tag = "barca_" + os.path.basename(lf).split("_")[1]
        d, by_tid = collect_run(j["track"], tag, video=tr["video"], region=region)
        labels = {}
        for k in ("A", "B", "O"):
            for t in j["labels"].get(k, []):
                labels[int(t)] = {"A": "Team A", "B": "Team B", "O": "Other"}[k]
        other = {t for t, v in labels.items() if v == "Other"}
        recs = canonicalise(tag, d, by_tid, labels, other)
        all_recs += recs
        print(f"  {tag}: {len(recs)} tracks, {sum(len(r['crops']) for r in recs)} crops")

    # ---- PASC validated run ----------------------------------------
    pj = "out/_val150_r5fix.json"
    d = json.load(open(pj, encoding="utf-8"))
    shift = _df.clip_pitch_shift(d["video"])
    d, by_tid = collect_run(pj, "pasc", fisheye_shift=shift)
    labels = {int(k): v for k, v in (d.get("team_labels") or {}).items()}
    roles = d.get("team_roles") or {}
    other = {int(k) for k, v in roles.items() if "referee" in v}
    # GK tracks: per-frame 'team' == 'GK' majority
    gk_cnt, tot_cnt = Counter(), Counter()
    for fr in d["frames"]:
        for p in fr["players"]:
            tot_cnt[p["id"]] += 1
            if p.get("team") == "GK":
                gk_cnt[p["id"]] += 1
    gk = {t for t, c in gk_cnt.items() if c >= 0.3 * max(1, tot_cnt[t])}
    recs = canonicalise("pasc", d, by_tid, labels, other, gk_tids=gk)
    all_recs += recs
    print(f"  pasc: {len(recs)} tracks, {sum(len(r['crops']) for r in recs)} crops "
          f"(ref {sorted(other)}, GK {sorted(gk)})")

    # ---- other library clips (pseudo labels) ------------------------
    for jf in sorted(glob.glob("out/_clip_*.json")):
        key = os.path.basename(jf)[6:-5]
        d = json.load(open(jf, encoding="utf-8"))
        video = d["video"]
        if not os.path.exists(video):
            print("  skip (no video)", key)
            continue
        tag = "clip_" + key[-8:]
        # smoke runs were called without --region -> the pipeline auto-detected
        # the content region per frame; pass None to reproduce the same content
        try:
            sh = _df.clip_pitch_shift(video)
        except Exception:
            sh = None
        d, by_tid = collect_run(jf, tag, region=None, fisheye_shift=sh)
        labels = {int(k): v for k, v in (d.get("team_labels") or {}).items()}
        other = {t for t, v in labels.items() if v == "Other"}
        recs = canonicalise(tag, d, by_tid, labels, other)
        all_recs += recs
        print(f"  {tag}: {len(recs)} tracks, {sum(len(r['crops']) for r in recs)} crops")

    # summary
    clips = sorted({r["clip"] for r in all_recs})
    print("\nTOTAL", len(all_recs), "tracks,", sum(len(r["crops"]) for r in all_recs), "crops")
    for c in clips:
        rs = [r for r in all_recs if r["clip"] == c]
        cc = Counter(r["cls"] for r in rs)
        print(f"  {c:14s} tracks {len(rs):3d} cls {dict(cc)} "
              f"crops {sum(len(r['crops']) for r in rs)}")
    with open("out/_jersey_multiclip.pkl", "wb") as fh:
        pickle.dump(all_recs, fh)
    print("saved out/_jersey_multiclip.pkl")


if __name__ == "__main__":
    main()
