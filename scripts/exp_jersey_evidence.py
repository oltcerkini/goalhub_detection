"""A/B: multi-clip jersey CNN as vote evidence in TeamClassifier.

Barca: replay the 3 hand-labelled windows (75 GT tracks), same sequence as
exp_new_team_barca.py. PASC: replay the validated 150-frame calibrated window
(out/_val150_r5fix.json team_labels, 44 tracks) incl. a simulated prescan.
Runs each with jersey_evidence False/True.

    python scripts/exp_jersey_evidence.py [--only barca|pasc]
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from team_classifier import TeamClassifier  # noqa: E402
from equirect import normalize_frame  # noqa: E402
import dual_fisheye as _df  # noqa: E402

PASC_JSON = "out/_val150_r5fix.json"


def score_letters(pred, gt):
    best = None
    for swap in (False, True):
        m = {"Team A": "B" if swap else "A", "Team B": "A" if swap else "B",
             "Other": "O", "Unknown": "?"}
        ok = sum(m.get(pred.get(t), "?") == g for t, g in gt.items())
        if best is None or ok > best[0]:
            best = (ok, swap)
    return best[0], len(gt)


def score_names(pred, gt):
    best = None
    for swap in (False, True):
        m = {"Team A": "Team B" if swap else "Team A",
             "Team B": "Team A" if swap else "Team B",
             "Other": "Other", "Unknown": "?"}
        ok = sum(m.get(pred.get(t), "?") == g for t, g in gt.items())
        if best is None or ok > best[0]:
            best = (ok, swap)
    return best[0], len(gt)


def run_barca(use_jersey):
    tot_ok = tot_n = 0
    for lf in sorted(glob.glob("annotation_teams/*_labels.json")):
        j = json.load(open(lf, encoding="utf-8"))
        tr = json.load(open(j["track"], encoding="utf-8"))
        rx, ry, rw, rh = tr.get("region") or [0, 0, *tr["image_size"]]
        frames = {int(f["frame"]): f for f in tr["frames"]}
        f0, f1 = min(frames), max(frames)
        cap = cv2.VideoCapture(tr["video"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        tc = TeamClassifier(jersey_evidence=use_jersey)
        last_c = -(10 ** 9)
        cur = f0
        while cur <= f1:
            ok, raw = cap.read()
            if not ok:
                break
            if cur in frames and cur % 5 == 0:
                img = raw[ry:ry + rh, rx:rx + rw]
                for p in frames[cur].get("players", []):
                    tc.sample(img, p["id"], p["bbox"], cur)
                if tc.n_ready_tracks >= 8 and cur - last_c >= 96:
                    tc.cluster()
                    last_c = cur
            cur += 1
        cap.release()
        pred = tc.all_labels
        gt = {int(t): k for k in ("A", "B", "O") for t in j["labels"][k]}
        ok, n = score_letters(pred, gt)
        tot_ok += ok
        tot_n += n
        print(f"  barca {os.path.basename(lf)}: {ok}/{n}", flush=True)
    return tot_ok, tot_n


def run_barca_prescan(use_jersey):
    """Barca GT replay through the pipeline's actual label path: prescan_fit a
    frozen 2-team model on 16 frames, then live votes (no online cluster())."""
    tot_ok = tot_n = 0
    for lf in sorted(glob.glob("annotation_teams/*_labels.json")):
        j = json.load(open(lf, encoding="utf-8"))
        tr = json.load(open(j["track"], encoding="utf-8"))
        rx, ry, rw, rh = tr.get("region") or [0, 0, *tr["image_size"]]
        frames = {int(f["frame"]): f for f in tr["frames"]}
        f0, f1 = min(frames), max(frames)
        total = f1 - f0 + 1
        tc = TeamClassifier(jersey_evidence=use_jersey)
        cap = cv2.VideoCapture(tr["video"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        cur = f0
        while cur <= f1:                      # pass 1: prescan
            ok, raw = cap.read()
            if not ok:
                break
            if cur in frames and (cur - f0) % max(1, total // 16) == 0:
                img = raw[ry:ry + rh, rx:rx + rw]
                for p in frames[cur].get("players", []):
                    tc.prescan_sample(img, p["bbox"])
            cur += 1
        tc.prescan_fit()
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        cur = f0
        while cur <= f1:                      # pass 2: live votes
            ok, raw = cap.read()
            if not ok:
                break
            if cur in frames:
                img = raw[ry:ry + rh, rx:rx + rw]
                for p in frames[cur].get("players", []):
                    tc.sample(img, p["id"], p["bbox"], cur)
            cur += 1
        cap.release()
        pred = tc.all_labels
        gt = {int(t): k for k in ("A", "B", "O") for t in j["labels"][k]}
        ok, n = score_letters(pred, gt)
        tot_ok += ok
        tot_n += n
        print(f"  barca(prescan) {os.path.basename(lf)}: {ok}/{n}", flush=True)
    return tot_ok, tot_n


def run_pasc(use_jersey, prescan=True):
    d = json.load(open(PASC_JSON, encoding="utf-8"))
    frames = {int(f["frame"]): f for f in d["frames"]}
    f0, f1 = min(frames), max(frames)
    shift = _df.clip_pitch_shift(d["video"])
    span = float(d.get("span_deg", 180.0))
    tc = TeamClassifier(jersey_evidence=use_jersey)
    total = f1 - f0 + 1
    # pass 1: prescan (16 evenly spaced frames -> fit frozen 2-team model)
    if prescan:
        cap = cv2.VideoCapture(d["video"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        cur = f0
        while cur <= f1:
            ok, raw = cap.read()
            if not ok:
                break
            if cur in frames and (cur - f0) % max(1, total // 16) == 0:
                img, _ = normalize_frame(raw, span=span, fisheye_shift=shift)
                for p in frames[cur].get("players", []):
                    tc.prescan_sample(img, p["bbox"])
            cur += 1
        cap.release()
        tc.prescan_fit()
    # pass 2: live sampling + votes against the (frozen) model
    cap = cv2.VideoCapture(d["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        if cur in frames:
            img, _ = normalize_frame(raw, span=span, fisheye_shift=shift)
            for p in frames[cur].get("players", []):
                tc.sample(img, p["id"], p["bbox"], cur)
        cur += 1
    cap.release()
    pred = tc.all_labels
    gt = {int(k): v for k, v in (d.get("team_labels") or {}).items()}
    ok, nn = score_names(pred, gt)
    return ok, nn, pred, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--prescan-barca", action="store_true",
                    help="use the pipeline's prescan_fit + live votes path for Barca")
    a = ap.parse_args()
    if a.prescan_barca:
        for use in (False, True):
            ok, n = run_barca_prescan(use)
            print(f"BARCA-PRESCAN jersey_evidence={use}: {ok}/{n} = "
                  f"{ok / max(n, 1):.3f}", flush=True)
        return
    if a.only in (None, "barca"):
        for use in (False, True):
            ok, n = run_barca(use)
            print(f"BARCA jersey_evidence={use}: {ok}/{n} = {ok / max(n, 1):.3f}",
                  flush=True)
    if a.only in (None, "pasc"):
        for use in (False, True):
            ok, n, pred, gt = run_pasc(use)
            wrong = [(t, gt[t], pred.get(t)) for t in gt
                     if pred.get(t) != gt[t]]
            print(f"PASC jersey_evidence={use}: {ok}/{n} = {ok / max(n, 1):.3f} "
                  f"wrong={wrong}", flush=True)


if __name__ == "__main__":
    main()
