"""Replay the shipped TeamClassifier on the 3 Barca labelled windows (75 tracks)
from the raw videos — regression check for the Lab-based classifier."""
import glob
import json
import os
import sys
from collections import defaultdict

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from team_classifier import TeamClassifier  # noqa: E402


def run_file(label_file):
    j = json.load(open(label_file, encoding="utf-8"))
    tr = json.load(open(j["track"], encoding="utf-8"))
    rx, ry, rw, rh = tr.get("region") or [0, 0, *tr["image_size"]]
    frames = {int(f["frame"]): f for f in tr["frames"]}
    f0, f1 = min(frames), max(frames)
    cap = cv2.VideoCapture(tr["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    tc = TeamClassifier()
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
    labels = j["labels"]
    gt = {}
    for k in ("A", "B", "O"):
        for t in labels[k]:
            gt[t] = k
    best = None
    for swap in (False, True):
        m = {"Team A": "B" if swap else "A", "Team B": "A" if swap else "B",
             "Other": "O", "Unknown": "?"}
        ok_n = sum(m.get(pred.get(t), "?") == gt[t] for t in gt)
        if best is None or ok_n > best[0]:
            best = (ok_n, swap, m)
    ok_n, swap, m = best
    wrong = [(t, gt[t], pred.get(t)) for t in gt if m.get(pred.get(t), "?") != gt[t]]
    return ok_n, len(gt), wrong


def main():
    files = sorted(glob.glob("annotation_teams/*_labels.json"))
    tot_ok = tot_n = 0
    for f in files:
        ok, n, wrong = run_file(f)
        tot_ok += ok
        tot_n += n
        print(f"{os.path.basename(f)}: {ok}/{n}  wrong={wrong}")
    print(f"TOTAL {tot_ok}/{tot_n} = {tot_ok / max(tot_n, 1):.3f}")


if __name__ == "__main__":
    main()
