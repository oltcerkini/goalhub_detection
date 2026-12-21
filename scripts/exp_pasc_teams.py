"""Experiment: re-sample PASC jersey colours in CIELAB from the saved track boxes
and check whether a Lab-based cluster separates the two real kits (white vs dark)
better than the current BGR classifier. Writes a contact sheet for visual check."""
import json
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, ".")
from equirect import normalize_frame  # noqa: E402

VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
         "2nd Half - VR180 [M_9XLrqoXdM].mkv")
JSON = "out/_pasc_play.json"
EVERY = 5


def main():
    global JSON
    if len(sys.argv) > 1:
        JSON = sys.argv[1]
    d = json.load(open(JSON, encoding="utf-8"))
    frames = {int(f["frame"]): f for f in d["frames"]}
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(min(frames)))
    cur = int(min(frames))
    samples = defaultdict(list)     # tid -> [(L,a,b, npx)]
    best = {}                       # tid -> (h, frame_idx, bbox, frame_img)
    while cur <= max(frames):
        ok, raw = cap.read()
        if not ok:
            break
        if cur in frames and (cur - min(frames)) % EVERY == 0:
            img, _ = normalize_frame(raw, span=180.0)
            H, W = img.shape[:2]
            for p in frames[cur]["players"]:
                x0, y0, x1, y1 = [int(round(v)) for v in p["bbox"]]
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(W, x1), min(H, y1)
                if x1 - x0 < 4 or y1 - y0 < 8:
                    continue
                tt = y0 + int(0.15 * (y1 - y0))
                tb = y0 + int(0.55 * (y1 - y0))
                tx0 = x0 + int(0.20 * (x1 - x0))
                tx1 = x0 + int(0.80 * (x1 - x0))
                patch = img[tt:tb, tx0:tx1]
                if patch.size == 0:
                    continue
                lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
                bgr = patch.reshape(-1, 3).astype(float)
                # turf = green/dry; skin = reddish-orange bright
                h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
                b, g, r = bgr[:, 0], bgr[:, 1], bgr[:, 2]
                green = (h >= 30) & (h <= 95) & (s > 45)
                dry = (g >= b + 8) & (r >= b + 2) & (s > 55) & (v > 75) & (v < 190)
                skin = (h <= 25) & (s > 40) & (s < 160) & (v > 95)
                keep = ~(green | dry | skin) & (lab[:, 0] > 25)
                if keep.sum() < 4:
                    continue
                med = np.median(lab[keep], axis=0)
                samples[str(p["id"])].append(med)
                hh = y1 - y0
                if hh > best.get(str(p["id"]), (0,))[0]:
                    cx0 = max(0, x0 - 4); cy0 = max(0, y0 - 4)
                    cx1 = min(W, x1 + 4); cy1 = min(H, y1 + 4)
                    best[str(p["id"])] = (hh, cur, (x0, y0, x1, y1),
                                          img[cy0:cy1, cx0:cx1].copy())
        cur += 1
    cap.release()

    tids = sorted(samples, key=lambda t: -len(samples[t]))
    meds = {t: np.median(np.array(samples[t]), axis=0) for t in tids}
    print(f"{len(tids)} tracks sampled")
    for t in tids[:45]:
        L, a, b = meds[t]
        print(f"  t{t:>3} n={len(samples[t]):>3} L={L:5.1f} a={a:5.1f} b={b:5.1f} "
              f"cur={d['team_labels'].get(t)}")

    # contact sheet: biggest crop per track, labelled with Lab median
    cells = []
    for t in tids[:60]:
        info = best.get(t)
        if not info:
            continue
        h, fi, bbox, crop = info
        crop = cv2.resize(crop, (120, 160), interpolation=cv2.INTER_CUBIC)
        L, a, b = meds[t]
        cv2.putText(crop, f"{t} L{L:.0f}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(crop, f"a{a:.0f} b{b:.0f}", (2, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(crop, str(d["team_labels"].get(t, "?"))[:6], (2, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        cells.append(crop)
    cols = 10
    rows = []
    for i in range(0, len(cells), cols):
        row = cells[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(cells[0]))
        rows.append(np.hstack(row))
    cv2.imwrite("out/_pasc_teams_sheet.jpg", np.vstack(rows))
    print("sheet out/_pasc_teams_sheet.jpg")
    if len(sys.argv) > 2:
        cv2.imwrite(sys.argv[2], np.vstack(rows))
        print("sheet", sys.argv[2])


if __name__ == "__main__":
    main()
