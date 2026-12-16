"""Contact sheets of tracked players' torso crops, for labelling team kits.

    python scripts/team_sheets.py --track out/_demo_goal_track.json \
        --clip barca_1274 --outdir annotation_teams [--per-sheet 10] [--crops 6]

Writes annotation_teams/<clip>_s1.jpg, _s2.jpg ... (rows = tracks, cols = crops),
and annotation_teams/<clip>_tracks.json with the sampled source frames.
"""

import argparse
import json
import os

import cv2
import numpy as np


def torso(img, bbox, top=0.15, bot=0.55, pad_frac=0.10):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    h, w = img.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    if x2 <= x1 or y2 <= y1:
        return None
    tt = y1 + int((y2 - y1) * top)
    tb = y1 + int((y2 - y1) * bot)
    px = max(1, int((x2 - x1) * pad_frac))
    py = max(1, int((tb - tt) * pad_frac))
    tt, tb = max(0, tt - py), min(h, tb + py)
    x1, x2 = max(0, x1 - px), min(w, x2 + px)
    if tb <= tt or x2 <= x1:
        return None
    return img[tt:tb, x1:x2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--outdir", default="annotation_teams")
    ap.add_argument("--per-sheet", type=int, default=10)
    ap.add_argument("--crops", type=int, default=6)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--cell-w", type=int, default=110)
    ap.add_argument("--cell-h", type=int, default=150)
    args = ap.parse_args()

    j = json.load(open(args.track, encoding="utf-8"))
    rx, ry, rw, rh = j.get("region") or [0, 0, j["image_size"][0], j["image_size"][1]]
    frames = j["frames"]
    os.makedirs(args.outdir, exist_ok=True)

    # Collect up to `crops` torso crops per track, spread evenly over its life.
    seen = {}
    for i, fr in enumerate(frames):
        for p in fr.get("players", []):
            seen.setdefault(p["id"], []).append((i, p["bbox"]))
    tracks = {}
    for tid, occ in seen.items():
        idxs = np.linspace(0, len(occ) - 1, min(args.crops, len(occ))).astype(int)
        tracks[tid] = [occ[k] for k in sorted(set(idxs))]

    cap = cv2.VideoCapture(j["video"])
    crops = {tid: [] for tid in tracks}
    cur = None
    img = None
    for i, fr in enumerate(frames):
        if i % args.every != 0:
            continue
        for tid, pts in tracks.items():
            for (fi, bb) in pts:
                if fi != i:
                    continue
                if cur != fr["frame"]:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fr["frame"])
                    ok, raw = cap.read()
                    if not ok:
                        continue
                    img = raw[ry:ry + rh, rx:rx + rw]
                    cur = fr["frame"]
                c = torso(img, bb)
                if c is not None:
                    crops[tid].append(c)
    cap.release()

    tids = sorted(crops, key=lambda t: -len(crops[t]))
    meta = {"track": args.track, "clip": args.clip, "tracks": {}}
    cells = args.crops
    row_h = args.cell_h
    for tid in tids:
        meta["tracks"][str(tid)] = {"n": len(crops[tid])}
    for s in range(0, len(tids), args.per_sheet):
        chunk = tids[s:s + args.per_sheet]
        sheet = np.full((len(chunk) * row_h, 120 + cells * args.cell_w, 3), 35, np.uint8)
        for r, tid in enumerate(chunk):
            cv2.putText(sheet, f"t{tid}", (8, r * row_h + row_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            for k, c in enumerate(crops[tid][:cells]):
                ch, cw = c.shape[:2]
                sc = min(args.cell_w / cw, args.cell_h / ch)
                rs = cv2.resize(c, (max(1, int(cw * sc)), max(1, int(ch * sc))),
                                interpolation=cv2.INTER_CUBIC)
                y0 = r * row_h + (row_h - rs.shape[0]) // 2
                x0 = 120 + k * args.cell_w + (args.cell_w - rs.shape[1]) // 2
                sheet[y0:y0 + rs.shape[0], x0:x0 + rs.shape[1]] = rs
        path = os.path.join(args.outdir, f"{args.clip}_s{s // args.per_sheet + 1}.jpg")
        cv2.imwrite(path, sheet)
        print("wrote", path, sheet.shape)
    json.dump(meta, open(os.path.join(args.outdir, f"{args.clip}_tracks.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
