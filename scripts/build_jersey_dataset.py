"""Collect torso-crop jersey samples from saved pipeline runs (json + video) for
training the per-feature jersey/team classifier.

For each run: read frames sequentially, crop the torso band of every saved
player box, resize to 64x128, store as npy + meta (clip, tid, frame, team label
from the run's per-frame `team` / `team_labels`).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame  # noqa: E402
import dual_fisheye as _df  # noqa: E402


def collect(run_json, video, out_dir, clip_tag, every=3, fisheye=False,
            region=None, shift=None):
    d = json.load(open(run_json, encoding="utf-8"))
    frames = {int(f["frame"]): f for f in d["frames"]}
    f0, f1 = min(frames), max(frames)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    n = 0
    meta = []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        if cur in frames and (cur - f0) % every == 0:
            if fisheye:
                img, _ = normalize_frame(raw, span=180.0, fisheye_shift=shift)
            else:
                img, _ = normalize_frame(raw, span=float(d.get("span_deg", 180.0)),
                                         region=region,
                                         fisheye_shift=shift)
            H, W = img.shape[:2]
            for p in frames[cur]["players"]:
                x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 - x1 < 4 or y2 - y1 < 10:
                    continue
                # torso + a little context around it (jersey top only per user)
                tt = y1 + int((y2 - y1) * 0.08)
                tb = y1 + int((y2 - y1) * 0.55)
                tx1 = max(0, x1 - 2)
                tx2 = min(W, x2 + 2)
                crop = img[tt:max(tt + 4, tb), tx1:tx2]
                if crop.size == 0:
                    continue
                crop = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_CUBIC)
                stem = f"{clip_tag}_{cur}_{p['id']}_{n}"
                np.save(out_dir / f"{stem}.npy", crop)
                meta.append({"file": f"{stem}.npy", "clip": clip_tag,
                             "tid": p["id"], "fidx": cur,
                             "team": p.get("team"),
                             "conf": p.get("conf")})
                n += 1
        cur += 1
    cap.release()
    (out_dir / f"meta_{clip_tag}.json").write_text(json.dumps(meta))
    print(clip_tag, "crops", n, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/jersey_crops")
    a = ap.parse_args()
    jobs = []
    # PASC calibrated window (dual-fisheye)
    pv = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
          "2nd Half - VR180 [M_9XLrqoXdM].mkv")
    shift = _df.clip_pitch_shift(pv)
    jobs.append(("out/_val150_v3.json", pv, "pasc", True, None, shift))
    # DDWOLVES night + Sports Nano
    for key, tag in (("A1WwetUCZoA", "ddwolves"), ("j2iM3LCEjK0", "sports")):
        vids = [str(p) for base in ("assets/180Videos", "assets/yt_downloads")
                for p in Path(base).glob("*.mkv") if key in p.name]
        jf = Path(f"out/_clip_{key}.json")
        if vids and jf.exists():
            jobs.append((str(jf), vids[0], tag, True, None,
                         _df.clip_pitch_shift(vids[0])))
    for rj, vid, tag, fish, reg, sh in jobs:
        if not Path(rj).exists():
            print("skip (no json)", tag); continue
        collect(rj, vid, a.out, tag, every=4, fisheye=fish, region=reg, shift=sh)


if __name__ == "__main__":
    main()
