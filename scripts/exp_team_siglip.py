"""Experiment: SigLIP-embedding team classifier vs the current colour KMeans.

Extracts torso crops per track from a saved track JSON, embeds them with
SigLIP, clusters tracks with KMeans(2), and renders a contact sheet for
visual inspection. Read-only: touches no pipeline code.

    python scripts/exp_team_siglip.py --track out/_demo_goal_track.json \
        --out out/_team_siglip_sheet.jpg [--max-tracks 16] [--every 4]
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans
from transformers import SiglipModel, SiglipProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from team_classifier import TeamClassifier


def torso_crop(frame, bbox, top=0.12, bot=0.58):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    fh, fw = frame.shape[:2]
    x1, x2 = max(0, x1), min(fw, x2)
    if x2 <= x1 or y2 <= y1:
        return None
    tt = y1 + int((y2 - y1) * top)
    tb = y1 + int((y2 - y1) * bot)
    tt, tb = max(0, tt), min(fh, tb)
    if tb <= tt:
        return None
    pad = max(2, (tb - tt) // 10)
    c = frame[max(0, tt - pad):min(fh, tb + pad),
              max(0, x1 - pad):min(fw, x2 + pad)]
    return c if c.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="out/_demo_goal_track.json")
    ap.add_argument("--out", default="out/_team_siglip_sheet.jpg")
    ap.add_argument("--max-tracks", type=int, default=16)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--max-crops", type=int, default=6)
    args = ap.parse_args()

    j = json.load(open(args.track, encoding="utf-8"))
    video = j["video"]
    rx, ry, rw, rh = j["region"]
    frames = j["frames"]

    print("loading SigLIP...")
    dev = "cpu"
    model = SiglipModel.from_pretrained("google/siglip-base-patch16-224").to(dev).eval()
    proc = SiglipProcessor.from_pretrained("google/siglip-base-patch16-224")

    # Collect torso crops per track + feed the existing colour classifier.
    crops = {}          # tid -> [crop, ...]
    tc = TeamClassifier()
    cap = cv2.VideoCapture(video)
    fidx = None
    img = None
    for i, fr in enumerate(frames):
        if i % args.every != 0:
            continue
        n = fr["frame"]
        if n != fidx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, raw = cap.read()
            if not ok:
                continue
            img = raw[ry:ry + rh, rx:rx + rw]
            fidx = n
        for p in fr.get("players", []):
            bb = p["bbox"]
            if (bb[2] - bb[0]) < 8 or (bb[3] - bb[1]) < 16:
                continue
            tid = p["id"]
            tc.sample(img, tid, bb, i)
            if len(crops.get(tid, [])) < args.max_crops:
                c = torso_crop(img, bb)
                if c is not None:
                    crops.setdefault(tid, []).append(c)
    cap.release()
    tc.cluster()
    colour_lbl = tc.all_labels

    tids = sorted(crops, key=lambda t: -len(crops[t]))[:args.max_tracks]
    print(f"{len(crops)} tracks with crops; showing top {len(tids)}")

    # Embed: mean of normalised per-crop embeddings per track.
    emb, use_tids = {}, []
    batch, owner = [], []
    for tid in tids:
        for c in crops[tid]:
            batch.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            owner.append(tid)
    with torch.no_grad():
        for s in range(0, len(batch), 32):
            inp = proc(images=batch[s:s + 32], return_tensors="pt").to(dev)
            f = model.get_image_features(**inp)
            if not torch.is_tensor(f):
                f = f.pooler_output
            f = f / f.norm(dim=-1, keepdim=True)
            for k, v in enumerate(f.cpu().numpy()):
                by = owner[s + k]
                emb.setdefault(by, []).append(v)
    feats = {t: np.mean(emb[t], axis=0) for t in tids if t in emb}
    use_tids = [t for t in tids if t in feats]
    X = np.array([feats[t] for t in use_tids])
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X)
    sig_lbl = {t: ("SigA" if km.labels_[i] == 0 else "SigB")
               for i, t in enumerate(use_tids)}
    na = sum(v == "SigA" for v in sig_lbl.values())
    nb = sum(v == "SigB" for v in sig_lbl.values())
    print(f"SigLIP KMeans: {na} SigA, {nb} SigB")

    # Agreement between the two methods (ignore 'Other'/'Unknown' in colour).
    pair = {}
    for t in use_tids:
        key = (sig_lbl[t], colour_lbl.get(t, "Unknown"))
        pair[key] = pair.get(key, 0) + 1
    print("sig-vs-colour pairs:", pair)

    # Contact sheet: one row per track, up to 4 crops.
    cols = 4
    cw, ch = 120, 180
    sheet = np.full((len(use_tids) * ch, cols * cw + 150, 3), 40, np.uint8)
    for r, t in enumerate(use_tids):
        cl = sig_lbl[t]
        col = (0, 160, 0) if cl == "SigA" else (0, 0, 200)
        cv2.rectangle(sheet, (0, r * ch), (6, (r + 1) * ch), col, -1)
        txt = f"t{t} {cl} {colour_lbl.get(t, '?')}"
        cv2.putText(sheet, txt, (10, r * ch + ch // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        for k, c in enumerate(crops[t][:cols]):
            h, w = c.shape[:2]
            sc = min(cw / w, ch / h)
            rs = cv2.resize(c, (max(1, int(w * sc)), max(1, int(h * sc))))
            y0 = r * ch + (ch - rs.shape[0]) // 2
            x0 = 150 + k * cw + (cw - rs.shape[1]) // 2
            sheet[y0:y0 + rs.shape[0], x0:x0 + rs.shape[1]] = rs
    cv2.imwrite(args.out, sheet)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
