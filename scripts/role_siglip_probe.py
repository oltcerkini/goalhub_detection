"""SigLIP-feature linear probe for the role task (player/referee/goalkeeper).

Features: frozen google/siglip-base-patch16-224 image embeddings of the torso
crops (cached to out/_role_siglip_feats.npz); classifier: logistic regression;
validation: leave-one-window-out, track-level mean of per-crop probabilities.
"""
import os
import pickle
import sys

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_role_classifier import (CLIPS, REFS, DROP_O, CLASSES,
                                           track_truth)

CACHE = "out/_role_siglip_feats.npz"


def load_items():
    items = []
    for clip in CLIPS:
        d = pickle.load(open(f"out/_team_cache/{clip}_labels.pkl", "rb"))
        labels = d["j"]["labels"]
        crops = d["crops"]
        gt = {t: 0 for t in labels["A"] + labels["B"]}
        for t in labels["O"]:
            if (clip, t) in DROP_O:
                continue
            gt[t] = 1 if t in REFS.get(clip, set()) else 2
        for t, lab in gt.items():
            for c in crops.get(t, []):
                items.append((c, lab, clip, t))
    return items


def extract(items):
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return z["X"], z["y"], z["clip"], z["tid"]
    from transformers import SiglipModel, SiglipProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SiglipModel.from_pretrained("google/siglip-base-patch16-224").to(dev).eval()
    proc = SiglipProcessor.from_pretrained("google/siglip-base-patch16-224")
    imgs = [cv2.cvtColor(cv2.resize(c, (64, 64), interpolation=cv2.INTER_CUBIC),
                         cv2.COLOR_BGR2RGB) for c, *_ in items]
    feats = []
    with torch.no_grad():
        for s in range(0, len(imgs), 64):
            inp = proc(images=imgs[s:s + 64], return_tensors="pt").to(dev)
            f = model.get_image_features(**inp)
            if not torch.is_tensor(f):
                f = f.pooler_output
            feats.append(f.cpu().numpy())
    X = np.concatenate(feats).astype(np.float32)
    y = np.array([it[1] for it in items])
    clip = np.array([it[2] for it in items])
    tid = np.array([it[3] for it in items])
    np.savez(CACHE, X=X, y=y, clip=clip, tid=tid)
    return X, y, clip, tid


def main():
    items = load_items()
    X, y, clip, tid = extract(items)
    print("features", X.shape)

    truth = track_truth()
    tot = [0, 0]
    per_class = {c: [0, 0] for c in CLASSES}
    for held in CLIPS:
        tr = clip != held
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        clf.fit(X[tr], y[tr])
        te = clip == held
        proba = clf.predict_proba(X[te])
        gt, _ = truth[held]
        # aggregate per track
        for t in np.unique(tid[te]):
            m = tid[te] == t
            if t not in gt:
                continue
            p = proba[m].mean(axis=0)
            pred = int(np.argmax(p))
            ok = pred == gt[t]
            tot[0] += ok
            tot[1] += 1
            per_class[CLASSES[gt[t]]][0] += ok
            per_class[CLASSES[gt[t]]][1] += 1
            if not ok:
                print(f"  miss {held} t{t:>3} true={CLASSES[gt[t]]} "
                      f"pred={CLASSES[pred]} p={np.round(p, 2).tolist()}")
    print("siglip probe:", tot[0], "/", tot[1], "=", round(tot[0] / max(tot[1], 1), 3))
    for c in CLASSES:
        print("   ", c, per_class[c])


if __name__ == "__main__":
    main()
