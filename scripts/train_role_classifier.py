"""Train a small role classifier on torso crops: player / referee / goalkeeper.

Data: the hand-labelled tracks in annotation_teams (A/B = player; O split by the
visual labelling notes into referee / goalkeeper) + the cached crops of
scripts/team_eval.py (out/_team_cache/*.pkl).
Validation: leave-one-window-out (train on 2 Barca windows, test on the 3rd),
track-level prediction = mean of per-crop softmax; compared against the
colour-rule baseline (hue rule) on the same tracks.
Final model (all 3 windows) saved to role_classifier.pt when it beats the rule.

    python scripts/train_role_classifier.py
"""
import glob
import os
import pickle
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from team_classifier import is_other_kit

CLIPS = ["barca_1274", "barca_855", "barca_1080"]
REFS = {"barca_1274": {5, 8, 23}, "barca_855": {1, 9, 35}, "barca_1080": {4, 10}}
DROP_O = {("barca_1080", 18), ("barca_1080", 26), ("barca_1274", 46)}
CLASSES = ["player", "referee", "goalkeeper"]
CW, CH = 48, 64          # model input (w, h)
SEED = 0


def load_data():
    items = []
    for clip in CLIPS:
        p = f"out/_team_cache/{clip}_labels.pkl"
        d = pickle.load(open(p, "rb"))
        labels = d["j"]["labels"]
        crops = d["crops"]
        gt = {}
        for t in labels["A"] + labels["B"]:
            gt[t] = 0
        for t in labels["O"]:
            if (clip, t) in DROP_O:
                continue
            gt[t] = 1 if t in REFS.get(clip, set()) else 2
        for t, lab in gt.items():
            for c in crops.get(t, []):
                items.append((c, lab, clip, t))
    return items


def prep(crop):
    x = cv2.resize(crop, (CW, CH), interpolation=cv2.INTER_CUBIC)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return x


class Net(nn.Module):
    def __init__(self, nc=3):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(64, nc)

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


def augment(crops):
    out = []
    rng = np.random.default_rng()
    for c in crops:
        h, w = c.shape[:2]
        x = c
        if rng.random() < 0.5:
            x = x[:, ::-1]
        # random sub-crop (85-100%) then resize
        fr = rng.uniform(0.85, 1.0)
        hw, ww = max(4, int(w * fr)), max(4, int(h * fr))
        x0 = rng.integers(0, max(1, w - ww + 1))
        y0 = rng.integers(0, max(1, h - hw + 1))
        x = x[y0:y0 + hw, x0:x0 + ww]
        x = prep(x)
        # brightness / contrast / slight saturation jitter
        x = x * rng.uniform(0.8, 1.25) + rng.uniform(-0.08, 0.08)
        if rng.random() < 0.5:
            g = x.mean(axis=2, keepdims=True)
            x = g + (x - g) * rng.uniform(0.7, 1.3)
        out.append(np.clip(x, 0, 1))
    return np.stack(out).transpose(0, 3, 1, 2)


def train_model(items, train_clips, epochs=30, bs=64, seed=SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = [it for it in items if it[2] in train_clips]
    y = np.array([it[1] for it in tr])
    cnt = np.bincount(y, minlength=3).astype(float)
    wgt = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32,
                       device=dev)
    model = Net().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss(weight=wgt)
    n = len(tr)
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, bs):
            bidx = idx[s:s + bs]
            xb = augment([tr[i][0] for i in bidx])
            yb = torch.tensor([tr[i][1] for i in bidx], dtype=torch.long)
            xb = torch.from_numpy(xb).to(dev)
            yb = yb.to(dev)
            loss = lossf(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(bidx)
        if ep % 10 == 9:
            print(f"    epoch {ep + 1}: loss {tot / n:.3f}")
    return model


@torch.no_grad()
def predict_probs(model, crops):
    model.eval()
    dev = next(model.parameters()).device
    if not crops:
        return None
    x = np.stack([prep(c) for c in crops]).transpose(0, 3, 1, 2)
    p = torch.softmax(model(torch.from_numpy(x).float().to(dev)), 1).cpu().numpy()
    return p.mean(axis=0)       # track-level: mean of per-crop softmax


def track_truth():
    """clip -> {tid: class_idx} restricted to labelled tracks."""
    out = {}
    for clip in CLIPS:
        d = pickle.load(open(f"out/_team_cache/{clip}_labels.pkl", "rb"))
        labels = d["j"]["labels"]
        gt = {t: 0 for t in labels["A"] + labels["B"]}
        for t in labels["O"]:
            if (clip, t) in DROP_O:
                continue
            gt[t] = 1 if t in REFS.get(clip, set()) else 2
        out[clip] = (gt, d["crops"])
    return out


def rule_baseline(crops):
    """Current colour rule: hue-Other -> (yellowish = referee else keeper)."""
    meds = []
    for c in crops:
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        keep = (v > 45) & (~((h >= 30) & (h <= 95) & (s > 45) & (v < 200)))
        if keep.sum() >= 5:
            meds.append(np.median(hsv[keep], axis=0))
    if not meds:
        return 0
    m = np.median(np.array(meds), axis=0).round().astype(int)
    if not is_other_kit(m):
        return 0
    h, s, v = m
    return 1 if (20 <= h <= 35 and s >= 100 and v >= 85) else 2


def main():
    items = load_data()
    print("crops:", len(items), "classes:",
          np.bincount([it[1] for it in items], minlength=3).tolist())
    truth = track_truth()

    # leave-one-window-out
    tot = {"model": [0, 0], "rule": [0, 0]}
    per_class = {c: [0, 0] for c in CLASSES}
    for held in CLIPS:
        train_clips = [c for c in CLIPS if c != held]
        print(f"\n== held-out {held} (train {train_clips})")
        model = train_model(items, train_clips)
        gt, crops = truth[held]
        for tid in sorted(gt):
            cs = crops.get(tid, [])
            if not cs:
                continue
            probs = predict_probs(model, cs)
            pred_m = int(np.argmax(probs)) if probs is not None else -1
            pred_r = rule_baseline(cs)
            ok_m = pred_m == gt[tid]
            ok_r = pred_r == gt[tid]
            tot["model"][0] += ok_m
            tot["model"][1] += 1
            tot["rule"][0] += ok_r
            tot["rule"][1] += 1
            per_class[CLASSES[gt[tid]]][0] += ok_m
            per_class[CLASSES[gt[tid]]][1] += 1
            if not ok_m or not ok_r:
                print(f"  t{tid:>3} true={CLASSES[gt[tid]]:<10s} "
                      f"model={CLASSES[pred_m] if pred_m >= 0 else '?':<10s} "
                      f"rule={CLASSES[pred_r]:<10s} p={np.round(probs, 2).tolist() if probs is not None else None}")
    print("\n== leave-one-window-out (track-level)")
    for k, (c, n) in tot.items():
        print(f"  {k:6s} {c}/{n} = {c / max(n, 1):.3f}")
    for c in CLASSES:
        cc, nn = per_class[c]
        print(f"    {c:10s} {cc}/{nn}")

    # final model on all data
    mo = os.path.join("out", "_role_model_test.pt")
    model = train_model(items, CLIPS)
    torch.save({"state": model.state_dict(), "width": CW, "height": CH,
                "classes": CLASSES}, mo)
    print("saved", mo)


if __name__ == "__main__":
    main()
