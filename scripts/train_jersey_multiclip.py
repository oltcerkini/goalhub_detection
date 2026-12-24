"""Fine-tune the jersey torso-crop team CNN on the multi-clip dataset.

Classes (canonical, matching the pipeline naming): 0 = dimmer kit (Team A),
1 = brighter kit (Team B), 2 = Other (referee/GK). Leave-one-clip-out
validation (Barca windows / U12 two windows grouped by source video); initial
weights from the Barca-only jersey_clf.pt with the 0/1 head rows swapped.

Augmentation: flip, brightness/contrast, noise, and synthetic kit recolour
(random hue rotation of kit pixels, same V -> keeps the dim/bright ordering).
"""
import os
import pickle
import random
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

OUT = "jersey_clf_mc.pt"


class Net(nn.Module):
    def __init__(self):
        super().__init__()

        def blk(a, b, s=1):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, stride=s, padding=1, bias=False),
                nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.f = nn.Sequential(
            blk(3, 32), blk(32, 32), nn.MaxPool2d(2),
            blk(32, 64), blk(64, 64), nn.MaxPool2d(2),
            blk(64, 128), blk(128, 128), nn.MaxPool2d(2),
            blk(128, 128), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(128, 3)

    def forward(self, x):
        return self.head(self.f(x).flatten(1))

    def embed(self, x):
        return self.f(x).flatten(1)


def prep(crop):
    """64x64 BGR uint8 (crops are already 64x64 from the builder)."""
    if crop.shape[0] != 64 or crop.shape[1] != 64:
        return cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    return crop


def recolour_kit(im_u8):
    """Hue-rotate (and mildly re-saturate) the kit pixels of a 64x64 crop."""
    hsv = cv2.cvtColor(im_u8, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    kit = ~((h >= 30) & (h <= 95) & (s > 45)) & (v > 45)
    if int(kit.sum()) < 20:
        return im_u8
    dh = np.random.randint(0, 180)
    sm = np.random.uniform(0.75, 1.25)
    out = hsv.copy()
    out[:, :, 0] = np.where(kit, (h.astype(int) + dh) % 180, h).astype(np.uint8)
    out[:, :, 1] = np.where(kit, np.clip(s * sm, 0, 255), s).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_HSV2BGR)


def aug(im_u8, recolour=True):
    if recolour and random.random() < 0.7:
        im_u8 = recolour_kit(im_u8)
    if random.random() < 0.5:
        im_u8 = im_u8[:, ::-1]
    rgb = cv2.cvtColor(np.ascontiguousarray(im_u8), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
    if random.random() < 0.7:
        x = x * random.uniform(0.8, 1.2) + random.uniform(-0.12, 0.12)
    if random.random() < 0.3:
        x = x + torch.randn_like(x) * 0.03
    return x.clamp(0, 1)


def train_on(samples, epochs=30, bs=32, lr=1e-3, init=None, recolour=True):
    net = Net().cuda()
    if init is not None:
        net.load_state_dict(init)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    data = [(cls, prep(crop)) for cls, crop in samples]
    for ep in range(epochs):
        net.train()
        random.shuffle(data)
        for i in range(0, len(data), bs):
            batch = data[i:i + bs]
            x = torch.stack([aug(im, recolour) for _, im in batch]).cuda()
            y = torch.tensor([c for c, _ in batch]).cuda()
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(x), y, label_smoothing=0.05)
            loss.backward()
            opt.step()
        sched.step()
    return net


@torch.no_grad()
def eval_tracks(net, recs):
    net.eval()
    ok = tot = 0
    per = Counter()
    for r in recs:
        votes = Counter()
        for c in r["crops"]:
            rgb = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
            x = x[None].cuda()
            p = torch.softmax(net(x), 1)[0] + torch.softmax(net(x.flip(-1)), 1)[0]
            votes[int(p.argmax())] += 1
        if not votes:
            continue
        pred = votes.most_common(1)[0][0]
        tot += 1
        ok += int(pred == r["cls"])
        per[(r["cls"], pred)] += 1
    return ok, tot, per


def group_of(clip):
    if clip.startswith("barca"):
        return "barca"
    if clip in ("clip_RbvCNTYg", "clip_u12_b"):
        return "u12"
    return clip


def load_init():
    """Barca-only CNN: its classes were 0=white/bright A, 1=navy/dim B -> swap."""
    if not os.path.exists("jersey_clf.pt"):
        return None
    sd = torch.load("jersey_clf.pt", map_location="cpu")["state_dict"]
    for k in ("head.weight", "head.bias"):
        if k in sd:
            sd[k] = sd[k][[1, 0, 2]]
    return sd


def main():
    recs = pickle.load(open("out/_jersey_multiclip.pkl", "rb"))
    groups = sorted({group_of(r["clip"]) for r in recs})
    print("groups:", groups)
    init = load_init()

    # ---- leave-one-clip-out ----
    tot_ok = tot_n = 0
    for g in groups:
        tr = [r for r in recs if group_of(r["clip"]) != g]
        te = [r for r in recs if group_of(r["clip"]) == g]
        samples = [(r["cls"], c) for r in tr for c in r["crops"]]
        net = train_on(samples, epochs=25, init=init)
        ok, n, per = eval_tracks(net, te)
        tot_ok += ok
        tot_n += n
        print(f"LOO {g:16s}: {ok}/{n} = {ok / max(n, 1):.3f}  "
              f"conf {dict(sorted(per.items()))}")
    print(f"LOO TOTAL {tot_ok}/{tot_n} = {tot_ok / max(tot_n, 1):.3f}")

    # ---- final model on all clips ----
    samples = [(r["cls"], c) for r in recs for c in r["crops"]]
    net = train_on(samples, epochs=40, init=init)
    ok, n, per = eval_tracks(net, recs)
    print(f"TRAIN (all) {ok}/{n} = {ok / max(n, 1):.3f}")
    torch.save({"state_dict": net.state_dict()}, OUT)
    print("saved", OUT, "crops", len(samples))


if __name__ == "__main__":
    main()
