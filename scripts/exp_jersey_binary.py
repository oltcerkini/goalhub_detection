"""Experiment: binary (dim kit vs bright kit) jersey CNN — drop the Other class.

The 3-class LOO confusion shows the Other class is the main error source
(Other recall ~0.1-0.2; many team tracks predicted Other). This trains the
same CNN as a 2-class dim/bright head on the team tracks only (cls 0/1) and
reports leave-one-clip-out team-track accuracy, comparable to the 3-class
model's team-only accuracy (28k dataset: 259/372 = 0.696).
"""
import os
import pickle
import random
import sys
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_jersey_multiclip import prep, aug, group_of  # noqa: E402

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)


class Net2(nn.Module):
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
        self.head = nn.Linear(128, 2)

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


def train_bin(samples, epochs=25, bs=32, lr=1e-3):
    net = Net2().cuda()
    if os.path.exists("jersey_clf.pt"):
        sd = torch.load("jersey_clf.pt", map_location="cpu")["state_dict"]
        sd = {k: v for k, v in sd.items() if not k.startswith("head")}
        missing = net.load_state_dict(sd, strict=False)
        _ = missing
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    data = [(cls, prep(crop)) for cls, crop in samples]
    for ep in range(epochs):
        net.train()
        random.shuffle(data)
        for i in range(0, len(data), bs):
            batch = data[i:i + bs]
            x = torch.stack([aug(im) for _, im in batch]).cuda()
            y = torch.tensor([c for c, _ in batch]).cuda()
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(x), y, label_smoothing=0.05)
            loss.backward()
            opt.step()
        sched.step()
    return net


@torch.no_grad()
def eval_bin(net, recs):
    net.eval()
    ok = tot = 0
    for r in recs:
        if r["cls"] not in (0, 1):
            continue
        votes = Counter()
        for c in r["crops"]:
            rgb = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
            x = x[None].cuda()
            p = torch.softmax(net(x), 1)[0] + torch.softmax(net(x.flip(-1)), 1)[0]
            votes[int(p.argmax())] += 1
        if votes:
            tot += 1
            ok += int(votes.most_common(1)[0][0] == r["cls"])
    return ok, tot


def main():
    recs = pickle.load(open("out/_jersey_multiclip.pkl", "rb"))
    groups = sorted({group_of(r["clip"]) for r in recs})
    tot_ok = tot_n = 0
    for g in groups:
        tr = [r for r in recs if group_of(r["clip"]) != g and r["cls"] in (0, 1)]
        te = [r for r in recs if group_of(r["clip"]) == g]
        samples = [(r["cls"], c) for r in tr for c in r["crops"]]
        net = train_bin(samples, epochs=25)
        ok, n = eval_bin(net, te)
        tot_ok += ok
        tot_n += n
        print(f"LOO {g:16s}: teams {ok}/{n} = {ok / max(n, 1):.3f}", flush=True)
    print(f"LOO TOTAL teams {tot_ok}/{tot_n} = {tot_ok / max(tot_n, 1):.3f}")
    # final model
    samples = [(r["cls"], c) for r in recs if r["cls"] in (0, 1) for c in r["crops"]]
    net = train_bin(samples, epochs=35)
    torch.save({"state_dict": net.state_dict()}, "jersey_bin_mc.pt")
    print("saved jersey_bin_mc.pt", len(samples), "crops")


if __name__ == "__main__":
    main()
