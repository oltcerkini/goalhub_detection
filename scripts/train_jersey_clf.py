"""Train a jersey-crop team classifier (A / B / Other) on the Barca hand-labelled
torso crops (out/_team_cache/*.pkl, 75 GT tracks, 3 windows) with leave-one-window
out validation vs the rule-based classifier (which scored 0.893 on candidates).

Model: small CNN on 64x64 torso crops; track label = majority over its crops.
"""
import glob
import pickle
import random
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(a, b, s=1):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, stride=s, padding=1, bias=False),
                nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.f = nn.Sequential(
            blk(3, 32), blk(32, 32), nn.MaxPool2d(2),    # 32
            blk(32, 64), blk(64, 64), nn.MaxPool2d(2),   # 16
            blk(64, 128), blk(128, 128), nn.MaxPool2d(2),  # 8
            blk(128, 128), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(128, 3)

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


def prep(crop):
    im = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return im.transpose(2, 0, 1)


def aug(im):
    if random.random() < 0.5:
        im = im[:, ::-1]
    x = torch.from_numpy(np.ascontiguousarray(im))
    if random.random() < 0.7:
        x = x * random.uniform(0.8, 1.2) + random.uniform(-0.12, 0.12)
    if random.random() < 0.3:
        x = x + torch.randn_like(x) * 0.03
    return x


def main():
    windows = []
    for f in glob.glob("out/_team_cache/*.pkl"):
        d = pickle.load(open(f, "rb"))
        windows.append((f, d["j"]["labels"], d["crops"]))
    print("windows", len(windows))

    # sample build per window: (track_id, class 0/1/2, crops)
    per_win = []
    for f, labels, crops in windows:
        gt = {}
        for k, ci in (("A", 0), ("B", 1), ("O", 2)):
            for t in labels.get(k, []):
                gt[int(t)] = ci
        tr = []
        for t, ci in gt.items():
            cs = crops.get(t) or crops.get(str(t)) or []
            for c in cs:
                if c is not None and c.size:
                    tr.append((t, ci, prep(c)))
        per_win.append((f, gt, tr))
        print(f, len(gt), "gt tracks", len(tr), "crops")

    def train_on(trains, epochs=30, bs=16, lr=1e-3):
        net = Net().cuda()
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        data = [(ci, im) for (_, ci, im) in trains]
        for ep in range(epochs):
            net.train()
            random.shuffle(data)
            for i in range(0, len(data), bs):
                batch = data[i:i + bs]
                x = torch.stack([aug(im) for _, im in batch]).cuda()
                y = torch.tensor([ci for ci, _ in batch]).cuda()
                opt.zero_grad()
                loss = nn.functional.cross_entropy(net(x), y)
                loss.backward()
                opt.step()
        return net

    def eval_on(net, gt, crops):
        net.eval()
        pred = {}
        with torch.no_grad():
            for t, ci in gt.items():
                cs = crops.get(t) or crops.get(str(t)) or []
                votes = Counter()
                for c in cs:
                    if c is None or not c.size:
                        continue
                    x = torch.from_numpy(prep(c))[None].cuda()
                    votes[int(net(x).argmax(1))] += 1
                if votes:
                    pred[t] = votes.most_common(1)[0][0]
        # best permutation of A<->B
        best = None
        for swap in (False, True):
            m = {0: 1 if swap else 0, 1: 0 if swap else 1, 2: 2}
            ok = sum(1 for t in gt if pred.get(t) is not None
                     and m[pred[t]] == gt[t])
            if best is None or ok > best[0]:
                best = (ok, swap, m)
        ok, swap, m = best
        team_ok = sum(1 for t in gt if gt[t] in (0, 1) and pred.get(t) is not None
                      and m[pred[t]] == gt[t])
        team_n = sum(1 for t in gt if gt[t] in (0, 1))
        oth_ok = sum(1 for t in gt if gt[t] == 2 and pred.get(t) == 2)
        oth_n = sum(1 for t in gt if gt[t] == 2)
        return ok, len(gt), team_ok, team_n, oth_ok, oth_n

    tot = [0] * 6
    for i in range(len(per_win)):
        tr = []
        for j in range(len(per_win)):
            if j != i:
                tr += per_win[j][2]
        net = train_on(tr, epochs=30)
        f, gt, _ = per_win[i]
        r = eval_on(net, gt, windows[i][2])
        tot = [a + b for a, b in zip(tot, r)]
        print(f"held-out {f.split(chr(92))[-1]}: acc {r[0]}/{r[1]} "
              f"team {r[2]}/{r[3]} other {r[4]}/{r[5]}")
    acc = tot[0] / max(tot[1], 1)
    print(f"LEAVE-ONE-WINDOW-OUT total {tot[0]}/{tot[1]} = {acc:.3f} "
          f"(team {tot[2]}/{tot[3]}, other {tot[4]}/{tot[5]})")
    # final model on all windows
    all_tr = [x for w in per_win for x in w[2]]
    net = train_on(all_tr, epochs=40)
    torch.save({"state_dict": net.state_dict()}, "jersey_clf.pt")
    print("saved jersey_clf.pt (trained on", len(all_tr), "crops)")


if __name__ == "__main__":
    main()
