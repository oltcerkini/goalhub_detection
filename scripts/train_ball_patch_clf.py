"""Train the ball candidate patch classifier (WASB FP-filter pattern).

Patches mined by scripts/mine_ball_patches.py (64x64 BGR, pos = candidate within
12 px of the known ball, neg = >= 30 px). Cross-clip validation: train on one
clip's patches, evaluate on the other clip (no scene leakage).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PATCH_DIR = Path("out/_ball_patches")


def load_all():
    X, y, tags = [], [], []
    for lab, yi in (("pos", 1), ("neg", 0)):
        for p in sorted((PATCH_DIR / lab).glob("*.npy")):
            im = np.load(p).astype(np.float32) / 255.0
            X.append(im.transpose(2, 0, 1))
            y.append(yi)
            tags.append(p.name.split("_")[0])
    return np.stack(X), np.array(y), np.array(tags)


class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(cin, cout, s=1):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=s, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.f = nn.Sequential(
            blk(3, 32), blk(32, 32), nn.MaxPool2d(2),      # 32x32
            blk(32, 64), blk(64, 64), nn.MaxPool2d(2),     # 16x16
            blk(64, 128), blk(128, 128), nn.MaxPool2d(2),  # 8x8
            blk(128, 128), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        return self.head(self.f(x).flatten(1)).squeeze(1)


def train_eval(Xtr, ytr, Xte, yte, epochs=25, bs=32, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    net = SmallNet().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        [max(1.0, (ytr == 0).sum() / max(1, (ytr == 1).sum()))]).cuda())
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32)))
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.cuda(), yb.cuda()
            opt.zero_grad()
            loss = lossf(net(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss) * len(xb)
        if (ep + 1) % 5 == 0:
            print(f"  ep {ep+1} loss {tot/len(ds):.3f}", flush=True)
    net.eval()
    with torch.no_grad():
        sc = torch.sigmoid(net(torch.from_numpy(Xte).cuda())).cpu().numpy()
    auc = float(np.mean(sc[yte == 1][:, None] > sc[yte == 0][None, :]))
    acc = float(((sc >= 0.5) == (yte == 1)).mean())
    return net, sc, auc, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ball_patch_clf.pt")
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    X, y, tags = load_all()
    print("patches", X.shape, "pos", int(y.sum()), "neg", int((1 - y).sum()),
          "tags", {t: int((tags == t).sum()) for t in set(tags)})
    for tr_tag, te_tag in (("BarcaG", "PASC"), ("PASC", "BarcaG")):
        mtr = tags == tr_tag
        mte = tags == te_tag
        if mtr.sum() < 10 or mte.sum() < 10:
            print("skip", tr_tag, te_tag, int(mtr.sum()), int(mte.sum()))
            continue
        print(f"train {tr_tag} ({int(mtr.sum())}) -> test {te_tag} ({int(mte.sum())})")
        net, sc, auc, acc = train_eval(X[mtr], y[mtr], X[mte], y[mte],
                                       epochs=a.epochs)
        print(f"  cross-clip AUC {auc:.3f} acc {acc:.3f} "
              f"(pos {int((y[mte]==1).sum())} neg {int((y[mte]==0).sum())})")
    # final model on everything
    net, sc, auc, acc = train_eval(X, y, X, y, epochs=a.epochs)
    torch.save({"state_dict": net.state_dict()}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
