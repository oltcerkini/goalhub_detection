"""Experiment: contrastive jersey embedding (per-clip team identity) vs the
3-class dim/bright CNN.

Train: supervised contrastive loss over (clip, team) identities on torso crops;
flip/noise/brightness augmentation (no hue recolour — colour similarity IS the
signal here). Eval (leave-one-clip-out): embed the held-out clip's crops,
per-track median embedding, KMeans(2) on the tracks -> team accuracy vs labels.

    python scripts/exp_jersey_embed.py [--epochs 30] [--save]
"""
import argparse
import pickle
import random
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)


class EmbedNet(nn.Module):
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

    def forward(self, x):
        e = self.f(x).flatten(1)
        return F.normalize(e, dim=1)


def to_tensor(crop_u8, train=False):
    c = crop_u8
    if train and random.random() < 0.5:
        c = c[:, ::-1]
    rgb = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
    if train and random.random() < 0.6:
        x = x * random.uniform(0.85, 1.15) + random.uniform(-0.08, 0.08)
    if train and random.random() < 0.2:
        x = x + torch.randn_like(x) * 0.02
    return x.clamp(0, 1)


def supcon_loss(z, labels, temp=0.12):
    sim = z @ z.T / temp
    n = z.size(0)
    eye = torch.eye(n, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    logden = torch.logsumexp(sim, dim=1)
    pos_exp = torch.exp(sim) * pos
    pos_cnt = pos.sum(1)
    valid = pos_cnt > 0
    if not valid.any():
        return z.sum() * 0
    log_pos = torch.log(pos_exp.sum(1)[valid]) - logden[valid]
    return -(log_pos / pos_cnt[valid]).mean()


def train_embed(recs, epochs=30, bs=128, lr=1e-3):
    # class id = (clip, cls) ; crop lists per class
    by_class = defaultdict(list)
    for r in recs:
        cid = f"{r['clip']}|{r['cls']}"
        for c in r["crops"]:
            by_class[cid].append(c)
    classes = [c for c, v in by_class.items() if len(v) >= 2]
    net = EmbedNet().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_class_batch = 16
    per_class = max(2, bs // n_class_batch)
    for ep in range(epochs):
        net.train()
        for _ in range(max(1, len(classes) * 2)):
            pick = random.choices(classes, k=n_class_batch)
            xs, ys = [], []
            for k, cid in enumerate(pick):
                items = by_class[cid]
                if len(items) < per_class:
                    sel = [random.choice(items) for _ in range(per_class)]
                else:
                    sel = random.sample(items, per_class)
                for c in sel:
                    xs.append(to_tensor(c, train=True))
                    ys.append(k)
            x = torch.stack(xs).cuda()
            y = torch.tensor(ys).cuda()
            opt.zero_grad()
            loss = supcon_loss(net(x), y)
            loss.backward()
            opt.step()
        sched.step()
    return net


@torch.no_grad()
def embed_tracks(net, recs):
    net.eval()
    embs = {}
    for r in recs:
        xs = torch.stack([to_tensor(c) for c in r["crops"]]).cuda()
        z = net(xs)
        e = z.mean(0)
        e = F.normalize(e[None], dim=1)[0].cpu().numpy()
        embs[(r["clip"], r["tid"])] = e
    return embs


def kmeans2_accuracy(embs, recs):
    from sklearn.cluster import KMeans
    # team tracks only (cls 0/1)
    tids = [(r["clip"], r["tid"]) for r in recs if r["cls"] in (0, 1)]
    gt = {k: r["cls"] for k, r in zip(tids, [r for r in recs if r["cls"] in (0, 1)])}
    X = np.array([embs[k] for k in tids])
    km = KMeans(2, random_state=0, n_init=10).fit(X)
    lab = km.labels_
    best = 0
    for sw in (False, True):
        m = {0: 1 if sw else 0, 1: 0 if sw else 1}
        ok = sum(m[lab[i]] == gt[tids[i]] for i in range(len(tids)))
        best = max(best, ok)
    return best, len(tids)


def group_of(clip):
    if clip.startswith("barca"):
        return "barca"
    if clip in ("clip_RbvCNTYg", "clip_u12_b"):
        return "u12"
    return clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    recs = pickle.load(open("out/_jersey_multiclip.pkl", "rb"))
    groups = sorted({group_of(r["clip"]) for r in recs})
    tot_ok = tot_n = 0
    for g in groups:
        tr = [r for r in recs if group_of(r["clip"]) != g]
        te = [r for r in recs if group_of(r["clip"]) == g]
        net = train_embed(tr, epochs=a.epochs)
        embs = embed_tracks(net, te)
        ok, n = kmeans2_accuracy(embs, te)
        tot_ok += ok
        tot_n += n
        print(f"LOO {g:16s}: teams {ok}/{n} = {ok / max(n, 1):.3f}", flush=True)
    print(f"LOO TOTAL {tot_ok}/{tot_n} = {tot_ok / max(tot_n, 1):.3f}")
    if a.save:
        net = train_embed(recs, epochs=a.epochs)
        torch.save({"state_dict": net.state_dict()}, "jersey_embed_mc.pt")
        print("saved jersey_embed_mc.pt")


if __name__ == "__main__":
    main()
