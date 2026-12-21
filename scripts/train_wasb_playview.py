"""Standalone fine-tune of WASB-SBDT (HRNet heatmap, MIT) on our play-view data.

Uses the repo's HRNet class, gen_heatmap target formula and quality-focal loss;
data = datasets/wasb_playview (real Barca goal + PASC pass sequences with GT and
synthetic pasted-ball sequences). Cross-clip validation: train on Barca goal +
synthetic, evaluate on PASC pass GT frames; then train on everything.

  python scripts/train_wasb_playview.py --epochs 20 --out wasb_playview.pt
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, ".")
sys.path.insert(0, "vendor/WASB-SBDT/src")
from models.hrnet import HRNet  # noqa: E402
from utils.heatmap import gen_heatmap  # noqa: E402

ROOT = Path("datasets/wasb_playview")
INW, INH = 512, 288
SCALE = INW / 1280.0          # view (1280x720) -> model input
SIGMA = 2.5
MINV = 0.6
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_cfg():
    return OmegaConf.create(yaml.safe_load(
        open("vendor/WASB-SBDT/src/configs/model/wasb.yaml", encoding="utf-8")))


class SeqSamples(Dataset):
    def __init__(self, samples, augment=False):
        self.samples = samples      # [(seq, [i,i+1,i+2], [gt or None]*3)]
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, k):
        seq, idxs, gts = self.samples[k]
        imgs = []
        hms = []
        for idx, gt in zip(idxs, gts):
            p = ROOT / "frames" / seq / f"{idx:05d}.jpg"
            im = cv2.imread(str(p))
            im = cv2.resize(im, (INW, INH), interpolation=cv2.INTER_AREA)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            im = (im - MEAN) / STD
            imgs.append(im.transpose(2, 0, 1))
            if gt is not None:
                hm = gen_heatmap((INW, INH), (gt[0] * SCALE, gt[1] * SCALE),
                                 SIGMA, min_value=MINV)
            else:
                hm = np.zeros((INH, INW), np.float32)
            hms.append(hm)
        x = np.concatenate(imgs, axis=0)             # (9,288,512)
        y = np.stack(hms, axis=0)                    # (3,288,512)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x.reshape(3, 3, INH, INW)[:, :, :, ::-1].reshape(9, INH, INW)
                y = y[:, :, ::-1]
            if np.random.rand() < 0.5:
                a = np.random.uniform(0.85, 1.15)
                b = np.random.uniform(-0.15, 0.15)
                x = x * a + b
            # slight gaussian noise
            if np.random.rand() < 0.3:
                x = x + np.random.randn(*x.shape).astype(np.float32) * 0.02
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y)))


def build_samples(gt_all, seqs, stride=1):
    out = []
    for seq in seqs:
        n = gt_all[seq]["n"]
        g = gt_all[seq]["gt"]
        # synthetic trajectories: every 2nd stack start is enough (dense data)
        st = max(stride, 2) if seq.startswith("syn_") and stride == 1 else stride
        for i in range(0, n - 2, st):
            idxs = [i, i + 1, i + 2]
            gts = [g.get(str(j)) for j in idxs]
            out.append((seq, idxs, gts))
    return out


def qfl(p_logits, target, beta=2.0):
    p = torch.sigmoid(p_logits).clamp(1e-4, 1 - 1e-4)
    loss = (torch.abs(p - target) ** beta
            * ((1 - target) * torch.log(1 - p) + target * torch.log(p)))
    return -loss.mean()


@torch.no_grad()
def evaluate(model, val_ds, val_samples, name=""):
    model.eval()
    dl = DataLoader(val_ds, batch_size=16, shuffle=False)
    dists, probs, fp, n_neg = [], [], 0, 0
    k = 0
    for xb, yb in dl:
        out = model(xb.cuda())[0]
        hm = torch.sigmoid(out[:, 1]).cpu().numpy()
        for j in range(len(hm)):
            seq, idxs, gts = val_samples[k]
            k += 1
            h = hm[j]
            v, u = np.unravel_index(np.argmax(h), h.shape)
            px, py = u / SCALE, v / SCALE
            prob = float(h[v, u])
            if gts[1] is not None:
                d = float(np.hypot(px - gts[1][0], py - gts[1][1]))
                dists.append(d)
                probs.append(prob)
            else:
                n_neg += 1
                if prob > 0.5:
                    fp += 1
    ds = np.array(dists) if dists else np.array([999.0])
    print(f"[{name}] n={len(dists)} median {np.median(ds):.1f}px "
          f"<=10px {np.mean(ds<=10):.2f} <=20px {np.mean(ds<=20):.3f} "
          f"mean peak {np.mean(probs) if probs else 0:.2f} | "
          f"no-ball frames peak>0.5: {fp}/{n_neg}", flush=True)
    return float(np.mean(ds <= 20)) if dists else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="wasb_playview.pt")
    ap.add_argument("--val", default="pasc_pass",
                    help="sequence name used for cross-clip validation")
    ap.add_argument("--train-seqs", default=None,
                    help="comma-separated seq names (default: all except val)")
    a = ap.parse_args()
    gt_all = json.load(open(ROOT / "gt.json", encoding="utf-8"))
    val_seq = a.val
    if a.train_seqs:
        train_seqs = a.train_seqs.split(",")
    else:
        train_seqs = [s for s in gt_all if s != val_seq and gt_all[s]["gt"]]
    print("train seqs:", train_seqs, flush=True)
    tr_samples = build_samples(gt_all, train_seqs, stride=1)
    va_samples = build_samples(gt_all, [val_seq], stride=3)
    tr_ds = SeqSamples(tr_samples, augment=True)
    va_ds = SeqSamples(va_samples, augment=False)
    print(f"samples train {len(tr_samples)} val {len(va_samples)}", flush=True)

    cfg = load_cfg()
    model = HRNet(cfg)
    ck = torch.load("vendor/wasb/wasb_soccer.pt", map_location="cpu",
                    weights_only=False)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
    model.load_state_dict(sd, strict=False)
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs,
                                                       eta_min=a.lr * 0.05)
    dl = DataLoader(tr_ds, batch_size=a.batch, shuffle=True, num_workers=3,
                    drop_last=True)
    scaler = torch.amp.GradScaler("cuda")
    best = -1.0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        nb = 0
        for xb, yb in dl:
            xb, yb = xb.cuda(), yb.cuda()
            opt.zero_grad()
            with torch.autocast("cuda"):
                out = model(xb)[0]                  # (B,3,288,512)
                loss = qfl(out, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        print(f"epoch {ep+1}/{a.epochs} loss {tot/max(nb,1):.4f} "
              f"{time.time()-t0:.0f}s", flush=True)
        if (ep + 1) % 4 == 0 or ep == a.epochs - 1:
            hit = evaluate(model, va_ds, va_samples, name=f"val {val_seq}")
            if hit >= best:
                best = hit
                torch.save({"model_state_dict": model.state_dict(),
                            "epoch": ep + 1}, a.out)
    print("best val hit<=20px:", best, "saved", a.out)


if __name__ == "__main__":
    main()
