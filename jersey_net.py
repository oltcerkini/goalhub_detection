"""Multi-clip jersey/team CNN: shared architecture + lazy loader for evidence
votes in TeamClassifier.

Classes (canonical, matching TeamClassifier naming): 0 = dimmer kit (Team A),
1 = brighter kit (Team B), 2 = Other (referee/GK). Weights: jersey_clf_mc.pt
(trained on 12 clip groups, 14k torso crops; scripts/train_jersey_multiclip.py).
"""
import os

import cv2
import numpy as np


class Net:
    """torch.nn.Module built lazily so importing this module needs no torch."""

    @staticmethod
    def build(n_classes=3):
        import torch.nn as nn

        class _Net(nn.Module):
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
                self.head = nn.Linear(128, n_classes)

            def forward(self, x):
                return self.head(self.f(x).flatten(1))
        return _Net()


class JerseyModel:
    def __init__(self, path="jersey_clf_mc.pt", n_classes=3):
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = Net.build(n_classes)
        sd = torch.load(path, map_location="cpu")["state_dict"]
        self.net.load_state_dict(sd)
        self.net.to(self.device).eval()

    def probs(self, torso_bgr):
        """3-class softmax probs for a torso crop (any size), flip-TTA."""
        t = self.torch
        c = cv2.resize(torso_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = t.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with t.no_grad():
            p = t.softmax(self.net(x), dim=1)[0] + \
                t.softmax(self.net(x.flip(-1)), dim=1)[0]
        return (p / 2.0).cpu().numpy()


_MODEL = None
_TRIED = False
_MODELS = (("jersey_bin_mc.pt", 2), ("jersey_clf_mc.pt", 3))


def get_model():
    """Lazy singleton; prefers the binary dim/bright model when present.
    GH_JERSEY_MODEL=<path> overrides (used for leave-one-clip-out validation)."""
    global _MODEL, _TRIED
    if not _TRIED:
        _TRIED = True
        for path, ncls in _MODELS:
            try:
                if os.path.exists(path):
                    _MODEL = JerseyModel(path, n_classes=ncls)
                    break
            except Exception as e:                   # noqa: BLE001
                print(f"  jersey model {path} unavailable: {e}")
        ov = os.environ.get("GH_JERSEY_MODEL")
        if ov and os.path.exists(ov):
            try:
                import torch
                sd = torch.load(ov, map_location="cpu")["state_dict"]
                ncls = int(sd["head.weight"].shape[0])
                _MODEL = JerseyModel(ov, n_classes=ncls)
            except Exception as e:                   # noqa: BLE001
                print(f"  jersey model {ov} unavailable: {e}")
        if _MODEL is None:
            print("  jersey model unavailable")
    return _MODEL
