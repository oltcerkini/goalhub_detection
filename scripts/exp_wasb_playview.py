"""Evaluate WASB-SBDT (soccer pretrained, MIT) on our play-view crops.

Model: HRNet (3 frames 288x512 RGB -> 3 heatmaps), weights from MODEL_ZOO
(vendor/wasb/wasb_soccer.pt), repo cloned at vendor/WASB-SBDT (MIT).
For each target frame with a known ball position, render the 42-deg play view
aimed at the ball for frames t-1, t, t+1 (same pose), run the model, take the
middle heatmap peak, map back to view px, and measure the distance to the GT.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
sys.path.insert(0, "vendor/WASB-SBDT/src")
from equirect import normalize_frame  # noqa: E402
from spherical_projection import (equirect_to_perspective,  # noqa: E402
                                  perspective_px_to_equirect)
from ft_vr180_player_extract3 import equipx_to_view  # noqa: E402
import dual_fisheye as _df  # noqa: E402
from models.hrnet import HRNet  # noqa: E402

ZFOV, ZW, ZH = 42.0, 1280, 720
INW, INH = 512, 288
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PASC_VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
              "2nd Half - VR180 [M_9XLrqoXdM].mkv")
MAX_OFF = 0.2   # azimuth offset used by the repo's coordinate convention?


def load_model():
    cfg = OmegaConf.create(yaml.safe_load(
        open("vendor/WASB-SBDT/src/configs/model/wasb.yaml", encoding="utf-8")))
    model = HRNet(cfg)
    ck = torch.load("vendor/wasb/wasb_soccer.pt", map_location="cpu",
                    weights_only=False)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval().cuda()
    return model


def prep(frames):
    """frames: list of 3 BGR views -> tensor (1,9,INH,INW)"""
    out = []
    for f in frames:
        im = cv2.resize(f, (INW, INH), interpolation=cv2.INTER_AREA)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        im = (im - MEAN) / STD
        out.append(im.transpose(2, 0, 1))
    x = np.concatenate(out, axis=0)[None].astype(np.float32)
    return torch.from_numpy(x)


def eval_clip(name, video, frames_dict, gt_map, span, vspan, region, shift,
              max_frames=80):
    model = load_model()
    cap = cv2.VideoCapture(video)
    f0, f1 = min(frames_dict), max(frames_dict)
    tids = sorted(gt_map)
    if len(tids) > max_frames:
        idx = np.linspace(0, len(tids) - 1, max_frames).astype(int)
        tids = [tids[i] for i in idx]
    # cache images in a window
    dists = []
    for fidx in tids:
        if not (f0 < fidx < f1):
            continue
        poses = {}
        gt = gt_map[fidx]
        # frame cache
        views = []
        okall = True
        for dt in (-1, 0, 1):
            fi = fidx + dt
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, raw = cap.read()
            if not ok:
                okall = False
                break
            if shift is not None:
                content, _ = normalize_frame(raw, span=span, fisheye_shift=shift)
            else:
                content, _ = normalize_frame(raw, span=span, region=region)
            H, W = content.shape[:2]
            if not poses:
                yaw = (gt[0] / W - 0.5) * span
                pitch = float(np.clip((0.5 - gt[1] / H) * vspan - 4.0, -58, 8))
                poses["yaw"], poses["pitch"], poses["W"], poses["H"] = yaw, pitch, W, H
            view = equirect_to_perspective(content, poses["yaw"], poses["pitch"],
                                           ZFOV, ZW, ZH, h_span_deg=span,
                                           v_span_deg=vspan)
            views.append(view)
        if not okall:
            continue
        x = prep(views).cuda()
        with torch.no_grad():
            out = model(x)                      # dict {scale: (1,3,288,512)}
        hm = out[0] if isinstance(out, dict) else (
            out[0] if isinstance(out, (list, tuple)) else out)
        hmid = torch.sigmoid(hm[0, 1]).cpu().numpy()     # middle frame
        v, u = np.unravel_index(np.argmax(hmid), hmid.shape)
        prob = float(hmid[v, u])
        px = u * ZW / INW
        py = v * ZH / INH
        gvp = equipx_to_view(gt[0], gt[1], poses["yaw"], poses["pitch"], ZFOV,
                             ZW, ZH, poses["W"], poses["H"], span, vspan)
        if gvp is None:
            continue
        d = float(np.hypot(px - gvp[0], py - gvp[1]))
        dists.append((d, prob, fidx))
    cap.release()
    if not dists:
        print(name, "no frames evaluated")
        return
    ds = np.array([d for d, _, _ in dists])
    ps = np.array([p for _, p, _ in dists])
    print(f"{name}: n={len(ds)}  median dist {np.median(ds):.1f} px  "
          f"<=10px {np.mean(ds<=10):.2f}  <=20px {np.mean(ds<=20):.2f}  "
          f"<=40px {np.mean(ds<=40):.2f}  mean peak prob {ps.mean():.2f}")


def main():
    # PASC pass (from the old validated trail, conf>=0.3)
    pj = json.load(open("out/_pasc_play.json", encoding="utf-8"))
    pframes = {int(f["frame"]): f for f in pj["frames"]}
    pgt = {int(p[0]): (float(p[1]), float(p[2]))
           for p in (pj.get("ball_trail") or []) if p[3] >= 0.3}
    shift = _df.clip_pitch_shift(PASC_VIDEO)
    eval_clip("PASC", PASC_VIDEO, pframes, pgt, 180.0, 120.0, None, shift)

    # Barca goal window
    bj = json.load(open("out/_reg_goal_zoom.json", encoding="utf-8"))
    bframes = {int(f["frame"]): f for f in bj["frames"]}
    bgt = {}
    for tt, x, y, c in (bj.get("ball_lockon_trail") or []):
        if c >= 0.5:
            bgt[int(round(tt * bj["fps"]))] = (float(x), float(y))
    cal = json.loads(Path("out/_calib_v2_anchor.json").read_text())
    eval_clip("BarcaG", bj["video"], bframes, bgt,
              float(cal.get("span_deg", 180.0)),
              float(cal.get("vspan_deg", 180.0)), bj.get("region"), None)


if __name__ == "__main__":
    main()
