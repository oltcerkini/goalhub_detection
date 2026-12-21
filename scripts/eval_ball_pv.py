"""Evaluate ball methods on the PASC play-view click GT (annotation_ball_pv).

Clicks are in play-view px of the rendered pasc_pass frames; the same pose
sequence is recomputed to also compare the pipeline trails (equirect px).
Methods: YOLO ball models on the play-view frame, WASB play-view heatmap model,
classical bright-blob candidates, and the pipeline trails of saved runs.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
sys.path.insert(0, "scripts")
from spherical_projection import perspective_px_to_equirect  # noqa: E402

PV = Path("annotation_ball_pv")
FRAMES = Path("datasets/wasb_playview/frames/pasc_pass")
ZFOV, ZW, ZH = 42.0, 1280, 720
ALPHA = 0.18
SPAN, VSPAN = 180.0, 120.0
W, H = 2400, 1600
FPS = 29.97002997002997


def load_gt():
    cands = [PV / "ball_gt.json", PV / "ball_gt (2).json"]
    f = next((p for p in cands if p.exists()), None)
    if f is None:
        return []
    gt = json.loads(f.read_text())
    man = json.loads((PV / "manifest.js").read_text().split("=", 1)[1]
                     .rsplit(";", 1)[0])
    src = {m["frame"]: m["src_idx"] for m in man}
    out = []
    for a in gt.get("annotations", []):
        lab = a.get("label") or {}
        if lab.get("x") is None or lab.get("none"):
            continue
        out.append((src[a["frame"]], float(lab["x"]), float(lab["y"])))
    return out


def pose_sequence():
    pj = json.load(open("out/_pasc_play.json", encoding="utf-8"))
    frames = {int(f["frame"]): f for f in pj["frames"]}
    gt = {int(p[0]): (float(p[1]), float(p[2]))
          for p in (pj.get("ball_trail") or []) if p[3] >= 0.3}
    f0, f1 = min(frames), max(frames)
    yaw = pitch = None
    poses = {}
    for fidx in range(f0, f1 + 1):
        g = gt.get(fidx)
        if g is not None:
            tx, ty = g
        else:
            pls = (frames.get(fidx) or {}).get("players", [])
            if pls:
                tx = float(np.median([(p["bbox"][0] + p["bbox"][2]) / 2
                                      for p in pls]))
                ty = float(np.median([p["bbox"][3] for p in pls]))
            elif yaw is not None:
                tx = (yaw / SPAN + 0.5) * W
                ty = (0.5 - (pitch + 4.0) / VSPAN) * H
            else:
                tx, ty = W * 0.5, H * 0.55
        tyaw = (tx / W - 0.5) * SPAN
        tpitch = float(np.clip((0.5 - ty / H) * VSPAN - 4.0, -58.0, 8.0))
        if yaw is None:
            yaw, pitch = tyaw, tpitch
        else:
            a = 1.0 - (1.0 - ALPHA) ** (30.0 / FPS)
            yaw += a * (tyaw - yaw)
            pitch += a * (tpitch - pitch)
        yaw = float(np.clip(yaw, -SPAN / 2.0, SPAN / 2.0))
        pitch = float(np.clip(pitch, -58.0, 8.0))
        poses[fidx] = (yaw, pitch)
    return poses, f0


def eval_yolo(weights, gt):
    from ultralytics import YOLO
    m = YOLO(weights)
    ds = []
    for idx, gx, gy in gt:
        im = cv2.imread(str(FRAMES / f"{idx:05d}.jpg"))
        r = m.predict(im, imgsz=1280, conf=0.08, verbose=False)[0]
        bd = 999.0
        if r.boxes is not None:
            for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy(),
                               r.boxes.xyxy.cpu().numpy()):
                if c != 0:
                    continue
                x1, y1, x2, y2 = map(float, b)
                w, h = x2 - x1, y2 - y1
                if 3 <= w <= 120 and 3 <= h <= 120 and 0.4 <= w / h <= 2.5:
                    d = float(np.hypot((x1 + x2) / 2 - gx, (y1 + y2) / 2 - gy))
                    bd = min(bd, d)
        ds.append(bd)
    ds = np.array(ds)
    print(f"  {Path(weights).name:38s} n={len(ds)} med {np.median(ds):6.1f}px "
          f"<=10 {np.mean(ds<=10):.2f} <=25 {np.mean(ds<=25):.2f}")
    return ds


def eval_blob(gt):
    ds = []
    for idx, gx, gy in gt:
        im = cv2.imread(str(FRAMES / f"{idx:05d}.jpg"))
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 2] > 150) & (hsv[..., 1] < 110)).astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        cands = [(cents[i][0], cents[i][1]) for i in range(1, n)
                 if 12 <= stats[i][4] <= 1500
                 and 0.4 <= stats[i][2] / max(stats[i][3], 1) <= 2.5]
        d = min((np.hypot(c[0] - gx, c[1] - gy) for c in cands), default=999.0)
        ds.append(d)
    ds = np.array(ds)
    print(f"  {'bright-blob candidates':38s} n={len(ds)} med {np.median(ds):6.1f}px "
          f"<=10 {np.mean(ds<=10):.2f} <=25 {np.mean(ds<=25):.2f}")
    return ds


def eval_trail(name, json_path, gt, poses, f0):
    try:
        d = json.load(open(json_path, encoding="utf-8"))
    except Exception:
        return
    tr = {int(p[0]): (p[1], p[2], p[3]) for p in (d.get("ball_trail") or [])}
    ds = []
    for idx, gx, gy in gt:
        fidx = f0 + idx
        fidx = round((19901 + idx)) if fidx != 19901 + idx else fidx
        fidx = 19901 + idx
        p = tr.get(fidx)
        if p is None:
            ds.append(999.0)
            continue
        yaw, pitch = poses[fidx]
        ex, ey = perspective_px_to_equirect(
            gx, gy, yaw, pitch, ZFOV, ZW, ZH, W, H, h_span_deg=SPAN,
            v_span_deg=VSPAN)
        ds.append(float(np.hypot(p[0] - ex, p[1] - ey)))
    ds = np.array(ds)
    print(f"  {name:38s} n={len(ds)} med {np.median(ds):6.1f}px "
          f"<=10 {np.mean(ds<=10):.2f} <=25 {np.mean(ds<=25):.2f} (equirect px)")


def eval_wasb(gt, weights="wasb_playview.pt"):
    if not Path(weights).exists():
        return
    import torch
    import yaml
    from omegaconf import OmegaConf
    sys.path.insert(0, "vendor/WASB-SBDT/src")
    from models.hrnet import HRNet
    import train_wasb_playview as T
    model = HRNet(OmegaConf.create(yaml.safe_load(
        open("vendor/WASB-SBDT/src/configs/model/wasb.yaml", encoding="utf-8"))))
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval().cuda()
    ds = []
    for idx, gx, gy in gt:
        imgs = []
        for j in (idx - 1, idx, idx + 1):
            im = cv2.imread(str(FRAMES / f"{j:05d}.jpg"))
            if im is None:
                continue
            im = cv2.resize(im, (T.INW, T.INH), interpolation=cv2.INTER_AREA)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            im = (im - T.MEAN) / T.STD
            imgs.append(im.transpose(2, 0, 1))
        if len(imgs) != 3:
            continue
        x = torch.from_numpy(np.concatenate(imgs, 0)[None]).cuda()
        with torch.no_grad():
            out = model(x)[0]
        hm = torch.sigmoid(out[0, 1]).cpu().numpy()
        v_, u_ = np.unravel_index(np.argmax(hm), hm.shape)
        ds.append(float(np.hypot(u_ / T.SCALE - gx, v_ / T.SCALE - gy)))
    if ds:
        ds = np.array(ds)
        print(f"  {Path(weights).name:38s} n={len(ds)} med {np.median(ds):6.1f}px "
              f"<=10 {np.mean(ds<=10):.2f} <=25 {np.mean(ds<=25):.2f}")


def main():
    gt = load_gt()
    if not gt:
        print("no annotation_ball_pv ball_gt json")
        return
    print(f"{len(gt)} clicked frames: {[(i, round(x), round(y)) for i, x, y in gt]}")
    print("play-view px:")
    for w in ("ball_detector_yolo26m_1280.engine",
              "ball_detector_yolo26m_1280.pt",
              "ball_detector_yolo26m_1280_crop.pt",
              "ball_detector_yolo26m_1280_crop2.pt"):
        if Path(w).exists():
            try:
                eval_yolo(w, gt)
            except Exception as e:  # noqa: BLE001
                print(" ", w, "failed:", e)
    eval_blob(gt)
    try:
        eval_wasb(gt)
    except Exception as e:  # noqa: BLE001
        print("  wasb failed:", e)
    poses, f0 = pose_sequence()
    print("pipeline trails (equirect px):")
    eval_trail("val150b (wide-only baseline)", "out/_val150b.json", gt, poses, f0)
    eval_trail("val150_pb2 (crop2 play-view)", "out/_val150_pb2.json", gt, poses, f0)


if __name__ == "__main__":
    main()
