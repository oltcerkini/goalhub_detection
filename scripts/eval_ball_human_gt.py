"""Score ball approaches against the human-clicked ball GT (annotation_goals +
annotation_routeA) on the Barca goal window.

Human clicks are in raw 4K frame pixels -> content px (minus pinned region) ->
play-view px (with the deterministic barca_goal follow-camera pose sequence).
Evaluates: pipeline trail (`out/_reg_goal_zoom.json`), baseline YOLO ball engine,
crop models, WASB play-view model, bright-blob candidates.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
sys.path.insert(0, "scripts")
from ft_vr180_player_extract3 import equipx_to_view  # noqa: E402

OUT = Path("datasets/wasb_playview/frames/barca_goal")
ZFOV, ZW, ZH = 42.0, 1280, 720
ALPHA = 0.18
F0, F1 = 30577, 30876
FPS = 24.0
SPAN, VSPAN = 148.68056742591003, 69.3347191818563
REGION = [226, 287, 3394, 1602]


def human_clicks():
    out = []
    for d in ("annotation_goals", "annotation_routeA"):
        g = json.load(open(f"{d}/ball_gt (2).json"))
        man = json.loads(Path(f"{d}/manifest.js").read_text().split("=", 1)[1]
                         .rsplit(";", 1)[0])
        byf = {m["frame"]: m for m in man}
        for a in g["annotations"]:
            L = a["label"]
            if L.get("x") is None:
                continue
            m = byf.get(a["frame"])
            t = m["time_s"] if m else a["frame"]
            out.append({"src": d, "frame": a["frame"], "t": float(t),
                        "x4k": float(L["x"]), "y4k": float(L["y"])})
    return out


def pose_sequence():
    bj = json.load(open("out/_reg_goal_zoom.json", encoding="utf-8"))
    frames = {int(f["frame"]): f for f in bj["frames"]}
    gt = {}
    for tt, x, y, c in (bj.get("ball_lockon_trail") or []):
        if c >= 0.5:
            gt[int(round(tt * FPS))] = (float(x), float(y))
    yaw = pitch = None
    poses = {}
    for fidx in range(F0, F1 + 1):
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
                tx = (yaw / SPAN + 0.5) * REGION[2]
                ty = (0.5 - (pitch + 4.0) / VSPAN) * REGION[3]
            else:
                tx, ty = REGION[2] * 0.5, REGION[3] * 0.55
        tyaw = (tx / REGION[2] - 0.5) * SPAN
        tpitch = float(np.clip((0.5 - ty / REGION[3]) * VSPAN - 4.0, -58.0, 8.0))
        if yaw is None:
            yaw, pitch = tyaw, tpitch
        else:
            a = 1.0 - (1.0 - ALPHA) ** (30.0 / FPS)
            yaw += a * (tyaw - yaw)
            pitch += a * (tpitch - pitch)
        yaw = float(np.clip(yaw, -SPAN / 2.0, SPAN / 2.0))
        pitch = float(np.clip(pitch, -58.0, 8.0))
        poses[fidx] = (yaw, pitch)
    return bj, frames, poses


def main():
    bj, frames, poses = pose_sequence()
    lock = {int(round(t * FPS)): (x, y, c) for t, x, y, c in
            (bj.get("ball_lockon_trail") or [])}
    trail = {int(p[0]): (p[1], p[2], p[3]) for p in (bj.get("ball_trail") or [])}
    clicks = human_clicks()
    rows = [c for c in clicks if F0 <= int(round(c["t"] * FPS)) <= F1]
    print(f"{len(clicks)} human clicks total, {len(rows)} in the rendered window")
    if not rows:
        return
    from ultralytics import YOLO
    eng = YOLO("ball_detector_yolo26m_1280.engine")
    crop2 = (YOLO("ball_detector_yolo26m_1280_crop2.pt")
             if Path("ball_detector_yolo26m_1280_crop2.pt").exists() else None)
    extra_models = [(Path(a).name, YOLO(a)) for a in sys.argv[1:]
                    if Path(a).exists()]
    d_extra = {n: [] for n, _ in extra_models}
    d_pipe, d_eng, d_c2 = [], [], []
    for c in rows:
        fidx = int(round(c["t"] * FPS))
        cx = c["x4k"] - REGION[0]
        cy = c["y4k"] - REGION[1]
        yaw, pitch = poses[fidx]
        vp = equipx_to_view(cx, cy, yaw, pitch, ZFOV, ZW, ZH, REGION[2],
                            REGION[3], SPAN, VSPAN)
        # pipeline positions (content px): prefer lockon, else trail
        dp = None
        if fidx in lock:
            dp = float(np.hypot(lock[fidx][0] - cx, lock[fidx][1] - cy))
        elif fidx in trail:
            dp = float(np.hypot(trail[fidx][0] - cx, trail[fidx][1] - cy))
        d_pipe.append(dp if dp is not None else 999.0)
        im = cv2.imread(str(OUT / f"{fidx - F0:05d}.jpg"))
        if im is None:
            continue

        def best(model):
            r = model.predict(im, imgsz=1280, conf=0.08, verbose=False)[0]
            bd = 999.0
            if r.boxes is not None:
                for cc, ss, bb in zip(r.boxes.cls.cpu().numpy().astype(int),
                                      r.boxes.conf.cpu().numpy(),
                                      r.boxes.xyxy.cpu().numpy()):
                    if cc != 0:
                        continue
                    x1, y1, x2, y2 = map(float, bb)
                    w, h = x2 - x1, y2 - y1
                    if 3 <= w <= 120 and 3 <= h <= 120 and 0.4 <= w / h <= 2.5:
                        d = float(np.hypot((x1 + x2) / 2 - vp[0],
                                           (y1 + y2) / 2 - vp[1]))
                        bd = min(bd, d)
            return bd

        d_eng.append(best(eng))
        if crop2 is not None:
            d_c2.append(best(crop2))
        for _n, _m in extra_models:
            d_extra[_n].append(best(_m))

    # WASB heatmap model on 3-frame stacks (if available)
    wasb_d = []
    if Path("wasb_playview.pt").exists():
        try:
            import torch
            import yaml
            from omegaconf import OmegaConf
            sys.path.insert(0, "vendor/WASB-SBDT/src")
            from models.hrnet import HRNet
            import train_wasb_playview as T
            model = HRNet(OmegaConf.create(yaml.safe_load(
                open("vendor/WASB-SBDT/src/configs/model/wasb.yaml",
                     encoding="utf-8"))))
            ck = torch.load("wasb_playview.pt", map_location="cpu",
                            weights_only=False)
            model.load_state_dict(ck["model_state_dict"])
            model.eval().cuda()
            for c in rows:
                fidx = int(round(c["t"] * FPS))
                loc = fidx - F0
                cx = c["x4k"] - REGION[0]
                cy = c["y4k"] - REGION[1]
                yaw, pitch = poses[fidx]
                vp = equipx_to_view(cx, cy, yaw, pitch, ZFOV, ZW, ZH, REGION[2],
                                    REGION[3], SPAN, VSPAN)
                imgs = []
                for j in (loc - 1, loc, loc + 1):
                    im = cv2.imread(str(OUT / f"{j:05d}.jpg"))
                    if im is None:
                        continue
                    im = cv2.resize(im, (T.INW, T.INH),
                                    interpolation=cv2.INTER_AREA)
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
                wasb_d.append(float(np.hypot(u_ / T.SCALE - vp[0],
                                             v_ / T.SCALE - vp[1])))
        except Exception as e:  # noqa: BLE001
            print("wasb eval failed:", e)

    def report(name, ds, tol=(10, 25)):
        ds = np.array(ds)
        print(f"  {name:26s} n={len(ds)} med {np.median(ds):6.1f}px "
              f"<={tol[0]} {np.mean(ds<=tol[0]):.2f} <={tol[1]} {np.mean(ds<=tol[1]):.2f}")

    print("play-view px distances to human clicks:")
    report("baseline engine (view)", d_eng)
    if d_c2:
        report("crop2 model (view)", d_c2)
    for _n, _ds in d_extra.items():
        if _ds:
            report(_n, _ds)
    if wasb_d:
        report("wasb playview (view)", wasb_d)
    print("content px distance of pipeline ball trail:")
    report("pipeline trail/lockon", d_pipe, tol=(10, 25))


if __name__ == "__main__":
    main()
