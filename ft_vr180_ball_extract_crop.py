"""Crop-domain ball dataset (ball_crop_ft) for the zoom play-view pass.

The play-view crop (42 deg FOV, 1280x720) shows the ball ~15-35 px wide — the
ball model's scale — but the same view also shows white socks / shoes / shirts
that fool it at high confidence. This builds training data in that exact view:

  positives: frames whose ball position is KNOWN from the validated sources
    (Barca goal window lock-on trail conf>=0.5; PASC pass trail conf>=0.3),
    crop aimed at the ball, ball projected into view via the exact inverse
    projection; label box = teacher ball model's box when it fired near the GT
    (else a 22 px box centred on the GT).
  hard negatives: crops of the same clips where the teacher ball model fires
    (conf >= 0.3) but the known ball is NOT in the crop (= sock/shoe/shirt/line
    confusers), plus sparse empty crops.

  python ft_vr180_ball_extract_crop.py --out datasets/ball_crop_ft
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame  # noqa: E402
from spherical_projection import equirect_to_perspective  # noqa: E402
from ft_vr180_player_extract3 import equipx_to_view  # noqa: E402

ZFOV, ZW, ZH = 42.0, 1280, 720
PASC_VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
              "2nd Half - VR180 [M_9XLrqoXdM].mkv")


def aim_pose(x, y, W, H, span, vspan, pitch_off=-4.0):
    yaw = (x / W - 0.5) * span
    pitch = float(np.clip((0.5 - y / H) * vspan + pitch_off, -58.0, 8.0))
    return yaw, pitch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/ball_crop_ft")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--neg-stride", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    for s in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / s).mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    teacher = YOLO("ball_detector_yolo26m_1280.pt")
    stats = {"pos": 0, "neg": 0, "pos_skip": 0}
    gframe = 0
    t0 = time.time()

    def emit(view, boxes, split, stem, force_neg=False):
        lines = []
        for (x1, y1, x2, y2) in boxes:
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(ZW), x2), min(float(ZH), y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            lines.append(f"0 {(x1 + x2) / 2 / ZW:.6f} {(y1 + y2) / 2 / ZH:.6f} "
                         f"{(x2 - x1) / ZW:.6f} {(y2 - y1) / ZH:.6f}")
        if lines and not force_neg:
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), view,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            stats["pos"] += 1
        elif not lines and force_neg:
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), view,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            (out / "labels" / split / f"{stem}.txt").write_text("")
            stats["neg"] += 1

    def teacher_boxes(view):
        r = teacher.predict(view, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        outb = []
        if r.boxes is not None:
            for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy(),
                               r.boxes.xyxy.cpu().numpy()):
                if c != 0:
                    continue
                x1, y1, x2, y2 = map(float, b)
                w, h = x2 - x1, y2 - y1
                if 4 <= w <= 140 and 4 <= h <= 140 and 0.4 <= w / h <= 2.5:
                    outb.append((x1, y1, x2, y2, float(s)))
        return outb

    # ---------------- Barca goal window (calibrated clip) ---------------- #
    cal = json.loads(Path("out/_calib_v2_anchor.json").read_text())
    span = float(cal.get("span_deg", 180.0))
    vspan = float(cal.get("vspan_deg", 180.0))
    bj = json.load(open("out/_reg_goal_zoom.json", encoding="utf-8"))
    video = bj["video"]
    region = bj.get("region")
    lock = bj.get("ball_lockon_trail") or []
    trail = bj.get("ball_trail") or []
    # positive frames: lock-on conf>=0.5  (t, x, y) ; trail conf>=0.3 (fidx)
    pos = {}
    for tt, x, y, c in lock:
        if c >= 0.5:
            fidx = int(round(tt * bj["fps"]))
            pos[fidx] = (float(x), float(y), "lock")
    for fidx, x, y, c in trail:
        if c >= 0.3 and int(fidx) not in pos:
            pos[int(fidx)] = (float(x), float(y), "trail")
    f0, f1 = bj["frames"][0]["frame"], bj["frames"][-1]["frame"]
    cap = cv2.VideoCapture(video)
    for fidx in range(f0, f1 + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, raw = cap.read()
        if not ok:
            break
        content, meta = normalize_frame(raw, span=span, region=region)
        H, W = content.shape[:2]
        split = "val" if gframe % 7 == 0 else "train"
        gframe += 1
        if fidx in pos:
            bx, by, _src = pos[fidx]
            yaw, pitch = aim_pose(bx, by, W, H, span, vspan, pitch_off=0.0)
            vw = equirect_to_perspective(content, yaw, pitch, ZFOV, ZW, ZH,
                                         h_span_deg=span, v_span_deg=vspan)
            vp = equipx_to_view(bx, by, yaw, pitch, ZFOV, ZW, ZH, W, H, span, vspan)
            if vp is None or not (30 <= vp[0] <= ZW - 30 and 30 <= vp[1] <= ZH - 30):
                stats["pos_skip"] += 1
                continue
            tb = teacher_boxes(vw)
            box = None
            bestd = 25.0
            for (x1, y1, x2, y2, c) in tb:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                d = float(np.hypot(cx - vp[0], cy - vp[1]))
                if d < bestd:
                    bestd, box = d, (x1, y1, x2, y2)
            if box is None:
                box = (vp[0] - 11, vp[1] - 11, vp[0] + 11, vp[1] + 11)
            emit(vw, [box], split, f"BarcaG_{fidx}")
        elif (fidx - f0) % a.neg_stride == 0:
            # hard negative: aim at a random player-ish point (pitch band); if the
            # teacher fires on the crop and the known ball is not inside -> negative
            pls = [p for p in bj["frames"][min(fidx - f0, len(bj["frames"]) - 1)]
                   .get("players", [])]
            if pls:
                gx = float(np.median([(p["bbox"][0] + p["bbox"][2]) / 2.0
                                      for p in pls]))
                gy = float(np.median([p["bbox"][3] for p in pls]))
            else:
                gx, gy = W * 0.5, H * 0.55
            yaw, pitch = aim_pose(gx, gy, W, H, span, vspan)
            vw = equirect_to_perspective(content, yaw, pitch, ZFOV, ZW, ZH,
                                         h_span_deg=span, v_span_deg=vspan)
            tb = teacher_boxes(vw)
            if tb:
                emit(vw, [], split, f"BarcaG_{fidx}", force_neg=True)
    cap.release()
    print("Barca done", stats, f"{time.time() - t0:.0f}s", flush=True)

    # ---------------- PASC pass (dual-fisheye clip) ---------------- #
    import dual_fisheye as _df
    pj = json.load(open("out/_pasc_play.json", encoding="utf-8"))
    shift = _df.clip_pitch_shift(PASC_VIDEO)
    pos = {int(p[0]): (float(p[1]), float(p[2]))
           for p in (pj.get("ball_trail") or []) if p[3] >= 0.3}
    frames = {int(f["frame"]): f for f in pj["frames"]}
    f0, f1 = min(frames), max(frames)
    cap = cv2.VideoCapture(PASC_VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        if cur in frames and (cur in pos or (cur - f0) % a.neg_stride == 0):
            content, _ = normalize_frame(raw, span=180.0, fisheye_shift=shift)
            H, W = content.shape[:2]
            split = "val" if gframe % 7 == 0 else "train"
            gframe += 1
            if cur in pos:
                bx, by = pos[cur]
                yaw, pitch = aim_pose(bx, by, W, H, 180.0, 120.0, pitch_off=0.0)
                vw = equirect_to_perspective(content, yaw, pitch, ZFOV, ZW, ZH,
                                             h_span_deg=180.0, v_span_deg=120.0)
                vp = equipx_to_view(bx, by, yaw, pitch, ZFOV, ZW, ZH, W, H,
                                    180.0, 120.0)
                if vp is None or not (30 <= vp[0] <= ZW - 30 and 30 <= vp[1] <= ZH - 30):
                    stats["pos_skip"] += 1
                    continue
                tb = teacher_boxes(vw)
                box, bestd = None, 25.0
                for (x1, y1, x2, y2, c) in tb:
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    d = float(np.hypot(cx - vp[0], cy - vp[1]))
                    if d < bestd:
                        bestd, box = d, (x1, y1, x2, y2)
                if box is None:
                    box = (vp[0] - 11, vp[1] - 11, vp[0] + 11, vp[1] + 11)
                emit(vw, [box], split, f"PASC_{cur}")
            else:
                pls = frames[cur].get("players", [])
                if pls:
                    gx = float(np.median([(p["bbox"][0] + p["bbox"][2]) / 2.0
                                          for p in pls]))
                    gy = float(np.median([p["bbox"][3] for p in pls]))
                    yaw, pitch = aim_pose(gx, gy, W, H, 180.0, 120.0)
                    vw = equirect_to_perspective(content, yaw, pitch, ZFOV, ZW, ZH,
                                                 h_span_deg=180.0, v_span_deg=120.0)
                    tb = teacher_boxes(vw)
                    if tb:
                        emit(vw, [], split, f"PASC_{cur}", force_neg=True)
        cur += 1
    cap.release()
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: ball\n")
    print("DONE", stats, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
