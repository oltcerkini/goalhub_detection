"""Mine candidate-level ball patches from the play-view ball detector stream.

For each frame with a KNOWN ball position (validated trails: Barca goal lock-on
conf>=.5, PASC pass trail conf>=.3) render the play-view crop the pipeline uses,
run the wide-scale ball detector at low conf, and save a 64x64 patch around every
candidate labelled by its distance to the known ball:
  pos: <= 12 px (equirect)   neg: >= 30 px   (12-30 px skipped: ambiguous)
Patches are stored as .npy arrays (uint8 BGR 64x64) + a meta jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame  # noqa: E402
from spherical_projection import (equirect_to_perspective,  # noqa: E402
                                  perspective_px_to_equirect)
import dual_fisheye as _df  # noqa: E402

ZFOV, ZW, ZH = 42.0, 1280, 720
PASC_VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
              "2nd Half - VR180 [M_9XLrqoXdM].mkv")


def aim_pose(x, y, W, H, span, vspan, off=-4.0):
    yaw = (x / W - 0.5) * span
    pitch = float(np.clip((0.5 - y / H) * vspan + off, -58.0, 8.0))
    return yaw, pitch


def patch64(view, cx, cy, size=48):
    x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
    x1, y1 = x0 + size, y0 + size
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - ZW), max(0, y1 - ZH)
    crop = view[max(0, y0):min(ZH, y1), max(0, x0):min(ZW, x1)]
    if crop.size == 0:
        return None
    crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REFLECT)
    return cv2.resize(crop, (64, 64), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/_ball_patches")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "pos").mkdir(parents=True, exist_ok=True)
    (out / "neg").mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    det = YOLO("ball_detector_yolo26m_1280.engine")
    meta = open(out / "meta.jsonl", "a")
    n = {"pos": 0, "neg": 0}

    def process(video, frames_dict, gt_map, span, vspan, region, fisheye_shift,
                tag, fidx_list):
        cap = cv2.VideoCapture(video)
        prev_gt = None
        for fidx in fidx_list:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, raw = cap.read()
            if not ok:
                break
            if fisheye_shift is not None:
                content, _ = normalize_frame(raw, span=span,
                                             fisheye_shift=fisheye_shift)
            else:
                content, _ = normalize_frame(raw, span=span, region=region)
            H, W = content.shape[:2]
            gt = gt_map.get(fidx)
            if gt is not None:
                aim = gt
            elif prev_gt is not None:
                aim = prev_gt
            else:
                pls = (frames_dict.get(fidx) or {}).get("players", [])
                if pls:
                    aim = (float(np.median([(p["bbox"][0] + p["bbox"][2]) / 2
                                            for p in pls])),
                           float(np.median([p["bbox"][3] for p in pls])))
                else:
                    aim = (W * 0.5, H * 0.55)
            prev_gt = aim
            yaw, pitch = aim_pose(aim[0], aim[1], W, H, span, vspan)
            view = equirect_to_perspective(content, yaw, pitch, ZFOV, ZW, ZH,
                                           h_span_deg=span, v_span_deg=vspan)
            r = det.predict(view, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
            if r.boxes is None:
                continue
            for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy(),
                               r.boxes.xyxy.cpu().numpy()):
                if c != 0:
                    continue
                x1, y1, x2, y2 = map(float, b)
                w, h = x2 - x1, y2 - y1
                if not (4 <= w <= 160 and 4 <= h <= 160 and 0.4 <= w / h <= 2.5):
                    continue
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                ex, ey = perspective_px_to_equirect(
                    cx, cy, yaw, pitch, ZFOV, ZW, ZH, W, H,
                    h_span_deg=span, v_span_deg=vspan)
                if gt is None:
                    continue          # no trusted ball position this frame
                d = float(np.hypot(ex - gt[0], ey - gt[1]))
                if d <= 12:
                    lab = "pos"
                elif d >= 30:
                    lab = "neg"
                else:
                    continue
                pat = patch64(view, cx, cy)
                if pat is None:
                    continue
                stem = f"{tag}_{fidx}_{n[lab]}"
                np.save(out / lab / f"{stem}.npy", pat)
                meta.write(json.dumps({
                    "file": f"{lab}/{stem}.npy", "label": lab, "tag": tag,
                    "fidx": fidx, "conf": round(float(s), 3),
                    "box_w": round(w, 1), "box_h": round(h, 1),
                    "dist_px": round(d, 1), "vx": round(cx, 1), "vy": round(cy, 1),
                    "ex": round(ex, 1), "ey": round(ey, 1)}) + "\n")
                n[lab] += 1
        cap.release()
        print(tag, "done", n, flush=True)

    # --- Barca goal window (calibrated clip) ---
    bj = json.load(open("out/_reg_goal_zoom.json", encoding="utf-8"))
    bframes = {int(f["frame"]): f for f in bj["frames"]}
    bgt = {}
    for tt, x, y, c in (bj.get("ball_lockon_trail") or []):
        if c >= 0.5:
            bgt[int(round(tt * bj["fps"]))] = (float(x), float(y))
    for fidx, x, y, c in (bj.get("ball_trail") or []):
        if c >= 0.3 and int(fidx) not in bgt:
            bgt[int(fidx)] = (float(x), float(y))
    cal = json.loads(Path("out/_calib_v2_anchor.json").read_text())
    process(bj["video"], bframes, bgt, float(cal.get("span_deg", 180.0)),
            float(cal.get("vspan_deg", 180.0)), bj.get("region"), None,
            "BarcaG", sorted(bframes))

    # --- PASC pass (dual-fisheye clip) ---
    pj = json.load(open("out/_pasc_play.json", encoding="utf-8"))
    pframes = {int(f["frame"]): f for f in pj["frames"]}
    pgt = {int(p[0]): (float(p[1]), float(p[2]))
           for p in (pj.get("ball_trail") or []) if p[3] >= 0.3}
    shift = _df.clip_pitch_shift(PASC_VIDEO)
    process(PASC_VIDEO, pframes, pgt, 180.0, 120.0, None, shift,
            "PASC", sorted(pframes))
    meta.close()
    print("TOTAL", n)


if __name__ == "__main__":
    main()
