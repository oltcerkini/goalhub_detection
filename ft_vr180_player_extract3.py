"""Crop-domain VR180 player dataset (ft3) for the zoom play-view pass.

The pipeline's Layer A renders a 1280x720, 42-deg perspective crop of the play
area from the equirect frame and runs the player detector on it. This builds
training data in exactly that domain:

  * sample frames across the calibrated clip (step --step-s),
  * aim the crop at a deterministic interior point of the traced pitch outline
    (mirrors the zoom camera that follows the play),
  * teacher (yolo26l.pt @ 1920 on the CROP, where players are ~2.4x larger than
    in the equirect) detects players; boxes whose ground point is outside the
    traced pitch outline are dropped (= bystanders become background/hard
    negatives, like ft2),
  * write 1280x720 crops + YOLO labels (normalised view coords).

The ft2 tile-domain images (datasets/vr180_player_ft2) are copied in too so a
fine-tune on ft3 does not forget the wide-tile pass.

  python ft_vr180_player_extract3.py --preview 3     # debug overlays only
  python ft_vr180_player_extract3.py
"""
import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame                        # noqa: E402
from spherical_tiling import pitch_polygon_from_trace       # noqa: E402
from spherical_projection import (equirect_to_perspective,  # noqa: E402
                                  perspective_px_to_equirect)
import auto_snap                                            # noqa: E402

OUT = Path("datasets/vr180_player_ft3")
FT2 = Path("datasets/vr180_player_ft2")
ZFOV, ZW, ZH = 42.0, 1280, 720


def grass_frac(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    return float(((h >= 18) & (h <= 100) & (s > 25)).mean())


def load_polygon(trace_path, img):
    H, W = img.shape[:2]
    tr = json.loads(Path(trace_path).read_text())
    tw, th = tr.get("size") or (W, H)
    sx, sy = W / float(tw), H / float(th)
    scaled = json.loads(json.dumps(tr))
    for ln in scaled.get("lines", []):
        ln["points"] = [[p[0] * sx, p[1] * sy] for p in ln.get("points", [])]
    snapped = auto_snap.snap_trace(scaled, img, max_shift=80.0)
    return pitch_polygon_from_trace(snapped, W, H)


def on_pitch(gx, gy, gh, poly, margin_frac=0.04, min_px=2.0, max_px=25.0):
    m = min(max(min_px, margin_frac * gh), max_px)
    return bool(cv2.pointPolygonTest(poly, (float(gx), float(gy)), True) >= -m)


def equipx_to_view(X, Y, yaw_deg, pitch_deg, fov_deg, out_w, out_h, eq_w, eq_h,
                   h_span_deg, v_span_deg):
    """Equirect pixel -> perspective view pixel (inverse of
    perspective_px_to_equirect). Returns (u, v) or None behind the camera."""
    yaw = ((X / float(eq_w)) - 0.5) * h_span_deg
    pitch = (0.5 - (Y / float(eq_h))) * v_span_deg
    yr, pr = np.radians(yaw), np.radians(pitch)
    d = np.array([np.sin(yr) * np.cos(pr), np.sin(pr),
                  np.cos(yr) * np.cos(pr)], dtype=np.float64)
    yv, pv = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.sin(yv) * np.cos(pv), np.sin(pv),
                    np.cos(yv) * np.cos(pv)], dtype=np.float64)
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    den = float(d @ fwd)
    if den <= 0.05:
        return None
    fx = (out_w / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    x = float(d @ right) / den
    y = -float(d @ up) / den
    return out_w / 2.0 + fx * x, out_h / 2.0 + fx * y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="assets/180Videos/Barca Academy Austin 04B "
                                      "Blue vs FC DallasAlamo 4K 180VR [llQXdpryFjI].mkv")
    ap.add_argument("--calibration", default="out/_calib_uniform2.json")
    ap.add_argument("--trace", default="out/_snap_trace.json")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--step-s", type=float, default=3.0)
    ap.add_argument("--start-s", type=float, default=11.0)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--crops-per-frame", type=int, default=1)
    ap.add_argument("--preview", type=int, default=0,
                    help="debug overlays for the first N frames and exit")
    ap.add_argument("--no-copy-ft2", action="store_true")
    a = ap.parse_args()

    cal = json.loads(Path(a.calibration).read_text())
    span = float(cal.get("span_deg", 180.0))
    vspan = float(cal.get("vspan_deg", 180.0))

    out = Path(a.out)
    for s in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / s).mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    teacher = YOLO("yolo26l.pt")

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n_total * 0.5))
    ok, raw = cap.read()
    content0, meta0 = normalize_frame(raw, span=span)
    region = list(meta0["region"])
    H, W = content0.shape[:2]
    poly = load_polygon(a.trace, content0)
    if poly is None:
        raise SystemExit("trace polygon failed")
    poly_arr = np.asarray(poly, np.float32).reshape(-1, 2)
    px0, py0 = poly_arr.min(0)
    px1, py1 = poly_arr.max(0)
    cx_poly, cy_poly = float(poly_arr[:, 0].mean()), float(poly_arr[:, 1].mean())
    print(f"video: {n_total} frames @ {fps:.1f} fps | content {W}x{H} "
          f"span={span:.2f} vspan={vspan:.2f} | poly bbox x[{px0:.0f},{px1:.0f}] "
          f"y[{py0:.0f},{py1:.0f}]", flush=True)
    cv2.imwrite(str(Path("out") / "_ft3_poly.jpg"),
                cv2.polylines(content0.copy(), [np.asarray(poly, np.int32)], True,
                              (0, 0, 255), 4))

    step_f = max(1, int(round(a.step_s * fps)))
    start_f = int(round(a.start_s * fps))
    stats = {"frames": 0, "crops_pos": 0, "crops_neg": 0, "boxes_kept": 0,
             "boxes_dropped": 0}
    gframe = 0
    t0 = time.time()
    rng = random.Random(1234)
    for fi in range(start_f, n_total, step_f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, raw = cap.read()
        if not ok:
            break
        content, _ = normalize_frame(raw, span=span, region=region)
        if content.shape[0] != H or content.shape[1] != W:
            content = cv2.resize(content, (W, H), interpolation=cv2.INTER_AREA)
        split = "val" if gframe % 7 == 0 else "train"
        stats["frames"] += 1
        for ci in range(a.crops_per_frame):
            # aim the crop at a deterministic pseudo-random interior point of the
            # traced pitch outline (the play can be anywhere on the pitch; the
            # pipeline's zoom camera follows the play, so uniform coverage of the
            # pitch reproduces its crop distribution)
            tx = ty = None
            for _ in range(40):
                cx_ = rng.uniform(px0, px1)
                cy_ = rng.uniform(py0, py1)
                if cv2.pointPolygonTest(poly, (float(cx_), float(cy_)), False) >= 0:
                    tx, ty = cx_, cy_
                    break
            if tx is None:
                tx, ty = cx_poly, cy_poly
            yaw = (tx / W - 0.5) * span
            pitch = float(np.clip((0.5 - ty / H) * vspan - 4.0, -58.0, 8.0))
            view = equirect_to_perspective(content, yaw, pitch, ZFOV, ZW, ZH,
                                           h_span_deg=span, v_span_deg=vspan)
            gf = grass_frac(view)
            r = teacher.predict(view, imgsz=a.imgsz, conf=a.conf, iou=0.6,
                                verbose=False)[0]
            kept, dropped = [], []
            dropped_off = 0      # off-pitch people (bystanders/staff)
            if r.boxes is not None and len(r.boxes):
                for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                                   r.boxes.conf.cpu().numpy(),
                                   r.boxes.xyxy.cpu().numpy()):
                    if c != 0:
                        continue
                    x1, y1, x2, y2 = map(float, b)
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 4 or bh < 12 or not (0.6 <= bh / max(bw, 1e-6) <= 9.0):
                        continue
                    # ground point / box height in equirect px (for the ROI test)
                    gx, gy = perspective_px_to_equirect(
                        (x1 + x2) / 2.0, y2, yaw, pitch, ZFOV, ZW, ZH, W, H,
                        h_span_deg=span, v_span_deg=vspan)
                    topx, topy = perspective_px_to_equirect(
                        (x1 + x2) / 2.0, y1, yaw, pitch, ZFOV, ZW, ZH, W, H,
                        h_span_deg=span, v_span_deg=vspan)
                    gh = abs(topy - gy)
                    if on_pitch(gx, gy, gh, poly):
                        # require the box to sit mostly inside the crop
                        inx = min(x2, ZW) - max(x1, 0)
                        iny = min(y2, ZH) - max(y1, 0)
                        if inx >= 0.6 * bw and iny >= 0.6 * bh:
                            kept.append((x1, y1, x2, y2))
                            stats["boxes_kept"] += 1
                        else:
                            dropped.append((x1, y1, x2, y2))
                            stats["boxes_dropped"] += 1
                    else:
                        dropped.append((x1, y1, x2, y2))
                        dropped_off += 1
                        stats["boxes_dropped"] += 1
            stem = f"BarcaZ_{fi:06d}_{ci}"
            if a.preview and stats["frames"] <= a.preview:
                vis = view.copy()
                for (x1, y1, x2, y2) in kept:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 220, 0), 2)
                for (x1, y1, x2, y2) in dropped:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 0, 255), 2)
                cv2.putText(vis, f"kept {len(kept)} dropped {len(dropped)}",
                            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imwrite(str(Path("out") / f"_ft3_prev_{fi}_{ci}.jpg"), vis)
                continue
            lines = []
            for (x1, y1, x2, y2) in kept:
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(ZW), x2), min(float(ZH), y2)
                lines.append(
                    f"0 {(x1 + x2) / 2 / ZW:.6f} {(y1 + y2) / 2 / ZH:.6f} "
                    f"{(x2 - x1) / ZW:.6f} {(y2 - y1) / ZH:.6f}")
            if lines:
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), view,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                (out / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(lines))
                stats["crops_pos"] += 1
            elif (dropped_off and gf >= 0.12 and gframe % 2 == 0) or \
                    (gf >= 0.30 and (gframe + ci) % 12 == 0):
                # hard negatives: crops whose people are all off-pitch (bystanders)
                # sampled every 2nd frame + sparse plain-turf crops (keep the
                # negative ratio ~10-20%: more starves recall)
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), view,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                (out / "labels" / split / f"{stem}.txt").write_text("")
                stats["crops_neg"] += 1
        gframe += 1
        if a.preview and stats["frames"] >= a.preview:
            break
        if stats["frames"] % 25 == 0:
            print(f"  {stats['frames']} frames ({fi}/{n_total}) {stats} "
                  f"{time.time() - t0:.0f}s", flush=True)
    cap.release()
    if a.preview:
        print("preview done", stats)
        return
    if not a.no_copy_ft2 and FT2.exists():
        n_cp = 0
        for split in ("train", "val"):
            for p in (FT2 / "images" / split).glob("*.jpg"):
                dst = out / "images" / split / p.name
                if not dst.exists():
                    shutil.copy2(p, dst)
                    n_cp += 1
                lp = FT2 / "labels" / split / (p.stem + ".txt")
                if lp.exists():
                    dl = out / "labels" / split / (p.stem + ".txt")
                    if not dl.exists():
                        dl.write_bytes(lp.read_bytes())
        print(f"copied {n_cp} ft2 tile images", flush=True)
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: player\n")
    print("DONE", stats, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
