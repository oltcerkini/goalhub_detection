"""Corrected VR180 player dataset (ft2) from a calibrated clip.

Fixes two problems of the first distillation (datasets/vr180_player_ft):
  1. Domain: tiles are rendered with the calibration's spans (span/vspan), i.e.
     the exact view the pipeline feeds the detector at inference (the first set
     used aspect-auto vspan 84.6 / span 180 while the pipeline runs 149/69).
  2. Labels: teacher (yolo26l.pt @ native 1920) boxes whose ground contact is
     outside the user's traced pitch outline (snapped to the painted white
     line) are bystanders/bench people -> dropped; tiles left with no player
     become negatives (hard negatives for the bench crowd).

Tiles of the uncalibrated clips from the first set are copied over unchanged
(their pipeline domain is span 180 / auto vspan, same as their extraction).

  python ft_vr180_player_extract2.py --preview 3   # debug overlays only
  python ft_vr180_player_extract2.py
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame                        # noqa: E402
from spherical_tiling import (build_grid, tile_equirect,    # noqa: E402
                              tile_pixel_to_equirect,
                              pitch_polygon_from_trace)
import auto_snap                                            # noqa: E402

SRC = Path("datasets/vr180_player_ft")
OUT = Path("datasets/vr180_player_ft2")
KEEP_PREFIXES = ("PASC", "DDWOLVES", "SportsFootba")       # copied unchanged


def grass_frac(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    return float(((h >= 18) & (h <= 100) & (s > 25)).mean())


def load_polygon(trace_path, img):
    """Trace outline snapped to the painted white lines (wide search)."""
    H, W = img.shape[:2]
    tr = json.loads(Path(trace_path).read_text())
    tw, th = tr.get("size") or (W, H)
    sx, sy = W / float(tw), H / float(th)
    scaled = json.loads(json.dumps(tr))
    for ln in scaled.get("lines", []):
        ln["points"] = [[p[0] * sx, p[1] * sy] for p in ln.get("points", [])]
    snapped = auto_snap.snap_trace(scaled, img, max_shift=80.0)
    poly = pitch_polygon_from_trace(snapped, W, H)
    return poly


def box_ground_eq(bbox, yaw, pitch, fov, span, W, H, vspan):
    """Tile bbox -> (ground_x_eq, ground_y_eq, box_h_eq) in equirect px."""
    x1, y1, x2, y2 = bbox
    gc = tile_pixel_to_equirect((x1 + x2) / 2.0, y2, yaw, pitch, fov,
                                span, W, H, vspan=vspan)
    tc = tile_pixel_to_equirect((x1 + x2) / 2.0, y1, yaw, pitch, fov,
                                span, W, H, vspan=vspan)
    return gc[0], gc[1], abs(tc[1] - gc[1])


def on_pitch(gx, gy, gh, poly, margin_frac=0.04, min_px=2.0, max_px=25.0):
    m = min(max(min_px, margin_frac * gh), max_px)
    inside = cv2.pointPolygonTest(poly, (float(gx), float(gy)), True) >= -m
    return bool(inside)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="assets/180Videos/Barca Academy Austin 04B Blue "
                                      "vs FC DallasAlamo 4K 180VR [llQXdpryFjI].mkv")
    ap.add_argument("--calibration", default="out/_calib_uniform2.json")
    ap.add_argument("--trace", default="out/_snap_trace.json")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--step-s", type=float, default=12.0)
    ap.add_argument("--start-s", type=float, default=13.9)   # fi = 333 (mod 72 = 45, off old grid)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--preview", type=int, default=0,
                    help="write debug overlays for the first N sampled frames and exit")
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
    # fixed content crop + polygon from a mid-clip daylight frame (camera is fixed)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n_total * 0.5))
    ok, raw = cap.read()
    content0, meta0 = normalize_frame(raw, span=span)
    region = list(meta0["region"])
    H, W = content0.shape[:2]
    poly = load_polygon(a.trace, content0)
    grid = build_grid(span, 60.0, vspan)
    n_poly = 0 if poly is None else len(poly)
    print(f"video: {n_total} frames @ {fps:.1f} fps | content {W}x{H} span={span:.2f} "
          f"vspan={vspan:.2f} tiles={len(grid)} | poly points={n_poly}", flush=True)
    if poly is None:
        raise SystemExit("trace polygon failed")
    cv2.imwrite(str(Path("out") / "_ft2_poly.jpg"),
                cv2.polylines(content0.copy(), [np.asarray(poly, np.int32)], True,
                              (0, 0, 255), 4))

    step_f = max(1, int(round(a.step_s * fps)))
    start_f = int(round(a.start_s * fps))
    stats = {"frames": 0, "tiles_pos": 0, "tiles_neg": 0, "boxes_kept": 0,
             "boxes_dropped": 0, "kept": 0, "dropped": 0}
    gframe = 0
    t0 = time.time()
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
        for img, yaw, pitch, fov, tid in tile_equirect(content, grid, span,
                                                       vspan=vspan):
            gf = grass_frac(img)
            r = teacher.predict(img, imgsz=a.imgsz, conf=a.conf, iou=0.6,
                                verbose=False)[0]
            bh, bw = img.shape[:2]
            kept_lines, dropped = [], []
            if r.boxes is not None and len(r.boxes):
                for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                                   r.boxes.conf.cpu().numpy(),
                                   r.boxes.xyxy.cpu().numpy()):
                    if c != 0:
                        continue
                    x1, y1, x2, y2 = map(float, b)
                    w, h = x2 - x1, y2 - y1
                    if w < 4 or h < 12 or not (0.6 <= h / max(w, 1e-6) <= 9.0):
                        continue
                    gx, gy, gh = box_ground_eq((x1, y1, x2, y2), yaw, pitch, fov,
                                               span, W, H, vspan)
                    if on_pitch(gx, gy, gh, poly):
                        cx, cy = (x1 + x2) / 2.0 / bw, (y1 + y2) / 2.0 / bh
                        kept_lines.append((f"0 {cx:.6f} {cy:.6f} {w/bw:.6f} {h/bh:.6f}",
                                           (x1, y1, x2, y2, gx, gy)))
                        stats["boxes_kept"] += 1
                    else:
                        dropped.append((x1, y1, x2, y2, gx, gy))
                        stats["boxes_dropped"] += 1
            stem = f"BarcaLLE_{fi:06d}_{tid}"
            if a.preview and stats["frames"] <= a.preview:
                vis = img.copy()
                for (_l, (x1, y1, x2, y2, gx, gy)) in kept_lines:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 200, 0), 3)
                for (x1, y1, x2, y2, gx, gy) in dropped:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 0, 255), 3)
                if kept_lines or dropped:
                    p = Path("out") / f"_ft2_prev_{fi}_{tid}.jpg"
                    cv2.imwrite(str(p), vis)
                continue
            if kept_lines:
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                (out / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(l for l, _ in kept_lines))
                stats["tiles_pos"] += 1
            elif (dropped and gf >= 0.12) or (gf >= 0.30 and (gframe + tid) % 5 == 0):
                # hard negatives: tiles whose people were all bystanders (bench
                # crowd) + a sparse sample of plain turf tiles
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                (out / "labels" / split / f"{stem}.txt").write_text("")
                stats["tiles_neg"] += 1
        gframe += 1
        if a.preview and stats["frames"] >= a.preview:
            break
        if stats["frames"] % 25 == 0:
            print(f"  {stats['frames']} frames ({fi}/{n_total}) {stats} "
                  f"{time.time()-t0:.0f}s", flush=True)
    cap.release()

    if a.preview:
        print("preview done", stats)
        return
    # copy the uncalibrated clips from the first dataset unchanged
    for split in ("train", "val"):
        for p in (SRC / "images" / split).glob("*.jpg"):
            if not p.stem.startswith(KEEP_PREFIXES):
                continue
            dst = out / "images" / split / p.name
            if not dst.exists():
                shutil.copy2(p, dst)
            lp = SRC / "labels" / split / (p.stem + ".txt")
            if lp.exists():
                (out / "labels" / split / (p.stem + ".txt")).write_bytes(
                    lp.read_bytes())
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: player\n")
    print("DONE", stats, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
