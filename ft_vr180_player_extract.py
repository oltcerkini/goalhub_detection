"""Build a VR180 tile-domain player dataset by teacher distillation.

The pipeline runs the player detector on perspective tiles (build_grid / fov 60,
1920x1080), not on the raw equirect. So training images must be tiles. Teacher =
the existing yolo26l.pt at NATIVE tile resolution (imgsz=1920, low conf) — higher
recall than the pipeline's 1280px inference. The student learns to match that
recall at 1280px. Held-out val = every 7th sampled frame (distribution-matched).

Handles BOTH clip layouts:
  * equirect content (aspect 1.3..5.0)  -> tile_equirect(content, grid)
  * dual-fisheye SBS (portrait eyes)    -> ray-rendered perspective tiles
    (dual_fisheye.fisheye_tile_maps) in the same fov-60/1920x1080 domain.

Idempotent (skips existing files). Writes datasets/vr180_player_ft + data.yaml.

  python ft_vr180_player_extract.py [--step-s 15] [--imgsz 1920] [--conf 0.05]
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame                 # noqa: E402
from spherical_tiling import build_grid, tile_equirect  # noqa: E402
import dual_fisheye as df                            # noqa: E402

VSPAN_MIN, VSPAN_MAX = 20.0, 180.0
OUT = Path("datasets/vr180_player_ft")


def auto_vspan(w, h):
    return round(float(min(VSPAN_MAX, max(VSPAN_MIN, 180.0 * h / w))), 2)


def grass_frac(img):
    """Grass/turf fraction — wide hue range so dormant/brown winter fields count."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    return float(((h >= 18) & (h <= 100) & (s > 25)).mean())


def clip_tag(path):
    al = "".join(c for c in Path(path).stem if c.isalnum())
    return al[:12] + "_" + al[-6:]


def probe(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    ok, raw = cap.read()
    cap.release()
    if not ok:
        return None
    if df.is_dual_fisheye(raw):
        eye, _ = df.eye_from_raw(raw)
        return {"n": n, "fps": fps, "kind": "fisheye", "eye_shape": eye.shape}
    content, meta = normalize_frame(raw, span=180.0)
    H, W = content.shape[:2]
    return {"n": n, "fps": fps, "kind": "equirect", "region": meta["region"],
            "W": W, "H": H, "vspan": auto_vspan(W, H), "aspect": W / max(1, H)}


def handle_tile(img, stem, split, out, teacher, a, gframe, tid, stats):
    if (out / "images" / split / f"{stem}.jpg").exists():
        return
    gf = grass_frac(img)
    if gf < 0.12:
        return
    r = teacher.predict(img, imgsz=a.imgsz, conf=a.conf, iou=0.6, verbose=False)[0]
    bh, bw = img.shape[:2]
    lines = []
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
            cx, cy = (x1 + x2) / 2.0 / bw, (y1 + y2) / 2.0 / bh
            lines.append(f"0 {cx:.6f} {cy:.6f} {w/bw:.6f} {h/bh:.6f}")
    if lines:
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
        stats["pos"] += 1
    elif gf >= 0.30 and (gframe + tid) % 5 == 0:
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out / "labels" / split / f"{stem}.txt").write_text("")
        stats["neg"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step-s", type=float, default=15.0)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--clips", nargs="*", default=None)
    a = ap.parse_args()

    out = Path(a.out)
    for s in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / s).mkdir(parents=True, exist_ok=True)

    clips = a.clips or (sorted(glob.glob("assets/180Videos/*.mkv"))
                        + sorted(glob.glob("assets/yt_downloads/*.mkv")))
    from ultralytics import YOLO
    teacher = YOLO("yolo26l.pt")

    stats = {"pos": 0, "neg": 0, "frames": 0, "skipped_clips": []}
    gframe = 0
    t_all = time.time()
    for path in clips:
        name = Path(path).name
        info = probe(path)
        if info is None:
            stats["skipped_clips"].append((name[:40], "unreadable"))
            continue
        tag = clip_tag(path)
        step_f = max(1, int(round(a.step_s * info["fps"])))
        cap = cv2.VideoCapture(path)
        n_proc = 0

        if info["kind"] == "equirect" and not (1.3 <= info["aspect"] <= 5.0):
            stats["skipped_clips"].append((name[:40], round(info["aspect"], 2)))
            print(f"SKIP {name[:50]} (odd aspect)", flush=True)
            cap.release(); continue

        if info["kind"] == "equirect":
            W, H, region, vspan = info["W"], info["H"], info["region"], info["vspan"]
            grid = build_grid(180.0, 60.0, vspan)
            print(f"== [equirect] {name[:50]} | {W}x{H} asp={info['aspect']:.2f} "
                  f"vspan={vspan} step={step_f}f tiles={len(grid)}", flush=True)
        else:
            eye_shape = info["eye_shape"]
            maps = [df.fisheye_tile_maps(eye_shape, y, p) for (y, p) in df.tile_grid_dirs()]
            print(f"== [fisheye] {name[:50]} | eye {eye_shape[1]}x{eye_shape[0]} "
                  f"step={step_f}f tiles={len(maps)}", flush=True)

        for fi in range(0, info["n"], step_f):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, raw = cap.read()
            if not ok:
                break
            split = "val" if gframe % 7 == 0 else "train"
            gf_idx = gframe
            gframe += 1
            n_proc += 1
            stats["frames"] += 1
            if info["kind"] == "equirect":
                content, _ = normalize_frame(raw, span=180.0, region=region)
                if content.shape[0] != H or content.shape[1] != W:
                    content = cv2.resize(content, (W, H), interpolation=cv2.INTER_AREA)
                for img, yaw, pitch, fov, tid in tile_equirect(content, grid, 180.0,
                                                               vspan=vspan):
                    handle_tile(img, f"{tag}_{fi:06d}_{tid}", split, out,
                                teacher, a, gf_idx, tid, stats)
            else:
                eye, _ = df.eye_from_raw(raw)
                for tid, m in enumerate(maps):
                    img = df.render_tile(eye, m)
                    handle_tile(img, f"{tag}_{fi:06d}_{tid}", split, out,
                                teacher, a, gf_idx, tid, stats)
        cap.release()
        print(f"   {n_proc} frames; totals pos={stats['pos']} neg={stats['neg']} "
              f"elapsed={time.time()-t_all:.0f}s", flush=True)

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\n"
        "names:\n  0: player\n")
    print("DONE", stats, f"total {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
