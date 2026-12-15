"""Build a VR180-only ball fine-tune dataset from the VR180 match clips.

Positives: frames where the temporal lock-on tracker is confidently following a
moving ball on the pitch (same auto-label logic as auto_label_ball.py, kind=180).
Negatives: frames captured while searching (empty label) — crowd, boards, feet.
Also mines hard-negative static lookalikes: high-conf ball-sized candidates that
do not move are saved as empty-label crops.

VR180-only (no SoccerNet broadcast patches — those dominated and degraded the
prior fine-tune). Held-out val = every 7th emitted sample.

  python ft_vr180_ball_extract.py [--segs-per-clip 2] [--dur 40]
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
import ultralytics                                  # noqa: E402
from ball_lockon import BallLockOn                  # noqa: E402
from equirect import normalize_frame                # noqa: E402
from spherical_tiling import pitch_polygon_from_trace  # noqa: E402

OUT = Path("datasets/vr180_ball_ft")
SAVE_W = 2048
BOX = 14.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--segs-per-clip", type=int, default=2)
    ap.add_argument("--dur", type=float, default=40.0)
    ap.add_argument("--per-seg", type=int, default=25)
    ap.add_argument("--emit_hz", type=float, default=1.0)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--trace", default=None, help="pitch trace JSON (pitch ROI)")
    ap.add_argument("--region", type=int, nargs=4, default=None,
                    help="content crop [x y w h] (pin to the trace frame)")
    ap.add_argument("--min_move", type=float, default=12.0,
                    help="px the ball must have moved over >=0.45 s (kills jitter/static)")
    ap.add_argument("--save-neg", action="store_true",
                    help="also emit empty-label frames while searching (default off)")
    ap.add_argument("--auto-roi", action="store_true",
                    help="derive the pitch polygon from the grass colour (no trace needed)")
    a = ap.parse_args()

    out = Path(a.out)
    for s in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / s).mkdir(parents=True, exist_ok=True)
    clips = a.clips or (sorted(glob.glob("assets/180Videos/*.mkv"))
                        + sorted(glob.glob("assets/yt_downloads/*.mkv")))
    model = ultralytics.YOLO("ball_detector_yolo26m.pt")

    n_pos = n_neg = gframe = 0
    t0 = time.time()
    for path in clips:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur_total = n / fps
        cap.set(cv2.CAP_PROP_POS_MSEC, min(60.0, dur_total * 0.1) * 1000)
        ok, raw = cap.read()
        if not ok:
            cap.release(); continue
        c0, meta = normalize_frame(raw, span=180.0, region=a.region)
        fisheye_shift = None
        if meta.get("fisheye"):
            import dual_fisheye as _df
            fisheye_shift = _df.clip_pitch_shift(path)
            if fisheye_shift is not None:
                c0, meta = normalize_frame(raw, span=180.0, region=a.region,
                                           fisheye_shift=fisheye_shift)
        region = meta["region"]
        H, W = c0.shape[:2]
        if W / max(1, H) < 1.3 or W / max(1, H) > 5.0:
            print("SKIP odd aspect", Path(path).name[:40], round(W / max(1, H), 2), flush=True)
            cap.release(); continue
        tag = "".join(c for c in Path(path).stem if c.isalnum())
        tag = tag[:10] + "_" + tag[-5:]
        poly = None
        if a.trace:
            import json as _json
            poly = pitch_polygon_from_trace(_json.load(open(a.trace)), W, H)
        elif a.auto_roi:
            from spherical_tiling import grass_roi_polygon
            poly = grass_roi_polygon(c0, hue=(18, 100))
        def _in_poly(x, y):
            if poly is None:
                return True
            return cv2.pointPolygonTest(poly.astype(np.float32),
                                        (float(x), float(y)), True) >= 0.0
        cfilt = (lambda x, y: cv2.pointPolygonTest(
            poly.astype(np.float32), (float(x), float(y)), True) >= -10.0)             if poly is not None else None
        print(f"== {Path(path).name[:50]} {W}x{H} segs={a.segs_per_clip} "
              f"poly={'Y' if poly is not None else 'N'}", flush=True)
        for si in range(a.segs_per_clip):
            start = 60.0 + si * max(60.0, (dur_total * 0.8) / a.segs_per_clip)
            if start + a.dur > dur_total:
                break
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
            lock = BallLockOn(model, W, H, pitch_poly=poly, win=260, up=3.0,
                              imgsz=1024, track_gate=90.0, candidate_filter=cfilt)
            fidx = int(round(start * fps))
            end_f = int(round((start + a.dur) * fps))
            step = max(1, int(round(fps / 12.0)))
            emit_every = max(1, int(round(fps / a.emit_hz)))
            scan_buf, scan_times, acq_attempts = [], [], 0
            recent, emitted, neg_cd = [], 0, 0

            def save(frame, x=None, y=None, kind="pos"):
                nonlocal gframe, n_pos, n_neg
                sp = "val" if gframe % 7 == 0 else "train"
                gframe += 1
                sc = SAVE_W / frame.shape[1]
                im = cv2.resize(frame, (SAVE_W, int(round(frame.shape[0] * sc)))) \
                    if sc != 1.0 else frame
                stem = f"{tag}_s{si}_{fidx:06d}"
                cv2.imwrite(str(out / "images" / sp / (stem + ".jpg")), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                if kind == "pos" and x is not None and y is not None:
                    n_pos += 1
                    with open(out / "labels" / sp / (stem + ".txt"), "w") as f:
                        f.write(f"0 {x/W:.6f} {y/H:.6f} {BOX/W:.6f} {BOX/H:.6f}\n")
                else:
                    n_neg += 1
                    (out / "labels" / sp / (stem + ".txt")).write_text("")

            while fidx < end_f and emitted < a.per_seg:
                ok, raw = cap.read()
                if not ok:
                    break
                if fidx % step:
                    fidx += 1
                    continue
                t = fidx / fps
                frame, _ = normalize_frame(raw, span=180.0, region=region,
                                           fisheye_shift=fisheye_shift)
                if frame.shape[0] != H or frame.shape[1] != W:
                    frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
                if lock.state == "locked":
                    rec = lock.update(t, frame)
                    if rec and rec[4]:
                        x, y = rec[1], rec[2]
                        recent.append((t, x, y))
                        recent = [p for p in recent if p[0] >= t - 2.5]
                        moved = any((t - p[0]) >= 0.45 and
                                    np.hypot(x - p[1], y - p[2]) >= a.min_move
                                    for p in recent)
                        if (rec[3] >= a.conf and fidx % emit_every == 0
                                and y >= 0.33 * H and moved and _in_poly(x, y)):
                            save(frame, x, y, "pos")
                            emitted += 1
                    elif a.save_neg and neg_cd <= 0:
                        save(frame, kind="neg")
                        neg_cd = int(fps * 4)
                else:
                    if not scan_times or t - scan_times[-1] >= 0.4:
                        scan_buf.append(frame); scan_times.append(t)
                    if len(scan_buf) >= 5 and acq_attempts < 8:
                        seed = lock.acquire(scan_buf, scan_times)
                        acq_attempts += 1
                        scan_buf, scan_times = [], []
                        if seed is None:
                            fidx += int(fps * 0.5)
                    if a.save_neg and neg_cd <= 0:
                        save(frame, kind="neg")
                        neg_cd = int(fps * 4)
                neg_cd -= 1
                fidx += 1
            print(f"   seg{si} start={start:.0f}s emitted={emitted}", flush=True)
        cap.release()
        print(f"   totals pos={n_pos} neg={n_neg} elapsed={time.time()-t0:.0f}s", flush=True)

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: ball\n")
    print("DONE pos", n_pos, "neg", n_neg, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
