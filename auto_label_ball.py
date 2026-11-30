#!/usr/bin/env python3
"""Auto-label ball frames from video using the temporal lock-on tracker.

The single-frame detector is unreliable at ~10 px, but the temporal tracker
(zoom scan to acquire + dense local follow) follows the ball well in open play.
We use ITS track as the label, then emit ball-centred frames + YOLO boxes.

    python auto_label_ball.py --video <mp4|mkv> --start 300 --dur 40 \
        --tag tactical01 --out ball_autolabel [--kind tactical|180] [--per-seg 80]

Writes <out>/images/<tag>/f####.jpg and <out>/labels/<tag>/f####.txt, plus a
verification montage <out>/_check_<tag>.jpg.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
import ultralytics                       # noqa: E402
from ball_lockon import BallLockOn        # noqa: E402
from equirect import normalize_frame      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=40.0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="ball_autolabel")
    ap.add_argument("--kind", choices=["tactical", "180"], default="tactical")
    ap.add_argument("--per-seg", type=int, default=80, help="max frames emitted")
    ap.add_argument("--emit_hz", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--box", type=float, default=14.0)
    ap.add_argument("--ymin", type=float, default=0.33,
                    help="reject candidates above this frame fraction (ad boards/stands)")
    ap.add_argument("--min_move", type=float, default=2.0,
                    help="px the point must move over ~0.5s (rejects static lookalikes)")
    a = ap.parse_args()

    model = ultralytics.YOLO("ball_detector_yolo26m.pt")
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if a.kind == "180":
        cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000.0)
        ok, raw = cap.read()
        if not ok:
            print("read fail"); return
        content, _ = normalize_frame(raw)
        W, H = content.shape[1], content.shape[0]
    else:
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{a.video} {a.kind} {W}x{H} fps={fps} seg={a.start}+{a.dur}s")

    step = max(1, int(round(fps / 12.0)))          # sample ~12 fps for tracking
    lock = BallLockOn(model, W, H, pitch_poly=None, win=260, up=3.0, imgsz=1024,
                      track_gate=90.0)

    out_img = Path(a.out) / "images" / a.tag
    out_lbl = Path(a.out) / "labels" / a.tag
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000.0)
    fidx = int(round(a.start * fps))
    end_f = int(round((a.start + a.dur) * fps))
    emit_every = max(1, int(round(fps / a.emit_hz)))

    scan_buf, scan_times = [], []
    acq_attempts = 0
    n_emit = 0
    checks = []
    recent = []                      # (t, x, y) of detected points, for motion gate
    while fidx < end_f and n_emit < a.per_seg:
        ok, raw = cap.read()
        if not ok:
            break
        if (fidx) % step:
            fidx += 1
            continue
        t = fidx / fps
        if a.kind == "180":
            frame, _ = normalize_frame(raw)
        else:
            frame = raw
        if lock.state == "locked":
            rec = lock.update(t, frame)
            if rec and rec[4]:
                x, y = rec[1], rec[2]
                recent.append((t, x, y))
                recent = [p for p in recent if p[0] >= t - 1.0]
                # motion gate: must have MOVED over the last ~0.5 s (rejects static
                # lookalikes like an ad-board "0"); pitch-region gate: on the grass.
                moved = any(abs(p[0] - (t - 0.5)) < 0.30 and
                            np.hypot(x - p[1], y - p[2]) >= a.min_move for p in recent)
                if (rec[3] >= a.conf and (fidx % emit_every == 0)
                        and y >= a.ymin * H and moved):
                    name = f"{a.tag}_f{fidx:06d}"
                    cv2.imwrite(str(out_img / (name + ".jpg")), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                    with open(out_lbl / (name + ".txt"), "w") as f:
                        f.write(f"0 {x/W:.6f} {y/H:.6f} {a.box/W:.6f} {a.box/H:.6f}\n")
                    n_emit += 1
                    if len(checks) < 6:
                        checks.append((frame.copy(), x, y))
        else:
            if not scan_times or t - scan_times[-1] >= 0.4:
                scan_buf.append(frame); scan_times.append(t)
            if len(scan_buf) >= 5 and acq_attempts < 6:
                seed = lock.acquire(scan_buf, scan_times)
                acq_attempts += 1
                scan_buf, scan_times = [], []
                if seed is None:
                    # skip ahead a little and retry
                    fidx += int(fps * 1.0)
        fidx += 1
    cap.release()
    print(f"emitted {n_emit} label(s) for {a.tag}")

    # verification montage
    if checks:
        tiles = []
        for frame, x, y in checks:
            r = a.box * 4
            x0 = int(max(0, x - r)); y0 = int(max(0, y - r))
            crop = frame[y0:y0 + int(2 * r), x0:x0 + int(2 * r)].copy()
            cv2.rectangle(crop, (int(x - x0 - a.box / 2), int(y - y0 - a.box / 2)),
                          (int(x - x0 + a.box / 2), int(y - y0 + a.box / 2)), (0, 0, 255), 1)
            crop = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_CUBIC)
            tiles.append(crop)
        cv2.imwrite(str(Path(a.out) / f"_check_{a.tag}.jpg"), np.hstack(tiles),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("wrote", Path(a.out) / f"_check_{a.tag}.jpg")


if __name__ == "__main__":
    main()
