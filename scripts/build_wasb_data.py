"""Build play-view frame sequences with ball GT for WASB-style heatmap training.

For each real window with a validated ball trail, render the pipeline's play-view
crop (42 deg FOV, 1280x720) with a smoothed follow camera aimed at the ball (else
the previous aim), and store per-frame ball positions in view px.

Output: datasets/wasb_playview/
  frames/<seq>/<idx:05d>.jpg      1280x720 crops (consecutive frames)
  gt.json                         {seq: {"gt": {local_idx: [x,y] | null}, "span":...}}
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "calib")
from equirect import normalize_frame  # noqa: E402
from spherical_projection import equirect_to_perspective  # noqa: E402
from ft_vr180_player_extract3 import equipx_to_view  # noqa: E402
import dual_fisheye as _df  # noqa: E402

ZFOV, ZW, ZH = 42.0, 1280, 720
ALPHA = 0.18
PASC_VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
              "2nd Half - VR180 [M_9XLrqoXdM].mkv")


def render_seq(out, seq, video, fidx_list, gt_eq, span, vspan, region, shift,
               players_by_fidx):
    d = out / "frames" / seq
    d.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    yaw = pitch = None
    gt_view = {}
    for i, fidx in enumerate(fidx_list):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, raw = cap.read()
        if not ok:
            break
        if shift is not None:
            content, _ = normalize_frame(raw, span=span, fisheye_shift=shift)
        else:
            content, _ = normalize_frame(raw, span=span, region=region)
        H, W = content.shape[:2]
        gt = gt_eq.get(fidx)
        if gt is not None:
            tx, ty = gt
        else:
            pls = players_by_fidx.get(fidx, [])
            if pls:
                tx = float(np.median([(p["bbox"][0] + p["bbox"][2]) / 2
                                      for p in pls]))
                ty = float(np.median([p["bbox"][3] for p in pls]))
            elif yaw is not None:
                tx = (yaw / span + 0.5) * W
                ty = (0.5 - (pitch + 4.0) / vspan) * H
            else:
                tx, ty = W * 0.5, H * 0.55
        tyaw = (tx / W - 0.5) * span
        tpitch = float(np.clip((0.5 - ty / H) * vspan - 4.0, -58.0, 8.0))
        if yaw is None:
            yaw, pitch = tyaw, tpitch
        else:
            a = 1.0 - (1.0 - ALPHA) ** (30.0 / 24.0)
            yaw += a * (tyaw - yaw)
            pitch += a * (tpitch - pitch)
        yaw = float(np.clip(yaw, -span / 2.0, span / 2.0))
        pitch = float(np.clip(pitch, -58.0, 8.0))
        view = equirect_to_perspective(content, yaw, pitch, ZFOV, ZW, ZH,
                                       h_span_deg=span, v_span_deg=vspan)
        cv2.imwrite(str(d / f"{i:05d}.jpg"), view,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        if gt is not None:
            vp = equipx_to_view(gt[0], gt[1], yaw, pitch, ZFOV, ZW, ZH, W, H,
                                span, vspan)
            if vp is not None and 0 <= vp[0] < ZW and 0 <= vp[1] < ZH:
                gt_view[str(i)] = [round(vp[0], 1), round(vp[1], 1)]
    cap.release()
    print(seq, "frames", len(fidx_list), "gt in view", len(gt_view), flush=True)
    return {"gt": gt_view, "n": len(fidx_list)}


def main():
    out = Path("datasets/wasb_playview")
    out.mkdir(parents=True, exist_ok=True)
    meta = {}

    # ---- Barca goal window ----
    bj = json.load(open("out/_reg_goal_zoom.json", encoding="utf-8"))
    cal = json.loads(Path("out/_calib_v2_anchor.json").read_text())
    span = float(cal.get("span_deg", 180.0))
    vspan = float(cal.get("vspan_deg", 180.0))
    bframes = {int(f["frame"]): f for f in bj["frames"]}
    bgt = {}
    for tt, x, y, c in (bj.get("ball_lockon_trail") or []):
        if c >= 0.5:
            bgt[int(round(tt * bj["fps"]))] = (float(x), float(y))
    bpls = {k: v.get("players", []) for k, v in bframes.items()}
    fidx_list = sorted(bframes)
    meta["barca_goal"] = render_seq(
        out, "barca_goal", bj["video"], fidx_list, bgt, span, vspan,
        bj.get("region"), None, bpls)

    # ---- PASC pass window ----
    pj = json.load(open("out/_pasc_play.json", encoding="utf-8"))
    pframes = {int(f["frame"]): f for f in pj["frames"]}
    pgt = {int(p[0]): (float(p[1]), float(p[2]))
           for p in (pj.get("ball_trail") or []) if p[3] >= 0.3}
    shift = _df.clip_pitch_shift(PASC_VIDEO)
    ppls = {k: v.get("players", []) for k, v in pframes.items()}
    fidx_list = sorted(pframes)
    meta["pasc_pass"] = render_seq(
        out, "pasc_pass", PASC_VIDEO, fidx_list, pgt, 180.0, 120.0,
        None, shift, ppls)

    (out / "gt.json").write_text(json.dumps(meta, indent=1))
    print("DONE", {k: v["n"] for k, v in meta.items()})


if __name__ == "__main__":
    main()
