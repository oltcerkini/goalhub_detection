#!/usr/bin/env python3
"""Step 5 analytics from a VR180 track JSON (metre positions).

Reads a vr180_pipeline output (players/ball with pitch_m) and produces:
  - a pitch heatmap image (player-position density, drawn on a real-dimension pitch)
  - per-player distance covered (metres) and the busiest zones
  - a 2-team split by jersey colour (if --video given) + possession (nearest player
    to the ball per frame)
  - a JSON summary

    python stats180.py --track out/_stats_clip.json --cal out/_calib_v2_anchor.json \
        [--video assets/...mkv] [--out out/_stats]

Coordinates: pitch metres, x in [-L/2, L/2] (length), z in [-W/2, W/2] (width).
"""
import argparse
import json
import sys
from collections import defaultdict

import cv2
import numpy as np

DEFAULT_PITCH = {"length": 105.0, "width": 68.0}
GRASS_HUE = (35, 90)      # OpenCV H (0..179) range we treat as grass/jersey-noise


def _pitch_dims(cal):
    d = dict(DEFAULT_PITCH)
    if cal:
        d.update(cal.get("pitch") or {})
    return float(d["length"]), float(d["width"])


# --------------------------------------------------------------------------- #
# pitch drawing + heatmap
# --------------------------------------------------------------------------- #
def draw_pitch(L, Wm, ppm=9):
    cw, ch = int(L * ppm), int(Wm * ppm)
    img = np.zeros((ch, cw, 3), np.uint8)
    img[:] = (58, 120, 42)                              # green
    line = (235, 235, 235)

    def P(x, z):                                        # metres -> canvas
        return int((x + L / 2) * ppm), int((z + Wm / 2) * ppm)

    cv2.rectangle(img, P(-L / 2, -Wm / 2), P(L / 2, Wm / 2), line, 2)
    cv2.line(img, P(0, -Wm / 2), P(0, Wm / 2), line, 2)
    cv2.circle(img, P(0, 0), int(9.15 * ppm), line, 2)
    cv2.circle(img, P(0, 0), 3, line, -1)
    for sx in (-1, 1):
        xg = sx * L / 2
        cv2.rectangle(img, P(xg, -20.16), P(xg - sx * 16.5, 20.16), line, 2)   # penalty box
        cv2.rectangle(img, P(xg, -9.16), P(xg - sx * 5.5, 9.16), line, 2)      # 6-yard
        cv2.rectangle(img, P(xg, -3.66), P(xg - sx * 2.0, 3.66), (200, 200, 255), 2)  # goal
    return img, ppm


def heatmap_over(pitch, ppm, positions, L, Wm, sigma=9, cmap=cv2.COLORMAP_JET):
    if not positions:
        return pitch.copy()
    cw, ch = pitch.shape[1], pitch.shape[0]
    acc = np.zeros((ch, cw), np.float32)
    for x, z in positions:
        if not (np.isfinite(x) and np.isfinite(z)):
            continue
        if abs(x) > L / 2 + 5 or abs(z) > Wm / 2 + 5:
            continue
        cc = int((x + L / 2) * ppm); rr = int((z + Wm / 2) * ppm)
        if 0 <= cc < cw and 0 <= rr < ch:
            acc[rr, cc] += 1
    acc = cv2.GaussianBlur(acc, (0, 0), sigma)
    mx = acc.max()
    if mx <= 0:
        return pitch.copy()
    norm = np.clip(acc / (0.6 * mx), 0, 1)
    col = cv2.applyColorMap((norm * 255).astype(np.uint8), cmap)
    mask = norm > 0.12
    out = pitch.copy()
    out[mask] = (0.55 * col[mask] + 0.45 * pitch[mask]).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- #
# team split by jersey colour
# --------------------------------------------------------------------------- #
def _torso_feature(content, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h = y2 - y1
    if h < 6 or x2 - x1 < 3:
        return None
    ty1, ty2 = y1 + int(0.15 * h), y1 + int(0.55 * h)
    crop = content[max(0, ty1):ty2, max(0, x1):x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = (hh >= GRASS_HUE[0]) & (hh <= GRASS_HUE[1]) & (ss > 50)
    keep = (~grass) & (vv > 35)
    if keep.sum() < 20:
        keep = vv > 35
    if keep.sum() < 10:
        return None
    a = float(lab[..., 1][keep].mean()); b = float(lab[..., 2][keep].mean())
    return (a, b)


def split_teams(track, video):
    """Per-track median jersey colour (Lab a,b) -> KMeans(2). Returns id->team."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return {}, "video open failed"
    W, H = track["image_size"]
    feats = defaultdict(list)
    frames = track["frames"]
    for i, fr in enumerate(frames):
        if i % 8:                       # sample every 8th tracked frame
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, fr["t"] * 1000.0)
        ok, raw = cap.read()
        if not ok:
            continue
        from equirect import normalize_frame
        content, _ = normalize_frame(raw)
        if content.shape[1] != W or content.shape[0] != H:
            content = cv2.resize(content, (W, H), interpolation=cv2.INTER_AREA)
        for p in fr.get("players") or []:
            f = _torso_feature(content, p["bbox"])
            if f is not None:
                feats[p["id"]].append(f)
    cap.release()
    med = {tid: np.median(np.array(v), axis=0) for tid, v in feats.items() if len(v) >= 2}
    if len(med) < 2:
        return {}, "not enough player colour samples"
    ids = list(med)
    X = np.array([med[i] for i in ids], float)
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
        lab = km.labels_
    except Exception as e:              # noqa: BLE001
        # fallback: split by first PCA axis
        m = X - X.mean(0)
        _, _, vt = np.linalg.svd(m, full_matrices=False)
        lab = (m @ vt[0] > 0).astype(int)
        if not np.any(lab):
            return {}, f"team split failed ({e})"
    teams = {ids[i]: int(lab[i]) for i in range(len(ids))}
    c0 = sum(1 for v in teams.values() if v == 0)
    c1 = len(teams) - c0
    bal = min(c0, c1) / max(c0, c1, 1)
    if len(teams) < 12 or bal < 0.4:
        return teams, f"unreliable ({c0} vs {c1}, balance {bal:.2f})"
    return teams, f"ok ({c0} vs {c1})"


# --------------------------------------------------------------------------- #
# stats
# --------------------------------------------------------------------------- #
def distance_covered(track, max_gap_s=0.6, max_speed=12.0):
    """Per-track distance, rejecting teleport jumps (ID switches / mis-association).

    A sprint is <10 m/s; a metre step implying more than max_speed is not the same
    player (track fragmentation), so it is skipped rather than summed."""
    by_id = defaultdict(list)
    for fr in track["frames"]:
        for p in fr.get("players") or []:
            if p.get("pitch_m"):
                by_id[p["id"]].append((fr["t"], p["pitch_m"][0], p["pitch_m"][1]))
    dist, jumps = {}, 0
    for tid, seq in by_id.items():
        seq.sort()
        tot = 0.0
        for (t0, x0, z0), (t1, x1, z1) in zip(seq, seq[1:]):
            dt = t1 - t0
            if not (0 < dt <= max_gap_s):
                continue
            step = float(np.hypot(x1 - x0, z1 - z0))
            if step / dt > max_speed:
                jumps += 1
                continue
            tot += step
        dist[tid] = tot
    return dist, jumps


def possession(track, teams):
    counts = defaultdict(float)
    n = 0
    for fr in track["frames"]:
        ball = fr.get("ball")
        if not ball or not ball.get("pitch_m"):
            continue
        bx, bz = ball["pitch_m"]
        best, bd = None, 1e9
        for p in fr.get("players") or []:
            if not p.get("pitch_m"):
                continue
            d = (p["pitch_m"][0] - bx) ** 2 + (p["pitch_m"][1] - bz) ** 2
            if d < bd:
                bd, best = d, p["id"]
        if best is None:
            continue
        team = teams.get(best, -1)
        counts[team] += 1
        n += 1
    return counts, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--cal", default=None)
    ap.add_argument("--video", default=None, help="for jersey-based team split")
    ap.add_argument("--out", default="out/_stats")
    ap.add_argument("--ppm", type=float, default=9.0)
    a = ap.parse_args()

    track = json.load(open(a.track))
    cal = json.load(open(a.cal)) if a.cal else None
    L, Wm = _pitch_dims(cal)
    print(f"track frames={len(track['frames'])} pitch={L}x{Wm}m "
          f"cal_valid={track.get('calibration_valid')}")

    # gather positions
    pos_all = []
    for fr in track["frames"]:
        for p in fr.get("players") or []:
            if p.get("pitch_m"):
                pos_all.append((p["pitch_m"][0], p["pitch_m"][1]))
    print(f"player ground samples: {len(pos_all)}")

    dist, jumps = distance_covered(track)
    teams, tstat = ({}, "skipped")
    if a.video:
        teams, tstat = split_teams(track, a.video)
    reliable = tstat.startswith("ok")
    if not reliable:
        teams = {}                      # don't report team-based stats if unreliable
    print(f"team split: {tstat}; reliable={reliable}")
    print(f"distance: rejected {jumps} teleport step(s) (ID switches)")

    poss, npf = (possession(track, teams) if reliable else ({}, 0))
    if reliable:
        print(f"possession frames: {npf}  {dict(poss)}")
    else:
        print("possession: skipped (team split unreliable)")

    pitch, ppm = draw_pitch(L, Wm, a.ppm)
    heat = heatmap_over(pitch, ppm, pos_all, L, Wm)
    # title bar
    total_m = sum(dist.values())
    cv2.putText(heat, f"PLAYER HEATMAP  ({len(track['frames'])} frames, "
                f"{len(pos_all)} samples)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(heat, f"PLAYER HEATMAP  ({len(track['frames'])} frames, "
                f"{len(pos_all)} samples)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 1, cv2.LINE_AA)

    # per-team heatmaps if we have teams
    tiles = [heat]
    if teams:
        for team in sorted(set(teams.values())):
            tpos = [(p["pitch_m"][0], p["pitch_m"][1]) for fr in track["frames"]
                    for p in (fr.get("players") or [])
                    if p.get("pitch_m") and teams.get(p["id"]) == team]
            th = heatmap_over(pitch, ppm, tpos, L, Wm)
            cv2.putText(th, f"TEAM {team}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(th, f"TEAM {team}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(th)
    montage = np.hstack(tiles)
    cv2.imwrite(a.out + "_heatmap.jpg", montage, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # top movers
    ranked = sorted(dist.items(), key=lambda kv: -kv[1])
    print("top movers (m):", [(tid, round(d)) for tid, d in ranked[:8]])
    summary = {
        "frames": len(track["frames"]), "samples": len(pos_all),
        "pitch_m": [L, Wm], "team_split": tstat,
        "teams": {str(k): v for k, v in teams.items()},
        "possession_frames": npf, "possession": {str(k): v for k, v in poss.items()},
        "distance_total_m": round(total_m, 1),
        "distance_by_player_m": {str(tid): round(d, 1) for tid, d in ranked},
    }
    json.dump(summary, open(a.out + "_summary.json", "w"), indent=1)
    print(f"wrote {a.out}_heatmap.jpg and {a.out}_summary.json; "
          f"total distance {total_m:.0f} m")


if __name__ == "__main__":
    main()
