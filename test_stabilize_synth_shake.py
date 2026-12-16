"""Synthetic shake test: apply known jitter to a steady frame, then check
- estimate_rotation recovers the frame-to-frame rotation,
- Stabilizer180 removes the jitter (stabilized back to the clean frame),
- measure_shake flags a jittered video as shaky and a clean one as steady."""
import json
import sys

import cv2
import numpy as np

from stabilize180 import (Stabilizer180, estimate_rotation, euler_from_R,
                          R_from_euler, measure_shake)


def main():
    j = json.load(open("out/_demo_goal_track.json", encoding="utf-8"))
    rx, ry, rw, rh = j["region"]
    span, vspan = j["span_deg"], j["vspan_deg"]
    cap = cv2.VideoCapture(j["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30588)
    ok, raw = cap.read()
    cap.release()
    assert ok
    base = raw[ry:ry + rh, rx:rx + rw]
    base = cv2.resize(base, (rw // 2, rh // 2))       # 1697x801 for speed
    H, W = base.shape[:2]

    fps = 24.0
    n = 60
    st = Stabilizer180(W, H, span, vspan)
    frames = []
    for i in range(n):
        t = i / fps
        yaw = 0.8 * np.sin(2 * np.pi * 1.5 * t) + 0.15 * np.sin(2 * np.pi * 5 * t)
        pitch = 0.5 * np.sin(2 * np.pi * 2.0 * t + 0.7)
        roll = 0.3 * np.sin(2 * np.pi * 1.0 * t + 0.3)
        st.R_abs = R_from_euler(yaw, pitch, roll)
        frames.append(st.warp(base))

    # 1) estimator recovers the applied step rotation
    ra = R_from_euler(0.8 * np.sin(2 * np.pi * 1.5 * 10 / 24)
                      + 0.15 * np.sin(2 * np.pi * 5 * 10 / 24),
                      0.5 * np.sin(2 * np.pi * 2.0 * 10 / 24 + 0.7),
                      0.3 * np.sin(2 * np.pi * 1.0 * 10 / 24 + 0.3))
    rb = R_from_euler(0.8 * np.sin(2 * np.pi * 1.5 * 11 / 24)
                      + 0.15 * np.sin(2 * np.pi * 5 * 11 / 24),
                      0.5 * np.sin(2 * np.pi * 2.0 * 11 / 24 + 0.7),
                      0.3 * np.sin(2 * np.pi * 1.0 * 11 / 24 + 0.3))
    res = estimate_rotation(frames[10], frames[11], span, vspan, down=1)
    assert res is not None, "no estimate on synthetic jitter"
    R_true_step = rb.T @ ra      # frame_j coords = R_j^-1 R_i frame_i coords
    err = np.degrees(np.arccos(np.clip((np.trace(res["R"].T @ R_true_step) - 1) / 2,
                                       -1, 1)))
    print(f"step rotation recovery err {err:.3f} deg (inl {res['inliers']}/{res['matches']})")
    assert err < 0.1, err

    # 2) stabilizer undoes the jitter
    st2 = Stabilizer180(W, H, span, vspan)
    st2.anchor(frames[0])
    for f in frames[1:]:
        out, info = st2.update(f)
    m = 60
    d_before = np.abs(frames[-1][m:-m, m:-m].astype(np.float32)
                      - frames[0][m:-m, m:-m].astype(np.float32)).mean()
    d_after = np.abs(out[m:-m, m:-m].astype(np.float32)
                     - frames[0][m:-m, m:-m].astype(np.float32)).mean()
    print(f"last frame vs first: before {d_before:.2f} -> after {d_after:.2f}")
    assert d_after < d_before * 0.35, (d_before, d_after)

    # 3) measure_shake flags the jittered video and passes the clean one
    for name, seq in (("_synth_shaky.mp4", frames), ("_synth_clean.mp4", [base] * n)):
        path = "out/" + name
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        for f in seq:
            wr.write(f)
        wr.release()
        r = measure_shake(path, span=span, vspan=vspan, region=[0, 0, W, H],
                          frames=30)
        print(name, {k: r[k] for k in ("shaky", "jitter_std", "max_step")})
        if "shaky" in name:
            assert r["shaky"], r
        else:
            assert not r["shaky"], r
    print("PASS: synthetic shake test")


if __name__ == "__main__":
    main()
