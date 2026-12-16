"""Synthetic round-trip test for stabilize180: known rotation -> estimate -> undo."""
import json
import sys

import cv2
import numpy as np

from stabilize180 import (Stabilizer180, estimate_rotation, euler_from_R,
                          R_from_euler)


def main():
    j = json.load(open("out/_demo_goal_track.json", encoding="utf-8"))
    rx, ry, rw, rh = j["region"]
    span, vspan = j["span_deg"], j["vspan_deg"]
    cap = cv2.VideoCapture(j["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30588)
    ok, raw = cap.read()
    cap.release()
    if not ok:
        print("FAIL: cannot read frame")
        return 1
    A = raw[ry:ry + rh, rx:rx + rw]
    # work at 1/2 scale for a quick test
    A = cv2.resize(A, (rw // 2, rh // 2))
    H, W = A.shape[:2]
    print("frame", A.shape, "span", span, "vspan", vspan)

    for yaw, pitch, roll in [(0.8, -0.5, 0.4), (-1.5, 0.6, -0.8),
                             (3.0, 1.0, 1.5)]:
        R_true = R_from_euler(yaw, pitch, roll)
        st = Stabilizer180(W, H, span, vspan, down=1, orb_features=4000)
        st.R_abs = R_true
        B = st.warp(A)                       # B[u] = A[R_true u]
        res = estimate_rotation(A, B, span, vspan, down=1, orb_features=4000)
        if res is None:
            print(f"FAIL: no estimate for {yaw, pitch, roll}")
            return 1
        R_est = res["R"]
        err_deg = np.degrees(np.arccos(np.clip(
            (np.trace(R_est.T @ np.linalg.inv(R_true)) - 1) / 2, -1, 1)))
        print(f"applied yaw={yaw} pitch={pitch} roll={roll}: "
              f"inliers={res['inliers']}/{res['matches']} "
              f"R err={err_deg:.3f} deg  euler_est={tuple(round(v, 3) for v in euler_from_R(R_est))}")

        # undo: feed A then B into the stabilizer -> B' should match A
        st2 = Stabilizer180(W, H, span, vspan, down=1, orb_features=4000)
        out_a, _ = st2.update(A)
        out_b, info = st2.update(B)
        # compare on central region away from border replication
        m = 40
        diff = np.abs(out_b[m:-m, m:-m].astype(np.float32)
                      - A[m:-m, m:-m].astype(np.float32)).mean()
        base = np.abs(B[m:-m, m:-m].astype(np.float32)
                      - A[m:-m, m:-m].astype(np.float32)).mean()
        print(f"  stabilize B->A: mean|diff| {base:.2f} -> {diff:.2f} "
              f"(ok={info['ok']} inl={info['inliers']})")
        if err_deg > 0.1 or diff > base:
            print("FAIL")
            return 1
    print("PASS: stabilize180 synthetic round-trip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
