"""MotionLayer unit test: a moving box vs a static box on a static background."""
import numpy as np

from motion_layer import MotionLayer


def main():
    W, H = 640, 400
    ml = MotionLayer(W, H, work_w=320)
    rng = np.random.RandomState(0)
    static_box = [60, 120, 110, 220]          # 50x100 static "seated" person
    mx = 380
    mres = {}
    for fi in range(40):
        img = np.full((H, W, 3), 90, np.uint8)
        # textured background (so LK has features)
        tex = rng.randint(60, 120, (H // 8 + 1, W // 8 + 1, 3)).astype(np.uint8)
        img[0:H:8, 0:W:8] = tex[:len(range(0, H, 8)), :len(range(0, W, 8))]
        # static person: constant texture
        img[static_box[1]:static_box[3], static_box[0]:static_box[2]] = (130, 120, 200)
        # moving person: 8 px/frame to the right
        moving_box = [mx, 140, mx + 44, 240]
        img[moving_box[1]:moving_box[3], moving_box[0]:moving_box[2]] = (40, 190, 240)
        tracks = [{"id": 1, "bbox": static_box}, {"id": 2, "bbox": moving_box}]
        mres = ml.update(img, fi, tracks, fps=30.0)
        mx += 8
    s1, s2 = mres[1], mres[2]
    print("static:", s1, "moving:", s2)
    assert s1["static"] and s1["static_confirmed"], s1
    assert not s2["static"] and not s2["static_confirmed"], s2
    assert s2["speed"] > 50.0, s2
    print("PASS: motion layer")


if __name__ == "__main__":
    main()
