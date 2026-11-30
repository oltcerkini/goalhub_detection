"""PlayerTracker must assign each stable id at most once per frame.

Regression test for the duplicate-id-per-frame bug: two detections re-identifying
to the same lost track (position-only match) used to receive the same stable id.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from player_tracker import PlayerTracker       # noqa: E402


class _Fake:
    def __init__(self, xyxy):
        self.xyxy = np.asarray(xyxy, float)


def test_unique_per_frame():
    t = PlayerTracker()
    # several lost tracks clustered together (would all match the same one)
    seed = [[100, 100, 120, 160], [102, 102, 122, 162],
            [104, 104, 124, 164], [98, 98, 118, 158]]
    t._tracks = {i + 1: {"bbox": np.array(b, float), "missed": 1, "last_frame": 0,
                         "byte_id": i + 1, "appearance": None}
                 for i, b in enumerate(seed)}
    t._next_id = 10
    tracked = _Fake([[100, 100, 120, 160], [101, 101, 121, 161], [103, 103, 123, 163]])
    sids = t._assign_stable_ids(tracked, [100, 101, 102], [None, None, None])
    print("stable ids:", sids)
    assert len(sids) == len(set(sids)), f"duplicate ids within one frame: {sids}"

    # a second frame, same idea, still unique
    t.frame_count = 1
    for sid in t._tracks:
        t._tracks[sid]["missed"] = 1
    tracked2 = _Fake([[100, 100, 120, 160], [101, 101, 121, 161]])
    sids2 = t._assign_stable_ids(tracked2, [200, 201], [None, None])
    print("stable ids f2:", sids2)
    assert len(sids2) == len(set(sids2)), f"duplicate ids within frame 2: {sids2}"
    print("test_tracker_unique_ids: ALL PASS")


if __name__ == "__main__":
    test_unique_per_frame()
