"""Team classifier — clusters players into exactly 2 teams by jersey colour.

Collects per-frame mean colours per player, then takes the MEDIAN across all
frames for each player (robust to lighting outliers) and runs a single KMeans.
"""

import numpy as np
from collections import defaultdict
from sklearn.cluster import KMeans


class TeamClassifier:
    """Classifies tracked players into exactly 2 teams by jersey colour.

    Labels are neutral ("Team A" / "Team B") since KMeans cluster indices
    are arbitrary. The user picks which team is theirs in the post-processing
    team filter modal (where they can see actual track IDs).
    """

    def __init__(self, min_samples=10, sample_every=5,
                 torso_ratio=(0.15, 0.55), sat_threshold=35,
                 sample_gamma=1.4):
        self.min_samples = min_samples
        self.sample_every = sample_every
        self.torso_ratio = torso_ratio
        self.sat_thresh = sat_threshold
        self.sample_gamma = sample_gamma
        # Per-frame: frame_idx -> {track_id -> mean_hsv}
        self._frame_data = {}
        self._labels = {}

    def sample(self, frame, track_id, bbox, frame_idx):
        """Sample centre-torso kit colour (BGR mean), EXCLUDING pitch grass and
        deep shadow — so white kits are captured too (a saturation mask would drop
        white and break a white-vs-coloured team split)."""
        import cv2
        if frame_idx not in self._frame_data:
            self._frame_data[frame_idx] = {}
        if len(self._frame_data) > 0 and frame_idx % self.sample_every != 0:
            return

        x1, y1, x2, y2 = (int(v) for v in bbox)
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 <= x1 or y2 <= y1:
            return
        tt = y1 + int((y2 - y1) * self.torso_ratio[0])
        tb = y1 + int((y2 - y1) * self.torso_ratio[1])
        if tb <= tt:
            return
        torso = frame[tt:tb, x1:x2]
        if torso.size == 0:
            return
        if self.sample_gamma != 1.0:
            inv = 1.0 / self.sample_gamma
            tbl = np.array([(i / 255.0) ** inv * 255 for i in range(256)], np.uint8)
            torso = cv2.LUT(torso, tbl)

        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        bgr = torso.reshape(-1, 3).astype(np.float32)
        h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        grass = (h >= 30) & (h <= 95) & (s > 45)        # pitch green
        keep = (~grass) & (v > 45)                      # white+coloured kits, no grass/shadow
        if int(keep.sum()) < 5:
            return
        kit = bgr[keep]
        if len(kit) > 200:
            kit = kit[np.random.choice(len(kit), 200, replace=False)]
        self._frame_data[frame_idx][track_id] = kit.mean(axis=0)    # BGR mean

    def cluster(self, outlier_k=2.6, outlier_min=70.0):
        """Median kit colour (BGR) per track -> KMeans(2) (no hue-wrap, so a white
        kit separates from a coloured one). Team colours are oriented by luminance
        so the mapping is stable across re-clusters (no flicker). Strong colour
        outliers become 'Other' (referee/keeper/staff)."""
        track_frames = defaultdict(list)
        for tracks in self._frame_data.values():
            for tid, colour in tracks.items():
                track_frames[tid].append(colour)
        tids = list(track_frames.keys())
        if len(tids) < 2:
            print(f"  TeamClassifier: not enough tracks ({len(tids)} < 2)")
            return
        # drop tracks seen in only one sampled frame — a single noisy sample
        # shouldn't get a hard team label / skew the KMeans centres
        multi = [t for t in tids if len(track_frames[t]) >= 2]
        if len(multi) >= 2:
            tids = multi
        feats = {tid: np.median(np.array(track_frames[tid], float), axis=0) for tid in tids}
        data = np.array([feats[t] for t in tids], float)        # BGR
        km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(data)
        centers = km.cluster_centers_
        lum = centers.sum(axis=1)                               # brightness
        order = np.argsort(lum)                                 # dimmer = Team A (stable)
        team_of = {int(order[0]): "Team A", int(order[1]): "Team B"}
        d = np.linalg.norm(data - centers[km.labels_], axis=1)
        thr = {}
        for c in (0, 1):
            dc = d[km.labels_ == c]
            thr[c] = max(outlier_min, (float(np.median(dc)) * outlier_k) if len(dc) else outlier_min)
        self._labels = {}
        for i, tid in enumerate(tids):
            c = int(km.labels_[i])
            self._labels[tid] = "Other" if d[i] > thr[c] else team_of[c]
        na = sum(v == "Team A" for v in self._labels.values())
        nb = sum(v == "Team B" for v in self._labels.values())
        no = sum(v == "Other" for v in self._labels.values())
        print(f"  TeamClassifier: {na} A, {nb} B, {no} other ({len(tids)} tracks)")

    def get_team(self, track_id):
        return self._labels.get(track_id, "Unknown")

    @property
    def sampled_track_ids(self):
        return {tid for d in self._frame_data.values() for tid in d}

    @property
    def n_sampled_frames(self):
        return len(self._frame_data)

    @property
    def all_labels(self):
        return dict(self._labels)
