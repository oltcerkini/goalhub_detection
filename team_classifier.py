"""Team classifier — clusters players into exactly 2 teams by jersey colour.

Collects per-frame mean kit colours per player (torso pixels, excluding pitch
grass and deep shadow), takes the MEDIAN across frames per player, and runs one
KMeans(2) over [mean BGR, luminance contrast]. Strongly chromatic non-team kits
(referee yellow, keeper red/cyan/lime) are flagged "Other" by hue rule instead
of being forced into a team.

Validated on 75 hand-labelled tracks from 3 VR180 windows (scripts/team_eval.py):
0.64 -> 0.89 agreement (teams 48/54, referee/keeper 19/22).
"""

import numpy as np
from collections import defaultdict
from sklearn.cluster import KMeans

RATIO_W = 50.0        # weight of the luminance-contrast feature (p85/p15)


def is_other_kit(hsv):
    """Strongly chromatic hue typical of referees (yellow) or keepers
    (red / cyan / lime) — a colour distinct from ordinary team kits."""
    h, s, v = (int(x) for x in hsv)
    yellow = 14 <= h <= 42 and s >= 55 and v >= 75
    cyan = 82 <= h <= 102 and s >= 75 and v >= 70
    red = ((h <= 12 or h >= 165) and s >= 65 and v >= 65) or \
          (12 < h <= 22 and s >= 120 and v < 80)
    return bool(yellow or cyan or red)


class TeamClassifier:
    """Classifies tracked players into 2 teams (+ "Other" for refs/keepers).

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
        # Per-frame: frame_idx -> {track_id -> mean_bgr}; luminance contrast
        # (p15, p85) of the same kit pixels lives in _lum_data.
        self._frame_data = {}
        self._med_data = {}
        self._lum_data = {}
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
        raw_bgr = torso.reshape(-1, 3).astype(np.float32)
        raw_hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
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
        kit_idx = np.flatnonzero(keep)
        if len(kit_idx) > 200:
            # deterministic subsample (stable re-clusters; was unseeded random)
            keep_idx = kit_idx[np.linspace(0, len(kit_idx) - 1, 200).astype(int)]
        else:
            keep_idx = kit_idx
        self._frame_data[frame_idx][track_id] = bgr[keep_idx].mean(axis=0)   # BGR mean

        # Hue + luminance contrast from raw (un-gamma'd) kit pixels, same mask
        # rule as the colour sampling — used for the Other rule and the cluster.
        rh, rs, rv = raw_hsv[:, 0], raw_hsv[:, 1], raw_hsv[:, 2]
        rkeep = ~((rh >= 30) & (rh <= 95) & (rs > 45)) & (rv > 45)
        if int(rkeep.sum()) >= 5:
            rkit = raw_bgr[rkeep]
            self._med_data.setdefault(frame_idx, {})[track_id] = np.median(rkit, axis=0)
            lum = rkit @ np.array([0.114, 0.587, 0.299], np.float32)
            self._lum_data.setdefault(frame_idx, {})[track_id] = (
                float(np.percentile(lum, 15)), float(np.percentile(lum, 85)))

    def cluster(self):
        """Median kit colour (BGR) + luminance contrast per track. Chromatic
        non-team kits -> "Other". Remaining tracks -> KMeans(2) (no hue-wrap, so
        a white kit separates from a coloured one). Team colours are oriented by
        luminance so the mapping is stable across re-clusters (no flicker)."""
        import cv2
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

        ratios = {}
        for tid in tids:
            rr = []
            for tracks in self._lum_data.values():
                if tid in tracks:
                    p15, p85 = tracks[tid]
                    rr.append(p85 / max(p15, 1.0))
            ratios[tid] = float(np.median(rr)) if rr else 1.0

        other = set()
        for tid in tids:
            meds = [tracks[tid] for tracks in self._med_data.values() if tid in tracks]
            if not meds:
                continue
            med = np.median(np.array(meds), axis=0)
            hsv = cv2.cvtColor(np.uint8([[np.clip(med, 0, 255)]]),
                               cv2.COLOR_BGR2HSV)[0][0]
            if is_other_kit(hsv):
                other.add(tid)

        data_tids = [t for t in tids if t not in other]
        labels = {t: "Other" for t in other}
        if len(data_tids) >= 2:
            data = np.array([np.concatenate([feats[t], [RATIO_W * ratios[t]]])
                             for t in data_tids], float)
            km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(data)
            centers = km.cluster_centers_
            lum = centers[:, :3].sum(axis=1)                    # brightness
            order = np.argsort(lum)                             # dimmer = Team A (stable)
            team_of = {int(order[0]): "Team A", int(order[1]): "Team B"}
            for i, tid in enumerate(data_tids):
                labels[tid] = team_of[int(km.labels_[i])]
        self._labels = labels
        na = sum(v == "Team A" for v in labels.values())
        nb = sum(v == "Team B" for v in labels.values())
        no = sum(v == "Other" for v in labels.values())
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
