"""Team classifier — clusters players into exactly 2 teams by jersey colour.

Collects per-frame median kit colour per player in CIELAB (torso pixels,
excluding pitch turf, skin and deep shadow), takes the MEDIAN across frames per
player, and runs one KMeans(2) over the Lab median. Luminance (L) separates
white vs dark kits cleanly; chroma (a, b) separates coloured kits. Outliers far
from both centres are rejected to "Other". Strongly chromatic non-team kits
(referee yellow, keeper cyan/red/lime) are flagged "Other" by a hue rule.

Validated:
  - Barca 3 windows, 75 hand-labelled tracks (scripts/team_eval.py / replay):
    old BGR+contrast classifier 0.893; Lab classifier measured on the replay.
  - PASC window 664-678 s (replay against white/dark pseudo-GT from the
    track's median Lab): old 0.824 -> new 0.912.
"""

import os

import numpy as np
from collections import defaultdict
from sklearn.cluster import KMeans

OUTLIER_MIN_DIST = 20.0      # Lab units: minimum distance to be an outlier
OUTLIER_SEP_FRAC = 0.65      # ... or this fraction of the A/B centre separation
JERSEY_VOTE_CONF = 0.6       # min CNN softmax prob to cast a jersey vote
JERSEY_MIN_SAMPLES = 10      # only vote on mature tracks (early crops are noisy
                             # and locked PASC t9/t39 wrongly on 1-4 samples)
_JERSEY_LABELS = ("Team A", "Team B", "Other")   # CNN class order: dim, bright, other


def is_other_kit(hsv):
    """Strongly chromatic hue typical of referees (yellow) or keepers
    (red / cyan / lime) — a colour distinct from ordinary team kits."""
    h, s, v = (int(x) for x in hsv)
    yellow = 14 <= h <= 42 and s >= 55 and v >= 75
    cyan = 82 <= h <= 102 and s >= 75 and v >= 70
    red = ((h <= 12 or h >= 165) and s >= 65 and v >= 65) or \
          (12 < h <= 22 and s >= 120 and v < 80)
    return bool(yellow or cyan or red)


def _turf_mask(bgr, hsv):
    """Pitch-turf pixels: green grass OR dormant dry/brown grass.

    The green-only hue band misses winter grass (hue ~20-30); its pixels then
    read as 'yellow' and flood the referee-hue rule with false 'Other' labels
    (measured on the PASC daylight clips: 30/41 tracks Other).  Dry turf is
    green-dominant (G >= B+8, R >= B+2), saturated and mid-bright; white kits
    (low sat) and dark kits (low value) fail the rule and stay kit pixels.
    """
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    b, g, r = bgr[:, 0], bgr[:, 1], bgr[:, 2]
    green = (h >= 30) & (h <= 95) & (s > 45)
    # mid-bright v<190 keeps bright yellow reference/keeper kits (v~200+),
    # which share the dry-grass hue, out of the turf mask
    dry = (g >= b + 8) & (r >= b + 2) & (s > 55) & (v > 75) & (v < 190)
    return green | dry


class TeamClassifier:
    """Classifies tracked players into 2 teams (+ "Other" for refs/keepers).

    Labels are neutral ("Team A" / "Team B") since KMeans cluster indices
    are arbitrary. The user picks which team is theirs in the post-processing
    team filter modal (where they can see actual track IDs).

    Stability: once a cluster model exists, every sampled frame also votes for
    its track's team by nearest centre / Other hue rule, so a new or re-id'd
    track (track ids fragment constantly) is labelled within a couple of
    samples instead of staying "Unknown" until the next re-cluster. Re-clusters
    keep the old Team A/B naming by matching centres (luminance ordering is the
    first-cluster / fallback rule), and a track's existing label only flips if
    its own votes clearly support the new side (hysteresis). A track's label
    only locks after the second global cluster — early clusters can be biased
    by a handful of tracks/spectators, and locking on them poisoned the labels
    on the PASC clip (white and dark kits mixed across Team A/B).
    """

    def __init__(self, min_samples=10, sample_every=5,
                 torso_ratio=(0.15, 0.50), sat_threshold=35,
                 sample_gamma=1.0, jersey_evidence=None):
        self.min_samples = min_samples
        self.sample_every = sample_every
        self.torso_ratio = torso_ratio
        self.sat_thresh = sat_threshold
        self.sample_gamma = sample_gamma
        # cross-clip jersey CNN evidence (multi-clip fine-tune; GH_JERSEY_EVIDENCE)
        if jersey_evidence is None:
            jersey_evidence = os.environ.get("GH_JERSEY_EVIDENCE", "1") != "0"
        self._jersey = None
        if jersey_evidence:
            try:
                from jersey_net import get_model
                self._jersey = get_model()
            except Exception:                        # noqa: BLE001
                self._jersey = None
        # Per-frame: frame_idx -> {track_id -> median Lab of kit pixels}.
        # `_med_data` keeps the raw median BGR (hue rule for Other kits).
        self._frame_data = {}
        self._med_data = {}
        self._jersey_data = {}       # frame_idx -> {tid -> CNN probs (3,)}
        self._labels = {}
        self._centers = None            # (2,3) Lab KMeans centres
        self._center_names = None       # cluster index -> "Team A"/"Team B"
        self._sep = None                # distance between the two centres (Lab)
        self._votes = defaultdict(lambda: defaultdict(int))   # tid -> {label: n}
        self._locked = {}               # tid -> label, once evidence is decisive
        self._other_common = False      # Other-hue shared by many tracks = a team kit
        self._n_clusters = 0
        # prescan: samples across the whole video before the main pass so the team
        # colour model is learned up front and stays fixed (stable labels)
        self._pre_feats = []
        self._pre_meds = []
        self._prescan_done = False

    def _torso_feature(self, frame, bbox):
        """Kit-colour feature of one torso box: [L, 1.5a, 1.5b, gamma-BGR] + raw
        median BGR (hue rule). Same masks as sample(); used by the prescan."""
        import cv2
        x1, y1, x2, y2 = (int(v) for v in bbox)
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 - x1 < 2 or y2 - y1 < 4:
            return None, None
        tt = y1 + int((y2 - y1) * self.torso_ratio[0])
        tb = y1 + int((y2 - y1) * self.torso_ratio[1])
        if tb <= tt:
            return None, None
        torso = frame[tt:tb, x1:x2]
        if torso.size == 0:
            return None, None
        raw_bgr = torso.reshape(-1, 3).astype(np.float32)
        raw_hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        h, s, v = raw_hsv[:, 0], raw_hsv[:, 1], raw_hsv[:, 2]
        grass = _turf_mask(raw_bgr, raw_hsv)
        skin = (h <= 25) & (s > 40) & (s < 160) & (v > 95)
        keep = (~grass) & (~skin) & (v > 45) & (lab[:, 0] > 25)
        if int(keep.sum()) < 4:
            return None, None
        kit_idx = np.flatnonzero(keep)
        if len(kit_idx) > 200:
            keep_idx = kit_idx[np.linspace(0, len(kit_idx) - 1, 200).astype(int)]
        else:
            keep_idx = kit_idx
        labm = np.median(lab[keep_idx], axis=0)
        inv = 1.0 / 1.4
        tbl = np.array([(i / 255.0) ** inv * 255 for i in range(256)], np.uint8)
        gtorso = cv2.LUT(torso, tbl)
        ghsv = cv2.cvtColor(gtorso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        gk = ~((ghsv[:, 0] >= 30) & (ghsv[:, 0] <= 95) & (ghsv[:, 1] > 45)) \
            & (ghsv[:, 2] > 45)
        gidx = np.flatnonzero(gk)
        if len(gidx) > 200:
            gidx = gidx[np.linspace(0, len(gidx) - 1, 200).astype(int)]
        obgr = (gtorso.reshape(-1, 3).astype(np.float32)[gidx].mean(axis=0)
                if len(gidx) else np.zeros(3, np.float32))
        feat = np.concatenate([[labm[0], 1.5 * labm[1], 1.5 * labm[2]], obgr])
        rkeep = ~((h >= 30) & (h <= 95) & (s > 45)) & (v > 45)
        med = (np.median(raw_bgr[rkeep], axis=0) if int(rkeep.sum()) >= 5 else None)
        return feat, med

    def prescan_sample(self, frame, bbox):
        feat, med = self._torso_feature(frame, bbox)
        if feat is not None:
            self._pre_feats.append(feat)
            self._pre_meds.append(med)

    def prescan_fit(self):
        """Fit the 2-team colour model from the prescan samples and FREEZE it
        (later live samples vote against these fixed centres; cluster() becomes a
        no-op so labels never change because the model moved)."""
        import cv2
        if len(self._pre_feats) < 12:
            return False
        feats = np.array(self._pre_feats, float)
        other, loose = [], 0
        for i, m in enumerate(self._pre_meds):
            if m is None:
                continue
            hsv = cv2.cvtColor(np.uint8([[np.clip(m, 0, 255)]]),
                               cv2.COLOR_BGR2HSV)[0][0]
            if is_other_kit(hsv):
                loose += 1
                other.append(i)
        keep = np.ones(len(feats), bool)
        # a hue shared by half the samples is a TEAM KIT / dry-grass pollution,
        # not a referee/keeper marker: same rule as live cluster() — without it
        # the live hue rule voted "Other" for almost every PASC track (found
        # 12-23: the votes' colour distance said Team A/B correctly but the
        # polluted medians overrode them)
        self._other_common = loose >= 0.5 * len(feats)
        if not self._other_common and 0 < len(other) < len(feats) - 4:
            keep[other] = False
        data = feats[keep]
        km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(data)
        centers = km.cluster_centers_
        sep = float(np.linalg.norm(centers[0] - centers[1]))
        d = np.linalg.norm(data - centers[km.labels_], axis=1)
        rej = d > max(OUTLIER_MIN_DIST, OUTLIER_SEP_FRAC * sep)
        if rej.any() and int((~rej).sum()) >= 6:
            km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(data[~rej])
            centers = km.cluster_centers_
            sep = float(np.linalg.norm(centers[0] - centers[1]))
        order = np.argsort(centers[:, 0])
        self._centers = np.array(centers, float)
        self._center_names = {int(order[0]): "Team A", int(order[1]): "Team B"}
        self._sep = sep
        self._n_clusters = 2          # locks allowed (model is global, not early noise)
        self._prescan_done = True
        print(f"  TeamClassifier prescan: fit on {int(keep.sum())} samples, "
              f"sep {sep:.0f}, A L={centers[order[0]][0]:.0f} "
              f"B L={centers[order[1]][0]:.0f}")
        return True

    def sample(self, frame, track_id, bbox, frame_idx):
        """Sample centre-torso kit colour (median CIELAB), EXCLUDING pitch
        turf, skin and deep shadow — so white kits are captured too."""
        import cv2
        if self._frame_data and frame_idx % self.sample_every != 0:
            return
        x1, y1, x2, y2 = (int(v) for v in bbox)
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 - x1 < 2 or y2 - y1 < 4:
            return
        tt = y1 + int((y2 - y1) * self.torso_ratio[0])
        tb = y1 + int((y2 - y1) * self.torso_ratio[1])
        if tb <= tt:
            return
        torso = frame[tt:tb, x1:x2]
        if torso.size == 0:
            return
        if self._jersey is not None:
            try:
                self._jersey_data.setdefault(frame_idx, {})[track_id] = \
                    self._jersey.probs(torso)
            except Exception:                        # noqa: BLE001
                pass
        raw_bgr = torso.reshape(-1, 3).astype(np.float32)
        raw_hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        h, s, v = raw_hsv[:, 0], raw_hsv[:, 1], raw_hsv[:, 2]
        grass = _turf_mask(raw_bgr, raw_hsv)            # green or dry/brown turf
        skin = (h <= 25) & (s > 40) & (s < 160) & (v > 95)
        keep = (~grass) & (~skin) & (v > 45) & (lab[:, 0] > 25)
        if int(keep.sum()) < 4:
            return
        kit_idx = np.flatnonzero(keep)
        if len(kit_idx) > 200:
            # deterministic subsample (stable re-clusters; was unseeded random)
            keep_idx = kit_idx[np.linspace(0, len(kit_idx) - 1, 200).astype(int)]
        else:
            keep_idx = kit_idx
        labm = np.median(lab[keep_idx], axis=0)
        # second half of the feature: mean gamma-corrected BGR over the green-only
        # mask (the old classifier's feature; keeps its Barca team separation)
        inv = 1.0 / 1.4
        tbl = np.array([(i / 255.0) ** inv * 255 for i in range(256)], np.uint8)
        gtorso = cv2.LUT(torso, tbl)
        ghsv = cv2.cvtColor(gtorso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        gk = ~((ghsv[:, 0] >= 30) & (ghsv[:, 0] <= 95) & (ghsv[:, 1] > 45)) \
            & (ghsv[:, 2] > 45)
        gidx = np.flatnonzero(gk)
        if len(gidx) > 200:
            gidx = gidx[np.linspace(0, len(gidx) - 1, 200).astype(int)]
        obgr = (gtorso.reshape(-1, 3).astype(np.float32)[gidx].mean(axis=0)
                if len(gidx) else np.zeros(3, np.float32))
        self._frame_data.setdefault(frame_idx, {})[track_id] = np.concatenate(
            [[labm[0], 1.5 * labm[1], 1.5 * labm[2]], obgr])
        # hue-rule medians: green-pitch + shadow mask only (no dry-turf, no skin —
        # those ate greenish/red keeper and yellow referee kits on Barca)
        rh, rs, rv = raw_hsv[:, 0], raw_hsv[:, 1], raw_hsv[:, 2]
        rkeep = ~((rh >= 30) & (rh <= 95) & (rs > 45)) & (rv > 45)
        if int(rkeep.sum()) >= 5:
            self._med_data.setdefault(frame_idx, {})[track_id] = np.median(
                raw_bgr[rkeep], axis=0)

        # live vote once a cluster model exists (stable labels for new/re-id'd tracks)
        if self._centers is not None:
            self._cast_vote(track_id)

    # ---- live classification (between re-clusters) ------------------------- #
    def _feature_of(self, tid):
        cols = [tracks[tid] for tracks in self._frame_data.values() if tid in tracks]
        if not cols:
            return None
        return np.median(np.array(cols, float), axis=0)

    def _is_other_track(self, tid):
        import cv2
        meds = [tracks[tid] for tracks in self._med_data.values() if tid in tracks]
        if not meds:
            return False
        med = np.median(np.array(meds), axis=0)
        hsv = cv2.cvtColor(np.uint8([[np.clip(med, 0, 255)]]),
                           cv2.COLOR_BGR2HSV)[0][0]
        if not is_other_kit(hsv):
            return False
        # the chromatic kit colour must be consistent across the track's samples
        # (a noisy far-player crop must not turn yellow/red on one bad frame)
        hits = 0
        for m in meds:
            hm = cv2.cvtColor(np.uint8([[np.clip(m, 0, 255)]]),
                              cv2.COLOR_BGR2HSV)[0][0]
            hits += int(is_other_kit(hm))
        return hits >= 0.6 * len(meds)

    def _classify_feat(self, feat):
        d = np.linalg.norm(self._centers - feat[None, :], axis=1)
        i = int(np.argmin(d))
        if self._sep and d[i] > max(OUTLIER_MIN_DIST, OUTLIER_SEP_FRAC * self._sep):
            return "Other"
        return self._center_names[i]

    def _jersey_probs_of(self, tid):
        ps = [d[tid] for d in self._jersey_data.values() if tid in d]
        if not ps:
            return None
        return np.median(np.array(ps, float), axis=0)

    def _cast_vote(self, tid):
        if tid in self._locked:
            return
        if not self._other_common and self._is_other_track(tid):
            self._votes[tid]["Other"] += 1
        else:
            feat = self._feature_of(tid)
            if feat is not None:
                self._votes[tid][self._classify_feat(feat)] += 1
        # multi-clip jersey CNN evidence: an independent vote when confident,
        # on mature tracks only (early samples are noisy)
        if self._jersey is not None and self.sample_count(tid) >= JERSEY_MIN_SAMPLES:
            jp = self._jersey_probs_of(tid)
            if jp is not None and float(jp.max()) >= JERSEY_VOTE_CONF:
                self._votes[tid][_JERSEY_LABELS[int(jp.argmax())]] += 1
        self._maybe_lock(tid)

    def _maybe_lock(self, tid):
        """Freeze a track's label once its own votes are decisive, so a later
        re-cluster or a stray sample cannot flip it. Needs at least two global
        clusters first — the first cluster can be formed from only a handful of
        tracks (often spectators) and must not lock anything."""
        if self._n_clusters < 2:
            return
        v = self._votes.get(tid)
        if not v:
            return
        ranked = sorted(v.values(), reverse=True)
        tot = sum(ranked)
        top = ranked[0]
        second = ranked[1] if len(ranked) > 1 else 0
        if (tot >= 3 and second == 0) or (tot >= 4 and top >= 0.8 * tot):
            self._locked[tid] = max(v.items(), key=lambda kv: kv[1])[0]

    def _live_label(self, tid):
        v = self._votes.get(tid)
        if v and sum(v.values()) >= 2:            # need a little evidence
            return max(v.items(), key=lambda kv: kv[1])[0]
        return None

    def cluster(self):
        """Median kit Lab per track. Chromatic non-team kits -> "Other".
        Remaining tracks -> KMeans(2); outliers far from both centres are
        rejected to "Other"; refit on the inliers. Team names are kept across
        re-clusters by matching centres (luminance order as the fallback)."""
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
        feats = {tid: np.median(np.array(track_frames[tid], float), axis=0)
                 for tid in tids}

        other = set()
        other_loose = 0
        for tid in tids:
            meds = [tracks[tid] for tracks in self._med_data.values() if tid in tracks]
            if not meds:
                continue
            med = np.median(np.array(meds), axis=0)
            hsv = cv2.cvtColor(np.uint8([[np.clip(med, 0, 255)]]),
                               cv2.COLOR_BGR2HSV)[0][0]
            if not is_other_kit(hsv):
                continue
            other_loose += 1
            hits = 0
            for m in meds:
                hm = cv2.cvtColor(np.uint8([[np.clip(m, 0, 255)]]),
                                  cv2.COLOR_BGR2HSV)[0][0]
                hits += int(is_other_kit(hm))
            if hits >= 0.6 * len(meds):
                other.add(tid)

        data_tids = [t for t in tids if t not in other]
        # a hue shared by a large share of tracks is a TEAM KIT (e.g. a yellow
        # team at a 7-a-side), not a referee/keeper marker — don't hide it in Other
        self._other_common = other_loose >= 0.5 * max(len(tids), 1)
        if self._other_common:
            other = set()
            data_tids = list(tids)
            # release earlier vote-locks on "Other": they were cast before the
            # hue was known to be a team kit (PASC dry-grass false yellow)
            for tid in [t for t, lab in self._locked.items() if lab == "Other"]:
                del self._locked[tid]
                self._votes.pop(tid, None)
        labels = {t: "Other" for t in other}
        if len(data_tids) >= 2:
            data = np.array([feats[t] for t in data_tids], float)
            km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(data)
            centers = km.cluster_centers_
            sep = float(np.linalg.norm(centers[0] - centers[1]))
            d = np.linalg.norm(data - centers[km.labels_], axis=1)
            rejected = d > max(OUTLIER_MIN_DIST, OUTLIER_SEP_FRAC * sep)
            inl = ~rejected
            if rejected.any() and int(inl.sum()) >= 4:
                km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(data[inl])
                centers = km.cluster_centers_
                sep = float(np.linalg.norm(centers[0] - centers[1]))
                dd2 = np.linalg.norm(data[:, None, :] - centers[None, :, :], axis=2)
                lab_idx = np.argmin(dd2, axis=1)
                d = dd2[np.arange(len(data)), lab_idx]
                km.labels_ = lab_idx
                rejected = d > max(OUTLIER_MIN_DIST, OUTLIER_SEP_FRAC * sep)
            self._sep = sep
            name_of = None
            if self._centers is not None and self._center_names is not None:
                # keep the previous Team A/B naming: match each new centre to the
                # old one it replaced (a re-cluster must not swap the colours)
                old = np.asarray(self._centers, float)
                dd = ((centers[:, None, :] - old[None, :, :]) ** 2).sum(-1)
                a, b = int(np.argmin(dd[0])), int(np.argmin(dd[1]))
                if a != b:
                    name_of = {0: self._center_names[a], 1: self._center_names[b]}
            if name_of is None:
                lum = centers[:, 0]                             # Lab L (feature dim 0)
                order = np.argsort(lum)                         # dimmer = Team A (stable)
                name_of = {int(order[0]): "Team A", int(order[1]): "Team B"}
            inv_name = {v: k for k, v in name_of.items()}
            for i, tid in enumerate(data_tids):
                if tid in self._locked:          # decisive earlier votes win
                    lk = self._locked[tid]
                    if lk in inv_name:
                        feat_i = np.asarray(feats[tid], float)
                        d_lk = float(np.linalg.norm(feat_i - centers[inv_name[lk]]))
                        d_new = float(np.linalg.norm(
                            feat_i - centers[int(km.labels_[i])]))
                        if d_new < 0.5 * d_lk:
                            # the track's own kit now clearly belongs to the other
                            # cluster (track-id switch: PASC track 10 was a dark
                            # player early, a white one later) -> release the lock
                            del self._locked[tid]
                            self._votes.pop(tid, None)
                            labels[tid] = name_of[int(km.labels_[i])]
                            continue
                    labels[tid] = lk
                    continue
                if rejected[i]:
                    labels[tid] = "Other"
                    continue
                lab = name_of[int(km.labels_[i])]
                # no hysteresis here: with A/B naming matched across re-clusters
                # the cluster assignment is the best estimate; hysteresis kept
                # early wrong labels sticky (Barca replay 0.827 -> 0.800, PASC
                # 0.803 -> 0.754). Stability comes from locks + live votes.
                labels[tid] = lab
            self._centers = np.array(centers, float)
            self._center_names = dict(name_of)
            self._n_clusters += 1
            for tid in list(self._votes):
                self._maybe_lock(tid)
        self._labels = labels
        na = sum(v == "Team A" for v in labels.values())
        nb = sum(v == "Team B" for v in labels.values())
        no = sum(v == "Other" for v in labels.values())
        print(f"  TeamClassifier: {na} A, {nb} B, {no} other ({len(tids)} tracks)")

    def get_team(self, track_id):
        locked = self._locked.get(track_id)
        if locked is not None:
            return locked
        lab = self._labels.get(track_id)
        if lab is not None:
            return lab
        live = self._live_label(track_id)
        return live if live is not None else "Unknown"

    @property
    def sampled_track_ids(self):
        return {tid for d in self._frame_data.values() for tid in d}

    @property
    def n_sampled_frames(self):
        return len(self._frame_data)

    def sample_count(self, tid):
        return sum(1 for d in self._frame_data.values() if tid in d)

    @property
    def n_ready_tracks(self):
        """Tracks with >= 2 sampled frames (enough to cluster a team from)."""
        cnt = defaultdict(int)
        for d in self._frame_data.values():
            for tid in d:
                cnt[tid] += 1
        return sum(1 for v in cnt.values() if v >= 2)

    @property
    def all_labels(self):
        out = dict(self._labels)
        out.update(self._locked)
        for tid in self._votes:
            if tid not in out:
                live = self._live_label(tid)
                if live is not None:
                    out[tid] = live
        return out
