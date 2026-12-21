"""Replay team classification on the saved PASC window: sample torso colours from
the same track boxes the pipeline saved, run (A) the shipped TeamClassifier and
(B) a CIELAB-based classifier, compare against pseudo-GT (white kit L>=120 vs
dark kit L<=90 from the track's median Lab; Other/flag tracks excluded)."""
import json
import sys
from collections import defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, ".")
from equirect import normalize_frame  # noqa: E402
from team_classifier import TeamClassifier, is_other_kit, _turf_mask  # noqa: E402
import dual_fisheye as _df  # noqa: E402

VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
         "2nd Half - VR180 [M_9XLrqoXdM].mkv")
JSON = "out/_pasc_play.json"


class LabTeamClassifier:
    """CIELAB-based team classifier (experiment version).

    Feature per sample: median Lab of grass/skin/shadow-masked torso pixels.
    Teams: KMeans(2) on per-track median Lab. Other: hue rule on raw median BGR
    (yellow refs / flags, cyan keepers). Outlier rejection relative to the
    between-centre separation. Live voting + hysteresis + lock as shipped, but a
    track is not locked before the second global cluster (early clusters can be
    biased by a handful of tracks)."""

    def __init__(self, sample_every=5, torso_ratio=(0.15, 0.55)):
        self.sample_every = sample_every
        self.torso_ratio = torso_ratio
        self._frame_data = {}
        self._med_data = {}
        self._labels = {}
        self._centers = None
        self._center_names = None
        self._sep = None
        self._votes = defaultdict(lambda: defaultdict(int))
        self._locked = {}
        self._other_common = False
        self._n_clusters = 0

    def sample(self, frame, track_id, bbox, frame_idx):
        if self._frame_data and frame_idx % self.sample_every:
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
        bgr = torso.reshape(-1, 3).astype(np.float32)
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        b, g, r = bgr[:, 0], bgr[:, 1], bgr[:, 2]
        grass = _turf_mask(bgr, hsv)
        skin = (h <= 25) & (s > 40) & (s < 160) & (v > 95)
        keep = (~grass) & (~skin) & (v > 45) & (lab[:, 0] > 25)
        if int(keep.sum()) < 4:
            return
        idx = np.flatnonzero(keep)
        if len(idx) > 200:
            idx = idx[np.linspace(0, len(idx) - 1, 200).astype(int)]
        self._frame_data.setdefault(frame_idx, {})[track_id] = np.median(
            lab[idx], axis=0)
        rkeep = (~_turf_mask(bgr, hsv)) & (~skin) & (v > 45)
        if int(rkeep.sum()) >= 4:
            self._med_data.setdefault(frame_idx, {})[track_id] = np.median(
                bgr[rkeep], axis=0)
        if self._centers is not None:
            self._cast_vote(track_id)

    def _feature_of(self, tid):
        cols = [t[tid] for t in self._frame_data.values() if tid in t]
        if not cols:
            return None
        return np.median(np.array(cols, float), axis=0)

    def _is_other_track(self, tid):
        meds = [t[tid] for t in self._med_data.values() if tid in t]
        if not meds:
            return False
        med = np.median(np.array(meds), axis=0)
        hsv = cv2.cvtColor(np.uint8([[np.clip(med, 0, 255)]]),
                           cv2.COLOR_BGR2HSV)[0][0]
        if not is_other_kit(hsv):
            return False
        hits = 0
        for m in meds:
            hm = cv2.cvtColor(np.uint8([[np.clip(m, 0, 255)]]),
                              cv2.COLOR_BGR2HSV)[0][0]
            hits += int(is_other_kit(hm))
        return hits >= 0.6 * len(meds)

    def _classify_feat(self, feat):
        d = np.linalg.norm(self._centers - feat[None, :], axis=1)
        i = int(np.argmin(d))
        if self._sep and d[i] > 0.62 * self._sep:
            return "Other"
        return self._center_names[i]

    def _cast_vote(self, tid):
        if tid in self._locked:
            return
        if not self._other_common and self._is_other_track(tid):
            self._votes[tid]["Other"] += 1
        else:
            feat = self._feature_of(tid)
            if feat is not None:
                self._votes[tid][self._classify_feat(feat)] += 1
        self._maybe_lock(tid)

    def _maybe_lock(self, tid):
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
        if v and sum(v.values()) >= 2:
            return max(v.items(), key=lambda kv: kv[1])[0]
        return None

    def cluster(self):
        tf = defaultdict(list)
        for tracks in self._frame_data.values():
            for tid, col in tracks.items():
                tf[tid].append(col)
        tids = list(tf)
        if len(tids) < 2:
            return
        multi = [t for t in tids if len(tf[t]) >= 2]
        if len(multi) >= 2:
            tids = multi
        feats = {t: np.median(np.array(tf[t], float), axis=0) for t in tids}
        other = set()
        other_loose = 0
        for t in tids:
            meds = [d[t] for d in self._med_data.values() if t in d]
            if not meds:
                continue
            med = np.median(np.array(meds), axis=0)
            hsv = cv2.cvtColor(np.uint8([[np.clip(med, 0, 255)]]),
                               cv2.COLOR_BGR2HSV)[0][0]
            if not is_other_kit(hsv):
                continue
            other_loose += 1
            hits = sum(int(is_other_kit(cv2.cvtColor(
                np.uint8([[np.clip(m, 0, 255)]]), cv2.COLOR_BGR2HSV)[0][0]))
                for m in meds)
            if hits >= 0.6 * len(meds):
                other.add(t)
        data_tids = [t for t in tids if t not in other]
        self._other_common = other_loose > 0.25 * max(len(tids), 1)
        if self._other_common:
            other = set()
            data_tids = list(tids)
            for tid in [t for t, lab in self._locked.items() if lab == "Other"]:
                del self._locked[tid]
                self._votes.pop(tid, None)
        labels = {t: "Other" for t in other}
        if len(data_tids) >= 2:
            data = np.array([feats[t] for t in data_tids], float)
            km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(data)
            centers = km.cluster_centers_
            sep = float(np.linalg.norm(centers[0] - centers[1]))
            self._sep = sep
            d = np.linalg.norm(data - centers[km.labels_], axis=1)
            thr = max(35.0, 0.62 * sep)
            rejected = d > thr
            # refit on the inliers only
            inl = ~rejected
            if inl.sum() >= 4 and rejected.any():
                km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(data[inl])
                centers = km.cluster_centers_
                sep = float(np.linalg.norm(centers[0] - centers[1]))
                self._sep = sep
                d = np.linalg.norm(data - centers[km.labels_], axis=1)
                rejected = d > max(35.0, 0.62 * sep)
            name_of = None
            if self._centers is not None and self._center_names is not None:
                old = np.asarray(self._centers, float)
                dd = ((centers[:, None, :] - old[None, :, :]) ** 2).sum(-1)
                a, b = int(np.argmin(dd[0])), int(np.argmin(dd[1]))
                if a != b:
                    name_of = {0: self._center_names[a], 1: self._center_names[b]}
            if name_of is None:
                lum = centers[:, 0]
                order = np.argsort(lum)
                name_of = {int(order[0]): "Team A", int(order[1]): "Team B"}
            for i, tid in enumerate(data_tids):
                if tid in self._locked:
                    labels[tid] = self._locked[tid]
                    continue
                if rejected[i]:
                    labels[tid] = "Other"
                    continue
                lab = name_of[int(km.labels_[i])]
                prev = self._labels.get(tid)
                if prev in ("Team A", "Team B") and prev != lab:
                    v = self._votes.get(tid) or {}
                    if v.get(lab, 0) < 2 * max(v.get(prev, 0), 1):
                        lab = prev
                labels[tid] = lab
            self._centers = np.array(centers, float)
            self._center_names = dict(name_of)
            self._n_clusters += 1
        self._labels = labels

    def get_team(self, tid):
        if tid in self._locked:
            return self._locked[tid]
        if tid in self._labels:
            return self._labels[tid]
        live = self._live_label(tid)
        return live if live is not None else "Unknown"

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

    @property
    def n_ready_tracks(self):
        cnt = defaultdict(int)
        for d in self._frame_data.values():
            for tid in d:
                cnt[tid] += 1
        return sum(1 for v in cnt.values() if v >= 2)

    def sample_count(self, tid):
        return sum(1 for d in self._frame_data.values() if tid in d)


def pseudo_gt(med_lab, med_hue_other):
    """white/dark pseudo-GT from track median Lab; None if uncertain/other."""
    out = {}
    for t, (L, a, b) in med_lab.items():
        if t in med_hue_other:
            continue
        if L >= 120:
            out[t] = "W"
        elif L <= 90:
            out[t] = "D"
    return out


def score(pred, gt):
    # map Team A/B to W/D by best permutation
    best = None
    for swap in (False, True):
        m = {"Team A": "D" if swap else "W", "Team B": "W" if swap else "D",
             "Other": "O", "Unknown": "?"}
        ok = sum(m.get(pred.get(t), "?") == g for t, g in gt.items())
        if best is None or ok > best[0]:
            best = (ok, swap)
    ok, swap = best
    return ok / max(len(gt), 1), ok, len(gt), swap


def main():
    d = json.load(open(JSON, encoding="utf-8"))
    frames = {int(f["frame"]): f for f in d["frames"]}
    f0, f1 = min(frames), max(frames)
    shift = _df.clip_pitch_shift(VIDEO)
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    old = TeamClassifier()
    new = LabTeamClassifier()
    cur = f0
    lab_by_track = defaultdict(list)
    med_bgr_by_track = defaultdict(list)
    last_old = -(10 ** 9)
    last_new = -(10 ** 9)
    while cur <= f1:
        ok, raw = cap.read()
        if not ok:
            break
        if cur in frames and cur % 5 == 0:
            img, _ = normalize_frame(raw, span=180.0, fisheye_shift=shift)
            for p in frames[cur]["players"]:
                for clf in (old, new):
                    clf.sample(img, p["id"], p["bbox"], cur)
                # pseudo-GT collection (same torso sampling as Lab clf)
                x1, y1, x2, y2 = (int(v) for v in p["bbox"])
                H, W = img.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 - x1 < 2 or y2 - y1 < 4:
                    continue
                tt = y1 + int((y2 - y1) * 0.15)
                tb = y1 + int((y2 - y1) * 0.55)
                torso = img[tt:tb, x1:x2]
                bgr = torso.reshape(-1, 3).astype(np.float32)
                hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
                lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
                h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
                skin = (h <= 25) & (s > 40) & (s < 160) & (v > 95)
                keep = (~_turf_mask(bgr, hsv)) & (~skin) & (v > 45) & (lab[:, 0] > 25)
                if int(keep.sum()) >= 4:
                    lab_by_track[p["id"]].append(np.median(lab[keep], 0))
                    med_bgr_by_track[p["id"]].append(np.median(bgr[keep], 0))
            if old.n_ready_tracks >= 8 and cur - last_old >= 96:
                old.cluster()
                last_old = cur
            if new.n_ready_tracks >= 8 and cur - last_new >= 96:
                new.cluster()
                last_new = cur
        cur += 1
    cap.release()

    med_lab = {t: np.median(np.array(v), 0) for t, v in lab_by_track.items()}
    med_bgr = {t: np.median(np.array(v), 0) for t, v in med_bgr_by_track.items()}
    other_hue = set()
    for t, c in med_bgr.items():
        hsv = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]),
                           cv2.COLOR_BGR2HSV)[0][0]
        if is_other_kit(hsv):
            other_hue.add(t)
    gt = pseudo_gt(med_lab, other_hue)
    print(f"{len(gt)} pseudo-GT tracks "
          f"({sum(1 for v in gt.values() if v == 'W')} white, "
          f"{sum(1 for v in gt.values() if v == 'D')} dark)")
    for name, clf in (("old", old), ("new", new)):
        pred = clf.all_labels
        acc, ok, n, swap = score(pred, gt)
        print(f"{name}: acc {acc:.3f} ({ok}/{n}) swap={swap}")
        wrong = [(t, gt[t], pred.get(t)) for t in gt
                 if {"Team A": "D" if swap else "W",
                     "Team B": "W" if swap else "D"}.get(pred.get(t), "?") != gt[t]]
        print("  wrong:", wrong[:15])
        from collections import Counter
        print("  all labels:", Counter(pred.values()))


if __name__ == "__main__":
    main()
