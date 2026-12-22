"""Structural football priors for team/role assignment.

A real match has at most 22 players on the pitch (11 per team: 10 outfield +
1 goalkeeper); referees are not players. With the calibrated pitch positions
(metres) accumulated per track we can:
  - recognise goalkeepers by penalty-box occupancy ("goalkeeper", goal side)
  - recognise assistant referees by touchline occupancy ("referee")
  - cap outfield players per team per frame at 10 (keep the strongest, the
    excess is shown as Unknown) — total players drawn <= 22.
"""

import numpy as np


class TeamStructure:
    def __init__(self, pitch=None, min_samples=10, box_frac=0.5,
                 line_frac=0.5):
        p = pitch or {}
        self.L = float(p.get("length", 105.0))
        self.W = float(p.get("width", 68.0))
        self.pd = float(p.get("penalty_depth", 16.5))
        self.pw2 = float(p.get("penalty_half", 20.16)) / 2.0
        self.line_m = 1.5
        self.min_samples = int(min_samples)
        self.box_frac = float(box_frac)
        self.line_frac = float(line_frac)
        self._pos = {}          # tid -> [(x_m, z_m), ...]

    def observe(self, tid, x_m, z_m):
        self._pos.setdefault(int(tid), []).append((float(x_m), float(z_m)))

    def roles(self):
        """tid -> ("goalkeeper", "-x"/"+x") | ("referee", "assistant") | absent.

        At most ONE goalkeeper per goal side: when several track fragments
        accumulate in the same penalty box (defenders, subs, the keeper's own
        re-id fragments) only the best occupant (highest in-box fraction, then
        most samples) is flagged."""
        out = {}
        gk_cands = {}
        for tid, pts in self._pos.items():
            if len(pts) < self.min_samples:
                continue
            a = np.asarray(pts, float)
            x, z = a[:, 0], a[:, 1]
            in_box = ((np.abs(x) >= self.L / 2.0 - self.pd) &
                      (np.abs(z) <= self.pw2))
            line = np.abs(z) >= self.W / 2.0 - self.line_m
            if in_box.mean() >= self.box_frac:
                side = "-x" if np.median(x) < 0 else "+x"
                gk_cands.setdefault(side, []).append(
                    (float(in_box.mean()), len(pts), tid))
            elif line.mean() >= self.line_frac:
                out[tid] = ("referee", "assistant")
        for side, lst in gk_cands.items():
            lst.sort(reverse=True)
            out[lst[0][2]] = ("goalkeeper", side)
        return out

    def role(self, tid, roles=None):
        return (roles if roles is not None else self.roles()).get(int(tid))

    def gk_teams(self, team_of):
        """goalkeeper tid -> "Team A"/"Team B" from pitch geometry.

        Both teams' outfield shapes shift with the ball, but the defending
        team's players sit between the ball and their own goal — so over the
        window the team with the more negative mean x is the one defending the
        -x goal (and the other defends +x).  Keepers are kitted differently, so
        this is the cue that survives the colour classifier ("Other").
        """
        roles = self.roles()
        gks = {tid: side for tid, r in roles.items()
               if r[0] == "goalkeeper" for side in (r[1],)}
        if not gks:
            return {}
        xs = {}
        for tid, pts in self._pos.items():
            if tid in roles:                      # keeper/referee tracks are not outfield
                continue
            lab = team_of(tid)
            if lab in ("Team A", "Team B"):
                xs.setdefault(lab, []).extend(p[0] for p in pts)
        if set(xs) != {"Team A", "Team B"}:
            return {}
        means = {k: float(np.mean(v)) for k, v in xs.items()}
        left = "Team A" if means["Team A"] < means["Team B"] else "Team B"
        right = "Team B" if left == "Team A" else "Team A"
        return {tid: (left if side == "-x" else right) for tid, side in gks.items()}


def frame_labels(tracks, team_of, roles, max_outfield=10, weight=None):
    """Display label per player in one frame.

    tracks   : the frame's player records (id, conf, ...)
    team_of  : tid -> "Team A" / "Team B" / "Other" / "Unknown" (colour classifier)
    roles    : tid -> ("goalkeeper", side) | ("referee", side) (TeamStructure)
    Position roles win over colour (a keeper's kit is often "Other" by hue).
    Outfield players are capped at `max_outfield` per team: `weight` (tid -> number,
    e.g. sampled frames) picks the ones that stay, so the cut does not flicker
    between frames; confidence is the tie-break.
    """
    labels = {}
    for p in tracks:
        tid = int(p["id"])
        r = roles.get(tid)
        if r and r[0] == "goalkeeper":
            labels[tid] = "GK"
        elif r and r[0] == "referee" and team_of(tid) not in ("Team A", "Team B"):
            # an assistant referee wears a distinct (non-team) kit; a touchline
            # winger that the colour classifier places in a team is not a referee
            labels[tid] = "Referee"
        else:
            labels[tid] = team_of(tid)
    for team in ("Team A", "Team B"):
        keep = [p for p in tracks if labels.get(int(p["id"])) == team]
        if len(keep) > max_outfield:
            if weight is not None:
                # tie-break by track id — a per-frame confidence tie-break made
                # equal-weight tracks swap in/out of the cap every frame (the
                # B <-> Unknown flicker)
                keep.sort(key=lambda p: (-float(weight(int(p["id"]))),
                                         int(p["id"])))
            else:
                keep.sort(key=lambda p: -float(p.get("conf", 0.0)))
            for p in keep[max_outfield:]:
                labels[int(p["id"])] = "Unknown"
    return labels
