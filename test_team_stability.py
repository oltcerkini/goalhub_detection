"""Team labels stay stable: live voting for new tracks + naming kept on re-cluster."""
import numpy as np

from team_classifier import TeamClassifier

WHITE = (230, 230, 225)      # BGR
NAVY = (70, 45, 35)


def frame_with(kit):
    f = np.full((200, 200, 3), (140, 140, 140), np.uint8)   # neutral grey bg
    f[58:106, 40:120] = kit                                  # the torso slice
    return f


def main():
    clf = TeamClassifier(sample_every=1)
    bbox = [40, 40, 120, 160]
    for fi in range(6):
        clf.sample(frame_with(NAVY), 1, bbox, fi)
        clf.sample(frame_with(WHITE), 2, bbox, fi)
        clf.sample(frame_with(NAVY), 3, bbox, fi)
        clf.sample(frame_with(WHITE), 4, bbox, fi)
    clf.cluster()
    t_white = clf.get_team(2)
    t_navy = clf.get_team(1)
    assert t_white in ("Team A", "Team B") and t_navy in ("Team A", "Team B"), \
        (t_white, t_navy)
    assert t_white != t_navy, (t_white, t_navy)

    # a brand-new track (re-id) gets its team from live votes, no re-cluster
    clf.sample(frame_with(WHITE), 10, bbox, 7)
    assert clf.get_team(10) == "Unknown", "one sample is not enough evidence"
    clf.sample(frame_with(WHITE), 10, bbox, 8)
    assert clf.get_team(10) == t_white, clf.get_team(10)
    clf.sample(frame_with(NAVY), 11, bbox, 7)
    clf.sample(frame_with(NAVY), 11, bbox, 8)
    assert clf.get_team(11) == t_navy, clf.get_team(11)

    # re-clustering must not swap Team A <-> Team B
    before = {t: clf.get_team(t) for t in (1, 2, 3, 4)}
    for fi in range(9, 13):
        clf.sample(frame_with(NAVY), 1, bbox, fi)
        clf.sample(frame_with(WHITE), 2, bbox, fi)
    clf.cluster()
    after = {t: clf.get_team(t) for t in (1, 2, 3, 4)}
    assert before == after, (before, after)
    assert clf.get_team(2) == t_white and clf.get_team(1) == t_navy
    labs = clf.all_labels
    assert labs.get(1) == t_navy and labs.get(2) == t_white

    # once a track's votes are decisive its label locks; a normal re-cluster
    # keeps it (the lock is not a license to ignore the track's own feature —
    # a forced centre swap, i.e. a track whose kit clearly contradicts the
    # locked label, releases the lock and takes the fresh assignment)
    assert clf.get_team(2) in clf._locked.values(), "track 2 should be locked"
    # force a contradictory naming (simulates a track whose kit now clearly
    # belongs to the other cluster): a lock must not survive a clear contradiction
    clf._center_names = {k: ("Team B" if v == "Team A" else "Team A")
                         for k, v in clf._center_names.items()}
    clf.cluster()
    assert 2 not in clf._locked, "contradicted lock should be released"

    # a yellow TEAM kit (7-a-side) must be a team, not swallowed by the
    # referee-yellow "Other" rule when the hue is common across tracks
    YELLOW = (0, 222, 240)       # BGR
    BLUE = (200, 80, 40)
    yc = TeamClassifier(sample_every=1)
    for fi in range(6):
        for i in range(4):
            yc.sample(frame_with(YELLOW), i, bbox, fi)
            yc.sample(frame_with(BLUE), 10 + i, bbox, fi)
    yc.cluster()
    labs = [yc.get_team(t) for t in list(range(4)) + list(range(10, 14))]
    assert "Other" not in labs, labs
    assert len(set(labs[:4])) == 1 and len(set(labs[4:])) == 1 and labs[0] != labs[4], labs
    print("PASS: team stability")


if __name__ == "__main__":
    main()
