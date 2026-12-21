"""Unit test: TeamStructure roles + per-frame 22-player cap."""
from team_structure import TeamStructure, frame_labels


def main():
    pitch = {"length": 105, "width": 68, "penalty_depth": 16.5,
             "penalty_half": 20.16}
    ts = TeamStructure(pitch, min_samples=5)
    for _ in range(8):
        ts.observe(1, -44.0, 2.0)      # keeper in the -x penalty box
    for _ in range(8):
        ts.observe(2, 47.0, -3.0)      # keeper in the +x penalty box
    for _ in range(8):
        ts.observe(3, -5.0, 34.0)      # assistant referee on the touchline
    for _ in range(8):
        ts.observe(4, 0.0, 5.0)        # ordinary midfield player
    r = ts.roles()
    assert r[1] == ("goalkeeper", "-x"), r
    assert r[2] == ("goalkeeper", "+x"), r
    assert r[3][0] == "referee", r
    assert 4 not in r, r

    tracks = [{"id": 100 + i, "conf": 0.9 - i * 0.01} for i in range(13)]
    tracks += [{"id": 1, "conf": 0.8}, {"id": 3, "conf": 0.8}]
    tm = {100 + i: "Team A" for i in range(13)}
    tm[1] = "Other"
    tm[3] = "Other"
    labels = frame_labels(tracks, lambda t: tm.get(t, "Unknown"), r,
                          max_outfield=10)
    assert labels[1] == "GK" and labels[3] == "Referee", labels
    team_a = [t for t in labels if labels[t] == "Team A"]
    assert len(team_a) == 10, len(team_a)
    assert labels[110] == labels[111] == labels[112] == "Unknown", labels

    # cap with sample-count weights must not flicker: equal weights break ties
    # by track id, so jittering confidences cannot swap who is cut
    w = {100 + i: 5 for i in range(13)}
    prev = None
    for conf_shift in (0.0, 0.05, -0.03, 0.02):
        tr = [{"id": 100 + i, "conf": 0.8 + conf_shift * (i % 2)}
              for i in range(13)]
        lb = frame_labels(tr, lambda t: "Team A", {}, max_outfield=10,
                          weight=lambda t: w.get(t, 0))
        cut = tuple(sorted(t for t, v in lb.items() if v == "Unknown"))
        if prev is not None:
            assert cut == prev, (cut, prev)
        prev = cut

    # GK -> team attribution from pitch geometry: the team whose outfield mean
    # x is more negative defends the -x goal.
    tg = TeamStructure(pitch, min_samples=5)
    for _ in range(8):
        tg.observe(1, -44.0, 2.0)      # keeper in the -x box -> defends -x
        tg.observe(2, 47.0, -3.0)      # keeper in the +x box -> defends +x
    for _ in range(8):
        tg.observe(10, -20.0, 0.0)     # Team A outfield sits toward -x
        tg.observe(11, -10.0, 5.0)
        tg.observe(20, 15.0, 0.0)      # Team B outfield sits toward +x
        tg.observe(21, 25.0, -5.0)
    tm2 = {10: "Team A", 11: "Team A", 20: "Team B", 21: "Team B"}
    gk = tg.gk_teams(lambda t: tm2.get(t, "Other"))
    assert gk == {1: "Team A", 2: "Team B"}, gk
    # without both team labels nothing is attributed (no guessing)
    assert tg.gk_teams(lambda t: "Team A" if t in (10, 11) else "Other") == {}
    print("PASS: team_structure")


if __name__ == "__main__":
    main()
