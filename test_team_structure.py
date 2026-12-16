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
    print("PASS: team_structure")


if __name__ == "__main__":
    main()
