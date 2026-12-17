"""Goal rules: vspan threading, metre-plane rule, and the gap-tolerant entry rule."""
import numpy as np

from calib.goal_detect import (GOAL_HEIGHT, PITCH_LEN, _trail_from_3d, detect_goals,
                               detect_goals_px, detect_goal_entries, synthetic_test,
                               goal_line_x, pitch3d_to_equirect, predict_occluded_goal,
                               predict_occluded_goal_px, fast_approach_segment)

W, H = 3401, 1586
POSE = {"P": np.array([26.0, 9.5, -58.0]),
        "rvec": np.radians([18.0, 62.0, 7.0])}
SIDE = "right"
FPS = 24.0


def make_trail(pts3, span=180.0, vspan=180.0, noise=0.0):
    frames = np.arange(len(pts3))
    return _trail_from_3d(pts3, POSE, W, H, span, frames, noise=noise, vspan=vspan)


def cases():
    xg = goal_line_x(SIDE)
    n, f = 60, np.arange(60)
    return {
        "roll-in": np.stack([np.linspace(xg - 12, xg + 3, n), np.zeros(n), np.zeros(n)], 1),
        "wide": np.stack([np.linspace(xg - 12, xg + 3, n), np.zeros(n), np.full(n, 8.0)], 1),
        "over-bar": np.stack([np.linspace(xg - 12, xg + 3, n), np.full(n, 3.5), np.zeros(n)], 1),
        # a keeper standing in the mouth for the whole clip: no approach, no event
        "static-in-mouth": np.stack([np.full(n, xg - 0.5), np.full(n, 1.0),
                                     np.full(n, 0.5)], 1),
    }


def test_metre_rule_fires_only_for_roll_in():
    res = {}
    for name, pts in cases().items():
        trail = make_trail(pts)
        res[name] = len(detect_goals(trail, POSE, SIDE, W, H, 180.0, 180.0, consecutive=3))
    # the metre rule has no approach test, so a static ball in the mouth DOES
    # count here; approach rejection is the entry rule's job (next test).
    assert res["roll-in"] > 0, res
    assert res["wide"] == 0, res
    assert res["over-bar"] == 0, res
    print("  metre rule: PASS", res)


def test_vspan_threading():
    """The same 3D roll-in must be detected when the image uses a narrow vspan."""
    span, vspan = 150.0, 70.0
    trail = make_trail(cases()["roll-in"], span=span, vspan=vspan)
    ev = detect_goals(trail, POSE, SIDE, W, H, span, vspan, consecutive=3)
    assert len(ev) > 0, "vspan not threaded through the metre rule"
    ev_px = detect_goals_px(trail, POSE, SIDE, W, H, span, vspan, consecutive=3)
    assert len(ev_px) > 0, "vspan not threaded through the pixel rule"
    print("  vspan threading: PASS (metre + pixel rules fire)")


def test_entry_rule_one_event_and_rejects_static():
    n = 90
    t = np.arange(n) / FPS
    xg = goal_line_x(SIDE)
    # ball rolls in over ~1.2 s then rests in the net for the rest of the clip
    xs = np.clip(np.linspace(xg - 10, xg + 2, n), xg - 10, xg + 2)
    roll = np.stack([xs, np.zeros(n), np.zeros(n)], 1)
    ev = detect_goal_entries(make_trail(roll), POSE, SIDE, W, H, 180.0, 180.0,
                             fps=FPS, min_approach_px_s=20.0)
    assert len(ev) == 1, f"expected exactly one entry event, got {len(ev)}"
    # the keeper standing in the mouth must never fire (no approach)
    ev2 = detect_goal_entries(make_trail(cases()["static-in-mouth"]), POSE, SIDE,
                              W, H, 180.0, 180.0, fps=FPS)
    assert len(ev2) == 0, f"static keeper produced {len(ev2)} events"
    print("  entry rule: PASS (1 roll-in event, 0 for static keeper)")


def test_entry_rule_false_positives():
    xg = goal_line_x(SIDE)
    fps = FPS
    n = int(3 * fps)
    tt = np.arange(n) / fps
    cases = {
        # fast shot that goes wide of the posts (z beyond 3.66 m)
        "wide-fast": np.stack([np.linspace(xg - 12, xg + 3, n), np.zeros(n),
                               np.full(n, 5.0)], 1),
        # keeper shuffling inside the mouth: no approach from outside
        "keeper-shuffle": np.stack([np.full(n, xg - 0.5), np.full(n, 1.0),
                                    0.6 + 0.5 * np.sin(2 * np.pi * 2 * tt)], 1),
        # ball crossing 30 m in front of the goal (outside the depth gate), even
        # if its pixel ray lines up with the mouth
        "far-across-mouth": np.stack([np.full(n, xg - 30.0), np.zeros(n),
                                      np.linspace(-10, 10, n)], 1),
    }
    for name, pts in cases.items():
        ev = detect_goal_entries(make_trail(pts), POSE, SIDE, W, H, 180.0, 180.0,
                                 fps=fps)
        assert len(ev) == 0, f"{name} produced {len(ev)} events"
    # enters and comes back out (rebound off the net): still one goal event
    xb = np.concatenate([np.linspace(xg - 8, xg + 2, n // 2),
                         np.linspace(xg + 2, xg - 8, n - n // 2)])
    back = np.stack([xb, np.zeros(n), np.zeros(n)], 1)
    ev = detect_goal_entries(make_trail(back), POSE, SIDE, W, H, 180.0, 180.0, fps=fps)
    assert len(ev) == 1, f"enter-then-exit expected 1 event, got {len(ev)}"
    print("  entry-rule false positives: PASS (wide/keeper/far=0, enter-exit=1)")


def test_trajectory_occluded_goal():
    """Ball vanishes into the crowd before the line: predict the crossing."""
    xg = goal_line_x(SIDE)
    n = 60
    roll = np.stack([np.linspace(xg - 12, xg + 3, n), np.zeros(n), np.zeros(n)], 1)
    wide = np.stack([np.linspace(xg - 12, xg + 3, n), np.zeros(n), np.full(n, 5.0)], 1)
    over = np.stack([np.linspace(xg - 12, xg + 3, n), np.full(n, 3.5), np.zeros(n)], 1)
    away = np.stack([np.linspace(xg + 3, xg - 12, n), np.zeros(n), np.zeros(n)], 1)
    keeper = np.stack([np.full(n, xg - 0.5), np.full(n, 1.0), np.full(n, 0.5)], 1)

    def run(pts, frac=0.66):
        tr = _trail_from_3d(pts, POSE, W, H, 180.0, np.arange(len(pts)), noise=0.3,
                            vspan=180.0)
        cut = max(1, int(len(tr) * frac))
        return predict_occluded_goal(tr[:cut], POSE, SIDE, W, H, 180.0, 180.0, fps=FPS)

    ev = run(roll)
    assert len(ev) == 1, f"occluded roll-in expected 1 trajectory goal, got {len(ev)}"
    assert abs(ev[0]["mean_z_m"]) < 1.0, ev[0]
    assert 1.7 <= ev[0]["t_start"] <= 2.2, ev[0]
    assert len(run(wide)) == 0, "wide occluded shot must not be a goal"
    assert len(run(over)) == 0, "over-bar occluded shot must not be a goal"
    assert len(run(away)) == 0, "ball moving away must not be a goal"
    assert len(run(keeper)) == 0, "static keeper must not be a goal"
    print("  trajectory occluded goal: PASS (roll-in=1; wide/over/away/keeper=0)")


def test_trajectory_px_mouth_entry():
    """Ball pixels head into the goal-mouth quad, vanishing just before it."""
    mouth = np.array([[100, 100], [200, 100], [200, 160], [100, 160]], float)
    n = 26
    fr = np.arange(n)
    into = [(x, 130.0) for x in np.linspace(40, 200, n)]          # aimed at mouth centre
    past = [(x, 320.0) for x in np.linspace(40, 200, n)]          # aimed well below it
    still = [(60.0, 130.0) for _ in range(n)]                     # static

    def trail(xs_ys, cut_x=92.0, conf=0.85):
        out = []
        for i, (x, y) in enumerate(xs_ys):
            if x < cut_x or (i == 0 and xs_ys is still):
                out.append((x, y, int(fr[i]), conf))
        return out

    ev = predict_occluded_goal_px(trail(into), mouth, side="left", fps=FPS)
    assert len(ev) == 1, f"mouth entry expected 1 trajectory goal, got {len(ev)}"
    assert ev[0]["mouth_signed_px"] >= -14.0, ev[0]
    assert len(predict_occluded_goal_px(trail(past), mouth, side="left", fps=FPS)) == 0, \
        "path passing below the mouth must not be a goal"
    assert len(predict_occluded_goal_px(trail(still), mouth, side="left", fps=FPS)) == 0, \
        "static ball must not be a goal"
    print("  trajectory px mouth-entry: PASS (into=1; below/static=0)")


def test_fast_approach_segment():
    """Return the trailing fast run, cutting the slow occlusion-tail that follows."""
    # fast approach frames 0..11, then slow drift frames 12..17
    pts = []
    for i in range(12):
        pts.append((i / FPS, 40 + 8 * i, 130.0, 0.9))      # ~192 px/s fast
    for i in range(12, 18):
        pts.append((i / FPS, 136 + 1 * (i - 12), 130.0, 0.8))  # slow drift
    seg = fast_approach_segment(pts, fps=FPS)
    assert seg is not None, "expected a fast approach segment"
    assert seg[-1][0] < 12 / FPS + 1e-6, f"tail not cut: end={seg[-1][0]:.3f}"
    assert len(seg) >= 5, seg
    # all-static input: no fast run
    still = [(i / FPS, 60.0, 130.0, 0.9) for i in range(20)]
    assert fast_approach_segment(still, fps=FPS) is None, "static must yield no segment"
    print("  fast approach segment: PASS (fast run kept, slow tail cut, static=none)")


def test_physics_curved_shot():
    """A curved (accelerating) shot into the mouth needs the physics model."""
    mouth = np.array([[100, 100], [200, 100], [200, 160], [100, 160]], float)

    def make(x0, v0, a, y0, vy0, ay, n):
        tr = []
        for i in range(n):
            tt = i / FPS
            tr.append((x0 + v0 * tt + 0.5 * a * tt * tt,
                       y0 + vy0 * tt + 0.5 * ay * tt * tt, i, 0.9))
        return tr

    into = make(0.0, 150.0, 600.0, 130.0, 0.0, 0.0, 8)    # accelerating into mouth
    away = make(0.0, 150.0, 300.0, 130.0, 300.0, 0.0, 8)  # curves down, away
    ev = predict_occluded_goal_px(into, mouth, side="left", fps=FPS)
    assert len(ev) == 1, f"curved into-mouth expected 1 event, got {len(ev)}"
    assert ev[0]["motion_deg"] == 2, f"expected physics deg2, got {ev[0]['motion_deg']}"
    assert len(predict_occluded_goal_px(away, mouth, side="left", fps=FPS)) == 0, \
        "curved-away shot must not be a goal"
    print("  physics curved shot: PASS (into=1 deg2; away=0)")


def test_detect_shots():
    """Shots on target: every fast run whose extrapolated path reaches the mouth."""
    from calib.goal_detect import detect_shots_px, goal_mouth_polygon
    poly = goal_mouth_polygon(POSE, "left", W, H, 180.0, 180.0)
    c = poly.mean(0)
    n = 10
    into = [(float(c[0] - 12.0 * (n - 1 - i)), float(c[1]), i, 0.9) for i in range(n)]
    away = [(float(c[0] - 120.0 - 12.0 * i), float(c[1]), i, 0.9) for i in range(n)]
    slow = [(float(c[0] - 2.0 * (n - 1 - i)), float(c[1]), i, 0.9) for i in range(n)]
    ev = detect_shots_px(into, POSE, "left", W, H, 180.0, 180.0, fps=FPS)
    assert len(ev) == 1, f"into-mouth run expected 1 shot, got {len(ev)}"
    assert ev[0]["side"] == "left" and ev[0]["approach_px_s"] > 200, ev[0]
    assert detect_shots_px(away, POSE, "left", W, H, 180.0, 180.0, fps=FPS) == [], \
        "ball moving away from the mouth is not a shot"
    assert detect_shots_px(slow, POSE, "left", W, H, 180.0, 180.0, fps=FPS) == [], \
        "slow ball movement is not a shot"
    assert detect_shots_px(into, POSE, "right", W, H, 180.0, 180.0, fps=FPS) == [], \
        "left-goal shot must not register at the right goal"
    print("  shot events: PASS (into=1; away/slow/wrong-goal=0)")


if __name__ == "__main__":
    print("goal detect tests:")
    r = synthetic_test(verbose=False)
    assert r["pass"], r
    print("  synthetic roll/wide/over/far: PASS")
    test_metre_rule_fires_only_for_roll_in()
    test_vspan_threading()
    test_entry_rule_one_event_and_rejects_static()
    test_entry_rule_false_positives()
    test_trajectory_occluded_goal()
    test_trajectory_px_mouth_entry()
    test_fast_approach_segment()
    test_physics_curved_shot()
    test_detect_shots()
    print("ALL PASS")
