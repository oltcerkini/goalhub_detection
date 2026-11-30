# GoalHub VR180 — Plain-Language Plan

_Read this first. `VR180_ROADMAP.md` keeps the technical detail; this file stays short
and I update it after each step. You do NOT need to track the technical threads._

## The goal

Upload a 180° match video → the app finds **players + ball** → positions/distances in
**metres** → simple **events (goals)** → a **follow-camera video**.

## How we work

- **I pick the next step** from this plan, do it, and update "Status" here.
- **You only do something where a row says "needs you."** Everything else I handle.
- I don't move on claiming success without a measurement.
- If you ever feel lost: just read the **Current step** line and the **Needs you** section.

## Current step

**RESUME HERE (say "continue"):** saved 2026-11-30. **Steps 1–3 ✅ done. Step 4
partly fixed; Step 5 started.** Your two complaints are addressed: **the goal box now
sits on the real goal**, and **the ball marker no longer draws a player as the ball**.
But the ball is genuinely ambiguous with players' feet at ~10 px (enhancers tested — no
help), so I'm **not** claiming automatic goal confirmation works. I started **Step 5
(analytics)** and **the pitch heatmap works**; see the honest state below.

**What I fixed this session (all measured):**
- **The goal box is now anchored to the actual painted goal, not the calibration.**
  I found why it was off: the calibration is fitted to the *ground* lines, and its
  3-D goal-frame projection is a skewed parallelogram that misses the real goal by
  ~15–30 px even on the calibration frame. Worse, the goal slowly creeps during the
  match (the camera is ~static, <3 px global drift, but the two goals drift in
  *opposite* directions — a slight camera roll), so no single static box can fit.
  Fix: the box is your **traced goal outline**, template-tracked from your trace
  frame onto every frame. Measured on your clip: track score **0.94**, both goals'
  boxes verified sitting on the paint. (See `out/_goal_visual2.jpg`.)
- **The ball marker is honest now.** The pipeline knows every player box; if the
  lock-on "ball" lands inside a player's body it draws **"ball lost"** instead of a
  ball. Measured against your 18 hand labels on your clip: at **t=1283 the tracked
  ball is 3 px from your label**; at the goal line **t=1287 it is ~74 px off and
  sitting on a player** → now correctly shown as "ball lost".
- **A goal is only called when BOTH checks pass:** (1) the goal box is verified on
  the painted goal, **and** (2) the ball trail at the crossing is *not* riding on
  players. On your clip both boxes verify, but the crossing at **1287.6 s** is 69 %
  on players → it is reported as a **"possible goal — ball lost at line"**
  (a *candidate*, not a confirmed goal). So the app shows **0 confirmed goals** for
  this clip. That is the honest result given the ball is occluded at the line.

**Still NOT working / the one real blocker:** at ~10 px in the 180 fisheye far goal,
the ball is **ambiguous with the keeper's feet/shoes**. Tested and ruled out this
session (all measured): classical enhancers (cubic/lanczos/CLAHE/unsharp/denoise) and
**real AI super-resolution (EDSR 4×)** — ball conf **0.81→0.82**, no gain; multi-scale
consensus (ball in 4/5 scales, the FP in 5/5); tracking-gate sweeps (default already
best); a **tiny fine-tune on 11 verified goal frames collapsed the model** (open-play
0.9→0.5/0.0); and **auto-labeling is unusable** — it latched ad-board "0"s, line
marks, and players' bodies (circular: it uses the same confused detector). Also
confirmed the model was **already trained on ~200k+ pseudo-labeled frames**
(YouTube/DJI/public, rounds 3→7) — so it is NOT a data-volume problem.

**So there are only two real levers:** (a) a **human-verified** ball dataset
(semi-auto: I prep candidate crops, you approve/reject) — the honest version of
"more data + train"; or (b) a **closer camera** (bigger ball, no crowd ambiguity) —
the guaranteed fix.

**TOMORROW: high-level research** on which ball strategy to commit to — verify-label
dataset campaign vs closer-cam product decision vs alternative detectors/approaches —
*before* spending more effort. The working state below is preserved and committed.

**Step 5 started (this session):** new `stats180.py` turns a VR180 track into a
**pitch heatmap** on a real-dimension pitch — **demonstrated on a 37 s open-play
stretch** (`out/_stats_heatmap.jpg`): play concentrates around midfield and the
attacking penalty box, exactly as expected. It also computes per-player distance and,
when kits cluster cleanly, a team split + possession. On this clip, though, **track
IDs fragment** and the two kits don't separate automatically, so **per-player distance
is rough and team/possession are flagged unreliable** (not shown as fact). **Track-ID
fix shipped this session:** the player tracker was giving one id to **several
detections in the same frame** (a bug) and its appearance Re-ID was **disabled**
(`frame=None`). Fixed both — duplicate-id entries **132→0** on a 120-frame test and
fragments dropped (42→38 ids). Far-field fragmentation/jitter still limits per-player
distance, so the **heatmap stays the solid stat**; per-player/team stats stay
approximate and are labelled so. Next: tiny-far-player Re-ID and/or wire the heatmap
into the app.

**No action needed to keep going** — the stats side needs nothing from you. The ball
retrain path would need those ~15–20 goal-scrum labels; your pitch trace is fine.

✅ **Step 1 done** — virtual follow-camera + MP4 built and verified (clean perspective
view that pans to the action; new video in the app).

✅ **Step 2 done** — all six clips ran for short slices. Two big cheap bugs fixed:
player detection was being crippled by a wrong default vertical span (one clip found
only 3 players/frame where there are ~25) and the night clip's auto pitch-mask was
throwing away almost every player. After the fix every clip finds its players:
~22–33 per frame across normal/night/stereo/portrait/wide.

✅ **Step 3 done** — calibration is now fitted in **pixels** (it lands on the paint,
not just "low metres on average") and the earlier assumption that the video spans
180°×180° was wrong: the solver now finds the real spans (~149°×61° for your Barca
clip). On your original trace the fit error dropped from ~145 px to **5.4 px**, and
the calibration now produces metre positions with a median error under a metre.
You can also **see the fit**: after calibrating, white dashed lines show the fitted
pitch on your frame — if they sit on the painted lines, it's good. No action from you.

## What already works

- ✅ 180° video loads, crops correctly, handles stereo/night/portrait layouts
- ✅ **Players** detected + tracked well across the pitch — now consistent across all
  six clips (normal, night, stereo, portrait, wide) after the vertical-span fix
- ✅ Camera calibration from your traced pitch → positions in metres — now fitted in
  pixels (the projected pitch lands on the painted lines; ~5 px on a good trace) and
  **verifiable on screen** (white dashed overlay after calibrating)
- ✅ Off-pitch filtering (spectators/benches dropped)
- ✅ Web app: upload → trace pitch → process → **annotated MP4** back
- ✅ **Ball** tracked reliably on normal/closer footage (70% frames, ~2 px median)
- ✅ **Virtual follow-camera** — a perspective "follow shot" rendered to MP4, shown in the app

## The plan, in order

| # | Step | Who | Status |
|---|------|-----|--------|
| 1 | **Virtual follow-camera + MP4** — smooth camera that follows the action; render a clean MP4 | me | ✅ **Done** |
| 2 | **Run the pipeline on all your clips** (night, stereo, portrait, wide) and fix the cheap failures | me | ✅ **Done** |
| 3 | **Make calibration easier + more accurate** | me + your camera specs | ✅ **Done** — your specs are optional now; the spans are solved from the pitch |
| 4 | **Ball near goals / goal detection** — must work from the normal match camera (not behind-goal) | me | **Box on goal ✅, honest ball marker ✅; event still UNCONFIRMED** — goal box now anchored to the painted goal (tracked trace, score 0.94), marker says "ball lost" in the crowd; but the ball is occluded at the line so a goal is only a *candidate*. Next: recover ball identity through the crowd |
| 5 | **Events & analytics** (possession, shots, goals, heatmaps) from metre positions | me | **Started** — pitch heatmap works (`stats180.py`); fixed a player duplicate-ID bug + re-enabled appearance Re-ID (dup ids **132→0**, fewer fragments). Far-field fragmentation/jitter still limits per-player distance & team/possession. Next: tiny-far-player Re-ID + wire heatmap into app |

## The few things I actually need from you (only when listed)

1. **~15–20 labeled frames** — ONLY if we choose to retrain the ball (step 4), from the
   normal match camera view. **Not now** — first I'll try the no-new-data fix.

That's the whole list. If you have none of these handy, it's fine — steps 1–2 need
nothing from you.

## Known limits (so nothing surprises you)

- **The normal match camera means a ~10 px ball at the far goal.** That's the real
  target (a behind-goal camera is not the product), so step 4 has to beat that limit
  with smarter processing — zooming into the goal area and following movement,
  ignoring still things like the keeper/post — or with a small retrain on your view.
  Not failed; a known hard step.
- **Calibration accuracy now depends mainly on tracing neatness** (a 145-point
  hand-drawn edge wobbles by ~10 px). The app shows the fit so you can see when a
  line needs redoing. Camera specs are no longer needed — the spans are solved.
- Player detection is considered **done** and is not being changed.
