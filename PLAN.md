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

**RESUME HERE (say "continue"):** updated **2026-12-16 (end of day)**. Ball + goal + teams
+ off-pitch all working. Everything done 12-16, in order:
1. Zoom-first ball: validated → **no gain, stays env-gated OFF**.
2. Follow-cam pitch aim now vspan-aware.
3. **Team classifier upgraded**: 0.640→0.893 on 75 labelled tracks (annotation_teams/,
   scripts/team_eval.py) — hue rule for refs/GKs "Other" + luminance-contrast feature.
4. **Structural priors** (user idea): team_structure.py — GK by penalty box, assistant
   refs by touchline, ≤10 outfield/team/frame (players ≤22+GK); json has team_labels/
   team_roles.
5. **Stabilization** (`stabilize180.py`, opt-in `--stabilize`): visual gyro + remap;
   synthetic-shake test PASS; **lock-on under stabilization FIXED** (beam `_chains`,
   raw-space goal subsystem + mapped trail) → baseline AND `--stabilize` confirm GOAL
   left t=1284.3533; PASC 0 fakes. **App integration**: `/api/process` `stabilize` option
   default "auto" (measure_shake probe → --stabilize only when shaky; true/false force);
   results expose `stabilized`/`stabilize_auto`; UI shows it. (Corrected earlier artifact:
   "Sports shake" was per-frame fisheye-shift jump; library clips are steady.)
6. **Role classifier (player/referee/keeper) trained → NEGATIVE** (CNN 0.958 & SigLIP
   probe 0.958 vs hue rule 0.972) → rules stay, scripts kept.
7. **stats180 team split unified** with TeamClassifier+TeamStructure; fixed possession
   bug (assistant referee was "nearest to ball" on 38/101 frames).
8. **Calibration easier — auto-snap** (`calib/auto_snap.py`, wired in `/api/calibrate`):
   rough trace curves are snapped onto the painted white lines before solving (goal-frame
   labels untouched; raw trace kept as `_trace_raw.json`). Measured: trace paint score
   0.26→0.62; projected-pitch paint coverage 0.151→0.190 (≈ anchor 0.186; with the updated
   mask: raw 0.188 → snapped 0.253); **goal window 300f with snapped calib still confirms
   GOAL left t=1284.3533 trusted**. Turf mask generalized (colour-dominance rule) —
   verified on sports-night, DD-WOLVES-night, PASC-day and Barca frames (pitch mask
   fractions 0.52–0.64).
   **12-17: sloppy-trace robustness DONE** — auto-snap pulls jittered traces back
   onto paint (on-paint 0.46→0.67 / 0.36→0.50, clean 0.60→0.77; all solves valid);
   goal re-validated with new-mask snapped cal: **GOAL left t=1284.3533 trusted**
   (boxes 0.94/0.95, n=300). Snap UI hint added. **Auto-propose curves (zero-click):
   trialled and NEGATIVE** (`scripts/exp_auto_propose.py`) — photometric global fit
   collapses into degenerate compressed-pitch poses; traced+auto-snap stays the
   method. **Solver fix shipped (12-17): uniform equirect density** (vspan =
   span·H/W, median-based candidate selection) — 5/7 saved traces better paint
   coverage, 1 invalid→valid; goal regression with new cal: GOAL left t=1284.59
   trusted. Open: painted interior vs boundary features conflict by tens of px under
   the equirect model (far line ~20–35 px off, circle ~60 px high); interior refits
   match the circle but break the near touchline (auto-refit 103 px, manual refit2
   ~730 px — it wasn't a valid calibration) → not adopted; trace solve's compromise
   kept. **12-17 late shipped:** GK→team attribution (`gk_teams`) + shot events
   (`shot_events`, 1 shot left t=1284.36 → goal 1284.59; 0 false). Next: DP/snake
   auto-trace; snap UI preview.

**12-17 late — user feedback round: team-label stability + stabilizer check:**
- Team colours were flickering: labels only changed at the 96-frame re-cluster, new/
  re-id'd tracks stayed "Unknown" up to 4 s, the 40-frame warm-up showed everything
  grey, the ≤10/team frame cap cut by per-frame conf (flicker), spurious "Other" from
  one noisy sample, and re-cluster could rename teams. Fixes (TeamClassifier +
  frame_labels + pipeline): live per-sample voting once a cluster model exists (new
  track labelled after 2 samples; `all_labels` includes live labels), cluster centres
  matched to previous so Team A/B names never swap, hysteresis on label flips
  (flip only if own votes ≥2× support), Other hue must hold in ≥60% of samples,
  first cluster as soon as 8 tracks have ≥2 samples (was: 40 frames), cap keeps
  tracks by sample count then conf. Results on the same 150f @1274 run: first team
  frame 39→8, Unknown player-frames 37.8%→22.5% (18% after warm-up), label flips
  7→5 (remaining are role acquisitions GK/Ref: expected), Team A/B 21/19→21/17,
  `team_eval` unchanged 0.893, new `test_team_stability.py` passes. Render json now
  carries per-player `team` per frame (for the app/verification).
- Stabilizer complaint checked with measurements: shake probe on all 6 library clips
  — 5 steady (std 0.012–0.045°, max step 0.03–0.22°), only Barca-Challenger opening
  flagged (1.19° / 7.24°) but frames 0–8 are a start-up bump with motion-blurred
  frames where rotation estimation fails (NONE at down 2/3/4) → nothing for
  rotation stabilization to estimate; after the bump the clip is steady. So auto
  correctly skips stabilization on steady clips (UI shows "steady"); added a
  `stabilize` selector (auto / always / off) to the app form so it can be forced.

**12-17 late — GK→team attribution + shot events (shipped):**
- `TeamStructure.gk_teams(team_of)`: attributes each keeper to Team A/B from pitch
  geometry — the team whose outfield mean x is more negative defends the -x goal
  (shapes shift with the ball; the defending team sits between ball and own goal).
  Validated on the 1274 window: GK −x → Team B, GK +x → Team A, and an independent
  cue (mean GK↔team distance: 41 vs 50 m; 34 vs 39 m) agrees. JSON gains
  `gk_teams`; render tag shows "GK (Team B)"; unit test in test_team_structure.
- Shot events: `goal_detect.detect_shots_px` — every fast coherent ball run
  (conf ≥0.5, ≥80 px/s, ≥4 steps) whose extrapolated pixel path reaches a goal
  mouth. JSON gains `shot_events` (deduped per side 5 s, `goal_t` linked to a
  confirmed goal). Real run: exactly 1 shot — left t=1284.36 (274 px/s),
  goal_t=1284.59; 0 on the other side; 0 in the pre-goal 150f window; unit test
  in test_goal_detect. Needs --goals + valid calibration (goal_pose).

**12-17 — auto-snap robustness + UI hint (validated):**
- `scripts/_snap_robust.py` (jittered trace σ4/drift3, σ8/drift5; solve raw vs snapped):
  snapping pulls the trace back onto paint in every case — on-paint trace fraction
  clean 0.60→0.77, noisy-4 0.46→0.67, noisy-8 0.36→0.50; all solves valid=True.
  Projected-pitch coverage is not a clean discriminator (noisy 0.259→0.247,
  0.263→0.220; kept line sets differ) → on-paint trace fraction is the evidence.
- Goal re-validated with new-mask snapped calibration + snapped trace, 300f @1274:
  **GOAL left t=1284.3533 trusted** (boxes score 0.94/0.95, paint 0.59/0.62, n=300).
  Note: without `--trace` the goal-box anchor cannot verify (box_ok=False) — pass it.
- UI: trace step says "A rough trace is enough — lines snapped onto painted white
  lines automatically"; calibrate status appends snap stats.
- **Zero-click auto-propose (NEGATIVE, experiment kept):** `scripts/exp_auto_propose.py`
  fits pose+spans directly to the paint map (DE over 8 params). Every objective tried
  (mean paint along curves, turf covered/hull area, mask-F1, tangent-aligned paint
  score) is gamed by degenerate "compressed-pitch" poses (grazing camera at the horizon,
  curves squashed onto the white track band). Local refinement from canonical sideline
  seeds stays near the seed; seed ranking picked an off-pitch solution on frame 100s.
  Note the existing traced cal itself fits halfway/near-line well but its centre circle
  and far touchline are visibly off the white paint → room for improvement, but not via
  raw photometric fitting. Future idea: DP/snake extraction of the painted curves, then
  the existing trace solver. **Retried 12-17 late** (`scripts/exp_auto_propose2.py`):
  uniform density + realistic sideline camera box + zero-intolerant per-curve
  sqrt-coverage score — DE reaches 0.80 vs 0.576 for the real calibration, but the
  winner is still a collapse (near touchline above far, circle 11 px tall). The
  trace+auto-snap flow stays the zero-click closest; auto-trace via DP remains open.
- **Calibration-accuracy finding → root cause + fix (uniform equirect density):**
  the trace-only fit was under-determined in depth; fitting vspan freely let it drift
  to a distorted local minimum (vspan 51° instead of the uniform-equirect 69–70°).
  Evidence: an equirect frame (cropped or not) has equal angular resolution on both
  axes → vspan = span·H/W; the independent interior-point refit (`_calib_refit2.json`)
  landed at ratio 0.46 ≈ uniform; synthetic self-test passes with the constraint.
  **Shipped:** `fit_pixel(..., uniform_density=True)` fits 7 params (span, vspan
  derived) and selects candidates by median (the old 90% trim could win by abandoning
  a whole curve); `calibration_from_traces` defaults `uniform_density` true (opt-out
  flag in the trace JSON). Cross-clip test on 7 saved real traces: paint coverage
  better on 5/7 (mean 0.203 vs 0.183), 1 trace invalid→valid (7ea9a142), and the free
  fit produced an absurd vspan 188° on 79b2404f; worse on 2 (7d1b8b0b 0.244 vs 0.314,
  78c3926d 0.136 vs 0.155). Goal regression with the new Barca snap-solve calibration
  (span 148.7 / vspan 69.3): **GOAL left t=1284.59s trusted** (boxes 0.94/0.95,
  n=300; lock-on seed unchanged). Tests: test_metric_roi, test_goal_detect,
  test_goal_anchor, test_trace_roi ALL PASS.
- **Residual open (paint inconsistency):** the painted far touchline is ~20–35 px
  off the equirect-rectangle model and the projected centre circle sits ~60 px above
  the painted one. Pitch-dim sweep, cubic vertical-distortion fit, and interior-point
  refits do not reconcile it — the painted interior and boundary features conflict by
  tens of px under the equirect model. **Correction:** the manual interior refit
  (`_calib_refit2.json`) matches the circle/far line (744 vs 741) but breaks the near
  touchline by ~730 px and tilts the halfway → not a valid calibration (explains why
  swapping it in broke goal detection). Auto-refit (`scripts/exp_auto_refit.py`) same
  failure (interior 0.9 px, near touchline 103 px off) → not adopted. Auto circle
  detection itself works (`scripts/exp_snap_circle.py`, translate+scale grid on the
  paint map). The trace solve's compromise (near 8.8, goals 4.3/4.4, halfway 1.8 px,
  far 34 px) is the honest balance until a better projection model or cleaner paint
  evidence exists.

**12-14:** ported the drone-era guided-zoom ball re-detection
(open-play coverage 35→41/50, median 2.4→2.1 px; goal still 9/9; safe on VR180) and shipped
the **calibration decouple** (overlay drawn from the refit, detection keeps original).
**Heatmap + summary are now wired into the VR180 app** (Step 5). Fine-tuning on labels +
SoccerNet both *hurt* fisheye (Route A fine-tune measured negative) → kept the original
detector; Route B stays a contingency.

**12-14 later — player detector FINE-TUNED (measured win, wired as default):** built a
VR180 tile-domain dataset by teacher distillation (6,011 train / 1,047 val tiles from the
equirect clips + the 5 dual-fisheye clips via the new `dual_fisheye.py` perspective-tile
renderer; teacher = yolo26l@1920, student trained at 1280). **Round 2 `yolo26l_vr180.pt`**
beats baseline on the same held-out tiles @1280: recall 0.661→**0.790**, F1 0.768→**0.802**,
small/far players recall 0.32→**0.63** (conf 0.25). Real pipeline A/B: 24.1→26.0 players/frame,
goal detection unchanged (left goal t=1284.35s occluded-at-mouth). Wired: `PLAYER_MODEL`
prefers `yolo26l_vr180.pt` when present (else baseline), `PLAYER_CONF=0.25` for it; overrides
`--player-model/--player-conf`. **Ball fine-tune = negative** (50 VR180 auto-labels → model
collapsed 0/12 & 0/9; baseline kept; auto-label lock-on latches onto static sideline objects
without a pitch ROI). Team fixes: sample jersey colour from clean frame (not the overlaid
`vis`), drop 1-sample tracks from clustering.

**12-15 — dual-fisheye clips now run through the pipeline/app:** `equirect.normalize_frame`
auto-detects raw dual-fisheye SBS/mono input (portrait eye) and converts it to a 2400×1600
equirect (vspan 120) via `dual_fisheye.to_equirect_auto`, which auto-shifts the tilted
camera so the field sits inside the fixed tile grid. Pipeline ball path switched to content
for converted clips. Verified: PASC clip slice detects ~37 people/frame (incl. spectators;
ROI filtering needs a trace as usual), app frame-grab converts, equirect clips unchanged.

**12-15 — ball phantom-trail fix (found on the PASC clip):** guided zoom was sustaining
fake ball tracks on winter-grass texture (zoom hits conf 0.2–0.68 on grass flecks). Now zoom
may only sustain a track ≤25 frames after a *confident* full-frame hit (conf ≥0.10) near it,
and the trail marker is drawn only when conf ≥0.30 and not predicted. Flat-clip eval: 37/50
coverage (baseline 35), median 2.1 px, ≤10 px 0.95; PASC phantom window → 0 visible fake
markers. Also made the fisheye vertical shift deterministic per clip (median of 10 frames,
stored in upload meta) so app trace frames and pipeline frames align.

**12-15 later — normal-looking output camera + enhancement tests (no detection changes):**
follow-camera video now renders **clean 1920×1080** from the un-annotated frame, default
**FOV 50° zoom**, follows a confident ball (conf ≥0.30, not predicted) or the play centroid,
smoothly panned; `--follow-overlay` restores boxes, `--follow-fov` tunes zoom. Render-only —
detection/tracking untouched. Enhancement-on-input ("x-ray") tested on ball GT: raw stays
best overall; CLAHE helps Route A patch GT 10→12/12 but hurts full-frame (33→25/50);
sharpen/gamma/white-mask/top-hat/gray no net win → not adopted. Ball-label mining extended
to all clips via grass-colour pitch ROI (`--auto-roi` in ft_vr180_ball_extract.py).

**12-15 — ball resolution upgrade (validated, no retrain):** ball fine-tunes on mined
labels (VR-only 253 pos, x-ray 3-channel input, mixed with 5,000 SoccerNet_H250 images)
all collapsed on human GT → retraining abandoned (root cause: original ball model was
trained on 3840×833 pitch crops with ~20 px balls; our mined targets are 4–6 px).
Instead, raising the ball model's inference resolution 1024→**1280** (new TRT engine from
the same weights) improves everything: flat coverage 33→37/50, median 2.2→1.8 px, ≤10 px
.91→.97, Route A 10→11/12, Goal GT 9/9. Wired: open-play ball detection (full-frame +
guided zoom) uses the 1280 engine; the **goal lock-on stays on the validated 1024 engine**
(switching it to 1280 broke the Route-C approach, reverted; goal confirmed t=1284.35 again);
PASC phantom window still 0 visible fake markers.

**12-15 — zoom-first ball detection (CODE WRITTEN, env-gated OFF):**
user's architecture idea — detect the ball on a zoomed perspective view of the action
(ball ~20 px, model's training scale) while the wide tiled pass keeps global awareness of
players outside the zoom. Implemented in `vr180_pipeline.py` (+ `perspective_px_to_equirect`
in `spherical_projection.py`), env-gated `VR180_ZOOMVIEW_BALL=1` (default OFF).

**12-16 — zoom-first VALIDATED → NO GAIN, stays OFF (not enabled):**
- Goal window (300f @1274, gate ON): left goal still confirmed **t=1284.353**
  occluded-at-mouth; trail byte-identical to baseline (101 pts, 0 diff).
- PASC 69 s 60f: **0 visible fake markers** (25 low-conf/predicted frames). PASS.
- FC-Dallas 855 flag clip: trail identical to baseline — still rides the yellow flag
  (17 pts, same coords). Not worse, not fixed.
- Why the no-op: FOV 50° over 1920→model input 1280 = ~26 px/deg; the far ball stays
  ~11 px and the model returns **zero zoom-view detections on every frame**. Guided zoom
  works because it runs at ~165 px/deg (180 px direct equirect crop ×3, gated near the
  ball prediction). Narrowing FOV doesn't rescue acquisition: FOV 25 → still 0 dets;
  FOV 15 → dets, but on wrong objects (player white sock; building-window dot at 0.65
  when aimed AT the true ball). Cubic/lanczos remap doesn't help; a perspective view is
  blurrier than a direct crop. Centroid-centred 300–600 px equirect crops also find socks.
  Note `BallLockOn.scan` (300 px ×3, 1024 engine, chain acquisition) already is the
  working zoomed acquisition path. Kept: gate OFF; `VR180_ZOOMVIEW_FOV` env-overridable.

**12-16 — small queued items:** follow-cam `compute_camera_pose` is now vspan-aware
(`v_span` passed through `equirect_xy_to_spherical`; default 180 unchanged) — no more
pitch bias on narrow-vspan content. Team accuracy: tried SigLIP-base embeddings + KMeans(2)
on torso crops (`scripts/exp_team_siglip.py`, `out/_team_siglip_sheet.jpg`) — clusters mix
dark/white kits (4/16 agreement with colour KMeans) → negative; colour BGR KMeans stays.

**12-16 — TEAM ASSIGNMENT UPGRADED (measured, wired into `TeamClassifier`):**
- Built a hand-labelled validation set: 75 tracks over 3 Barca windows
  (`annotation_teams/*_labels.json`, sheets + `scripts/team_sheets.py`), eval harness
  `scripts/team_eval.py` (crops cached in `out/_team_cache`). Old classifier: **0.640**
  agreement (teams 46/54, referee/GK "Other" only **2/22** — refs yellow/keeper red-cyan-lime
  were forced into a team).
- New `TeamClassifier`: (1) "Other" by chromatic hue rule on the track's median kit colour
  (`is_other_kit`: ref yellow h 14-42 s≥55 v≥75; GK cyan h 82-102 s≥75; GK red h≤12/≥165
  s≥65 or dark-red h 13-22 s≥120 v<80); (2) remaining tracks KMeans(2) on
  [median mean-BGR, luminance contrast p85/p15 ×50] (dark kit with big white numbers was
  being averaged into grey/white); hue/contrast computed on raw (un-gamma'd) pixels;
  deterministic 200-pixel subsample (was unseeded random → labels flickered between runs).
  **New: 0.893 agreement (67/75)** — teams 48/54, Other 19/22 (per window 26/27, 25/27,
  16/21). Rejected on measurement: SigLIP embeddings (above), HSV histogram, Lab, multi-region,
  luminance percentiles (worse).
- Verified in real pipeline render (60f @855: white→blue, dark→red, refs→yellow Other;
  short late tracks stay Unknown until ≥2 sampled frames / next re-cluster).
- Still noisy: very small far players; tracks seen in 1 frame get no label ("Unknown").
  PASC track JSON has no trace ROI → not usable for validation (junk crops).
- **Queued (user asked): camera stabilization** — per-frame global motion (yaw/pitch/roll
  from feature tracking) → re-project to a stable reference frame so a once-traced
  calibration stays valid on shaky clips; research + prototype next.

**12-16 — STRUCTURAL PRIORS (user idea): ≤22 players on pitch, 11 per team, GK each, refs:**
- New `team_structure.py` (`TeamStructure`, `frame_labels`): from calibrated pitch
  positions per track — goalkeepers by penalty-box occupancy (≥50% of frames inside a
  box, goal side −x/+x), assistant referees by touchline occupancy (|z| ≥ width/2−1.5);
  main referee still by the colour hue rule ("Other"). Per frame: positional roles win
  over colour → boxes draw "GK" (orange) / "Referee" (yellow); outfield capped at 10 per
  team per frame (best-conf kept, excess → Unknown) so players drawn ≤ 22 + GK.
- Validated: 6/6 expected roles on the 2 labelled windows (GKs t13/t43 & t15/t36,
  assistants t5/t35), no false roles; `test_team_structure.py` passes; 150-frame pipeline
  run @1274 (`out/_struct_check.mp4`): Team A mean 9.5 max 10, Team B 9.2 max 10, GK 2,
  total players max exactly 22. Pipeline json now carries `team_labels` + `team_roles`.
- Open: GK→team attribution (keeper kits differ; side known but not which colour team
  defends that goal reliably) — GK is its own label; referee role classifier via training
  is the next step if the hue rule leaves gaps; stats180 still has its own older
  `split_teams` (Lab a,b) — unify with TeamClassifier + structure for possession.

**12-16 — CAMERA STABILIZATION PROTOTYPE (opt-in `--stabilize`, measured):**
- New `stabilize180.py` ("visual gyro"): per-frame 3-DoF rotation (yaw/pitch/roll) between
  consecutive equirect frames — good-features + subpixel Lucas-Kanade (forward-backward
  checked) → RANSAC Procrustes on unit rays (coarse 0.20°, then 3 rounds re-fit on the
  0.05° tight cluster so moving players can't bias it) → spherical remap onto the reference
  orientation (anchor = calibration trace frame `source_image` frame_85s.jpg, else
  `--stabilize-anchor`, else first frame). `test_stabilize180.py`: synthetic rotation
  recovery 0.000–0.003° (warp round-trip diff 9–17 → 0.6).
- Bugs found+fixed on the way: half-pixel offset in the warp output grid; ORB integer
  keypoints (±0.5 px) biased slow drift → LK; loose 0.35° RANSAC tolerance let players
  into the fit (0.2 px/frame fake yaw drift on a static clip) → tight refinement;
  feature mask excludes saturated glare (floodlights), crushed blacks, side borders.
- **CORRECTION (12-16 evening): the first "shake scan" results were ARTIFACTS.** With
  `normalize_frame` re-estimating the fisheye vertical shift per frame (when no shift is
  passed) the Sports clip's estimate jumps 2.03° at frame 44 → a fake 2° "shake" (and
  every per-frame measurement that called it without the clip shift inherited it). With
  the deterministic `dual_fisheye.clip_pitch_shift` the Sports clip is rock steady
  (consecutive median shift ≤ 0.03 px). Corrected whole-clip `measure_shake` screen
  (3×45-frame windows, fixed shift): Barca 0.021°, 11B 0.028°, DD WOLVES 0.024°, PASC Fire
  0.034°, Sports 0.0004°, PASC U11 DRV 0.022°, PASC U12 0.0007° = steady; **Barca-Challenger**
  shaky only in its opening window t≈0 (std 1.19°, step 7.2° — setup/bump at clip start);
  **PASC U11 Nether/VSA** mild (std 0.095°). The old "Sports 25.6→3.1 px" drift figure was
  measured through the per-frame shift and is retired. Valid stabilization evidence now:
  synthetic jitter (`test_stabilize_synth_shake.py`: step recovery 0.001°, last-vs-first
  diff 6.42→0.90 px, probe flags jittered clip 0.256°/0.47° vs clean 0.0003°, PASS);
  Barca 2970 s slow drift 2.3→0.9 px; DD static unharmed (0.7→1.0 px).
- Wired `vr180_pipeline.py`: `--stabilize` (default OFF), `--stabilize-anchor` (s);
  content stabilized before enhance/detection/render; json gains `"stabilize"` stats.
- **CAVEAT (RESOLVED 12-16 later):** on the Barca goal window `--stabilize` had changed
  the goal lock-on outcome — fixed below; stabilization now reproduces the baseline goal.

**12-16 later — LOCK-ON FIX UNDER STABILIZATION (validated):**
- Root cause chain: (1) warped frames drop one faint ball detection among the 5 lock-on
  scan frames → old greedy `_chains` broke on the first miss (`< min_len`); (2) with
  gap-skipping a nearby weak look-alike captured the chain → replaced by a small beam
  search in `BallLockOn._chains` (each state extends to candidates within `gate` with
  conf ≥ 0.5×chain-mean, or skips a scan, max 2 skips, beam 4; scoring left to acquire);
  (3) the lock-on *local tracker* then got stuck on a look-alike (white shorts) in warped
  frames — the goal subsystem was validated in raw pixel space, so with `--stabilize` the
  goal lock-on + paint anchor now consume the **raw** content, and after the run the raw
  lock trail is mapped into the stabilized (trace-aligned) pixel space through the
  per-frame rotation (`_map_trail_raw_to_stab`) so trail vs player boxes vs calibration
  polygons agree.
- Validated: baseline 300f @1274 (new beam chaining) → **GOAL left t=1284.35** trusted,
  seed (1283,771) n=4 — unchanged; `--stabilize` 300f @1274 → **GOAL left t=1284.35**
  trusted (occluded-at-mouth, approach 181 px/s, box verified); PASC 60f with
  `--stabilize` → 0 visible fake ball markers; mapping sanity raw(1283,771)→stab
  (1282.7,780.6) matches the measured stabilized seed. `test_goal_detect.py` ALL PASS.

**12-16 evening — STABILIZATION IN THE APP (auto shake probe):**
- `stabilize180.measure_shake(...)`: quick probe — 3×45-frame windows spread over the
  requested range, consecutive-frame rotation estimates; shaky = window jitter std > 0.08°
  or max step > 0.5°. On synthetic jitter it flags 0.256°/0.47° vs clean 0.0003°/0.0013°.
- `app180.py`: `_auto_stabilize(video, meta, cal, cal_v2, start, frames, opt)` — default
  `stabilize: "auto"` runs the probe in `/api/process` and appends `--stabilize` only when
  shaky; `true`/`1`/`on` forces it, `false`/`off` disables. Task stores `stabilized` +
  `stabilize_auto` (jitter stats); `/api/results` exposes both; `index180.html` shows
  "(stabilized: camera shake corrected)" and a muted probe line (steady / shake detected).
- Tests: `test_stabilize_synth_shake.py` PASS (rotation recovery 0.001°, frame diff
  6.42→0.90 px, probe shaky/clean); `_auto_stabilize` returns True/False correctly on the
  synthetic clips; TestClient smoke: GET / 200 (template has the new fields), POST
  /api/process {} → 400.

**12-16 evening — REFEREE / ROLE CLASSIFIER (trained, measured → NEGATIVE, not adopted):**
- Task: 3-class player / referee / goalkeeper from torso crops. Labels: annotation_teams
  A/B = player; O split by the visual labelling notes (refs yellow: 1274 t5/t8/t23,
  855 t1/t9/t35, 1080 t4/t10; others keeper; 3 ambiguous tracks dropped) → 72 tracks
  (54 P / 8 R / 10 GK), 2,915 cached crops (out/_team_cache).
- Tried (leave-one-window-out, track-level = mean of per-crop probs):
  1) tiny CNN from scratch (scripts/train_role_classifier.py, 3 conv + GAP, augment
     flip/crop/brightness/sat; after adding missing model.eval() in predict — BN bug made
     it predict "player" everywhere): **69/72 = 0.958** (P 54/54, R 7/8, GK 8/10).
  2) SigLIP-base frozen features + logistic regression (scripts/role_siglip_probe.py):
     **69/72 = 0.958** — identical misses.
  Colour-rule baseline on same tracks: **70/72 = 0.972** (R 7/8, GK 10/10). Both learned
  models miss the same ambiguous tracks (855 t1 mixed track; 855 t31/t39 cyan keeper,
  6–10 crops). → **rule + structure stay; classifier NOT wired** (no measured gain).
- Would unblock a win: more labelled referee/keeper tracks from diverse kit colours and
  lighting (non-yellow referees are the real prize — hue rule cannot see them by design).
  Scripts kept for that; validation-only model at out/_role_cnn_validation_only.pt.

**12-16 evening — stats180 team split unified with the pipeline classifier:**
- `stats180.split_teams` now reuses `TeamClassifier` (hue Other + contrast, deterministic)
  and `TeamStructure` roles (keepers/assistant refs excluded by pitch position) instead of
  its own older Lab a,b KMeans (`_torso_feature`/`GRASS_HUE` removed). `possession()`
  now only considers players that have a team label — a real bug: the nearest "player"
  to the ball on 38/101 frames was the assistant referee, which the old split had forced
  into a team.
- Checked on the 300f @1274 run (`out/_stats_unify*`): team split ok 14 vs 13, possession
  88 vs 13 (one team attacking this window), heatmap montage overall + TEAM 0 + TEAM 1
  renders. Call site passes `cal`.

**12-16 late — CALIBRATION EASIER: auto-snap trace onto painted lines (validated):**
- New `calib/auto_snap.py`: white-paint score map (grass pitch mask via largest
  grass-filled region — sky/clouds excluded; bright-vs-local-grass + desaturated, median
  background) → each traced point of the ground curves (touchlines, goal lines, halfway,
  penalty boxes, centre circle — NOT the 3D goal-frame labels) is moved along its curve
  normal ±12 px onto the nearest paint cluster; robust rolling-median of offsets (rejects
  player-white outliers); misses fall back to smoothed offset/0. A rough trace is enough.
- Wired into `app180` `/api/calibrate`: snaps the incoming trace with the uploaded frame
  (`<vid>_frame.jpg`) before solving; keeps the raw trace as `<vid>_trace_raw.json`;
  response gains `snap` stats; overlay now shows snapped points. TestClient end-to-end:
  200, snap {snapped_lines 7, total_moved 235, mean_abs_px 2.6}, quality valid.
- Measured on the Barca trace (85 s frame): white-line score at trace points 0.26 → 0.62;
  projected-pitch coverage within ±3 px of paint: raw-trace solve 0.151 (strict 0.043) →
  snapped-trace solve **0.190 (strict 0.081)** ≈ production anchor calibration
  0.186 (0.082) — the snapped solve kept the 241-pt touchline_near curve the raw solve
  had to drop as mistraced. Downstream: goal window 300f @1274 with the snapped
  calibration → **GOAL left t=1284.3533 trusted** (occluded-at-mouth, box verified) —
  identical to the production-calibration baseline.
- **Updated (end of day):** turf rule generalized to colour dominance (G ≥ B+8, R ≥ B+2,
  bright-desat sky excluded) — paint map verified on sports-night, DD-WOLVES-night,
  PASC-day and Barca frames (pitch-mask fractions 0.52–0.64; white-line maps visible).
  With the new mask on the Barca trace: raw solve paint coverage 0.188 → snapped 0.253
  (snap moved 251 pts, mean 2.81 px). **Robustness test in progress:** `scripts/_snap_robust.py`
  (jittered traces σ4/drift3 and σ8/drift5; solve raw vs snapped; `trace_on_paint` metric
  added, run interrupted at close). Early partial numbers: clean 0.188→0.253; noisy-4
  0.259→0.247; noisy-8 0.263→0.220 (coverage metric doesn't cleanly separate — all solve
  valid=True; on-paint trace-point fraction pending).
- Next for calibration: run `_snap_robust.py` → interpret; re-validate goal window with
  the re-snapped calibration if trace points changed; auto-propose curves (zero-click);
  snap UI hint "rough is enough".
- `--stabilize` now safe with goal detection (still opt-in; app default/auto next).

**✅ Calibration — resolved 2026-12-14 (decouple).** The old calibration drew the pitch
overlay slightly off the paint; swapping in the refit broke goal detection. Now the overlay
is drawn from the refit (`--overlay-calibration` or auto sibling `<cal>_refit.json`) while
detection keeps the original — verified center spot ~5 px from the clicked point, goal works.

Steps 1–3 ✅ done; Step 4 (ball/goal) ✅ working; Step 5 heatmap ✅ solid.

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

**The one real blocker — and what the research says:** at ~10 px the ball is lost in
the goal-mouth crowd (keeper's feet/shoes). We already proved this is **not** a
"sharpen/upscale/retrain harder" problem (enhancers, AI super-resolution, multi-scale,
tiny fine-tune, auto-labeling — all tested, all failed). **New (2026-12-01): researched
it properly** (~23 sources, claims fact-checked). Conclusion:
- **The blocker is *occlusion*, not detection.** A *visible* 10 px ball already locates
  to ~0–3 px. But at the goal line the ball is *behind people* — no detector can see
  it. So the fix is to **infer its path through the crowd** (follow its speed/direction
  before it vanishes, then check where that path crosses the goal line), not to detect
  harder.
- **Don't switch to the "TrackNet" ball machine** (the tennis-style temporal net). On
  soccer it loses head-to-head to our kind of detector and breaks in the exact slow
  goal-mouth crowd we care about — and it needs fresh labels anyway.
- **Do** run a **small, targeted human-label pass** — not for volume, but to teach the
  detector the specific confusions (keeper feet, white shorts, ad-board text) and the
  far-ball look in *our* fisheye view. Batches stay small (~15–20 frames).

**Route C — trajectory-confirmed goal (DONE this session, measured):** a goal is now
*confirmed* when a verified goal box **plus** the ball's clean pre-occlusion trajectory
reaching the goal mouth agree, and the ball is then lost in the crowd. Key technical
finding: at the far goal the metre-space lateral is **ill-conditioned** (a few px shift
swings the estimated position by metres), so the rule works in **pixel space** against
the goal-mouth polygon. Measured on your saved run: **real goal confirmed at t≈1284.3 s**
(side left), with the ball's clean 0.9-confidence approach reaching the mouth and then
dropping to 0.25 (occluded); the earlier 1287.6 s "crossing" is correctly rejected as
players. New functions in `calib/goal_detect.py` (`predict_occluded_goal_px`,
`fast_approach_segment`) + `_trajectory_goal` in the pipeline, all unit-tested
(`test_goal_detect.py`). Honest lower *candidate* tier kept when the path is uncertain.
Next: Route A (small targeted label pass) and Route D (SoccerNet-Tracking) as support.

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
| 4 | **Ball near goals / goal detection** — must work from the normal match camera (not behind-goal) | me | **Box on goal ✅, honest marker ✅, trajectory goal ✅ (measured)** — a clean ball approach into the mouth confirms the goal in pixel space (real goal found at t≈1284.3 s on the saved run; the 1287.6 s player "crossing" rejected). Next: Route A (targeted label pass) + Route D (SoccerNet-Tracking) to harden the far-ball detector |
| 5 | **Events & analytics** (possession, shots, goals, heatmaps) from metre positions | me | **Started** — pitch heatmap works (`stats180.py`); fixed a player duplicate-ID bug + re-enabled appearance Re-ID (dup ids **132→0**, fewer fragments). Far-field fragmentation/jitter still limits per-player distance & team/possession. **12-14: heatmap + summary wired into the VR180 app** (auto-generated after each run, shown in results). Next: tiny-far-player Re-ID |

## The few things I actually need from you (only when listed)

1. ~~Small label batch for Route A~~ — **closed negative** (fine-tune degraded;
   baseline kept). No batch needed.

2. ~~SoccerNet-Tracking (Route D) NDA call~~ — **DECIDED 2026-12-16 (user):**
   the product must be **free for commercial use without problems** → do NOT accept
   the NDA, no money, no restricted terms. "Fine line" = only use data/tools whose
   licence clearly allows commercial use (e.g. CC-BY) and look for permissive
   alternatives; skip anything gated/non-commercial. (The already-pulled public
   SN-Tracking-2023 mirror is not used for the product unless its licence checks out.)

That's the whole list — nothing is needed from you right now.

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
