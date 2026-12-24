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

## ARCHITECT PLAN — 2026-12-20 (user reset: accuracy first, many layers)

**Standing rules now (memory `feedback_architect_mode.md`):** think like an architect on
every step (compare best ways, then build); use ALL skills, subagents, web search,
GitHub repos, public datasets, papers in EVERY step; build **complementary layers**,
not one fragile one; **no "yes" without a shipped+measured result**; **ask the user
when anything is unclear**.

**User says is wrong (PASC frame 669 s verified):** far players (~10–25 px) missed;
seated spectators / sideline people / assistant ref boxed as players; jersey colours
don't identify teams (red vs dark-blue mixed); ball detected less than drone era.
Earlier agreed ideas never built: motion tracking as calibration alternative, jersey
colour + 11/team/1-GK math, second verification layer, zoomed broadcast-style moving
camera, per-feature fine-tunes.

**Layered architecture (independent, additive):**
1. **Camera-motion layer (no calibration):** per-frame rotation/background homography
   from optical flow (RANSAC). Gives stabilization, motion-compensated tracking, and a
   zero-trace play-region mask (static seated people vs moving players).
2. **Detection layer, zoomed broadcast-style:** follow-cam crop rendered at
   broadcast-like FOV; run player+ball detection on the zoomed view (far players 2–4×
   bigger, ball broadcast-sized), not only the full 2400×1600 frame.
3. **Team identity layer:** torso-patch colour model per track → 2 outfield kits + GK +
   ref (hue rule) → enforce football math (≤11/team incl 1 GK, ≤22 on pitch, GKs
   different kit, referees separate); spectators must not vote. New PASC team GT set.
4. **Verification layer (second layer done right):** independent per-track check —
   motion + appearance/template consistency, jersey plausibility, geometry; zoomed
   re-detect/embedding confirm. The earlier negative only tested same-model crop
   re-detect.
5. **Per-feature fine-tuning:** player (PASC domain, far-small players, off-pitch
   people as negatives), ball (zoomed/broadcast domain), team/role. Measured on human
   GT before adoption; never downgrade baselines.
6. **Calibration stays for metres/goals but is no longer the gate** — motion + zoomed
   detection + team math must work without it (PASC has no trace yet).

**GT sets first (small, ~15–20 frames):** PASC 664–678 s all-player boxes (pitch vs
off-pitch), team colour GT (A/B/GK/ref), ball pass GT. Barca team_eval = regression.

**Order:** (1) build GT + measure current pipeline on PASC precisely; (2) research in
parallel (motion tracking, jersey/team math, zoomed broadcast detection, verification,
fine-tune recipes); (3) ship layer by layer with A/B measurements.

## 2026-12-20 progress — layers A/B/C shipped (measured)

Diagnosis (PASC 664–678 s): far players ~10–30 px missed; seated spectators /
sideline staff boxed; team labels mixed white↔dark kits (confirmed in torso crops:
white L≈130–212, dark L≈33–80, yet both Teams mixed due to early cluster lock-in +
BGR+contrast feature; old classifier PASC replay scored 0.36 vs pseudo-GT);
ball sparse at full-frame scale.

**Layer A — zoomed play-view pass (`vr180_pipeline.py`, `PLAY_ZOOM_*`, default ON).**
A 42° FOV 1280×720 perspective crop aimed at the play (ball if recent, else player
centroid; eased camera pose), player_model@1280 + ball_model run on the crop,
boxes mapped back to equirect px (`_zoom_view_map_box`), merged with the wide tiles
(zoom wins on duplicates, `_same_center`). Team-colour samples also taken from the
zoom view when the player is in it. Measured PASC 24f A/B: players/frame 35.8→39.2,
ball trail 7→18; far players boxed; ball on zoom view conf 0.87 vs sparse at wide.
Flags: `--no-zoom-play`, env `GH_PLAY_ZOOM=0`, `GH_PLAY_ZOOM_FOV`.
Research basis: 1280x720 @ 35–40° beats rendering 1920 then downscaling; crop-trained
model matters (next fine-tune); SAHI/cascade evidence.

**Layer B — team classifier rewritten (`team_classifier.py`).**
Feature = [Lab L, 1.5a, 1.5b (median, turf+skin+shadow-masked torso), gamma-BGR mean
(green-only mask)] per sample; per-track median; KMeans(2) + outlier reject
(dist > max(20, 0.65·sep) → Other) + refit on inliers; hue rule for refs/GKs
(green-only medians, 60% consistency); `other_common` if ≥50% loose Other hue;
locks only after 2nd global cluster; hysteresis removed (kept early errors sticky;
0.827→0.800). Validation replay (same harness, from video): Barca 75 GT tracks —
old 61/75 (team 44/54, other 17/21), new 61/75 (team 45/54, other 16/21); PASC
61-track pseudo-GT — old 22/61, new 49/61 (real flips: 1; rest are Other on
refs/flags flagged as Other — correct in fact). Harness: `scripts/exp_team_features.py`
(cached features, `out/_team_feat_cache.pkl`), `scripts/exp_new_team_barca.py`,
`scripts/exp_pasc_team_replay.py`, `scripts/exp_pasc_teams.py` (torso sheet).

**Layer C — motion layer (`motion_layer.py`, default ON, `--no-motion-filter`).**
GMC homography (goodFeaturesToTrack + LK + RANSAC) warps prev→cur; per-track
`diff` = moved-pixel fraction in body box, `speed` = camera-compensated ground-point
speed (median ~0.5 s back vs now); static = both low (large boxes trust diff);
`static_confirmed` = static ≥70% over history AND never moved fast. Pipeline drops a
static_confirmed track when its ground point is > 0.125·W (300 px) from any recent
moving-player ground point. Measured PASC: seated left-edge people static sf 0.65–0.75
at distance 390–460 px; moving players 17–160 px/s vs static ~0–3 px/s. Motion-based
`play_hull` exists in the module too. Next: validate the filter visually on the full
window, check ball/players regression, then Layer D (second-layer verification) and
Layer E (crop-domain fine-tune of player/ball models). Full-window run
`out/_pasc_play2.*` (zoom+new teams, WITHOUT motion filter) in progress.

**12-20 later fixes (measured while validating):**
- **Lock release rule:** PASC track-id switches (a track that was a dark player early
  and a white one later) had been locked by early unanimous votes; locks now release
  when the track's own feature clearly belongs to the other cluster (d_new < 0.5·d_lk).
  PASC replay labels flipped correctly (t10/59/70/55 → white team); Barca regression
  62/75 = 0.827 (old 0.813). Test updated (test_team_stability).
- **Zoom-view ball conf inflation:** zoom-view ball detections read 0.7–0.8 on white
  shirts/socks at the far sideline and bypass the trail's movement check → trail
  parked on a static white person (PASC 420f run: 324 pts but 250 near-static steps).
  Fix: zoom-view ball conf × 0.5 (PLAY_ZOOM_BALL_CONF_SCALE) → back to wide-pass
  range so static zoom detections still need motion.
- **Motion filter tuning:** large boxes (h≥60) trust frame diff only for both static
  and ever-moved (ground-point jitter spiked speed); ever-move speed 12→25 px/s;
  play points only from clearly moving tracks (speed≥8 or diff≥0.15). Offline
  val150 check: drops 2.0% of dets, exactly the seated bottom-left (-8,1538) and
  left-edge (1,1001) people.
- **Layer D seed shipped:** dual-pass agreement flag (`agree`, wide×zoom) is
  recorded per detection and propagated as `agreement` per track/player record.
- **Barca goal regression with all new layers ON — PASS:** `out/_reg_goal_zoom.json`
  (300f @1274, calib `out/_calib_v2_anchor.json` + trace `out/_snap_trace.json`):
  GOAL left t=1284.35 trusted (anchors 0.94/0.59, 0.95/0.62), 1 shot left t=1284.26
  (274 px/s) → goal; 300f in 469 s. No regression vs baseline (1284.35–1284.59).
- **Play-view ball injection gated OFF by default (`GH_PLAY_ZOOM_BALL=1` enables):**
  trail after the conf-scale fix still mixed (old 92 pts/45 conf≥0.3 in 668–673 s;
  play-view 119/103 but crops show white-shirt/sock hits at 20115/20065). Ball stays
  on the validated wide-pass + guided-zoom path; the ball layer needs a dedicated
  rebuild (crop-domain ball fine-tune, motion-gated association, static-white veto).
- Runs: `out/_pasc_play2.*` (420f zoom+new teams, no motion filter): players/frame
  35.5→41.2, `out/_val150.*` (668–673 s all layers before motion tuning + with
  play-ball ON), `out/_val150b.*` (defaults: zoom+motion ON, play-ball OFF):
  players/frame 40.3, ball trail 83 (63 conf≥0.3) vs old 92/45 same window,
  bottom-left seated boxes 139→38.
- **Layer E research (12-20):** Ultralytics fine-tuning guide — small objects:
  imgsz 1280, scale 0.2–0.3 (not 0.5), mosaic 0.6–0.8, close_mosaic ~20,
  mixup 0, lr0 5e-4–1e-3; background/negatives 5–8% (~10–15% ball), >30–50% hurts
  recall; teacher pseudo-label conf ≥0.5 helps noise; per-feature fine-tune
  recipe for 12 GB: yolo26l, batch 3-4, AdamW. Commercial-friendly extras:
  roboflow football-players-detection (CC BY 4.0), keremberke football-object-
  detection; avoid SoccerNet (NDA), SportsMOT/CrowdHuman (NC). Ultralytics native
  KD `distill_model=` exists (same family). **ft3 built**:
  `ft_vr180_player_extract3.py` — calibrated Barca clip, 42° 1280×720 crops aimed
  at deterministic random interior points of the traced pitch, teacher yolo26l.pt
  @1920 on the CROP, trace-ROI drops bystanders (=hard negatives), negatives:
  off-pitch-only crops (every 2nd) + sparse turf (1/12); ft2 tiles copied in so
  the wide-tile pass is not forgotten. `ft_vr180_player_train.py` gained
  augmentation args. Next: train r4 from yolo26l_vr180.pt, eval crop-val
  (`--include BarcaZ`), tile regression (`--exclude BarcaZ`), PASC + goal check.

**12-21 — player r4 (crop-domain fine-tune) PROMOTED to `yolo26l_vr180.pt`.**
`datasets/vr180_player_ft3`: 6,576 train (1,802 crops [460 neg] + 4,774 ft2
tiles) / 1,114 val (294 crops + 820 tiles); teacher yolo26l.pt@1920 on 42° crops,
trace-ROI drops bystanders. r4 trained from `yolo26l_vr180.pt` (r3 saved as
`yolo26l_vr180_r3.pt`), 15 ep, imgsz 1280, batch 3, lr0 .0008, mosaic .6,
close_mosaic 3, scale .25, translate .1, degrees 2, 2h; mAP50 .854 / mAP50-95
.700 (trainer val; r3 .838/.694). Head-to-head @1280/conf .25 (teacher labels):
crop-val (294) old P .768 R .900 F1 .829 → r4 P .825 R .924 F1 **.872** (neg
crops FPs 12→7); tile-val (820) old .800 → r4 .799 (parity: P up, R −.009).
Real footage: PASC 668–673 s players/frame 40.3 = 40.3, team tracks 72→65,
ball trail 83 unchanged; Barca goal regression 300f: GOAL left t=1284.35 trusted
+ shot 1284.26→goal (identical). Keep `--player-model` option; old r3 backed up.

**12-21 — ball crop-domain dataset built (`datasets/ball_crop_ft`,
`ft_vr180_ball_extract_crop.py`):** 285 crops (230 pos from validated trails:
Barca goal lock-on 185 + PASC pass 45; 55 teacher-FP hard negatives). Small —
augment with pasted ball patches before fine-tuning; ball model is shared by the
wide pass and the play-view pass, so any fine-tune must not regress the wide
trail (PASC val150 + Barca goal as regression).

**12-21 — ball crop fine-tune `ball_detector_yolo26m_1280_crop.pt` → MIXED /
NOT ADOPTED.** `scripts/aug_ball_crop.py` added 900 synthetic pasted-ball crops
(pitch band, circular feather). Trained from `ball_detector_yolo26m_1280.pt`:
batch 8 thrashed the 12 GB GPU (8-12 s/it); batch 3, 30 ep ≈ 33 min, mAP50 .556.
Crop-val (43 crops, teacher-derived labels): baseline P .33 R .09 F1 .14, 15 FP
on 9 neg crops → crop model P .94 R .44 F1 .60, 0 FP on neg. BUT:
- as the shared wide model: PASC val150 trail conf>=0.5 51→0 (high-conf
  detections vanish on tiny full-frame balls); Barca goal content trail 298 pts
  parked on a static white object at conf 0.65-0.82 (movement check bypassed at
  high conf); old zoomed-patch Route A eval 11/12→7/12. → rejected as BALL_MODEL.
- as a dedicated play-view ball model (`PLAY_ZOOM_BALL_MODEL`, env-gated
  GH_PLAY_ZOOM_BALL=1): PASC val150 ball trail identical to baseline (83 pts,
  63/51 conf) — the crop model rarely fires on the real ball in the play view
  (0 dets at fidx 20045 where the ball is known in view; recall .44).
Conclusion: baseline ball path stays; ball needs a different approach than a
small crop-domain fine-tune on ~230 auto-labels. `--ball-model` CLI arg added to
the pipeline for future A/B tests; crop model + dataset kept as artifacts.

**12-21 — ball layer rebuild (research → heatmap fine-tune route, in progress).**
Research (2 agents): WASB-SBDT (NTT, MIT) = HRNet heatmap trajectory net (3 frames
288×512 → 3 heatmaps, QFL, soccer pretrained), WASB-SBDT-FPFilter fork adds ResNet
patch classifier; TrackNetV3 needs static cam; reco dual-fisheye repo confirms
<12 px balls mostly missed; recommended: candidate patch classifier + motion prior
+ WASB fine-tune.
Tried: (a) candidate patch classifier (`scripts/mine_ball_patches.py` → 75 pos /
282 neg play-view patches; `scripts/train_ball_patch_clf.py`): cross-clip AUC
PASC→Barca 0.99 but Barca→PASC 0.45 (too few patches, one-scene positives) →
parked. (b) WASB soccer weights zero-shot on our play-view crops: median error
376 px, ≤20 px hits 2–9 % → useless without fine-tune. (c) WASB fine-tune on
Barca real GT only (185 frames): cross-clip PASC ≤20 px 6.7 % → overfits, needs
diverse scenes.
Building WASB play-view training data (`datasets/wasb_playview`,
`scripts/build_wasb_data.py`): real follow-cam sequences — barca_goal 300f (185
ball GT in view), pasc_pass 420f (45 GT); 18 synthetic background sequences from
all 9 clips (`scripts/render_bg_sequences.py`, 2×200f each, turf-centroid pose);
`scripts/synth_wasb_balls.py` pastes real ball patches along smooth trajectories
(motion blur, feather) → synthetic GT every frame. Trainer
`scripts/train_wasb_playview.py` (repo HRNet + QFL + AMP, cross-clip val on
pasc_pass; synthetic stride 2). Next: train on Barca+synthetic → val PASC GT;
then on all data; validate deploy path on the pipeline (play-view ball pass).

**12-21 ball layer — WASB fine-tune NEGATIVE; label drift found.**
WASB fine-tuned (Barca 185 real + 60 synthetic seqs) reached train loss ~0
(train samples predicted within 1 px) but cross-clip val on PASC GT ≤20 px
0 % — AND visual check showed the PASC "trail GT" itself is 20–40 px off the
visibly clear ball in the play-view crops (old trail drift), so both the earlier
crop-ball fine-tune labels and the WASB val were poisoned by shifted labels.
Baseline ball engine on play-view frames: 2–5 dets/frame (conf 0.08), mostly
white socks/shoes, real ball sometimes at 0.2–0.9.
Fix started: `annotation_ball_pv/` = 16-frame play-view click-ball sheet (user
clicks when back; annotate.html, manifest has src_idx/times) → `scripts/eval_ball_pv.py`
compares baseline/crop/crop2/WASB/bright-blob against the clicked GT.
Rebuilt ball crop dataset with blob-snapped labels (`datasets/ball_crop_ft2`:
210/230 positives snapped to the bright ball blob within ±30 px, 10 px min box)
→ training `vr180_ball_crop2` (`ball_detector_yolo26m_1280_crop2.pt`).

**12-21 — human-clicked ball GT evaluation (the truth) → play-view ball works!**
The user's earlier click JSONs (`annotation_goals` 9 clicks, `annotation_routeA`
12 clicks, Barca goal window, 4K frame px) mapped to content px (minus region
[226,287,3394,1602]) and play-view px (recomputed barca_goal follow-cam pose,
`scripts/eval_ball_human_gt.py`); pose mapping visually verified — circles sit on
the ball (ball in play view at the far goal is only ~10 px, not 15–25).
13 clicks in the rendered window — **play-view px distances**:
  baseline wide engine  median 188 px, ≤10 px 0.31
  crop2 (snapped labels) median **8.5 px**, ≤10 px **0.69**, ≤25 px 0.77
  WASB play-view model   median **7.3 px**, ≤10 px **0.62**, ≤25 px 0.69
  pipeline trail/lockon (content px) median 10.9 px, ≤10 0.46, ≤25 0.77
So both the snapped-label YOLO crop model and the WASB fine-tune DO find the real
ball — the earlier failed numbers came from the drifted PASC trail used as GT.
Play-view ball model now prefers `crop2` (`PLAY_ZOOM_BALL_MODEL`); pipeline test
`out/_val150_pb2.json` (GH_PLAY_ZOOM_BALL=1, PASC 150f) + `out/_reg_goal_pb2.json`
(Barca goal 300f) running. Note WASB also usable as play-view heatmap candidate.

**12-21 — play-view ball (crop2) PROMOTED to default (GH_PLAY_ZOOM_BALL=1).**
Pipeline with crop2 play-view ball: PASC val150 ball trail 83→104 frames
(conf>=0.3 57, >=0.5 42), smooth real-pass trajectory x 689→1526 (old stalled at
1139), crops visually on the ball at 20080/20100/20120 where old missed/empty;
Barca goal regression: GOAL left 1284.35 trusted + shot 1284.26→goal (unchanged).
`GH_PLAY_ZOOM_BALL=0` restores old wide-only behaviour. Still open for PASC:
honest click-GT (annotation_ball_pv pending); WASB play-view model (7.3 px on
human GT) could be added as an ensemble/backup candidate.

**12-21 — PASC play-view click GT (5 clicks; ball visible only there) +
bright-blob candidates.** `annotation_ball_pv/ball_gt (2).json`: clicked frames
only src 95/120/145/170/195 (t 667.2–670.5 s); rest none. Play-view px:
baseline engine med 401 px (≤10 .20); crop2 med 999 (≤10 .20); WASB med 437
(≤10 .40); **bright-blob candidates (V>150, S<110, area 12–1500) med 4.6 px
(≤10 .80, ≤25 1.0)**. Equirect trail vs clicks: old wide trail med 357 px →
crop2 play-view trail med 38.9 px (≤10 .40). Visual check: clicks on white blobs
at players' feet; crop2/trail hit ~2/5, baseline 0/5. Added bright-blob
candidates to the play-view ball pass (`PLAY_ZOOM_BLOB_ENABLED` default 1,
conf 0.12, same ROI + player-body filters) → test `_val150_pb3` + `_reg_goal_pb3`.
**Result: blob candidates NEGATIVE in the tracker** — PASC trail 104→145 pts but
conf≥0.5 42→1, near-static steps 37→53; click-GT trail median 39→178 px (drifted
onto white shirts at 20040/20170); Barca goal unchanged. Reverted to env-gated
OFF; shipped config = crop2 play-view ball only (pb2).

**12-21 — WASB heatmap added as 2nd play-view ball candidate (GH_PLAY_WASB=1
default; `wasb_playview.pt` loaded lazily, 3-frame play-view stack).** PASC
val150: trail 104→134 pts, conf≥0.3 57→120, conf≥0.5 42→57, x 689→1672 (was
1526), near-static 37→31/133; click-GT distance unchanged (38.9 px, ≤25 .40);
Barca goal regression unchanged (GOAL 1284.35 + shot 1284.26→goal). Crop checks:
20040 now on the ball (was off), 20080/20120 ✓, but new sock-ish FP at 20160 and
unclear 20145 → net positive coverage/confidence, some FP risk. Env
GH_PLAY_WASB=0 disables.

**12-21 — 11-per-team math cap ON everywhere + team labels in every run +
verification layer (agreement) in cap priority.** TeamClassifier now always
created (was render-only) and team labels are computed every frame for every run
(`p["team"]` in json). Frame cap ≤10 outfield/team ALWAYS (was calibrated-only):
priority = wide×zoom cross-confirmed (agreement≥0.4, +200k) then moving tracks
(motion_speed≥8 on ≥5 frames, +100k) then sample count. PASC val150 (pb5):
Team A 9.4/frame (max 10), Team B 9.3/frame (max 10), Unknown 21/frame; ball
unchanged 134 pts; Barca goal regression PASS (1284.35 + shot; 26.9 players/f).
Other-clips smoke test (`scripts/smoke_other_clips.py`, 40f each @60s):
all 7 ran end-to-end — qZiuleQYujQ 43.0 p/f (A/B balanced, ball 0),
4HSjuJZR3p8 21.8 (ball 5), A1WwetUCZoA night 30.8 (Other 282 — night colour
noise, ball 5≥.3), 9MzVv9Aq9sk 25.9 (ball 0≥.3), j2iM3LCEjK0 7-a-side 9.4
(red vs yellow teams right visually, ball 38/38), japek9W5QmQ 41.6 (Other 414),
2wFRbvCNTYg U12 59.6 (Unknown 1566 — many sideline people, no ROI/trace).
Known caveats: night/lighting colour noise (Other), busy U12 clip boxes many
sideline people (needs trace/ROI or calibration).

**12-22 — agreement-priority cap validated (PASC pb5 vs pb6):** with agreement
in the cap priority, all 10 edge/sideline tracks (x<150 or x>2100) went from
Team A/B labels → Unknown (were 6 team-coloured tracks in pb5); per-frame
Team A 9.4 / Team B 9.3 unchanged (max 10); ball 134 unchanged, players 40.1.

## MASTER TODO (user order 2026-12-22: step by step, forget nothing)

1. **DATA** — download all permissive datasets (in progress, 3 HF chains):
   COCO2017 20 GB, SoccerTrack v2 3.5 GB, RacketVision 7.5 GB, TeamTrack 8 GB,
   box2boxcam, football-player/ball-detection, keremberke, Voxel51, LibreYOLO,
   LVIS. Then convert COCO/YOLO/MOT/CSV into player/ball/jersey training sets.
2. **ENHANCEMENT** (user idea): enhance frames/crops when players or ball are
   hard to see — test CLAHE/unsharp/gamma/upscale (+ Real-ESRGAN x4 BSD-3, SCI
   MIT for dark) on the predicted crop vs raw on confirmed frames; wire the win.
3. **TEMPORAL PREDICTION** (user idea): from confident ball/player history
   predict the next frames (KF constant-velocity → parabolic after misses),
   search/enhance the predicted crop (coherent 7–9-frame trajectory-aligned
   stacking), reset/honest "lost" after ~15 misses.
4. **FINE-TUNE PLAYERS r5**: all new data (TeamTrack fisheye/drone 4.14M boxes,
   football-player-detection, keremberke, COCO person subset, box2boxcam
   negatives) + synthetic far-band minified players + far-player research
   (boundary-aware adaptive tiling, dedicated 1536–1792 px horizon tiles,
   YOLOv26 P2 head, RF-DETR teacher). Validate crop-val/tile-val/PASC/goal.
5. **FINE-TUNE BALL**: box2boxcam, football-ball-detection, SoccerTrack v2 ball,
   RacketVision, synthetic pastes + mined hard negatives (socks/shoes/white
   objects). Eval on human-click GT + Barca goal + PASC pass.
6. **FINE-TUNE JERSEY/TEAM**: cross-clip model on SoccerTrack v2 team_side
   labels + Barca GT + our torso crops (SigLIP/DINOv2 embeddings + head, or CNN);
   integrate as evidence in prescan/votes; validate Barca + PASC.
7. Keep Barca goal regression PASS after every tracker/model change
   (`out/_reg_goal_v6.json` pending check).

**Step 2 ENHANCEMENT — done, measured NEGATIVE; default changed.**
- On the predicted ball crop (guided zoom, 12 confirmed/clicked frames):
  raw 3x bicubic upscale = med 0.5 px, 12/12 ≤8 px (the guided-zoom patch is
  already near-perfect when the prediction is right); CLAHE / CLAHE+unsharp /
  4x = 0.92 ≤8 px → no gain.
- Night clip (DDWOLVES) A/B whole pipeline, 20f @60s: `--enhance none` →
  players/f **29.4**, ball **11**; `--enhance auto` (CLAHE) → 27.9, ball **0**.
  Tile test: raw 2.0 dets/tile (conf .45) vs CLAHE 1.4 vs gamma+CLAHE 1.0.
- → `ENHANCE` default changed "auto" → **"none"** (CLAHE stays selectable).
  Real-ESRGAN/SCI remain untested (only worth it if a use-case beats raw).

**Barca goal regression v6 (after tracker scoring / guided-only reset / blob
sustain-only): PASS** — GOAL left 1284.35 trusted + shot 1284.26→goal; 26.7
players/f, ball 105 (`out/_reg_goal_v6.json`).

**Step 3 TEMPORAL PREDICTION — implemented (v7 test running).**
- `BallTrailTracker`: constant-acceleration term (ax/ay EMA, capped ±30) in
  the position prediction — a kicked ball accelerates; plain CV lagged 10–20 px
  on fast starts (verified tracker tests pass).
- Guided zoom now aims at the VELOCITY-EXTRAPOLATED position of the last ball
  (`prev_ball_vel` stored at emit) and widens window/gate with the gap
  (win 180·(1+0.12·dt), gate 60+18·dt), up to 8 missed frames.
- `out/_val150_v7.*` + `out/_reg_goal_v7.json` running.
- Next in step 3: coherent stacking (7–9 trajectory-aligned crops averaged) for
  low-conf ball frames; declare lost after ~15 misses.
- **v7 RESULT — NEGATIVE, reverted:** trail vs pb4 reference median 16→49 px
  (within 25 px 53%→35%); checkpoints 20040 84, 20080 25, 20120 60 (v6: 84,
  18, 2). Acceleration prediction + velocity-extrapolated widened guided-zoom
  both reverted → code = validated v6 (goal regression PASS at `_reg_goal_v6`).
- **Step 1/4/5 data conversions done:** `scripts/convert_ext_datasets.py` →
  `datasets_ext/player_r5_ext` (2114/660: football_player_det + keremberke
  player + SoccerTrack v2 panoramic 10×4-min clips 120 frames each resized
  1280w) and `datasets_ext/ball_r5_ext` (3075/881: football_ball_det +
  keremberke football + box2boxcam). Merged: `datasets/ball_r5` 4217/924
  (ball_crop_ft2 + ext), `datasets/player_r5` 8690/1774 (ft3 + ext).
  Training chain launched: **ball r5** (from ball_detector_yolo26m_1280.pt,
  20 ep) → **player r5** (from yolo26l_vr180.pt, 12 ep) ~3.5 h total.
  Note: SoccerTrack v2 ungated repack has NO team labels (only player boxes);
  team-labelled cross-clip data unavailable → jersey via synthetic recolour
  augmentation + our crops.
- **Coherent stacking (`ball_zoom.stack_detect_candidates`, 12-22):** k=7 hit
  ≤20 px vs pb4 reference 18%, k=5 25%, k=3 **44%** (median 24 px) around the
  lagging v6 prediction — fast pass smears the stack; no clear win over the
  single-frame guided zoom (which finds the ball at 0.5 px once the prediction
  is right). Kept as an opt-in helper, NOT wired into the default trail.
- **Snap-to-ball refinement NEGATIVE:** guided zoom around the v6 trail each
  frame (win 80, gate 35) made positions WORSE vs the pb4 reference (median
  5→16 px) — the trail itself is the cleaner estimate (v6 trail vs pb4 over the
  pass: median 5 px, within 25 px 60%). Not wired.
- **Dedicated 40° horizon-band tiles NEGATIVE for far players (r4):** PASC
  f20050/20150 — 60° tiles far-band 30/29 dets vs 40° band 25/24 (overlap
  23/21, only 2-3 extra) and 8 extra predicts/frame. The 42° play-view crop
  already provides the zoomed far-player coverage (and r5 is trained on 42°
  crops). Not adopted.

**Jersey model status (step 6):** CNN trained on Barca hand GT — leave-one-window-
out **0.920** (team 53/54) vs rule-based 0.893. Cross-clip transfer weak (PASC
agreement ~0.57, night ~0.44) because the CNN only saw one match's kits and A/B
are clip-relative. DINOv2 ViT-S/14 embeddings (Apache-2.0, frozen, 56×56)
+ KMeans on the same Barca GT: team acc 42/54 = 0.778 → NEGATIVE (worse than
Lab colour KMeans) — not adopted. Cross-clip team-labelled data unavailable
(SoccerTrack v2 repack has no team labels) → jersey stays prescan Lab model;
next option: synthetic recolour augmentation or per-clip self-training.

**12-22/23 — fine-tunes r5 trained.**
- **Ball r5** (`ball_detector_yolo26m_1280_r5.pt`, from baseline, ball_r5 4217/924,
  20 ep, trainer mAP50 .717): on the human-click GT play-view frames median
  **6.3 px** (≤10 .62, ≤25 .69) vs crop2 8.5 px (≤10 .69) / baseline 188 px —
  roughly on par with crop2. Pipeline trail test (PASC, `--ball-model r5`) running.
- **Player r5** (`yolo26l_vr180_r5.pt`, from r4, player_r5 10,965/2,099 =
  ft3 + SoccerTrack v2 panoramic + keremberke + football-player-detection + COCO
  person 2.6k; 12 ep, trainer mAP50 .914): head-to-head on the shared ft3 val
  splits — crop-val r4 F1 .872 (P .825 R .924) vs r5 .871 (P .830 R .916);
  tile-val .799 vs .800 → **parity** (no regression, 2.4× more diverse data).
  Real-footage validation running: `out/_val150_p5.json` (PASC with r5),
  `out/_val150_b5.json` (PASC with ball r5), `out/_reg_goal_p5.json` (Barca goal
  with r5).
- TeamTrack fisheye converted → `datasets_ext/player_r6_ext` (1,216/190) for a
  later pass; RacketVision deferred (frames not extracted in download).

**12-23 — r5 real-footage checks + CRITICAL team bug found & fixed.**
- Player r5 on PASC 150f: players/f 22.8→23.3, tracks 50→55, Barca goal with r5
  **PASS** (1284.35 + shot), Barca players/f 26.7→27.3. Ball r5 trail (PASC):
  144 pts but conf≥0.3 32 (confidences lower than baseline); vs pb4 reference
  median 5 px / 60% within 25 (v6: 16 px / 53%) BUT the 3 confirmed checkpoints
  worse (20040 d142 vs 84, 20080 d43 vs 18, 20120 d1 vs 2) → mixed, NOT promoted;
  ball baseline + crop2 stay.
- **BUG (found in the r5 analysis):** after the prescan rewrite, ALL calibrated
  PASC runs (v3-v6, p5) labelled most players **"Other"** — `prescan_fit` never
  set `_other_common`, so the live hue rule (`_is_other_track`, polluted by dry
  grass in the green-only medians) overrode the correct Team A/B colour votes.
  Fix: `_other_common = loose >= 0.5 * len(feats)` in prescan_fit (same rule as
  live cluster()). 24-frame check after fix: Team A 109 / Team B 90 frames,
  14A/10B tracks, no Other flood. Re-validation `out/_val150_r5fix.*` running.
  (The earlier "labels stable: 55 changes" was stability of mostly-Other labels.)

**12-23 — r5 promotion decision: NOT promoted (parity/mixed).**
`out/_val150_r5fix.*` (r5 player + fixed teams, calibrated PASC 150f): teams
recovered — per-frame Team A 9.2 (max 10) / Team B 7.0 (max 10) / GK 1.9,
tracks 30A/14B/0 Other, labels A 1383 / B 1045 / GK 282 / Unknown 784; frame
671.7 view confirms red on dark kit, blue on white kit, cyan motion arrows.
Residual flicker: Unknown↔Team boundary toggles at the ≤10 cap (e.g. t21 23
changes) + a couple of A↔B on 2 tracks. Ball trail vs pb4 reference: v6 (r4)
med 16 px / 53% vs r5 39 px / 38% — r5 player perturbs the trail worse; ball r5
with r4 player: med 5 px / 60% (better mid-pass) but checkpoints worse
(20040 d142) → mixed. Decision: keep defaults r4 player + baseline ball engine +
crop2 play-view ball; r5 weights kept on disk (`yolo26l_vr180_r5.pt`,
`ball_detector_yolo26m_1280_r5.pt`) for reference — the big-data r5 fine-tunes
gave parity on val but no measured win on real footage.

**12-23 plan (user: "now what"):** (1) **far-player fine-tune r6** — SoccerTrack
v2 rebuilt as NATIVE-resolution 1280×720 crops around the play
(`scripts/convert_soccertrack_crops.py`: native boxes 34–74 px = our zoom-crop
domain; the earlier 1280-wide resize shrank them to 11–25 px which is why r5
didn't gain on far players) + TeamTrack fisheye + ft3 → train r6 from r4, eval
far-player recall; (2) team polish — **cap membership now sticky**
(`track_final_label`: an already-coloured track never greys out at the ≤10 cap
boundary); synthetic-recolour cross-clip jersey training idea; (3) ball polish —
mine hard negatives (socks/white objects) for crop2; acquisition-lag work;
(4) app end-to-end check on PASC with the new calibration.

**12-23 — JERSEY/TEAM multi-clip fine-tune + integrated as vote evidence (step 6).**
- Dataset `out/_jersey_multiclip.pkl` (`scripts/build_jersey_multiclip.py`):
  449 tracks / 14,110 torso crops (64x64, band 0.15–0.50) from 12 clip groups —
  3 Barca hand-GT windows + PASC r5fix (44 tracks, GK→Other, ref 11→Other) +
  the 8 library clips (pseudo labels from their smoke runs). Labels canonicalised
  across clips *by measured kit luminance*: 0 = dimmer kit (matches pipeline
  "Team A" = lower-L centre), 1 = brighter kit ("Team B"), 2 = Other.
- Model `jersey_clf_mc.pt` (`scripts/train_jersey_multiclip.py`, same small CNN
  as jersey_clf, init from Barca-only weights w/ 0/1 head rows swapped).
  Aug: flip/brightness/noise + **synthetic kit recolour** (hue-rotate kit pixels,
  same V → keeps dim/bright ordering). LOO across 9 clip groups (barca windows
  and the 2 U12 windows grouped by source video): **285/449 = 0.635** (train on
  all 423/449 = 0.942). Per-group LOO varies a lot (barca .653, pasc .705,
  Vv9Aq9sk .788, ek9W5QmQ .569, juJZR3p8 .31) — cross-clip transfer is
  intrinsically limited: a single crop cannot know which kit is the clip's
  dimmer one when both are similar luminance.
- **Integration** (`jersey_net.py` lazy loader; `team_classifier.py`):
  `TeamClassifier.__init__(jersey_evidence=None→GH_JERSEY_EVIDENCE, default ON)`;
  `sample()` stores CNN probs per track sample; `_cast_vote()` casts an
  independent vote when the track-median prob ≥ `JERSEY_VOTE_CONF=0.6` AND the
  track is mature (`JERSEY_MIN_SAMPLES=10` — without this gate the CNN locked
  PASC t9/t39 on 1–4 early noisy crops: 44/44→42/44). Exe: `_JERSEY_LABELS`
  maps CNN class 0/1/2 → "Team A"/"Team B"/"Other" (same luminance naming).
- Validation `scripts/exp_jersey_evidence.py` (A/B off/on):
  **Barca GT replay 75 tracks: 0.800 → 0.813** (+1, barca_1274 t2 flipped to the
  right team; barca_1080 16/21, barca_855 22/27 unchanged) — NOTE: in-sample
  (the shipped model saw the Barca windows; honest LOO fold-model A/B = 0.800
  → 0.800, see 12-24 block).
  **PASC val150 replay (44 tracks vs r5fix labels): 44/44 → 44/44** (with gate;
  no regression). Caveat: PASC labels are the classifier's own output (circular
  baseline), Barca 75-track GT is the real check.
- Barca goal regression with evidence ON: `out/_reg_goal_jc.json` (300f @1274,
  calib `out/_calib_v2_anchor.json` + trace `out/_snap_trace.json`) — **PASS**:
  GOAL left t=1284.35 trusted + shot 1284.26→goal (+274 px/s), 26.7 players/f,
  ball 105 — identical to `_reg_goal_v6`.

**12-24 — jersey round 2: more data, binary head, embedding, honest fold A/B.**
- Dataset rebuilt every-frame (`EVERY=1`): 28,151 crops (`out/_jersey_multiclip.pkl`,
  347 MB). 3-class retrain w/ cosine LR + label smoothing + stronger recolour
  aug + flip-TTA: **LOO 0.617** (was 0.635; barca .693 vs .653, pasc .500 vs
  .705) → not better; train acc 1.000 = memorising. Kept as `jersey_clf_mc.pt`.
- **Binary dim/bright head** (`scripts/exp_jersey_binary.py`, drops the noisy
  Other class, 23,194 team crops, `jersey_bin_mc.pt`): LOO **team-track
  276/372 = 0.742** (3-class team-only 0.696; barca .926, pasc .756).
  Contrastive embedding experiment (`scripts/exp_jersey_embed.py`, SupCon over
  (clip,team) + per-clip KMeans): 0.720 — not adopted.
  `jersey_net.get_model()` now prefers `jersey_bin_mc.pt` (2-class) and
  supports `GH_JERSEY_MODEL=<path>` + flip-TTA in `probs()`.
- **Honest A/B with LOO fold models** (`out/_jersey_bin_loo_{barca,pasc}.pt`):
  online-cluster Barca replay 60/75 = 0.800 → 0.800; prescan-path Barca replay
  (`--prescan-barca` in `scripts/exp_jersey_evidence.py`) 57/75 = 0.760 → 0.760;
  PASC 44/44 → 44/44. → the earlier 0.800→0.813 gain was **in-sample**
  (model trained on the Barca windows). In the prescan path the 3-vote colour
  lock fires before jersey votes start (sample 10), so votes are mostly inert.
- Tried and REVERTED: `JERSEY_VOTE_WEIGHT=2` (neutral), lock-override when
  jersey ≥.75/.9 disagrees (prescan Barca 57→55/56; PASC 44→42/43 — worse).
  Final config: vote weight 1, conf 0.6, gate 10 samples, no override.
  Honest verdict: jersey evidence is non-regressive but adds no measured gain;
  the cross-clip model (LOO team .742) is the best so far.

**12-24 — player r6 (far-player fine-tune) resumed + evaluated.**
- Resumed from `last.pt` (12-23 run died at ep 7/12) → completed 12 ep: val
  mAP50 .898 / mAP50-95 .717. Weights `yolo26l_vr180_r6.pt`.
- Val (ft3 splits, 1280/conf .25, `eval_player_clean.py`): crop-val (BarcaZ 294)
  r4 .872 / r5 .871 → r6 **.881** (P .847 R .916); tile-val (820) r4 .799 /
  r5 .800 → r6 **.805** (P .851 R .764).
- Real footage: PASC val150 (668 s, 150f) `out/_val150_p6.json`: players/f **24.1**
  (r5fix 23.3, v6/r4 22.8), tracks 50, teams/frame A 10.1 / B 8.0 / GK 1.9;
  Barca goal `out/_reg_goal_r6.json` **PASS** (GOAL 1284.35 + shot 1284.26;
  26.1 players/f, ball 106).
- **BUT ball trail regressed vs pb4 reference: med 100.8 px (v6 15.8, r5fix 39.5),
  within-25 px 19% (53/38%), conf≥.3 17 (71/59); PASC click-GT med 95.8 (v6 54.9,
  r5fix 57.5); trail parks on the known static white object (1347,779) f20085–20109.**
  First held back (not promoted) on 12-24 pending a cause.
- **12-24 cause found — the player-body ball filter (not the aim):**
  - Aim-decoupling test (env `GH_ZP_AIM_JSON` pins zp_target to a recorded aim
    sequence, `out/_pasc_aim_r4.json`): r4+aimfix = exact v6 (15.8) but
    r6+aimfix = 173.7 → aim is NOT the cause.
  - `GH_NO_BALL_BODY_FILTER=1` (skip the `_in_player_body` rejection of ball
    candidates): **r6 → 3.6 px median / 62% within 25 / conf≥.3 77** (best yet,
    beats v6 15.8/53%/71); r4 → 138.5 (r4 needs the filter on).
    Cause: r6 boxes reject the true ball during the far pass (67/134 reference
    points inside a torso band vs 50/134 for r4; 20 points newly rejected, via
    tiny far boxes h 11–18 px). `GH_BALL_BODY_MIN_H=20` partial fix: r6 29.3,
    r4 68.4 (worse than either extreme) → not used.
  - Barca goal regression with r6 + no filter: **PASS** (GOAL 1284.35 + shot
    1284.26; `out/_reg_goal_r6_nobody.json`, 26.1 players/f, ball 136).
- **PROMOTED (12-24): player r6 → `yolo26l_vr180.pt` (r4 backed up `_r4.pt`) AND
  the player-body ball filter now OFF by default** (`GH_BALL_BODY_FILTER=1` opts
  back in) — promoted as a pair: r6 without the filter is the win, r4 needs it.
  Confirmation on default config: `out/_val150_promoted.json` +
  `out/_reg_goal_promoted.json`.
  Caveat: 5-frame PASC click-GT drifted 54.9 → 75.6 px med (≤10 .40 both);
  134-pt pb4 trail is the stronger signal.

**12-24 late — ball hard-negative mining for crop2 → NEGATIVE (crop3 / crop3b),
NOT adopted.**
- Mined hard negatives (`scripts/mine_ball_negatives.py`): ran crop2 on the 20
  ball-free play-view sequences (`datasets/wasb_playview/frames/bg_*`, 4,040
  frames; scanned stride 8 = 505 frames): **170/505 frames had false detections
  at conf≥0.15** (white objects near the line, conf up to .88; mostly the Barca
  / U12 backgrounds). Added those 170 frames as empty-label negatives →
  `datasets/ball_crop_ft3` (ft2 1142/43 + 170 neg = 1312 train / 43 val).
- **crop3** = retrain from `ball_detector_yolo26m_1280.pt` on ft3 (30 ep,
  early-stopped ep 9, best ep 1: val mAP50 .381 / mAP50-95 .147 vs crop2
  .279/.144): FP frames **16/505**, Barca human-click GT med **3.4 px**
  (≤10 .77; crop2 8.5/.69), PASC click GT unchanged (≤10 .20) — BUT PASC
  val150 pipeline trail **3.6 → 125.1 px** (within25 62→16%, conf≥.3 77→56):
  the far-pass ball response is lost (recall ≤25 px on pasc_pass GT frames
  179–224: crop2 .40 → crop3 .10) and a static white-object candidate (cap
  .45) takes over (debug: frames 20094–20101). Barca goal regression PASS.
- **crop3b** = fine-tune from crop2 on ft3 (12 ep, lr0 2e-4): FP **4/505**,
  clicks med 7.4 px (≤10 .69), same trail failure 125.1 px (recall .07).
- **Verdict: hard-negative retrain NOT adopted** — FPs + clicks improve, the
  pipeline trail regresses badly. `PLAY_ZOOM_BALL_MODEL` stays crop2; new
  `GH_PLAY_BALL_MODEL` env override added for A/B testing. Weights kept
  (`ball_detector_yolo26m_1280_crop3.pt`, `_crop3b.pt`).

**12-22 — remaining-gaps investigation:**
- *Night clip (DDWOLVES) colour:* sampled 48 tracks — team A dark navy
  (L 66–103), team B white/red (L 112–184); "Other" mostly genuine: hue rule
  catches yellow ref/keeper (t12 h30 s91 v135, t17 h24 s60 v215) and strong-red
  bibs/keepers (t7 h178 s155, t43 h166 s120). Some red shirts split across A/B
  (t5 red→B, t6 red→A) — night floodlight white-balance noise; not a clean bug
  to fix without night GT. (Note: first analysis attempt hung when
  normalize_frame was called without a cached fisheye shift; always pass
  `fisheye_shift`.)
- *U12 Henlopen clip 59.6 boxes/frame:* the frame shows a crowd lined up along
  the far touchline — colour/motion can't separate a standing crowd on the line;
  needs pitch ROI (trace/calibration) or a crowd negative.
- *Auto-trace first test (`out/_pasc_lines_mask.jpg`):* white-line mask
  (grayscale minus 31px median blur >18 & S<90) is clean on PASC: 2.2% pixels;
  Hough on the mask finds the halfway line (vertical, x≈1220, len 553) and the
  near touchline arc (chains of 36°/-33° segments) — but the far touchline and
  goal lines are below threshold on dry grass, so a full 6-curve auto-trace is
  not there yet (partial auto-trace / snap assist only). Still the way to unlock
  metres/goals/ROI on PASC-class clips is a ~30 s manual trace in the app
  (as done for Barca).

**12-22 — PASC clip calibrated (user traced in app; video_id 9b2781a3).**
Trace (pitch 4 corners + halfway + centre circle, 9v9 80×50) → auto-snap →
solver: span 171.3° / vspan 114.2° (was default 180/120!), fit 3.1 px,
valid=true, corners 4/4; suspect labels centre_circle/touchline_near (overlay
visually sits on the paint incl. penalty boxes, halfway, circle). Files:
app_data180/calibrations/9b2781a3.{json,_trace.json}; overlay
app_data180/uploads/9b2781a3_calib.jpg. App port made configurable
(`APP180_PORT`; 8081/8082 taken by SearXNG here). Full pipeline run with the
calibration: `out/_pasc_cal.*` (664–678 s, rendered + follow) — check results.
Note: goals need goal-frame labels (goal_left/right) which the app trace tool
does not ask for — goal events on PASC need that extra trace later.
Lesson for the user's point: end product must be zero-click auto-calibration;
this trace is the GT target for automating it.
Result (`out/_pasc_cal.json`, 420f @664–678 s with the calibration): players/frame
40.4→24.9 (roi_mode trace; bottom-left seated boxes 139→0; **0** players beyond
pitch+3 m), ALL 10,477 player records + 365 ball-trail pts have pitch_m;
teams per frame A 8.8 / B 7.7 (max 10); ball trail 365 pts (conf≥0.3 301) vs 134
in the 150-frame uncalibrated window; pitch dims saved are 105×68 (the overlay's
penalty box/halfway/circle matched the paint so the field is 11v11-marked).
`out/_pasc_cal.mp4`, `_pasc_cal_follow.mp4`.

**12-22 (user feedback on the calibrated video) — fixes:**
Diagnosis on `_pasc_cal.json`: (a) 58/63 tracks change team label (577 changes;
cap Team↔Unknown toggling via dynamic weights, some A↔B); (b) GK per frame mean
3.8/max 7 (roles flagged every fragment in a box); 1331 duplicate box pairs
IoU>0.5; 7 short ghost tracks; track gaps ~5800 frames; (c) ball trail 365 pts
but visually on socks/empty grass (90% inside pitch though; cal vs uncalib
trails differ 155 px median).
Fixes shipped: (1) **Team-class prescan** (`TeamClassifier.prescan_sample/fit`):
24 frames across the video, play-view detection, fit 2-team colour model ONCE
and freeze it (`_prescan_done` → live cluster() skipped); live votes against the
frozen model; (2) **sticky cap weight** (computed once at 10 samples, frozen) —
no cap flicker; (3) duplicate-box suppression IoU≥0.55 keep higher conf;
(4) single GK per goal side in `TeamStructure.roles()`; (5) **motion-blob ball
candidates** (rolling median of past 16 gray frames, |diff|>22, compact blobs
area 3–160/≤18 px, player-core exclusion, inside trace ROI; conf 0.15) — hit
the visually-confirmed ball within 4–6 px on all 3 test frames where detectors
missed. Test run `out/_val150_v2.*` (calibrated 668–673 s).

**12-22 v2 run debug + extra fixes → v3 test:** v2 (val150): dups 1331→**0**,
GK/frame 3.8→**1.9** (max 2), players 22.7/f, label changes 577→158 (150f) BUT:
(1) prescan never fit (aimed the crop at the turf centroid = empty near grass,
0 player detections) → switched prescan to the TILE grid (16 frames × 10 tiles,
~45 s); (2) ball trail parked at (1348,777) conf 0.81 = a white object BEYOND
the far line (metric ground-ray z=-54.8 vs half-width 34 → 21 m off pitch) read
by the wide model above the tracker's high-conf bypass; tracker score's
`0.1*hits` gave a 150-hit static track ~+15 and it dominated. Fixes:
`_ball_conf_cap` — candidates whose metric ground point is >4 m beyond the
pitch get conf capped to 0.45 (airborne ball still moves → trackable; static
white objects can't park the trail); BallTrailTracker hits capped at 50 in the
score. `out/_val150_v3.*` + `out/_reg_goal_v3.json` running.

**12-22 v3 results + ball park root cause + research outputs.**
v3 (`_val150_v3.json`): prescan fit on **535 samples, sep 147 (A L57 / B L180)**
→ label changes 158→**55** (mostly 1-2 early Unknown→Team + a few Other↔Team from
the hue-consistency rule), GK/f **1.88 (max 2)**, dups **0**, players/f 22.7.
Barca goal regression with v3 changes **PASS** (1284.35 + shot).
Ball STILL parked at (1348,777) conf 0.81 → debug (`GH_BALL_DEBUG=1`): a
motion-blob candidate (0.15) at a white object beyond the far line won one frame
(20039), then the **guided-zoom re-detector** around the new prediction returned
RAW conf 0.83 (no trace-ROI/pitch-cap/player-body filter) → self-sustaining.
Fix: guided-zoom `extra` candidates now go through the same trace-ROI,
player-body and `_ball_conf_cap` checks (v4 run `_val150_v4.json`).
Research outputs (12-22 agents), recorded for the fine-tune queue:
- Jersey model: SigLIP-base (Apache-2.0) / DINOv2 ViT-S (Apache-2.0) frozen
  embeddings + small MLP head on torso crops; label tracks with canonical kit
  colour + role; our crops collector `scripts/build_jersey_dataset.py`.
- Datasets (permissive, HF): trackbench/soccertrack_v2 (CC BY 4.0, 3.5 GB, 4K
  panoramic + MOT boxes), Totorotibo84 box2boxcam ball (CC BY 4.0, 917 MB, 2.4k
  sideline images), martinjolif football-player-detection (CC BY 4.0, 372),
  football-ball-detection (CC BY 4.0, 1.2k), keremberke/football-object-
  detection (CC BY 4.0, 1.2k), Voxel51 segmentation (CC0). Downloads started to
  `datasets_ext/`.
- Enhancement/prediction: Real-ESRGAN x4 (BSD-3) on zoomed crops for low-conf
  frames only; SCI (MIT) for dark crops; KF CV → parabolic prediction after
  misses with age-scaled gate; **coherent 7–9-frame crop stacking along the
  predicted trajectory** (√N SNR boost, ~30 lines OpenCV); declare ball lost
  at ~15 misses. Frame interpolation not recommended for detection.

**12-22 ball parking — v4/v5/v6 debugging (trail still parked at (1348,777)):**
- v4: guided-zoom candidates filtered (trace ROI / player-body / conf-cap) →
  parked point conf dropped 0.83→0.44 but trail STILL parked.
- Tracker scoring: hits weight 0.1→0.03 (cap 50) + `guided_only_streak`:
  a trail sustained ONLY by guided zoom (no primary candidate within 20 px) for
  >45 frames (~1.5 s) is reset → v5 re-acquired the real ball after reset
  (20116 (1490,878) vs GT (1510,881)) but the initial park remained.
- Debug trace f20021-20048 (`GH_BALL_DEBUG=1`): at f20036 the motion-blob
  buffer fills → 23-39 low-conf candidates/frame; the tracker's best hops
  between blob chains (775,866)→(1196,828)→(1348,779); at f20040 guided zoom
  around the wrong pick gives 0.45 → sustained. Real ball candidates exist at
  0.2-0.27 ((725,881) f20040 → (783,868) f20043, the pass) but get fragmented
  by the blob spray.
- v6: motion blob becomes SUSTAIN-ONLY (brighter-than-bg only, compact, within
  90 px of the live trail; no global spray) + v4/v5 fixes. Run `_val150_v6.json`.
  **v6 RESULT — parking fixed:** trail 133 pts (conf≥0.3 71) follows the real
  pass: 20038 (688,892) → 20048 (885,838) → 20080 (1301,843) [18 px from the
  confirmed ball] → 20120 (1509,879) [**2 px** from the confirmed ball] → 20128
  (1534,882); crop check: circles on/next to the ball during the pass (10–20 px
  lag early when fast, within 2–8 px mid-pass); loses again after 20145. Motion
  arrows (cyan, camera-compensated velocity) now drawn in the annotated render;
  `motion_vel` in json. Barca goal regression `_reg_goal_v6.json` running.
- Far-player research (agent): boundary-aware adaptive tiling + train on exact
  tile distribution (AP_S +0.03); dedicated high-res horizon tiles 1536-1792;
  YOLO26 P2 stride-4 head; minified-player synthetic far-band augmentation;
  RF-DETR (Apache-2.0) high-res teacher distillation; skip full-frame SR.
- Datasets downloading: COCO2017 20 GB, SoccerTrack v2 3.5 GB, box2boxcam,
  football-player/ball, keremberke, Voxel51, LibreYOLO, RacketVision 7.5 GB,
  TeamTrack 8 GB (fisheye/drone), LVIS. Jersey CNN trained (0.920 LOO Barca vs
  0.893; cross-clip transfer weak → needs multi-clip data).

**12-20 user additions:** team colour must come from the **jersey TOP only** (never
shorts/socks) → `TeamClassifier` torso band (0.15, 0.55) → **(0.15, 0.50)**.
Band sweep (`scripts/exp_jersey_band.py`, 6 bands × 2 passes): Barca GT + PASC
pseudo-GT; e.g. (0.15,0.50) Barca 0.813 team 45/54 other 16/21, PASC 0.745;
(0.15,0.55) 0.827/0.755; tight (0.14,0.46) Barca 0.747 / PASC 0.812 (PASC likes
tighter, Barca a bit larger). Ship 0.50 = shirt only; replay 0.800 (1 track vs
0.813 at 0.55 — accepted per user rule). **Product must work on ANY uploaded
football clip** (any kit colours, day/night, dry/green grass, 7v7–11v11, any
camera) — no per-clip constants; validate defaults across clips. **Every session:
research web/GitHub + fine-tune per feature (ball, players, teams, roles…).**

## Current step

**RESUME HERE (say "continue"):** updated **2026-12-20** — architect plan above;
layers A/B/C progress block above.
**MAIN TEST CLIP = PASC U11 Red Dragons vs Deep Run Valley [M_9XLrqoXdM]**
(Barca = calibrated regression clip). State 12-19: team classifier fixed for non-Barca
footage (dry-grass turf mask, common-hue = team kit); **player fine-tune r3 promoted**
(`yolo26l_vr180.pt` = corrected-label + calibrated-domain model; cleaned Barca-val F1
.60→.89, bystander FPs 1674→3, goal still confirmed 1284.59); team-lock + cap-flicker
fix; second-layer detection NEGATIVE (not wired); PASC 664–678 s run
(`out/_pasc_play.*`): 35.5 players/frame incl. sideline people, teams 13A/14B, ball
pass tracked 668.2→676.7 s.
Updated **2026-12-19** — see the dated 12-18/12-19
blocks below. **MAIN TEST CLIP = PASC U11 Red Dragons vs Deep Run Valley [M_9XLrqoXdM]**
(Barca = calibrated regression clip). Latest: team classifier fixed for non-Barca footage
(dry-grass turf mask, common-hue = team kit); **player fine-tune r3 promoted**
(`yolo26l_vr180.pt` = corrected-label + calibrated-domain model; cleaned Barca-val F1
.60→.89, bystander FPs 1674→3, goal still confirmed 1284.59); team-lock + cap-flicker fix;
second-layer detection NEGATIVE (not wired).
Earlier: 2026-12-16 — ball + goal + teams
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

**12-19 night — PASC playing window 664–678 s: players + ball (main clip, no calibration).**
- Action found by scanning ball candidates: a ~8 s pass at t≈667.5–675.5 s near the
  halfway line (ball trail x 648→1918; the other "candidates" were a static white object
  at (1073,1140), heads, corner flags, clouds). Ran the full pipeline on 664–678 s
  (420 frames, 29.97 fps): `out/_pasc_play.mp4` (annotated), `out/_pasc_play_follow.mp4`
  (clean follow-cam, ball clearly visible), `out/_pasc_play.json`.
- Results: 35.5 players/frame (65 tracks); ball trail 143 pts, pass tracked 668.2→676.7 s,
  45 pts conf ≥0.3 (drawn), 25 ≥0.5, peak 0.81; marker verified on the ball inside a
  player's feet crop. Teams: Team A 27 / Team B 36 tracks, 0 Other.
- Fixes shipped this window: cap ≤10/team now applies only when a calibration is valid
  (`metric.valid`; without it the cap greyed 45% of PASC players — Unknown 6706→644);
  team classifier: dry-grass turf mask + "common hue = team kit" (>25% share; releases
  Other locks) — PASC cluster 7A/5B/17 Other → 13A/14B/0 Other; Sports clip 8A/7B/0.
  Barca team_eval still 0.893; tests pass (yellow-team test added).
- Known gaps on PASC: no calibration yet → no metres/goals and no ROI → sideline/staff
  people still boxed (assistant referee with flag bottom-right, seated people at the
  bottom corners, people past the left/right white lines) + 1 duplicate track on the
  near-camera referee; auto pitch-ROI from white paint tried → lines too faint on dry
  grass (only goal box detected), not adopted. Far adjacent players' boxes overlap —
  do NOT merge by IoU (checked: two different people). Next: trace/calibration for PASC.

**12-19 — PASC Deep Run Valley is the MAIN test clip; team classifier fixed for non-Barca.**
- User: stop defaulting to Barca; PASC U11 Red Dragons vs Deep Run Valley
  (`assets/yt_downloads/... [M_9XLrqoXdM].mkv`, dual-fisheye 4K → 2400x1600) is clearer —
  now the main clip (Barca stays the calibrated regression clip). Also checked:
  Sports Football Viewpt Nano (dusk 7-a-side, yellow kit), PASC Nether/Skyline, PASC U12
  Henlopen (all dual-fisheye). None have a calibration yet → no pitch_m/goal until a trace
  is made in the app.
- Team classifier bugs found on these clips (all fixed in `team_classifier.py`):
  (a) dormant brown grass (hue ~23, s~119) was NOT masked → torso samples read "yellow"
  → referee-hue rule marked 30/41 PASC tracks Other; fix `_turf_mask` = green band OR
  dry-turf dominance (g≥b+8 & r≥b+2 & s>55 & 75<v<190 — the v<190 bound keeps bright
  yellow ref/keeper kits). (b) a real yellow TEAM kit (Sports clip) also hit the Other
  rule → if >25% of tracks share the Other-hue it is treated as a team kit
  (`_other_common`), including releasing earlier Other vote-locks. (c) team-cap tie-break
  already fixed 12-18.
- Measured: PASC 40f @30s (no calib, no ball): cluster 7A/5B/17 Other → **13A/14B/0 Other**;
  Sports re-sim 4A/5B/10+ Other → **8A/7B/0 Other**; Barca `team_eval.py` still 0.893;
  tests pass (yellow-team test added). Still open on PASC: edge/near-camera people boxed
  (no ROI/calibration), far tiny players 10-20 px (team sampling marginal), no calibration.

**12-18 — player fine-tune r3 on corrected labels + calibrated tile domain (promoted).**
- Root cause found: the first distillation (`datasets/vr180_player_ft`) (a) rendered
  tiles with span=180 / aspect-auto vspan (84.6°) while the pipeline runs the
  calibration spans (148.68 / 69.33) → the old `yolo26l_vr180.pt` was out-of-domain
  at inference, and (b) inherited COCO-teacher bystander labels as `player`.
- New extractor `ft_vr180_player_extract2.py` (calibrated clip llQXdpryFjI): tiles in
  the exact inference domain, teacher boxes filtered by the paint-snapped traced
  pitch outline (wide auto-snap max_shift=80 → the old 12 px snap left the near
  touchline ~30–50 px off the paint and kept bench people). 330 frames, trainer-
  style 12 s step off the old grid → `datasets/vr180_player_ft2`: 4774 train / 820
  val (1,255 positive + 1,379 bench/turf negative tiles from Barca; non-Barca clips
  copied unchanged). 13,119 boxes kept, 25,524 bystander/crowd boxes dropped.
- Trained r3 from `yolo26l.pt`, 20 ep, imgsz 1280, batch 3, workers 2, lr0 .001
  (batch 8 thrashed the 12 GB GPU — 49 min no epoch). Best mAP50 .838 / mAP50-95
  .694 → `yolo26l_vr180_v2.pt` (old default backed up `yolo26l_vr180_r2.pt`).
- Eval @ pipeline setting (1280 / conf .25, IoU .5) — `scripts/eval_player_clean.py`:
  cleaned Barca val (383 tiles): **old P .446 R .910 F1 .599, 1674 FPs on 200
  bystander/turf tiles → new P .892 R .896 F1 .894, 3 FPs**; non-Barca (old clips)
  val (437): old F1 .775 → new .764 (P .815, R .719). Pipeline 150f @1274: player
  frames 4044→3799 (27.0→25.3/frame), tracks 49→46, bench crowd boxes gone except
  one yellow-vest track on the line; ball detections 87 = unchanged. Goal window
  300f @1274 re-validated with v2: **GOAL left t=1284.59 trusted** (box_verified,
  trajectory) + 1 shot t=1284.36 — identical to baseline → **v2 promoted to
  `yolo26l_vr180.pt`** (old default kept as `yolo26l_vr180_r2.pt`).

**12-18 — team labels: track lock + cap-flicker fix (shipped, validated).**
- `TeamClassifier._locked`: once a track's own live votes are decisive (2
  unanimous, or ≥4 with ≥80% share) its label is frozen; re-clusters and stray
  samples can no longer change it. `get_team`/`all_labels` honour it.
- Found the real flicker source in the 150f @1274 run: the ≤10/team frame cap
  (`frame_labels`) tied equal sample-counts by *per-frame confidence*, so tracks
  swapped in/out of the cap every frame (Team B↔Unknown 84 transitions). Tie-break
  is now the track id (deterministic). Also: referee role only overrides colour
  when the track is not a confident Team A/B player (touchline winger ≠ referee).
- Measured on the same 150f @1274 window (same flags): label changes *after* a
  track's first label 100→16 (−84%; the rest are one-off role acquisitions); cap
  flicker (Team↔Unknown) 84→8; `scripts/team_eval.py` unchanged 0.893 (67/75);
  `test_team_stability.py` (+lock test) and `test_team_structure.py` (+cap
  stability test) pass. Bench/sideline tracks are still labelled Referee by the
  touchline positional rule — see detections note above.
- **Next:** fine-tune the player model on corrected labels (bystanders not
  `player`) or a track-level bystander rule; also DP/snake auto-trace.

**12-18 — second-layer ("double layer") detection experiment: NEGATIVE, not wired.**
- `second_layer.py` + `scripts/exp_second_layer.py`: for every layer-1 tile box,
  crop a context window and re-detect at imgsz=640 (cascade / zoom-in pattern).
  Measured on 40 held-out VR180 player tiles (teacher-distilled GT, L1 = 1280/conf
  0.25: P .822 R .803 F1 .812): hard verification (drop unconfirmed) gives P .933
  but R .408 → F1 .568; real players fail re-confirmation ~50% (context 2.5–4.0;
  a 10-tile sweep got 75% acceptance only at context 6 where there is no zoom).
  Box refinement on accepted pairs degrades IoU vs GT .941→.913 and ground-point
  y err 2.0→2.4 px. Same-model higher-res pass (1920, conf .25) vs 1280: F1 .799 vs
  .803 (noise; 1920/conf .1: R .895 but P .590). A zero-crop pass confirms 99% of
  L1 boxes (same model, no FP info).
- Root cause of the visible wrong boxes (bench/spectator people boxed at 0.97 conf):
  the teacher-distilled player dataset (`datasets/vr180_player_ft`) inherits COCO
  "person" labels, so bystanders on the sideline/bench are labelled `player`
  (confirmed in val tile BarcaAcademyAust_000000_0.jpg). A person-level second
  detector cannot reject a real person — the fix is label quality (fine-tune with
  off-pitch people as background/negatives), plus tighter track-level off-pitch
  rules; pixel-trace margins (0.08·bbox_h) let bench tracks at −7 px inside.
- Research pass (repos worth adopting later): roboflow/sports (MIT, SigLIP team
  clustering + Radar), obss/sahi (sliced inference + NMM), akhilpm/DroneDetectron2
  (Cascaded Zoom-In), julianzu9612/RFDETR-Soccernet (HF, SoccerNet-Tracking
  player/ref/GK/ball), mguti97/SoccerNet-v3D (YOLOv11 ball weights), AtomScott/
  TeamTrack + SportsLabKit (team-affiliated tracking), JianglangKang/SoccerEDMF
  (dual-model).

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
