# Standing instructions (user, 2026-12-15)

- **Internet/GitHub research is always allowed — make it a habit.** Whenever something can be
  improved (detection, tracking, camera, tooling), freely search the web / GitHub for tools,
  open-source repos, datasets, papers, and information — no need to ask first.
- **Training, fine-tuning and optimization are always authorized.** Download any data or
  tools, collect labels, train/fine-tune models, and tune constants whenever it can make the
  technology stronger — no need to ask first.
- **Never downgrade anything.** Detection models/weights and validated baselines stay
  intact; adopt a change only when a measurement shows it helps or at least does not regress.
  New features should be render-only/opt-in/validated. Validate against the human GT sets
  (`annotation_routeA/`, `annotation_goals/`, `annotation/ball_gt.json`).
- **Product:** VR180 football vision — players + red/blue teams, ball detection/tracking,
  goal confirmation, metre positions, pitch heatmap, and a clean normal-looking zoomed
  follow-camera video (not the raw 180° look). End product uses the normal wide camera.
- **Style:** very brief chat replies (1–3 sentences); technical detail goes in `PLAN.md`
  and the persistent memory at
  `C:\Users\PC\.claude\projects\C--Users-PC-goalhub-detection\memory\MEMORY.md`.
- **On session start:** read `PLAN.md` ("RESUME HERE") and the memory index first.
