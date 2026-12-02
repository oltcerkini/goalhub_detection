#!/usr/bin/env python3
"""Route A batch — far-ball + goal-mouth hard cases for detector fine-tuning.

Native full frames at inference scale, from the Barca goal clip. Two lessons the
model needs from THIS view:
  * far-ball POSITIVES — the tiny (~10 px) ball as it approaches the goal (label the ball)
  * crowd "none" — frames where the ball is behind players at the mouth (label NONE —
    teaches it NOT to fake a ball in the scrum)

    annotation_routeA/frames/f{id:06d}.jpg  manifest.js  annotate.html
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\PC\goalhub_detection")
os.chdir(r"C:\Users\PC\goalhub_detection")
import cv2

VIDEO = ("assets/180Videos/Barca Academy Austin 04B Blue vs "
         "FC DallasAlamo 4K 180VR [llQXdpryFjI].mkv")
OUT = Path("annotation_routeA")

# ball VISIBLE & approaching the far goal (label the ball)
POS = [1281.7, 1282.1, 1282.5, 1282.9, 1283.3, 1283.7, 1284.1, 1284.3]
# ball occluded in the goal-mouth crowd (label NONE)
NONE = [1284.7, 1285.3, 1286.1, 1286.9, 1287.6, 1288.0, 1290.0]
FRAMES = [("pos", t) for t in POS] + [("none", t) for t in NONE]


def main():
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "frames").glob("*.jpg"):
        old.unlink()
    cap = cv2.VideoCapture(VIDEO)
    manifest = []
    for i, (kind, t) in enumerate(FRAMES):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            print(f"  skip t={t} (read failed)")
            continue
        cv2.imwrite(str(OUT / "frames" / f"f{i:06d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        manifest.append({"frame": i, "candidate": None, "third": "",
                         "dual": (i % 5 == 0), "time_s": round(t, 1), "kind": kind})
    cap.release()
    (OUT / "manifest.js").write_text(
        "const MANIFEST = " + json.dumps(manifest, indent=1) + ";\n")
    src = Path("annotation/annotate.html").read_text()
    (OUT / "annotate.html").write_text(src.replace("clip:'f5bacf2f'",
                                                   "clip:'barca_goal_A'"))
    npos = sum(1 for m in manifest if m["kind"] == "pos")
    print(f"wrote {len(manifest)} frames ({npos} ball-visible, {len(manifest)-npos} crowd/none)"
          f" -> {OUT/'frames'}")
    print(f"  open {OUT/'annotate.html'} in a browser")


if __name__ == "__main__":
    main()
