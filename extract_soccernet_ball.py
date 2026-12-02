"""Route D: pull REAL human ball boxes from SoccerNet SN-Tracking-2023.

The gt.txt class column is stripped (-1), but gameinfo.ini maps each tracklet to a
class ('ball;1', 'player ...', 'referee', 'goalkeeper'). So ball boxes = gt.txt
rows whose track-id maps to 'ball'. Read over HTTP range (remotezip) — no 9.6 GB
image download. Writes per-sequence ball rows + a summary to out/soccernet_ball/.
"""
import json
import statistics
import urllib.request as u
from pathlib import Path

from remotezip import RemoteZip

URL = ("https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/"
       "resolve/main/train.zip")
OUT = Path("out/soccernet_ball")
OUT.mkdir(parents=True, exist_ok=True)

final = u.urlopen(u.Request(URL, method="HEAD")).geturl()
summary, sizes = {}, []
with RemoteZip(final) as z:
    names = z.namelist()
    seqs = sorted({n.split("/")[1] for n in names if n.startswith("train/SNMOT-")})
    total = 0
    for s in seqs:
        gi, gt = f"train/{s}/gameinfo.ini", f"train/{s}/gt/gt.txt"
        if gi not in names or gt not in names:
            continue
        ball_ids = set()
        for line in z.read(gi).decode("utf-8", "ignore").splitlines():
            if line.startswith("trackletID_"):
                k, v = line.split("=", 1)
                if v.strip().lower().startswith("ball"):
                    ball_ids.add(k.split("_")[1])
        if not ball_ids:
            summary[s] = {"ball_boxes": 0}
            continue
        W = H = None
        for ln in z.read(f"train/{s}/seqinfo.ini").decode("utf-8", "ignore").splitlines():
            if ln.startswith("imWidth"):
                W = int(ln.split("=")[1])
            if ln.startswith("imHeight"):
                H = int(ln.split("=")[1])
        rows = []
        for line in z.read(gt).decode("utf-8", "ignore").splitlines():
            p = line.strip().split(",")
            if len(p) >= 6 and p[1] in ball_ids:
                fr = int(float(p[0])); x, y, w, h = map(float, p[2:6])
                rows.append((fr, x, y, w, h)); sizes.append((w, h))
        total += len(rows)
        summary[s] = {"ball_boxes": len(rows), "ball_ids": sorted(ball_ids), "W": W, "H": H}
        with open(OUT / f"{s}.txt", "w") as f:
            for fr, x, y, w, h in rows:
                f.write(f"{fr} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}\n")

json.dump({"total_ball_boxes": total, "seqs": summary,
           "note": "normalized cx,cy,w,h; images are 1920x1080 broadcast"},
          open(OUT / "summary.json", "w"), indent=1)
present = sum(1 for v in summary.values() if v["ball_boxes"] > 0)
wmed = statistics.median(w for w, h in sizes) if sizes else 0
hmed = statistics.median(h for w, h in sizes) if sizes else 0
print(f"sequences: {len(summary)}  with ball: {present}")
print(f"total ball boxes: {total}")
print(f"median ball box: {wmed:.1f} x {hmed:.1f} px  (frames 1920x1080)")
print(f"wrote labels -> {OUT}/")
