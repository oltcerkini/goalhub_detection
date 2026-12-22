"""Smoke-test the full pipeline on the 7 other library clips (40 frames each,
rendered) to check it works across clip types / lighting / kit colours."""
import json
import subprocess
import sys
from pathlib import Path

KEYS = ["qZiuleQYujQ", "4HSjuJZR3p8", "A1WwetUCZoA", "9MzVv9Aq9sk",
        "j2iM3LCEjK0", "japek9W5QmQ", "2wFRbvCNTYg"]


def find_clip(k):
    for base in ("assets/180Videos", "assets/yt_downloads"):
        for p in Path(base).glob("*.mkv"):
            if k in p.name:
                return str(p)
    return None


def main():
    n_frames = 40
    for k in KEYS:
        v = find_clip(k)
        if v is None:
            print(k, "MISSING"); continue
        out_json = f"out/_clip_{k}.json"
        out_mp4 = f"out/_clip_{k}.mp4"
        cmd = [sys.executable, "-u", "vr180_pipeline.py", "--video", v,
               "--start", "60", "--frames", str(n_frames),
               "--out", out_json, "--render", out_mp4]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(k, "FAILED rc", r.returncode, r.stderr[-300:])
            continue
        d = json.load(open(out_json, encoding="utf-8"))
        fr = d["frames"]
        npf = sum(len(f["players"]) for f in fr) / max(len(fr), 1)
        from collections import Counter
        tm = Counter()
        for f in fr:
            for p in f["players"]:
                tm[p.get("team")] += 1
        bt = d.get("ball_trail") or []
        print(f"{k}: frames {len(fr)} players/f {npf:.1f} "
              f"teams {dict(tm)} ball {len(bt)} "
              f"(>=0.3 {sum(1 for p in bt if p[3] >= 0.3)})", flush=True)


if __name__ == "__main__":
    main()
