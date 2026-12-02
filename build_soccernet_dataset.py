"""Build a SoccerNet ball training subset (images + YOLO labels) via HTTP range.

Uses the ball boxes already extracted by extract_soccernet_ball.py, then fetches
ONLY the image frames that contain a ball (per-sequence cap) with remotezip — not
the 9.6 GB train.zip. Output: out/soccernet_ds/{images,labels} + data.yaml.

Usage: python build_soccernet_dataset.py --seqs 8 --per-seq 40
"""
import argparse
import urllib.request as u
from pathlib import Path

from remotezip import RemoteZip

URL = ("https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/"
       "resolve/main/train.zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=8)
    ap.add_argument("--per-seq", type=int, default=40)
    a = ap.parse_args()

    lab_root = Path("out/soccernet_ball")
    ds = Path("out/soccernet_ds")
    (ds / "images").mkdir(parents=True, exist_ok=True)
    (ds / "labels").mkdir(parents=True, exist_ok=True)

    final = u.urlopen(u.Request(URL, method="HEAD")).geturl()
    n_img = 0
    with RemoteZip(final) as z:
        seq_files = sorted(lab_root.glob("SNMOT-*.txt"))[:a.seqs]
        for lf in seq_files:
            seq = lf.stem
            # rows: frame cx cy w h (normalized)
            rows = [ln.split() for ln in lf.read_text().splitlines() if ln.strip()]
            by_frame = {}
            for fr, cx, cy, w, h in rows:
                by_frame.setdefault(int(fr), []).append((float(cx), float(cy),
                                                         float(w), float(h)))
            frames = sorted(by_frame)[: a.per_seq]
            for fr in frames:
                src = f"train/{seq}/img1/{fr:06d}.jpg"
                try:
                    data = z.read(src)
                except KeyError:
                    continue
                name = f"{seq}_{fr:06d}"
                (ds / "images" / f"{name}.jpg").write_bytes(data)
                with open(ds / "labels" / f"{name}.txt", "w") as f:
                    for cx, cy, w, h in by_frame[fr]:
                        f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                n_img += 1
            print(f"  {seq}: {len(frames)} frames, running total {n_img}")

    (ds / "data.yaml").write_text(
        f"path: {ds.resolve().as_posix()}\ntrain: images\nval: images\n"
        "names:\n  0: ball\n")
    print(f"built {n_img} images+labels -> {ds}/  (single class: ball)")


if __name__ == "__main__":
    main()
