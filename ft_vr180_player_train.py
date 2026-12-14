"""Fine-tune yolo26l on the VR180 tile-domain player dataset.

Student is trained at imgsz=1280 to match the teacher's native-1920 recall.
Output is a NEW file (yolo26l_vr180.pt) — the baseline yolo26l.pt / flat defaults
are left untouched.

  python ft_vr180_player_train.py [--epochs 20] [--batch 8] [--name vr180_player_r1]
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/vr180_player_ft/data.yaml")
    ap.add_argument("--model", default="yolo26l.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--name", default="vr180_player_r1")
    a = ap.parse_args()

    data = Path(a.data)
    if not data.exists():
        raise SystemExit(f"dataset not found: {data} (run ft_vr180_player_extract.py)")
    n_tr = len(list((data.parent / "images/train").glob("*.jpg")))
    n_va = len(list((data.parent / "images/val").glob("*.jpg")))
    print(f"dataset: {data}  train={n_tr} val={n_va}", flush=True)

    model = YOLO(a.model)
    res = model.train(
        data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        device=0, workers=a.workers, amp=True,
        project="runs/detect/goalhub_finetune", name=a.name, exist_ok=True,
        patience=10, verbose=True, lr0=a.lr0, lrf=0.01, warmup_epochs=2,
        cos_lr=True, close_mosaic=5, deterministic=False,
    )
    cands = sorted(Path("runs").rglob(f"{a.name}/weights/best.pt"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if cands:
        shutil.copy2(cands[0], "yolo26l_vr180.pt")
        print(f"copied {cands[0]} -> yolo26l_vr180.pt")
    md = res.results_dict
    print("metrics mAP50=%.3f mAP50-95=%.3f" % (
        md.get("metrics/mAP50(B)", float("nan")),
        md.get("metrics/mAP50-95(B)", float("nan"))), flush=True)


if __name__ == "__main__":
    main()
