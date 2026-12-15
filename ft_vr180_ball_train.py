"""Fine-tune the ball detector on the VR180-only ball dataset.

Starts from the current ball_detector_yolo26m.pt (baseline) and writes a NEW file
ball_detector_yolo26m_vr180.pt — baseline weights are untouched. Adopt only if
human-GT evaluation shows no regression.

  python ft_vr180_ball_train.py [--epochs 15] [--batch 16] [--name vr180_ball_r1]
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/vr180_ball_ft2/data.yaml")
    ap.add_argument("--model", default="ball_detector_yolo26m.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--name", default="vr180_ball_r1")
    ap.add_argument("--out-model", default="ball_detector_yolo26m_vr180.pt")
    a = ap.parse_args()
    data = Path(a.data)
    if not data.exists():
        raise SystemExit(f"dataset not found: {data} (run ft_vr180_ball_extract.py)")
    n_tr = len(list((data.parent / "images/train").glob("*.jpg")))
    n_va = len(list((data.parent / "images/val").glob("*.jpg")))
    print(f"dataset: {data} train={n_tr} val={n_va}", flush=True)
    model = YOLO(a.model)
    res = model.train(
        data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        device=0, workers=a.workers, amp=True,
        project="runs/detect/goalhub_finetune", name=a.name, exist_ok=True,
        patience=8, verbose=True, lr0=a.lr0, lrf=0.01, warmup_epochs=2,
        cos_lr=True, mosaic=0.0, close_mosaic=0, deterministic=False)
    cands = sorted(Path("runs").rglob(f"{a.name}/weights/best.pt"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if cands:
        shutil.copy2(cands[0], a.out_model)
        print(f"copied {cands[0]} -> {a.out_model}")
    md = res.results_dict
    print("metrics mAP50=%.3f mAP50-95=%.3f" % (
        md.get("metrics/mAP50(B)", float("nan")),
        md.get("metrics/mAP50-95(B)", float("nan"))), flush=True)


if __name__ == "__main__":
    main()
