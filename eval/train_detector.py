"""Fine-tune YOLO11n (COCO-pretrained) on the auto-labelled sim chairs, then
export to ONNX for the CPU runtime.

  python eval/train_detector.py                     # CPU, ~15-25 min on an i7-11800H
  python eval/train_detector.py --device 0          # if a CUDA build of torch is installed

Why fine-tune: the COCO model found the red chair in only 57/222 visible test
frames (recall 0.26, nothing beyond 4 m): our box-primitive chairs are far
from COCO's photo chairs. Training is offline, which the brief allows (GPU
optional); the robot still runs the ONNX model on CPU only.
"""
import argparse
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(os.path.join(REPO, "models", "yolo11n.pt"))
    model.train(data=os.path.join(REPO, "data", "yolo", "data.yaml"), epochs=a.epochs, imgsz=a.imgsz,
                batch=a.batch, device=a.device, workers=a.workers, project=os.path.join(REPO, "runs"),
                name="chair", exist_ok=True, patience=6, seed=0, deterministic=True, plots=True,
                hsv_h=0.0,          # no hue augmentation: colour is decided downstream anyway
                fliplr=0.5, mosaic=1.0, close_mosaic=3)
    best = os.path.join(REPO, "runs", "chair", "weights", "best.pt")
    for sz in (320, 416):
        onnx = YOLO(best).export(format="onnx", imgsz=sz)
        dst = os.path.join(REPO, "models", f"chair_yolo11n_{sz}.onnx")
        shutil.move(onnx, dst)
        print("exported", dst)
    os.makedirs(os.path.join(REPO, "results", "detector_training"), exist_ok=True)
    for f in ("results.csv", "results.png", "PR_curve.png", "confusion_matrix.png"):
        src = os.path.join(REPO, "runs", "chair", f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(REPO, "results", "detector_training", f))


if __name__ == "__main__":
    sys.exit(main())
