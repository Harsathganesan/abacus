"""Training script for the custom BrainyGo Abacus YOLO11n-seg instance segmentation model."""
import argparse
import os
import shutil
import sys

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import yolo_detector


def train(epochs=100, imgsz=640, batch=8, base_model="yolo11n-seg.pt"):
    data_yaml = yolo_detector.ensure_dataset_structure()
    train_imgs = os.listdir(os.path.join(yolo_detector.DATASET_DIR, "images", "train"))
    if not train_imgs:
        raise RuntimeError(
            f"No training images found in {os.path.join(yolo_detector.DATASET_DIR, 'images', 'train')}. "
            "Add annotated Soroban images (split by capture session) before running training."
        )
    try:
        # pyrefly: ignore[missing-import]
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install 'ultralytics' to train the custom abacus YOLO segmentation model.") from exc

    model = YOLO(base_model)
    results = model.train(
        task="segment",
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="models",
        name="abacus_seg",
        exist_ok=True,
    )
    best_pt = os.path.join("models", "abacus_seg", "weights", "best.pt")
    if os.path.isfile(best_pt):
        shutil.copy2(best_pt, yolo_detector.DEFAULT_WEIGHTS_PATH)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom Abacus YOLO11n-seg model.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--base", type=str, default="yolo11n-seg.pt")
    args = parser.parse_args()
    train(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, base_model=args.base)

