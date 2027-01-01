"""Training script for the custom BrainyGo Abacus YOLO object detector."""
import argparse
import os
import sys

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import yolo_detector


def train(epochs=50, imgsz=640, base_model="yolov8n.pt"):
    data_yaml = yolo_detector.ensure_dataset_structure()
    train_imgs = os.listdir(os.path.join(yolo_detector.DATASET_DIR, "images", "train"))
    if not train_imgs:
        raise RuntimeError(
            f"No training images found in {os.path.join(yolo_detector.DATASET_DIR, 'images', 'train')}. "
            "Add annotated abacus images before running training."
        )
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install 'ultralytics' to train the custom abacus YOLO model.") from exc

    model = YOLO(base_model)
    results = model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, project="models", name="abacus_yolo")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom Abacus YOLO detector.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--base", type=str, default="yolov8n.pt")
    args = parser.parse_args()
    train(epochs=args.epochs, imgsz=args.imgsz, base_model=args.base)

