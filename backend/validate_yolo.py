"""Validation script for the custom BrainyGo Abacus YOLO model."""
import os
import sys

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import yolo_detector


def validate(weights_path=yolo_detector.DEFAULT_WEIGHTS_PATH):
    data_yaml = yolo_detector.ensure_dataset_structure()
    model = yolo_detector.load_yolo_model(weights_path)
    if model is None:
        return {
            "status": "pending_training",
            "message": "Custom YOLO weights not found. Using OpenCV baseline until training completes.",
            "data_yaml": data_yaml,
        }
    metrics = model.val(data=data_yaml)
    return {"status": "validated", "metrics": str(metrics)}


if __name__ == "__main__":
    print(validate())

