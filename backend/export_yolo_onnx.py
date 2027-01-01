"""Export custom-trained YOLO26n-pose / YOLO26n-seg abacus models to ONNX."""
import argparse
import os
import sys

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)


def export_onnx(weights_path, imgsz=640):
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Trained weights not found at {weights_path}. Train model first.")
    try:
        # pyrefly: ignore[missing-import]
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install 'ultralytics' to export ONNX.") from exc
    model = YOLO(weights_path)
    return model.export(format="onnx", imgsz=imgsz, simplify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export trained Abacus YOLO weights to ONNX.")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    print("Exported:", export_onnx(args.weights, imgsz=args.imgsz))

