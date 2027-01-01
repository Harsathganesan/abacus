"""Custom YOLO abacus object-detection pipeline with explicit OpenCV baseline fallback."""
import logging
import os

# pyrefly: ignore[missing-import]
import cv2

import config
import reader

logger = logging.getLogger(__name__)

YOLO_CLASSES = [
    "upper_bead",
    "lower_bead",
    "rod",
    "center_bar",
    "frame",
]

DATASET_DIR = os.path.join(config.BASE_DIR, "yolo_dataset")
DEFAULT_WEIGHTS_PATH = os.path.join(config.BASE_DIR, "models", "abacus_seg.pt")
LEGACY_WEIGHTS_PATH = os.path.join(config.BASE_DIR, "models", "abacus_yolo.pt")


def ensure_dataset_structure():
    """Create YOLO segmentation dataset folders (train/val/test + raw_sessions) and data.yaml."""
    for sub in (
        "images/train",
        "images/val",
        "images/test",
        "labels/train",
        "labels/val",
        "labels/test",
        "raw_sessions",
    ):
        os.makedirs(os.path.join(DATASET_DIR, sub), exist_ok=True)
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    lines = [
        f"path: {DATASET_DIR.replace(os.sep, '/')}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(YOLO_CLASSES)}",
        "names:",
    ] + [f"  {idx}: {name}" for idx, name in enumerate(YOLO_CLASSES)]
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return yaml_path


def get_model_status(weights_path=DEFAULT_WEIGHTS_PATH):
    """Report whether custom-trained abacus YOLO segmentation weights are available."""
    resolved_path = weights_path
    if weights_path == DEFAULT_WEIGHTS_PATH and not os.path.isfile(DEFAULT_WEIGHTS_PATH) and os.path.isfile(LEGACY_WEIGHTS_PATH):
        resolved_path = LEGACY_WEIGHTS_PATH
    weights_exists = os.path.isfile(resolved_path)
    try:
        # pyrefly: ignore[missing-import]
        import ultralytics  # noqa: F401
        ultralytics_installed = True
    except ImportError:
        ultralytics_installed = False

    if weights_exists and ultralytics_installed:
        return {
            "model_loaded": True,
            "model_status": "custom_yolo_ready",
            "training_status": "TRAINED",
            "detection_mode": "yolo",
            "model_version": os.path.basename(resolved_path),
            "weights_path": os.path.basename(resolved_path),
            "classes": YOLO_CLASSES,
        }
    return {
        "model_loaded": False,
        "model_status": "pending_training",
        "training_status": "NOT_TRAINED",
        "detection_mode": "opencv_baseline",
        "model_version": "opencv-baseline-v1",
        "weights_available": weights_exists,
        "ultralytics_installed": ultralytics_installed,
        "classes": YOLO_CLASSES,
    }


_MODEL_CACHE = {}


def load_yolo_model(weights_path=DEFAULT_WEIGHTS_PATH):
    """Load custom-trained YOLO model once and reuse it; otherwise return None (use OpenCV baseline)."""
    status = get_model_status(weights_path)
    if not status["model_loaded"]:
        logger.info("Custom abacus YOLO model not trained yet (%s); using OpenCV baseline.", status["training_status"])
        return None
    if weights_path not in _MODEL_CACHE:
        # pyrefly: ignore[missing-import]
        from ultralytics import YOLO
        _MODEL_CACHE[weights_path] = YOLO(weights_path)
    return _MODEL_CACHE[weights_path]


def export_yolo_annotation(img, detection_result, stem, split="train"):
    """Save image and YOLO-format bounding box annotations from a valid detection result."""
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    ensure_dataset_structure()
    ih, iw = img.shape[:2]
    img_path = os.path.join(DATASET_DIR, "images", split, f"{stem}.jpg")
    lbl_path = os.path.join(DATASET_DIR, "labels", split, f"{stem}.txt")
    cv2.imwrite(img_path, img)

    lines = []
    corners = detection_result.get("frame_corners")
    if corners and len(corners) == 4:
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        x1, x2 = max(0.0, min(xs)), min(float(iw), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(ih), max(ys))
        lines.append(
            f"4 {((x1 + x2) / 2) / iw:.6f} {((y1 + y2) / 2) / ih:.6f} {(x2 - x1) / iw:.6f} {(y2 - y1) / ih:.6f}"
        )

    bw, bh = detection_result.get("board_size", [iw, ih])
    bar = detection_result.get("bar_row")
    if bar and len(bar) == 2:
        by1, by2 = bar
        lines.append(f"3 0.500000 {((by1 + by2) / 2) / bh:.6f} 0.940000 {max(4, by2 - by1) / bh:.6f}")

    for rod in detection_result.get("rod_details", []):
        for box in rod.get("boxes", []):
            cls_id = 0 if str(box.get("label", "")).startswith("U") else 1
            cx = ((box["x1"] + box["x2"]) / 2.0) / bw
            cy = ((box["y1"] + box["y2"]) / 2.0) / bh
            w = max(1.0, box["x2"] - box["x1"]) / bw
            h = max(1.0, box["y2"] - box["y1"]) / bh
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    with open(lbl_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    return {"image_path": img_path, "label_path": lbl_path, "annotations": len(lines)}


def detect_abacus_and_beads(img, calibration=None, num_rods=3, weights_path=DEFAULT_WEIGHTS_PATH):
    """Run custom YOLO if trained, otherwise run verified OpenCV baseline (never fake results)."""
    status_info = get_model_status(weights_path)
    yolo_detections = []

    if status_info["model_loaded"]:
        model = load_yolo_model(weights_path)
        if model is not None:
            preds = model.predict(img, verbose=False)
            for p in preds:
                for b in getattr(p, "boxes", []):
                    cls_idx = int(b.cls[0])
                    conf = float(b.conf[0])
                    xyxy = [round(float(v), 1) for v in b.xyxy[0].tolist()]
                    yolo_detections.append({
                        "class_id": cls_idx,
                        "class_name": YOLO_CLASSES[cls_idx] if cls_idx < len(YOLO_CLASSES) else str(cls_idx),
                        "confidence": round(conf, 3),
                        "bbox": xyxy,
                    })

    result = reader.read_detailed(img, calibration, num_rods=num_rods)
    result["detection_mode"] = status_info["detection_mode"]
    result["yolo_status"] = status_info["model_status"]
    result["yolo_classes"] = YOLO_CLASSES
    if yolo_detections:
        result["yolo_detections"] = yolo_detections
    return result

