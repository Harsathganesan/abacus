"""Instance mask extraction per bead (YOLO11n-seg 5-class or single-class 'bead' when trained, else OpenCV)."""
import os
# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np
import reader

SEG_WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models", "abacus_seg.pt")
BEAD_CLASS_NAMES = {"bead", "upper_bead", "lower_bead"}
_SEG_MODEL_CACHE = {}


def get_bead_model_status():
    """Report whether custom YOLO segmentation weights exist."""
    exists = os.path.isfile(SEG_WEIGHTS_PATH)
    try:
        # pyrefly: ignore[missing-import]
        import ultralytics  # noqa: F401
        ultralytics_ok = True
    except ImportError:
        ultralytics_ok = False
    return {
        "model_loaded": bool(exists and ultralytics_ok),
        "training_status": "TRAINED" if (exists and ultralytics_ok) else "NOT_TRAINED",
        "classes": ["upper_bead", "lower_bead", "rod", "center_bar", "frame"] if exists else [],
        "status": "custom_yolo11n_seg" if (exists and ultralytics_ok) else "pending_training_opencv_baseline",
    }


def _get_seg_model():
    if SEG_WEIGHTS_PATH not in _SEG_MODEL_CACHE:
        # pyrefly: ignore[missing-import]
        from ultralytics import YOLO
        _SEG_MODEL_CACHE[SEG_WEIGHTS_PATH] = YOLO(SEG_WEIGHTS_PATH)
    return _SEG_MODEL_CACHE[SEG_WEIGHTS_PATH]


def detect_bead_masks(board):
    """Return list of bead instances {'mask': uint8(0/255), 'bbox': (x1,y1,x2,y2), 'confidence': float, 'class_name': str}."""
    status = get_bead_model_status()
    if status["model_loaded"]:
        try:
            model = _get_seg_model()
            names = getattr(model, "names", None) or {}
            preds = model.predict(board, verbose=False)
            instances = []
            bh, bw = board.shape[:2]
            for p in preds:
                masks = getattr(p, "masks", None)
                boxes = getattr(p, "boxes", None)
                if masks is None or boxes is None:
                    continue
                for m_data, b in zip(masks.data, boxes):
                    cls_id = int(b.cls[0]) if hasattr(b, "cls") else 0
                    cls_name = str(names.get(cls_id, "bead")) if isinstance(names, dict) else "bead"
                    if names and cls_name not in BEAD_CLASS_NAMES:
                        continue
                    m = (m_data.cpu().numpy() > 0.5).astype(np.uint8) * 255
                    if m.shape != (bh, bw):
                        m = cv2.resize(m, (bw, bh), interpolation=cv2.INTER_NEAREST)
                    x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
                    instances.append({
                        "mask": m,
                        "bbox": (x1, y1, x2, y2),
                        "confidence": round(float(b.conf[0]), 3),
                        "class_name": cls_name,
                    })
            if instances:
                return instances, "yolo11n_seg"
        except Exception:
            pass

    # OpenCV instance mask baseline (HSV+LAB + rod-local Watershed)
    full_mask = reader.segment_orange_beads_hsv_lab(board, relax_dark=True)
    bar = reader._find_bar_13rod(board, full_mask)
    rod_xs, rod_spacing = reader._detect_rods_auto(board, full_mask, bar)
    upper_by_rod, upper_mask = reader._detect_upper_deck(board, bar, rod_xs, rod_spacing)
    u_heights = [b[3] - b[1] for boxes in upper_by_rod.values() for b in boxes]
    est_h = float(np.median(u_heights)) if u_heights else max(22.0, board.shape[0] * 0.13)
    lower_by_rod, lower_mask, _, _ = reader._detect_lower_deck(board, bar, rod_xs, rod_spacing, est_h)

    instances = []
    bh, bw = board.shape[:2]
    for deck_dict, is_upper in ((upper_by_rod, True), (lower_by_rod, False)):
        for rod_idx, boxes in deck_dict.items():
            for (x1, y1, x2, y2) in boxes:
                m = np.zeros((bh, bw), dtype=np.uint8)
                ry1, ry2 = max(0, y1), min(bh, y2)
                rx1, rx2 = max(0, x1), min(bw, x2)
                if is_upper:
                    m[ry1:ry2, rx1:rx2] = upper_mask[ry1:ry2, rx1:rx2]
                else:
                    ly1, ly2 = max(0, ry1 - bar[1]), max(0, ry2 - bar[1])
                    if ly2 > ly1:
                        m[ry1:ry2, rx1:rx2] = lower_mask[ly1:ly2, rx1:rx2]
                if int((m > 0).sum()) < 20:
                    m[ry1:ry2, rx1:rx2] = 255
                instances.append({
                    "mask": m,
                    "bbox": (rx1, ry1, rx2, ry2),
                    "confidence": 0.90,
                })
    return instances, "opencv_baseline"

