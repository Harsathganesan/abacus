"""Phase 3: Extract and normalize individual Soroban rod crops for CNN classification."""
import base64
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

import reader

NORM_WIDTH = 128
NORM_HEIGHT = 256


def _encode_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")) if ok else ""


def extract_rod_crops(
    board: np.ndarray,
    rod_x_list: List[int],
    bar_row: Tuple[int, int],
    target_size: Tuple[int, int] = (NORM_WIDTH, NORM_HEIGHT),
) -> List[Dict[str, Any]]:
    """Crop each rod cleanly around its X center and normalize to target_size (W, H)."""
    bh, bw = board.shape[:2]
    if not rod_x_list:
        return []

    if len(rod_x_list) >= 2:
        diffs = [rod_x_list[i + 1] - rod_x_list[i] for i in range(len(rod_x_list) - 1)]
        spacing = float(np.median(diffs))
    else:
        spacing = float(bw) * 0.25

    half_w = max(18, int(round(spacing * 0.48)))
    crops: List[Dict[str, Any]] = []
    tw, th = target_size

    for idx, rx in enumerate(rod_x_list):
        x1 = max(0, int(rx) - half_w)
        x2 = min(bw, int(rx) + half_w)
        y1 = 0
        y2 = bh
        raw_crop = board[y1:y2, x1:x2]
        if raw_crop.size == 0:
            continue

        norm_crop = cv2.resize(raw_crop, (tw, th), interpolation=cv2.INTER_AREA)
        q = reader.assess_image_quality(raw_crop)
        crops.append({
            "rod_index": idx,
            "rod_number": idx + 1,
            "x_center": int(rx),
            "bbox": [x1, y1, x2, y2],
            "crop_bgr": norm_crop,
            "crop_preview": _encode_b64(norm_crop),
            "quality": q,
            "bar_y_norm": [round(bar_row[0] / bh, 4), round(bar_row[1] / bh, 4)],
        })

    return crops

