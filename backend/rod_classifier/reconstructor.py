"""Phase 8: Virtual Soroban reconstruction and annotated debug visualization."""
import base64
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _encode_jpg_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")) if ok else ""


def build_virtual_reconstruction(
    rod_predictions: List[Dict[str, Any]],
    bar_row: Tuple[int, int],
    board_size: Tuple[int, int],
    units_rod_index: int,
) -> Dict[str, Any]:
    """Build deterministic virtual Soroban rod/bead layout from recognized rod predictions."""
    bw, bh = board_size
    bar_norm = [round(bar_row[0] / max(1, bh), 4), round(bar_row[1] / max(1, bh), 4)]
    n = max(1, len(rod_predictions))

    rods_svg = []
    for i, rp in enumerate(rod_predictions):
        rec_status = rp.get("recognition_status", "FAILED")
        digit = rp.get("digit")
        is_uncertain = rec_status != "RECOGNIZED" or digit is None
        u_act = 1 if (not is_uncertain and int(digit) >= 5) else 0
        l_act = (int(digit) - 5 if int(digit) >= 5 else int(digit)) if not is_uncertain else 0

        u_state = "UNCERTAIN" if is_uncertain else ("ACTIVE" if u_act else "INACTIVE")
        upper = [{
            "y1": 0.13 if u_act else 0.04,
            "y2": 0.23 if u_act else 0.14,
            "state": u_state,
        }]
        lower = []
        for b in range(4):
            act = (b < l_act) and not is_uncertain
            l_state = "UNCERTAIN" if is_uncertain else ("ACTIVE" if act else "INACTIVE")
            y1 = (0.32 + b * 0.115) if act else (0.52 + b * 0.115)
            lower.append({"y1": y1, "y2": y1 + 0.11, "state": l_state})

        rods_svg.append({
            "rod_number": rp.get("rod_number", i + 1),
            "x_norm": round((i + 0.5) / n, 4),
            "digit": int(digit) if not is_uncertain else None,
            "recognition_status": rec_status,
            "confidence": rp.get("confidence", 0.0),
            "is_units": i == units_rod_index,
            "upper": upper,
            "lower": lower,
        })

    return {
        "rod_count": len(rod_predictions),
        "units_rod_number": units_rod_index + 1,
        "bar_norm": bar_norm,
        "rods": rods_svg,
    }


def render_calibration_and_rod_debug(
    oriented_img: np.ndarray,
    corners: List[List[float]],
    board: np.ndarray,
    bar_row: Tuple[int, int],
    rod_predictions: List[Dict[str, Any]],
    units_rod_index: int,
) -> Dict[str, str]:
    """Render annotated original-board boundary and perspective-corrected rod classification debug images."""
    orig_vis = oriented_img.copy()
    if corners and len(corners) == 4:
        pts = np.array(corners, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(orig_vis, [pts], True, (0, 220, 255), 3)

    board_vis = board.copy()
    bh, bw = board_vis.shape[:2]
    cv2.line(board_vis, (0, bar_row[0]), (bw, bar_row[0]), (255, 220, 0), 2)
    cv2.line(board_vis, (0, bar_row[1]), (bw, bar_row[1]), (255, 220, 0), 2)

    for i, rp in enumerate(rod_predictions):
        bbox = rp.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        st = rp.get("recognition_status", "FAILED")
        color = (0, 200, 0) if st == "RECOGNIZED" else ((0, 210, 255) if st == "UNCERTAIN" else (0, 0, 220))
        cv2.rectangle(board_vis, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), color, 2)
        label = f"R{rp.get('rod_number', i+1)}:{rp['digit'] if rp.get('digit') is not None else '?'}"
        if i == units_rod_index:
            label += "*"
        cv2.putText(board_vis, label, (x1 + 4, max(18, bh - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

    return {
        "original_with_boundary": _encode_jpg_b64(orig_vis),
        "perspective_corrected_debug": _encode_jpg_b64(board_vis),
    }

