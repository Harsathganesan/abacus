"""Phase 2: Board detection, perspective correction, center-bar & dynamic rod localization."""
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import reader


def _geometry_signature(w: int, h: int, rod_count: int) -> str:
    raw = f"{w}x{h}:rods={rod_count}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def verify_calibration_geometry(saved_cal: Optional[Dict[str, Any]], board_w: int, board_h: int, detected_rods: int) -> bool:
    """Verify saved calibration matches the current board and camera geometry before reuse."""
    if not saved_cal or not saved_cal.get("rod_x_list"):
        return False
    saved_sig = saved_cal.get("geometry_signature")
    if not saved_sig:
        return False
    return saved_sig == _geometry_signature(board_w, board_h, detected_rods)


def detect_and_calibrate_board(
    img: np.ndarray,
    manual_calibration: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Detect board corners, warp perspective, locate center bar and all vertical rods dynamically."""
    if img is None or img.size == 0:
        return {"status": "FAILED", "reason": "Empty image."}

    oriented = reader._auto_orient_soroban(img)
    quality = reader.assess_image_quality(oriented)
    if min(quality["width"], quality["height"]) < 140:
        return {"status": "FAILED", "reason": "Image resolution is too low.", "quality": quality}
    if quality["brightness"] < 28.0:
        return {"status": "FAILED", "reason": "Insufficient lighting.", "quality": quality}

    proc = reader.enhance_abacus_image(oriented, quality) if quality["needs_enhancement"] else oriented

    frame_detected = True
    try:
        if manual_calibration and manual_calibration.get("frame_bounds"):
            corners = reader.order_corners(np.float32(manual_calibration["frame_bounds"]))
        else:
            corners = reader.find_frame(proc)
        w_est = float(np.linalg.norm(corners[1] - corners[0]))
        h_est = float(np.linalg.norm(corners[3] - corners[0]))
        aspect = w_est / max(1.0, h_est)
        board_w, board_h = (910, 280) if aspect >= 1.8 else (480, 400)
        board = reader.rectify(proc, corners, board_w, board_h)
    except reader.Unreadable as exc:
        frame_detected = False
        ih, iw = proc.shape[:2]
        corners = np.float32([[0, 0], [iw - 1, 0], [iw - 1, ih - 1], [0, ih - 1]])
        board_w, board_h = (910, 280) if (iw / max(1.0, float(ih))) >= 1.8 else (480, 400)
        board = cv2.resize(proc, (board_w, board_h))
        if not (manual_calibration and manual_calibration.get("allow_unframed")):
            return {
                "status": "FAILED",
                "reason": str(exc),
                "quality": quality,
                "frame_detected": False,
            }

    mask = reader.segment_orange_beads_hsv_lab(board, relax_dark=True)
    try:
        if manual_calibration and manual_calibration.get("bar_row"):
            bar_y1, bar_y2 = [int(v) for v in manual_calibration["bar_row"][:2]]
        else:
            bar_y1, bar_y2 = reader._find_bar_13rod(board, mask)
    except Exception:
        bar_y1, bar_y2 = int(board_h * 0.24), int(board_h * 0.31)

    if manual_calibration and manual_calibration.get("rod_x_list"):
        rod_xs = [int(x) for x in manual_calibration["rod_x_list"]]
    else:
        rod_xs = _detect_dynamic_rods(board, mask, (bar_y1, bar_y2))

    if not rod_xs:
        return {
            "status": "FAILED",
            "reason": "Could not locate vertical abacus rods.",
            "quality": quality,
            "frame_detected": frame_detected,
        }

    # Middle white-dot rod on 15-rod (9th = idx 8) or 13-rod (7th = idx 6), else rightmost
    if manual_calibration and manual_calibration.get("units_rod_index") is not None:
        units_idx = int(manual_calibration["units_rod_index"])
    elif len(rod_xs) == 15:
        units_idx = 8
    elif len(rod_xs) >= 7:
        units_idx = 6
    else:
        units_idx = len(rod_xs) - 1

    geom_sig = _geometry_signature(board_w, board_h, len(rod_xs))
    return {
        "status": "OK",
        "frame_detected": frame_detected,
        "oriented_image": oriented,
        "board": board,
        "board_size": [board_w, board_h],
        "corners": corners.tolist(),
        "bar_row": [bar_y1, bar_y2],
        "rod_x_list": rod_xs,
        "rod_count": len(rod_xs),
        "units_rod_index": units_idx,
        "quality": quality,
        "geometry_signature": geom_sig,
        "calibration_version": f"cal-{geom_sig}",
    }


def _detect_dynamic_rods(board: np.ndarray, mask: np.ndarray, bar_row: Tuple[int, int]) -> List[int]:
    """Locate vertical rod X coordinates dynamically from bead density and dark rod columns."""
    bh, bw = board.shape[:2]
    margin = max(14, int(bw * 0.03))
    col_energy = mask[:, margin:-margin].mean(axis=0)
    if col_energy.max() <= 0:
        return []

    # Smooth 1D profile to find rod column peaks
    k = max(5, int(bw * 0.015) | 1)
    smoothed = np.convolve(col_energy, np.ones(k) / k, mode="same")
    thresh = max(12.0, float(smoothed.max()) * 0.28)
    min_dist = max(24, int(bw / 22))

    peaks: List[int] = []
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] >= thresh and smoothed[i] >= smoothed[i - 1] and smoothed[i] >= smoothed[i + 1]:
            x_abs = i + margin
            if not peaks or (x_abs - peaks[-1]) >= min_dist:
                peaks.append(x_abs)
            elif smoothed[i] > smoothed[peaks[-1] - margin]:
                peaks[-1] = x_abs

    # If standard 15-rod spacing detected (>= 12 peaks), fit uniform 15-rod grid for stability
    if 12 <= len(peaks) <= 15 and (peaks[-1] - peaks[0]) > bw * 0.65:
        xs = np.linspace(peaks[0], peaks[-1], 15)
        return [int(round(v)) for v in xs]
    if 8 <= len(peaks) <= 11:
        xs = np.linspace(peaks[0], peaks[-1], len(peaks))
        return [int(round(v)) for v in xs]
    return peaks

