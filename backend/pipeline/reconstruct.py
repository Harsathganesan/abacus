"""Exact-geometry physical Soroban to virtual abacus reconstruction."""
import base64
# pyrefly: ignore[missing-import]
import cv2

import abacus_engine
from .board import find_board_corners
from .rectify import warp_board
from .beads import detect_bead_masks
from .layout import analyze_layout
from .contact import decide_rod_states
from .value import compute_abacus_value


def reconstruct_virtual_abacus(img, expected_answer=None, touch_ratio=0.25, apart_ratio=0.38,
                               units_rod_idx=None, bw=910, bh=280):
    """Detect physical abacus beads and reconstruct exact normalized virtual coordinates."""
    corners, corner_src = find_board_corners(img)
    board = warp_board(img, corners, width=bw, height=bh)
    instances, det_mode = detect_bead_masks(board)
    layout = analyze_layout(board, instances)

    bar = layout["bar"]
    median_h = layout["median_bead_h"]
    rods_out = []
    rod_decisions = {}

    for idx, rod in sorted(layout["rods"].items()):
        dec = decide_rod_states(
            rod["upper"], rod["lower"],
            rod["bar_top"], rod["bar_bot"],
            median_h, touch_ratio=touch_ratio, apart_ratio=apart_ratio,
        )
        rod_decisions[idx] = dec

        upper_norm = [
            {
                "y1": round(b["bbox"][1] / bh, 4),
                "y2": round(b["bbox"][3] / bh, 4),
                "cy": round(0.5 * (b["bbox"][1] + b["bbox"][3]) / bh, 4),
                "state": b["state"],
                "gap_frac": b["gap_frac"],
            }
            for b in dec["upper_beads"]
        ]
        lower_norm = [
            {
                "y1": round(b["bbox"][1] / bh, 4),
                "y2": round(b["bbox"][3] / bh, 4),
                "cy": round(0.5 * (b["bbox"][1] + b["bbox"][3]) / bh, 4),
                "state": b["state"],
                "gap_frac": b["gap_frac"],
            }
            for b in dec["lower_beads"]
        ]
        rods_out.append({
            "rod_number": rod["rod_number"],
            "x_norm": round(rod["x"] / bw, 4),
            "bar_top_norm": round(rod["bar_top"] / bh, 4),
            "bar_bot_norm": round(rod["bar_bot"] / bh, 4),
            "upper": upper_norm,
            "lower": lower_norm,
            "upper_count": dec["upper_count"],
            "lower_count": dec["lower_count"],
            "active_upper": dec["active_upper"],
            "active_lower": dec["active_lower"],
            "digit": (5 * dec["active_upper"] + dec["active_lower"]) if dec["status"] == "OK" else None,
            "status": dec["status"],
        })

    n_rods = len(rods_out)
    if units_rod_idx is None:
        units_rod_idx = 8 if n_rods == 15 else (6 if n_rods >= 7 else max(0, n_rods - 1))

    # Only compute value across valid target rods (or return UNCLEAR/RESCAN REQUIRED)
    target_decisions = {i: rod_decisions[i] for i in sorted(rod_decisions.keys()) if i <= units_rod_idx}
    val_res = compute_abacus_value(target_decisions, units_rod_idx=units_rod_idx)

    # Also compute value across all complete rods if any target rod was incomplete
    valid_rods = sum(1 for r in rods_out if r["status"] == "OK")
    confidence = round(valid_rods / max(1, n_rods), 3)

    verification_status = "UNCLEAR"
    if val_res["status"] == "OK" and expected_answer is not None:
        ev = abacus_engine.evaluate_answer(expected_answer, val_res["number"], status="OK", confidence=confidence)
        verification_status = ev["status"]
    elif val_res["status"] == "OK":
        verification_status = "OK"

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    orig_b64 = ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")) if ok else None

    return {
        "status": "OK" if val_res["status"] == "OK" else "UNCLEAR",
        "verification_status": verification_status,
        "detection_mode": det_mode,
        "corner_source": corner_src,
        "rod_count": n_rods,
        "units_rod_number": units_rod_idx + 1,
        "bar_norm": [round(bar[0] / bh, 4), round(bar[1] / bh, 4)],
        "rods": rods_out,
        "calculated_number": val_res["number"],
        "digits": val_res["digits"],
        "expected_answer": expected_answer,
        "confidence": confidence,
        "reason": val_res.get("reason", ""),
        "original_image": orig_b64,
    }

