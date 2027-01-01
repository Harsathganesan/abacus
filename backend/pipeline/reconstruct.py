"""Exact-geometry physical Soroban to virtual abacus reconstruction with per-stage confidences."""
import base64
# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np

import abacus_engine
from .board import find_board_corners
from .rectify import warp_board
from .beads import detect_bead_masks
from .layout import analyze_layout
from .contact import decide_rod_states, measure_edge_gap
from .value import compute_abacus_value


def _compute_board_confidence(img, corners):
    ih, iw = img.shape[:2]
    area = float(cv2.contourArea(np.float32(corners)))
    area_ratio = area / float(max(1, iw * ih))
    return round(float(min(1.0, max(0.2, area_ratio / 0.45))), 3)


def _compute_rod_confidence(rod_xs):
    if len(rod_xs) < 2:
        return 0.0
    diffs = np.diff(rod_xs).astype(np.float32)
    med = float(np.median(diffs))
    if med <= 0:
        return 0.0
    cv_err = float(np.std(diffs) / med)
    return round(float(max(0.0, min(1.0, 1.0 - cv_err * 2.0))), 3)


def _compute_bar_confidence(board, bar):
    grey = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    sy = np.abs(cv2.Sobel(grey, cv2.CV_64F, 0, 1, ksize=3))
    top_edge = float(sy[max(0, bar[0] - 2):min(board.shape[0], bar[0] + 3), 20:-20].mean())
    bot_edge = float(sy[max(0, bar[1] - 2):min(board.shape[0], bar[1] + 3), 20:-20].mean())
    return round(float(min(1.0, (top_edge + bot_edge) / 140.0)), 3)


def _render_reconstruction_debug(board, layout, rods_out):
    """Draw boundary, rods, bar line, bead boxes (green/orange/yellow), centers, and distances."""
    vis = board.copy()
    bh, bw = vis.shape[:2]
    (m_top, c_top), (m_bot, c_bot) = layout["bar_lines"]
    cv2.rectangle(vis, (1, 1), (bw - 2, bh - 2), (255, 180, 0), 2)
    cv2.line(vis, (0, int(round(c_top))), (bw, int(round(m_top * bw + c_top))), (255, 220, 0), 1)
    cv2.line(vis, (0, int(round(c_bot))), (bw, int(round(m_bot * bw + c_bot))), (255, 220, 0), 1)

    for r in rods_out:
        rx = int(round(r["x_norm"] * bw))
        cv2.line(vis, (rx, 0), (rx, bh), (120, 120, 120), 1)
        for b_list in (r["upper"], r["lower"]):
            for b in b_list:
                y1 = int(round(b["y1"] * bh))
                y2 = int(round(b["y2"] * bh))
                x1 = max(0, rx - 22)
                x2 = min(bw - 1, rx + 22)
                cy = int(round(b["cy"] * bh))
                st = b["state"]
                color = (0, 210, 0) if st == "ACTIVE" else ((0, 220, 255) if st == "UNCERTAIN" else (0, 140, 255))
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.circle(vis, (rx, cy), 2, color, -1)
                cv2.putText(vis, f"{b['contact_distance']:.1f}", (x1 + 2, min(bh - 3, y1 + 11)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def reconstruct_virtual_abacus(img, expected_answer=None, touch_ratio=0.22, apart_ratio=0.33,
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
    contact_results = []
    total_detected_beads = 0
    unambiguous_beads = 0

    for idx, rod in sorted(layout["rods"].items()):
        dec = decide_rod_states(
            rod["upper"], rod["lower"],
            rod["bar_top"], rod["bar_bot"],
            median_h, touch_ratio=touch_ratio, apart_ratio=apart_ratio,
        )
        rod_decisions[idx] = dec
        total_detected_beads += dec["upper_count"] + dec["lower_count"]

        upper_norm = []
        for b_idx, (inst, b) in enumerate(zip(rod["upper"], dec["upper_beads"])):
            dist_px = round(measure_edge_gap(inst, bar_edge_y=rod["bar_top"], bar_above=True), 1)
            if b["state"] != "UNCERTAIN":
                unambiguous_beads += 1
            contact_results.append({
                "rod": rod["rod_number"],
                "bead_type": "upper",
                "status": b["state"],
                "contact_distance": dist_px,
                "gap_frac": b["gap_frac"],
            })
            upper_norm.append({
                "y1": round(b["bbox"][1] / bh, 4),
                "y2": round(b["bbox"][3] / bh, 4),
                "cy": round(0.5 * (b["bbox"][1] + b["bbox"][3]) / bh, 4),
                "state": b["state"],
                "gap_frac": b["gap_frac"],
                "contact_distance": dist_px,
            })

        lower_norm = []
        prev_inst = None
        for b_idx, (inst, b) in enumerate(zip(rod["lower"], dec["lower_beads"])):
            dist_px = round(
                measure_edge_gap(inst, bar_edge_y=rod["bar_bot"], bar_above=False)
                if b_idx == 0 else measure_edge_gap(prev_inst, inst_b=inst),
                1,
            )
            prev_inst = inst
            if b["state"] != "UNCERTAIN":
                unambiguous_beads += 1
            contact_results.append({
                "rod": rod["rod_number"],
                "bead_type": f"lower_{b_idx + 1}",
                "status": b["state"],
                "contact_distance": dist_px,
                "gap_frac": b["gap_frac"],
            })
            lower_norm.append({
                "y1": round(b["bbox"][1] / bh, 4),
                "y2": round(b["bbox"][3] / bh, 4),
                "cy": round(0.5 * (b["bbox"][1] + b["bbox"][3]) / bh, 4),
                "state": b["state"],
                "gap_frac": b["gap_frac"],
                "contact_distance": dist_px,
            })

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

    target_decisions = {i: rod_decisions[i] for i in sorted(rod_decisions.keys()) if i <= units_rod_idx}
    val_res = compute_abacus_value(target_decisions, units_rod_idx=units_rod_idx)

    # Independent per-stage confidence metrics
    board_conf = _compute_board_confidence(img, corners)
    rod_conf = _compute_rod_confidence(layout["rod_xs"])
    bead_det_conf = round(float(min(1.0, total_detected_beads / max(1, 5 * n_rods))), 3)
    center_bar_conf = _compute_bar_confidence(board, bar)
    contact_conf = round(float(unambiguous_beads / max(1, total_detected_beads)), 3)
    overall_conf = round(0.25 * board_conf + 0.25 * bead_det_conf + 0.25 * center_bar_conf + 0.25 * contact_conf, 3)

    verification_status = "UNCLEAR"
    if val_res["status"] == "OK" and expected_answer is not None:
        ev = abacus_engine.evaluate_answer(expected_answer, val_res["number"], status="OK", confidence=overall_conf)
        verification_status = ev["status"]
    elif val_res["status"] == "OK":
        verification_status = "OK"

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    orig_b64 = ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")) if ok else None

    dbg_vis = _render_reconstruction_debug(board, layout, rods_out)
    ok_d, buf_d = cv2.imencode(".jpg", dbg_vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    dbg_b64 = ("data:image/jpeg;base64," + base64.b64encode(buf_d.tobytes()).decode("ascii")) if ok_d else None

    return {
        "status": "OK" if val_res["status"] == "OK" else "UNCLEAR",
        "final_status": "SUCCESS" if val_res["status"] == "OK" else "UNCLEAR",
        "verification_status": verification_status,
        "detection_mode": det_mode,
        "corner_source": corner_src,
        "board_confidence": board_conf,
        "rod_confidence": rod_conf,
        "bead_detection_confidence": bead_det_conf,
        "center_bar_confidence": center_bar_conf,
        "contact_confidence": contact_conf,
        "confidence": overall_conf,
        "rod_count": n_rods,
        "units_rod_number": units_rod_idx + 1,
        "bar_norm": [round(bar[0] / bh, 4), round(bar[1] / bh, 4)],
        "rods": rods_out,
        "contact_results": contact_results,
        "calculated_number": val_res["number"],
        "digits": val_res["digits"],
        "expected_answer": expected_answer,
        "reason": val_res.get("reason", ""),
        "original_image": orig_b64,
        "debug_image": dbg_b64,
    }
