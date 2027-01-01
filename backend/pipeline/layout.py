"""Find reckoning bar and rods in the warped board and assign each bead mask to a rod/deck."""
# pyrefly: ignore[missing-import]
import numpy as np
import reader


def analyze_layout(board, bead_instances):
    """Detect reckoning bar and rod centers, then assign each bead instance to (rod_idx, upper/lower)."""
    full_mask = reader.segment_orange_beads_hsv_lab(board, relax_dark=True)
    bar = reader._find_bar_13rod(board, full_mask)
    (m_top, c_top), (m_bot, c_bot) = reader._fit_bar_lines(board, full_mask, bar)
    rod_xs, rod_spacing = reader._detect_rods_auto(board, full_mask, bar)

    rods = {
        i: {
            "rod_index": i,
            "rod_number": i + 1,
            "x": rod_xs[i],
            "bar_top": m_top * rod_xs[i] + c_top,
            "bar_bot": m_bot * rod_xs[i] + c_bot,
            "upper": [],
            "lower": [],
        }
        for i in range(len(rod_xs))
    }

    heights = []
    for inst in bead_instances:
        x1, y1, x2, y2 = inst["bbox"]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        nearest = min(range(len(rod_xs)), key=lambda i: abs(rod_xs[i] - cx))
        if abs(rod_xs[nearest] - cx) > rod_spacing * 0.48:
            continue
        heights.append(max(1, y2 - y1))
        bar_mid = 0.5 * (rods[nearest]["bar_top"] + rods[nearest]["bar_bot"])
        if cy < bar_mid:
            rods[nearest]["upper"].append(inst)
        else:
            rods[nearest]["lower"].append(inst)

    for i in rods:
        rods[i]["upper"].sort(key=lambda b: b["bbox"][1])
        rods[i]["lower"].sort(key=lambda b: b["bbox"][1])

    median_bead_h = float(np.median(heights)) if heights else max(22.0, board.shape[0] * 0.13)
    return {
        "bar": bar,
        "bar_lines": ((m_top, c_top), (m_bot, c_bot)),
        "rod_xs": rod_xs,
        "rod_spacing": rod_spacing,
        "median_bead_h": median_bead_h,
        "rods": rods,
    }

