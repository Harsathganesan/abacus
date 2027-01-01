"""Edge-to-edge mask contact decisions per rod (1 upper, 4 lower, ACTIVE/INACTIVE/UNCERTAIN)."""
# pyrefly: ignore[missing-import]
import numpy as np


def _mask_y_bounds(inst):
    """Return actual foreground (y_top, y_bot) from the bead instance mask (fallback to bbox)."""
    mask = inst.get("mask")
    if mask is not None:
        ys = np.where(mask > 0)[0]
        if len(ys) > 0:
            return float(ys.min()), float(ys.max()) + 1.0
    _, y1, _, y2 = inst["bbox"]
    return float(y1), float(y2)


def measure_edge_gap(inst_a, inst_b=None, bar_edge_y=None, bar_above=True):
    """Measure edge-to-edge vertical gap in pixels from bead masks (never centre points)."""
    y1_a, y2_a = _mask_y_bounds(inst_a)
    if inst_b is not None:
        y1_b, y2_b = _mask_y_bounds(inst_b)
        return max(0.0, y1_b - y2_a)
    if bar_edge_y is not None:
        return max(0.0, float(bar_edge_y) - y2_a) if bar_above else max(0.0, y1_a - float(bar_edge_y))
    raise ValueError("Either inst_b or bar_edge_y must be provided")


def decide_rod_states(upper_beads, lower_beads, bar_top, bar_bot, median_bead_h,
                      touch_ratio=0.25, apart_ratio=0.38):
    """Classify 1 upper + 4 lower beads on a rod as ACTIVE, INACTIVE, or UNCERTAIN."""
    if median_bead_h <= 0:
        raise ValueError("median_bead_h must be positive")
    touch_px = float(touch_ratio) * float(median_bead_h)
    apart_px = float(apart_ratio) * float(median_bead_h)

    upper_sorted = sorted(upper_beads, key=lambda b: _mask_y_bounds(b)[0])
    lower_sorted = sorted(lower_beads, key=lambda b: _mask_y_bounds(b)[0])

    structure_valid = (len(upper_sorted) == 1 and len(lower_sorted) == 4)
    has_uncertain = False

    upper_states = []
    upper_gaps = []
    for inst in upper_sorted:
        gap = measure_edge_gap(inst, bar_edge_y=bar_top, bar_above=True)
        frac = gap / float(median_bead_h)
        upper_gaps.append(round(frac, 3))
        if gap <= touch_px:
            st = "ACTIVE"
        elif gap >= apart_px:
            st = "INACTIVE"
        else:
            st = "UNCERTAIN"
            has_uncertain = True
        upper_states.append({"bbox": inst["bbox"], "state": st, "gap_frac": round(frac, 3)})

    lower_states = []
    lower_gaps = []
    chain_active = True
    prev_inst = None
    for idx, inst in enumerate(lower_sorted):
        if idx == 0:
            gap = measure_edge_gap(inst, bar_edge_y=bar_bot, bar_above=False)
        else:
            gap = measure_edge_gap(prev_inst, inst_b=inst)
        frac = gap / float(median_bead_h)
        lower_gaps.append(round(frac, 3))

        if chain_active:
            if gap <= touch_px:
                st = "ACTIVE"
            elif gap >= apart_px:
                st = "INACTIVE"
                chain_active = False
            else:
                st = "UNCERTAIN"
                has_uncertain = True
                chain_active = False
        else:
            st = "INACTIVE"

        prev_inst = inst
        lower_states.append({"bbox": inst["bbox"], "state": st, "gap_frac": round(frac, 3)})

    active_upper = sum(1 for s in upper_states if s["state"] == "ACTIVE")
    active_lower = sum(1 for s in lower_states if s["state"] == "ACTIVE")

    if not structure_valid or has_uncertain:
        status = "RESCAN_REQUIRED"
    else:
        status = "OK"

    return {
        "status": status,
        "structure_valid": structure_valid,
        "has_uncertain": has_uncertain,
        "upper_count": len(upper_sorted),
        "lower_count": len(lower_sorted),
        "active_upper": active_upper,
        "active_lower": active_lower,
        "upper_gaps_frac": upper_gaps,
        "lower_gaps_frac": lower_gaps,
        "upper_beads": upper_states,
        "lower_beads": lower_states,
    }

