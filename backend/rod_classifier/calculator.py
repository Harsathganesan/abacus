"""Phase 7: Independent Soroban calculation engine for rod-classifier predictions."""
from typing import Any, Dict, List, Optional

import abacus_engine


def calculate_abacus_from_rod_predictions(
    rod_predictions: List[Dict[str, Any]],
    units_rod_index: Optional[int] = None,
    counted_rod_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Calculate final abacus number from ordered rod predictions (never substitute uncertain/failed rods)."""
    if not rod_predictions:
        return {
            "status": "FAILED",
            "calculated_number": None,
            "counted_rods": [],
            "reason": "No rod predictions supplied.",
        }

    n = len(rod_predictions)
    if units_rod_index is None:
        units_rod_index = 8 if n == 15 else (6 if n >= 7 else n - 1)
    if not (0 <= units_rod_index < n):
        raise ValueError(f"units_rod_index {units_rod_index} out of range for {n} rods")

    if counted_rod_count is not None:
        if counted_rod_count < 1:
            raise ValueError("counted_rod_count must be >= 1")
        start_idx = max(0, units_rod_index - counted_rod_count + 1)
    else:
        start_idx = 0

    counted = rod_predictions[start_idx:units_rod_index + 1]
    places = abacus_engine.place_names_for_digits(len(counted))

    counted_out: List[Dict[str, Any]] = []
    uncertain_reasons: List[str] = []
    digits_for_num: List[int] = []

    for rp, place in zip(counted, places):
        rec_status = str(rp.get("recognition_status", "FAILED")).upper()
        digit = rp.get("digit")
        if rec_status != "RECOGNIZED" or digit is None or not (0 <= int(digit) <= 9):
            uncertain_reasons.append(f"Rod {rp.get('rod_number')} ({place}): {rec_status}")
            counted_out.append({
                **rp,
                "place": place,
                "upper_active": None,
                "lower_active": None,
            })
        else:
            d = int(digit)
            digits_for_num.append(d)
            counted_out.append({
                **rp,
                "place": place,
                "digit": d,
                "upper_active": 1 if d >= 5 else 0,
                "lower_active": d - 5 if d >= 5 else d,
            })

    if uncertain_reasons:
        return {
            "status": "UNCERTAIN",
            "calculated_number": None,
            "units_rod_index": units_rod_index,
            "counted_rods": counted_out,
            "reason": "; ".join(uncertain_reasons),
        }

    total_value = 0
    for d in digits_for_num:
        total_value = total_value * 10 + d

    return {
        "status": "RECOGNIZED",
        "calculated_number": total_value,
        "units_rod_index": units_rod_index,
        "counted_rods": counted_out,
        "reason": None,
    }

