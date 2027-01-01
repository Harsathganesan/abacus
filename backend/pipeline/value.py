"""Compute rod digits and full abacus value; return RESCAN REQUIRED on invalid/uncertain rods."""


def compute_abacus_value(rod_decisions, units_rod_idx=None):
    """Compute rod digits and integer value from units_rod_idx leftward.

    If any target rod is not OK (wrong bead count or any UNCERTAIN bead),
    returns status='RESCAN REQUIRED' and number=None.
    """
    if not rod_decisions:
        return {"status": "RESCAN REQUIRED", "number": None, "digits": [], "reason": "No rods detected."}

    ordered_keys = sorted(rod_decisions.keys())
    if units_rod_idx is None:
        units_rod_idx = ordered_keys[-1]
    if units_rod_idx not in rod_decisions:
        return {"status": "RESCAN REQUIRED", "number": None, "digits": [], "reason": "Units rod out of range."}

    target_keys = [k for k in ordered_keys if k <= units_rod_idx]
    digits = []
    for k in target_keys:
        rod = rod_decisions[k]
        if rod["status"] != "OK" or rod["has_uncertain"] or not rod["structure_valid"]:
            return {
                "status": "RESCAN REQUIRED",
                "number": None,
                "digits": [],
                "reason": f"Rod {k + 1} unclear (U={rod['upper_count']}, L={rod['lower_count']}, uncertain={rod['has_uncertain']}).",
            }
        digit = 5 * int(rod["active_upper"]) + int(rod["active_lower"])
        digits.append(digit)

    number = int("".join(str(d) for d in digits)) if digits else 0
    return {
        "status": "OK",
        "number": number,
        "digits": digits,
        "units_rod_idx": units_rod_idx,
    }

