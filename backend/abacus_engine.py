"""Soroban bead conversion and rod-by-rod verification engine."""
import copy
import config


def digit_to_beads(digit):
    """Convert a single digit (0-9) into soroban upper and lower bead counts."""
    if not isinstance(digit, int) or isinstance(digit, bool) or not 0 <= digit <= 9:
        raise ValueError(f"Digit must be an integer from 0 to 9, got {digit!r}")
    upper = 1 if digit >= 5 else 0
    lower = digit - 5 if digit >= 5 else digit
    return {"upper": upper, "lower": lower, "digit": digit}


def beads_to_digit(upper, lower):
    """Convert active upper (0-1) and lower (0-4) bead counts to a digit (0-9)."""
    if upper not in (0, 1) or not 0 <= lower <= 4:
        raise ValueError(f"Invalid bead counts: upper={upper}, lower={lower}")
    return 5 * upper + lower


PLACE_NAMES_HIGH = [
    "ones", "tens", "hundreds", "thousands", "ten_thousands",
    "hundred_thousands", "millions", "ten_millions", "hundred_millions", "billions"
]


def place_names_for_digits(count):
    """Return ordered place names (most-significant first) for `count` digits."""
    if count <= 3:
        return list(config.PLACES)
    names = []
    for i in range(count - 1, -1, -1):
        names.append(PLACE_NAMES_HIGH[i] if i < len(PLACE_NAMES_HIGH) else f"10^{i}")
    return names


def number_to_beads(value):
    """Convert any non-negative integer into soroban bead configurations."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("Answer must be a non-negative integer")
    s = f"{value:03d}" if value <= 999 else str(value)
    places = place_names_for_digits(len(s))
    return {
        place: digit_to_beads(int(ch))
        for place, ch in zip(places, s)
    }


def _describe_rod_error(place, exp, det):
    """Produce a specific, child-friendly error description for one rod."""
    label = place.title()
    parts = []
    if det["upper"] != exp["upper"]:
        if det["upper"] > exp["upper"]:
            parts.append("Extra active upper bead detected")
        else:
            parts.append("Missing active upper bead")
    if det["lower"] != exp["lower"]:
        diff = det["lower"] - exp["lower"]
        if diff > 0:
            noun = "bead" if diff == 1 else "beads"
            parts.append(f"Extra active lower {noun} detected" if diff == 1
                         else f"{diff} extra active lower {noun} detected")
        else:
            missing = -diff
            noun = "bead" if missing == 1 else "beads"
            parts.append(f"Missing active lower {noun}" if missing == 1
                         else f"Missing {missing} active lower {noun}")
    detail = " and ".join(parts)
    return f"{label} place \u2013 {detail}."


def verify_configuration(expected, detected):
    """Compare expected and detected bead configurations rod by rod.

    Never compares only total numerical value; checks upper and lower bead counts
    independently for every rod.
    """
    places = list(expected.keys())
    rods = []
    errors = []
    correct_count = 0

    for place in places:
        exp = expected[place]
        det = detected.get(place, {"upper": 0, "lower": 0})
        upper_ok = int(exp["upper"]) == int(det["upper"])
        lower_ok = int(exp["lower"]) == int(det["lower"])
        is_correct = upper_ok and lower_ok
        if is_correct:
            correct_count += 1
            msg = f"{place.replace('_', ' ').title()}: Correct"
        else:
            msg = _describe_rod_error(place.replace("_", " "), exp, det)
            errors.append(msg)
        rods.append({
            "place": place,
            "correct": is_correct,
            "upper_ok": upper_ok,
            "lower_ok": lower_ok,
            "expected": {"upper": int(exp["upper"]), "lower": int(exp["lower"]),
                         "digit": beads_to_digit(int(exp["upper"]), int(exp["lower"]))},
            "detected": {"upper": int(det["upper"]), "lower": int(det["lower"]),
                         "digit": beads_to_digit(int(det["upper"]), int(det["lower"]))},
            "message": msg,
        })

    all_correct = correct_count == len(places)
    return {
        "overall_status": "CORRECT" if all_correct else "WRONG",
        "all_correct": all_correct,
        "score": round(100 * correct_count / max(1, len(places))),
        "correct_rods": correct_count,
        "total_rods": len(places),
        "rods": rods,
        "errors": errors,
        "headline": "CORRECT!" if all_correct else "TRY AGAIN!",
        "summary": ("Your abacus arrangement is correct."
                    if all_correct else " ".join(errors)),
    }


def normalize_calibration(raw=None):
    """Merge user-supplied calibration settings with defaults and validate bounds."""
    cal = copy.deepcopy(config.DEFAULT_CALIBRATION)
    if not raw:
        return cal
    for key in ("width", "height", "bead_h", "bead_w"):
        if key in raw and raw[key] is not None:
            cal[key] = max(16, int(raw[key]))
    for key in ("min_sharpness", "confidence_threshold"):
        if key in raw and raw[key] is not None:
            cal[key] = float(raw[key])
    cal["confidence_threshold"] = min(0.99, max(0.1, cal["confidence_threshold"]))
    for key in ("saturation_min", "value_min"):
        if key in raw and raw[key] is not None:
            cal[key] = min(255, max(0, int(raw[key])))
    if "rod_x" in raw and isinstance(raw["rod_x"], (list, tuple)) and len(raw["rod_x"]) == 3:
        cal["rod_x"] = [int(x) for x in raw["rod_x"]]
    if "bar_range" in raw and isinstance(raw["bar_range"], (list, tuple)) and len(raw["bar_range"]) == 2:
        cal["bar_range"] = [int(v) for v in raw["bar_range"]]
    if "upper_region" in raw and isinstance(raw["upper_region"], (list, tuple)) and len(raw["upper_region"]) == 2:
        cal["upper_region"] = [int(v) for v in raw["upper_region"]]
    if "lower_region" in raw and isinstance(raw["lower_region"], (list, tuple)) and len(raw["lower_region"]) == 2:
        cal["lower_region"] = [int(v) for v in raw["lower_region"]]
    if "hsv_lower" in raw and isinstance(raw["hsv_lower"], (list, tuple)) and len(raw["hsv_lower"]) == 3:
        cal["hsv_lower"] = [min(255, max(0, int(v))) for v in raw["hsv_lower"]]
    else:
        cal["hsv_lower"] = [0, cal["saturation_min"], cal["value_min"]]
    if "hsv_upper" in raw and isinstance(raw["hsv_upper"], (list, tuple)) and len(raw["hsv_upper"]) == 3:
        cal["hsv_upper"] = [min(255, max(0, int(v))) for v in raw["hsv_upper"]]
    if "perspective_correction" in raw:
        cal["perspective_correction"] = bool(raw["perspective_correction"])
    if "use_adaptive_color" in raw:
        cal["use_adaptive_color"] = bool(raw["use_adaptive_color"])
    if "frame_bounds" in raw:
        fb = raw["frame_bounds"]
        if fb and isinstance(fb, list) and len(fb) == 4:
            cal["frame_bounds"] = [[float(p[0]), float(p[1])] for p in fb]
        else:
            cal["frame_bounds"] = None
    return cal


def calculate_from_rods(rods_input):
    """Calculate the displayed Soroban number and rod-wise breakdown from detected rod beads."""
    if isinstance(rods_input, dict):
        items = [{"place": k, **v} for k, v in rods_input.items()]
    elif isinstance(rods_input, (list, tuple)):
        items = list(rods_input)
    else:
        raise ValueError("rods_input must be a list or dict of rod bead counts")

    if not items:
        raise ValueError("At least one rod is required")

    total = 0
    rod_results = []
    places_map = {}

    for item in items:
        place = str(item.get("place", "")).strip().lower()
        if place not in PLACE_NAMES_HIGH:
            raise ValueError(f"Unsupported place name: {place!r}")
        upper = int(item.get("upper", 0))
        lower = int(item.get("lower", 0))
        digit = beads_to_digit(upper, lower)
        power = PLACE_NAMES_HIGH.index(place)
        place_val = digit * (10 ** power)
        total += place_val
        entry = {
            "place": place,
            "upper": upper,
            "lower": lower,
            "digit": digit,
            "place_value": place_val,
        }
        rod_results.append(entry)
        places_map[place] = {"upper": upper, "lower": lower, "digit": digit}

    rod_results.sort(key=lambda r: PLACE_NAMES_HIGH.index(r["place"]), reverse=True)
    return {
        "number": total,
        "rods": rod_results,
        "places": places_map,
    }


def evaluate_answer(expected_answer, detected_answer=None, status="OK", confidence=1.0,
                    expected_beads=None, detected_beads=None):
    """Evaluate detected abacus answer against expected answer without marking UNCLEAR as INCORRECT."""
    if status != "OK" or detected_answer is None:
        return {
            "status": "UNCLEAR",
            "expected_answer": expected_answer,
            "detected_answer": None,
            "confidence": round(float(confidence), 3),
            "all_correct": False,
        }

    exp_cfg = expected_beads if expected_beads is not None else number_to_beads(int(expected_answer))
    det_cfg = detected_beads if detected_beads is not None else number_to_beads(int(detected_answer))
    verification = verify_configuration(exp_cfg, det_cfg)
    is_correct = verification["all_correct"] and (int(detected_answer) == int(expected_answer))
    return {
        "status": "CORRECT" if is_correct else "INCORRECT",
        "expected_answer": int(expected_answer),
        "detected_answer": int(detected_answer),
        "confidence": round(float(confidence), 3),
        "all_correct": is_correct,
        "verification": verification,
    }

