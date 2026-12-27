"""Read the number and individual bead positions shown on a three-rod abacus."""
from itertools import groupby

import cv2
import numpy as np

import abacus_engine
import config

UNCLEAR_MESSAGE = "Unable to detect clearly \u2013 Please adjust the abacus and try again"


class Unreadable(Exception):
    """Raised when another capture is needed. The message is shown to the learner."""


def order_corners(pts):
    """Top-left, top-right, bottom-right, bottom-left."""
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def find_frame(img):
    """Corners of the dark outer frame."""
    value = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    level, _ = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (value < min(level, 90)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise Unreadable("The abacus frame was not found. Capture again.")
    outline = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(outline, 0.02 * cv2.arcLength(outline, True), True)
    if len(approx) != 4 or cv2.contourArea(approx) < 0.2 * value.size:
        raise Unreadable("The whole abacus is not clearly visible. Capture again.")
    return order_corners(approx.reshape(4, 2).astype(np.float32))


def rectify(img, corners, width=None, height=None):
    w = width or config.WIDTH
    h = height or config.HEIGHT
    target = np.float32([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(corners, target), (w, h))


def find_bar(board, bar_range=None):
    """First and last row of the central bar."""
    value = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 2]
    top, bottom = bar_range or config.BAR_RANGE
    top = max(0, min(top, board.shape[0] - 2))
    bottom = max(top + 1, min(bottom, board.shape[0]))
    margin = max(10, min(30, board.shape[1] // 10))
    rows = np.nonzero((value[top:bottom, margin:-margin] < 85).mean(axis=1) > 0.75)[0] + top
    if not 6 <= len(rows) <= 36:
        raise Unreadable("The central bar is hidden. Move your hands away and capture again.")
    return int(rows[0]), int(rows[-1]) + 1


def bead_mask(board, cal=None):
    """Pixels with the colour of the beads."""
    hsv = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)
    if cal is None:
        mask = (hsv[:, :, 1] > config.SATURATION) & (hsv[:, :, 2] > config.VALUE)
    else:
        lower = np.array(cal["hsv_lower"], dtype=np.uint8)
        upper = np.array(cal["hsv_upper"], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper) > 0
        if cal.get("use_adaptive_color"):
            # Enhance local contrast for pale/wooden beads under uneven lighting
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            v_eq = clahe.apply(hsv[:, :, 2])
            sat_ok = hsv[:, :, 1] > max(25, cal["saturation_min"] // 2)
            val_ok = v_eq > max(40, cal["value_min"] - 15)
            mask = mask | (sat_ok & val_ok)
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)


def runs(column, bead_h=None):
    """(start, end) of every run of bead pixels in a 1-D boolean array."""
    bh = bead_h or config.BEAD_H
    out, position = [], 0
    for on, group in groupby(column.tolist()):
        size = len(list(group))
        if on and size > bh // 3:
            out.append((position, position + size))
        position += size
    return out


def section_beads(column, bar_at_end, bead_h=None):
    """Count (all beads, beads touching the bar) in one half of a rod."""
    bh = bead_h or config.BEAD_H
    total = engaged = 0
    length = len(column)
    for start, end in runs(column, bh):
        n = (end - start) / bh
        if abs(n - round(n)) > 0.3 or round(n) == 0:
            raise Unreadable("A bead is hidden or unclear. Capture again.")
        at_bar = (length - end if bar_at_end else start) <= 9
        at_frame = (start if bar_at_end else length - end) <= 22
        if not (at_bar or at_frame):
            raise Unreadable("A bead is between positions. Push it fully and capture again.")
        total += round(n)
        engaged += round(n) if at_bar else 0
    return total, engaged


def _section_beads_detailed(column, bar_at_end, y_offset, x_center, cal):
    """Detect bead centers, bounding boxes, active counts, and regularity score."""
    bh = cal["bead_h"]
    bw = cal["bead_w"]
    total = engaged = 0
    length = len(column)
    centers = []
    boxes = []
    fit_penalties = []
    bar_tol = max(9, int(bh * 0.30))
    frame_tol = max(22, int(bh * 0.65))

    for start, end in runs(column, bh):
        n = (end - start) / bh
        count = round(n)
        err = abs(n - count)
        if err > 0.32 or count == 0:
            raise Unreadable("A bead is hidden or unclear. Capture again.")
        fit_penalties.append(err)
        at_bar = (length - end if bar_at_end else start) <= bar_tol
        at_frame = (start if bar_at_end else length - end) <= frame_tol
        if not (at_bar or at_frame):
            raise Unreadable("A bead is between positions. Push it fully and capture again.")
        total += count
        if at_bar:
            engaged += count
        # Split run into individual bead centers/boxes (prevents double-counting)
        step = (end - start) / count
        for i in range(count):
            by1 = int(y_offset + start + i * step)
            by2 = int(y_offset + start + (i + 1) * step)
            cy = int((by1 + by2) / 2)
            centers.append({"x": int(x_center), "y": cy, "active": bool(at_bar)})
            boxes.append({
                "x1": int(x_center - bw // 2), "y1": by1,
                "x2": int(x_center + bw // 2), "y2": by2,
                "active": bool(at_bar),
            })

    avg_err = sum(fit_penalties) / len(fit_penalties) if fit_penalties else 0.0
    return total, engaged, centers, boxes, max(0.0, 1.0 - avg_err * 2.0)


def read_rod(mask, x, bar):
    strip = mask[:, max(0, x - 8):x + 9].mean(axis=1) > 0.5
    upper_total, upper = section_beads(strip[:bar[0]], bar_at_end=True)
    lower_total, lower = section_beads(strip[bar[1]:], bar_at_end=False)
    if upper_total != 1 or lower_total != 4:
        raise Unreadable("Not all beads can be seen. Move your hands away and capture again.")
    return 5 * upper + lower


def _read_rod_detailed(mask, x, bar, cal):
    half_strip = max(6, min(12, cal["bead_w"] // 8))
    x1 = max(0, x - half_strip)
    x2 = min(mask.shape[1], x + half_strip + 1)
    strip = mask[:, x1:x2].mean(axis=1) > 0.5

    u_start = max(0, min(cal["upper_region"][0], bar[0]))
    u_slice = strip[:bar[0]]
    u_total, u_active, u_centers, u_boxes, u_conf = _section_beads_detailed(
        u_slice, bar_at_end=True, y_offset=0, x_center=x, cal=cal
    )

    l_slice = strip[bar[1]:]
    l_total, l_active, l_centers, l_boxes, l_conf = _section_beads_detailed(
        l_slice, bar_at_end=False, y_offset=bar[1], x_center=x, cal=cal
    )

    if u_total != 1 or l_total != 4:
        raise Unreadable("Not all beads can be seen. Move your hands away and capture again.")

    rod_conf = 0.5 * (u_conf + l_conf)
    return {
        "upper": u_active,
        "lower": l_active,
        "digit": 5 * u_active + l_active,
        "confidence": round(rod_conf, 3),
        "centers": u_centers + l_centers,
        "boxes": u_boxes + l_boxes,
        "u_region_top": u_start,
    }


def read_board(board):
    """Digits (hundreds, tens, ones) from a rectified abacus image."""
    bar = find_bar(board)
    mask = bead_mask(board)
    return [read_rod(mask, x, bar) for x in config.ROD_X]


def compute_sharpness(img):
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(cv2.medianBlur(grey, 3), cv2.CV_64F).var())


def check_sharpness(img, min_sharpness=None):
    threshold = config.MIN_SHARPNESS if min_sharpness is None else min_sharpness
    sharpness = compute_sharpness(img)
    if sharpness < threshold:
        raise Unreadable("The picture is blurred. Hold still and capture again.")
    return sharpness


def read(img):
    """Full pipeline for a camera picture. Returns the three digits."""
    check_sharpness(img)
    return read_board(rectify(img, find_frame(img)))


def read_fixed(img):
    """Baseline: assume the abacus never moves and use a fixed rectangle."""
    return read_board(img[60:60 + config.HEIGHT, 80:80 + config.WIDTH])


def _read_13rod_board(board, cal, num_rods=3):
    """Detect beads on the rightmost `num_rods` of a rectified 13-rod soroban (910x280)."""
    rw = 910
    frame = 14
    spacing = (rw - 2 * frame) // 13
    all_rod_x = [frame + int((i + 0.5) * spacing) for i in range(13)]
    rod_cal = dict(cal)
    rod_cal.update({
        "width": rw,
        "height": 280,
        "bar_range": [60, 130],
        "bead_h": 24,
        "bead_w": 54,
        "hsv_lower": [0, 70, 55],
        "hsv_upper": [35, 255, 255],
        "use_adaptive_color": True,
    })
    bar = find_bar(board, rod_cal["bar_range"])
    mask = bead_mask(board, rod_cal)
    center_idx = 6  # middle rod (7th of 13) = Ones; higher places go left
    start_idx = max(0, center_idx - num_rods + 1)
    target_xs = all_rod_x[start_idx:center_idx + 1]
    places = abacus_engine.place_names_for_digits(num_rods)
    beads = {}
    digits = []
    confs = []
    for place, x in zip(places, target_xs):
        info = _read_rod_detailed(mask, x, bar, rod_cal)
        beads[place] = info
        digits.append(info["digit"])
        confs.append(info["confidence"])
    return bar, target_xs, places, beads, digits, confs


def read_detailed(img, calibration=None, num_rods=3):
    """Full configurable CV pipeline supporting both 3-rod and 13-rod sorobans.

    If the image is unclear, blurred, or confidence is below threshold, returns
    status='UNCLEAR' instead of guessing or marking an answer wrong.
    """
    cal = abacus_engine.normalize_calibration(calibration)
    try:
        sharpness = check_sharpness(img, cal["min_sharpness"])
        frame_found = True
        is_13rod = False
        try:
            if cal.get("frame_bounds") is not None:
                corners = order_corners(np.float32(cal["frame_bounds"]))
            else:
                corners = find_frame(img)
            w_est = float(np.linalg.norm(corners[1] - corners[0]))
            h_est = float(np.linalg.norm(corners[3] - corners[0]))
            is_13rod = (w_est / max(1.0, h_est)) >= 2.0
            if is_13rod:
                board = rectify(img, corners, 910, 280)
            elif cal.get("perspective_correction", True):
                board = rectify(img, corners, cal["width"], cal["height"])
            else:
                board = cv2.resize(img, (cal["width"], cal["height"]))
        except Unreadable:
            # Fallback for tightly-cropped or digital abacus screenshots
            frame_found = False
            ih, iw = img.shape[:2]
            corners = np.float32([[0, 0], [iw, 0], [iw, ih], [0, ih]])
            is_13rod = (iw / max(1.0, float(ih))) >= 2.0
            board = cv2.resize(img, (910, 280) if is_13rod else (cal["width"], cal["height"]))

        if is_13rod:
            bar, target_xs, _, beads, digits, rod_confs = _read_13rod_board(board, cal, num_rods=num_rods)
            board_size = [910, 280]
            rod_x_out = target_xs
        else:
            bar = find_bar(board, cal["bar_range"])
            mask = bead_mask(board, cal)
            beads = {}
            digits = []
            rod_confs = []
            for place, x in zip(config.PLACES, cal["rod_x"]):
                rod_info = _read_rod_detailed(mask, x, bar, cal)
                beads[place] = rod_info
                digits.append(rod_info["digit"])
                rod_confs.append(rod_info["confidence"])
            board_size = [cal["width"], cal["height"]]
            rod_x_out = list(cal["rod_x"])

        sharp_score = min(1.0, sharpness / max(1.0, cal["min_sharpness"] * 3.0))
        overall_conf = round(0.3 * sharp_score + 0.7 * (sum(rod_confs) / len(rod_confs)), 3)

        if overall_conf < cal["confidence_threshold"]:
            return {
                "status": "UNCLEAR",
                "confidence": overall_conf,
                "sharpness": round(sharpness, 2),
                "frame_detected": frame_found,
                "message": UNCLEAR_MESSAGE,
                "reason": "Detection confidence below threshold.",
            }

        return {
            "status": "OK",
            "confidence": overall_conf,
            "sharpness": round(sharpness, 2),
            "frame_detected": frame_found,
            "frame_corners": corners.tolist(),
            "bar_row": list(bar),
            "rod_x": rod_x_out,
            "board_size": board_size,
            "digits": digits,
            "beads": beads,
            "message": "Abacus detected clearly.",
        }
    except Unreadable as exc:
        return {
            "status": "UNCLEAR",
            "confidence": 0.0,
            "frame_detected": False,
            "message": UNCLEAR_MESSAGE,
            "reason": str(exc),
        }


def detect_preview(img, calibration=None):
    """Lightweight check for live camera preview positioning guidance."""
    cal = abacus_engine.normalize_calibration(calibration)
    sharpness = compute_sharpness(img)
    if sharpness < cal["min_sharpness"]:
        return {
            "abacus_visible": False,
            "sharpness": round(sharpness, 1),
            "confidence": 0.0,
            "guidance": "Hold steady \u2013 image looks blurry.",
        }
    try:
        corners = (order_corners(np.float32(cal["frame_bounds"]))
                   if cal.get("frame_bounds") is not None else find_frame(img))
        return {
            "abacus_visible": True,
            "sharpness": round(sharpness, 1),
            "confidence": 0.85,
            "frame_corners": corners.tolist(),
            "guidance": "Abacus detected! Hold steady and tap Capture & Verify.",
        }
    except Unreadable:
        return {
            "abacus_visible": False,
            "sharpness": round(sharpness, 1),
            "confidence": 0.2,
            "guidance": "Align the whole abacus inside the frame.",
        }
