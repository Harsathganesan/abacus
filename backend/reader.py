"""Read the number and individual bead positions shown on a 3-rod or 13-rod Soroban."""
import base64
import logging
from itertools import groupby

# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np

import abacus_engine
import config

logger = logging.getLogger(__name__)

UNCLEAR_MESSAGE = "Beads cannot be identified clearly."


class Unreadable(Exception):
    """Raised when another capture is needed. The message is shown to the learner."""


def order_corners(pts):
    """Top-left, top-right, bottom-right, bottom-left."""
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def assess_image_quality(img):
    """Evaluate sharpness (Laplacian + Tenengrad), brightness, contrast, motion blur, and size."""
    h, w = img.shape[:2]
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 1. Laplacian variance (without destructive medianBlur)
    laplacian = float(cv2.Laplacian(grey, cv2.CV_64F).var())

    # 2. Tenengrad (Sobel gradient energy)
    gx = cv2.Sobel(grey, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx ** 2 + gy ** 2))

    # 3. Motion blur directional imbalance
    gx_var = float(np.var(gx))
    gy_var = float(np.var(gy))
    motion_ratio = max(gx_var, gy_var) / (min(gx_var, gy_var) + 1e-6)

    # 4. Brightness & contrast
    brightness = float(np.mean(hsv[:, :, 2]))
    contrast = float(np.std(grey))

    lap_score = min(1.0, laplacian / 60.0)
    ten_score = min(1.0, tenengrad / 450.0)
    bright_score = 1.0 if 45.0 <= brightness <= 235.0 else max(0.0, brightness / 45.0)
    contrast_score = min(1.0, contrast / 35.0)
    quality_score = round(
        0.35 * lap_score + 0.35 * ten_score + 0.15 * bright_score + 0.15 * contrast_score,
        3,
    )

    return {
        "width": int(w),
        "height": int(h),
        "laplacian": round(laplacian, 2),
        "tenengrad": round(tenengrad, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "motion_ratio": round(motion_ratio, 2),
        "quality_score": quality_score,
        "needs_enhancement": laplacian < 75.0 or brightness < 75.0 or contrast < 35.0,
    }


def enhance_abacus_image(img, quality=None):
    """Apply edge-preserving denoising, CLAHE lighting normalization, and gentle sharpening."""
    if quality is None:
        quality = assess_image_quality(img)

    out = img.copy()
    # Edge-preserving denoise for noisy/low-light captures
    if quality["brightness"] < 90.0 or quality["laplacian"] > 300.0:
        out = cv2.bilateralFilter(out, 5, 35, 35)

    # CLAHE on L-channel in LAB space for uneven/low lighting
    if quality["brightness"] < 105.0 or quality["contrast"] < 42.0:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_chan)
        out = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    # Gentle unsharp mask for slightly blurred images (recovers bead boundaries without artifacts)
    if quality["laplacian"] < 80.0:
        blurred = cv2.GaussianBlur(out, (0, 0), 1.4)
        out = cv2.addWeighted(out, 1.45, blurred, -0.45, 0)

    return out


def find_frame(img):
    """Corners of the dark outer frame."""
    value = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    level, _ = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (value < min(level, 95)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise Unreadable("Abacus is not fully visible.")
    outline = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(outline)
    if area < 0.08 * value.size:
        raise Unreadable("Please move the camera closer.")
    approx = cv2.approxPolyDP(outline, 0.02 * cv2.arcLength(outline, True), True)
    if len(approx) == 4 and cv2.contourArea(approx) >= 0.18 * value.size:
        return order_corners(approx.reshape(4, 2).astype(np.float32))
    # Support black Soroban frames with rounded corners via minAreaRect
    rect = cv2.minAreaRect(outline)
    rw, rh = rect[1]
    long_side, short_side = max(rw, rh), max(1.0, min(rw, rh))
    if area >= 0.12 * value.size and (long_side / short_side) >= 1.35:
        box = cv2.boxPoints(rect).astype(np.float32)
        return order_corners(box)
    raise Unreadable("Abacus is not fully visible.")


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
    rows = np.nonzero((value[top:bottom, margin:-margin] < 90).mean(axis=1) > 0.72)[0] + top
    if not 6 <= len(rows) <= 38:
        raise Unreadable("Center reckoning bar not found clearly.")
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
            raise Unreadable("Beads cannot be identified clearly.")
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
    bar_tol = max(10, int(bh * 0.32))
    frame_tol = max(22, int(bh * 0.65))

    for start, end in runs(column, bh):
        n = (end - start) / bh
        count = round(n)
        err = abs(n - count)
        if err > 0.34 or count == 0:
            raise Unreadable("Beads cannot be identified clearly.")
        fit_penalties.append(err)
        at_bar = (length - end if bar_at_end else start) <= bar_tol
        at_frame = (start if bar_at_end else length - end) <= frame_tol
        if not (at_bar or at_frame):
            raise Unreadable("A bead is between positions. Push it fully and capture again.")
        total += count
        if at_bar:
            engaged += count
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
        raise Unreadable("Beads cannot be identified clearly.")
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
        raise Unreadable(f"Beads cannot be identified clearly (detected {u_total} upper, {l_total} lower).")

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


def segment_orange_beads_hsv_lab(board, relax_dark=False, return_parts=False):
    """Segment orange/brown Soroban beads using Gaussian blur + adaptive HSV + LAB color spaces."""
    blurred = cv2.GaussianBlur(board, (3, 3), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    h, s, v = cv2.split(hsv)
    l, a, b = cv2.split(lab)

    v_min = 24 if relax_dark else 30
    l_min = 18 if relax_dark else 24

    # Primary HSV + LAB mask (tolerant of bar shadows and glossy highlights)
    mask_hsv = ((h <= 30) | (h >= 163)) & (s >= 88) & (v >= v_min)
    mask_lab = (a >= 133) & (b >= 143) & (l >= l_min) & (l <= 238)
    mask = (mask_hsv & mask_lab).astype(np.uint8) * 255

    # Adaptive fallback if lighting is muted/washed out
    if int((mask > 0).sum()) < int(board.shape[0] * board.shape[1] * 0.035):
        s_thresh = max(55, int(np.percentile(s, 58)))
        a_thresh = max(129, int(np.percentile(a, 63)))
        b_thresh = max(136, int(np.percentile(b, 58)))
        mask_hsv = ((h <= 34) | (h >= 160)) & (s >= s_thresh) & (v >= max(20, v_min - 8))
        mask_lab = (a >= a_thresh) & (b >= b_thresh) & (l >= max(16, l_min - 6)) & (l <= 242)
        mask = (mask_hsv & mask_lab).astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    if return_parts:
        return mask, (mask_hsv.astype(np.uint8) * 255), (mask_lab.astype(np.uint8) * 255)
    return mask


def _find_bar_13rod(board, mask):
    """Locate the horizontal reckoning bar using Sobel-Y edges, low interior Sobel-X, and non-bead darkness."""
    bh, bw = board.shape[:2]
    grey = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    v = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 2]
    sy = np.abs(cv2.Sobel(grey, cv2.CV_64F, 0, 1, ksize=3))
    sx = np.abs(cv2.Sobel(grey, cv2.CV_64F, 1, 0, ksize=3))

    top = max(10, int(0.16 * bh))
    bot = min(bh - 20, int(0.54 * bh))
    margin = max(12, int(0.05 * bw))

    non_bead = (mask[:, margin:-margin] == 0)
    row_sy = np.array([
        (sy[y, margin:-margin][non_bead[y]].mean() if non_bead[y].any() else 0.0)
        for y in range(bh)
    ])
    row_sx = sx[:, margin:-margin].mean(axis=1)

    min_h = max(6, int(round(0.025 * bh)))
    max_h = max(min_h + 4, int(round(0.095 * bh)))
    best_s = -1.0
    best_bar = None

    for y1 in range(top, bot - min_h):
        for y2 in range(y1 + min_h, min(bot, y1 + max_h)):
            if (mask[y1:y2, margin:-margin] > 0).mean() > 0.14:
                continue
            if (v[y1:y2, margin:-margin] < 125).mean() < 0.68:
                continue
            above = (mask[4:y1, margin:-margin] > 0).mean() if y1 > 4 else 0.0
            below = (mask[y2:bh - 4, margin:-margin] > 0).mean() if y2 < bh - 4 else 0.0
            if above < 0.02 or below < 0.02:
                continue
            edge_s = float(row_sy[max(0, y1 - 1):min(bh, y1 + 2)].max() + row_sy[max(0, y2 - 1):min(bh, y2 + 2)].max())
            interior_sx = float(row_sx[y1 + 2:y2 - 2].mean()) if (y2 - y1) > 5 else 20.0
            score = edge_s / (10.0 + interior_sx)
            if score > best_s:
                best_s = score
                best_bar = (y1, y2)

    if best_bar is None:
        logger.warning("13-rod reckoning bar not found in rows %d..%d.", top, bot)
        raise Unreadable("Reckoning bar could not be identified clearly.")
    return best_bar


def _fit_bar_lines(board, mask, bar):
    """Fit linear top/bottom reckoning bar lines across x using per-slice bar detection."""
    bh, bw = board.shape[:2]
    grey = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    v = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 2]
    sy = np.abs(cv2.Sobel(grey, cv2.CV_64F, 0, 1, ksize=3))
    sx = np.abs(cv2.Sobel(grey, cv2.CV_64F, 1, 0, ksize=3))
    non_bead = (mask == 0)

    margin = max(12, int(0.05 * bw))
    n_slices = 5
    slice_w = max(24, (bw - 2 * margin) // n_slices)
    top_s = max(10, int(0.14 * bh))
    bot_s = min(bh - 20, int(0.50 * bh))
    min_h = max(6, int(round(0.025 * bh)))
    max_h = max(min_h + 4, int(round(0.095 * bh)))

    xs, y_tops, y_bots = [], [], []
    for k in range(n_slices):
        x1 = margin + k * slice_w
        x2 = min(bw - margin, x1 + slice_w)
        if x2 - x1 < 16:
            continue
        cx = 0.5 * (x1 + x2)
        m_sl = mask[:, x1:x2]
        v_sl = v[:, x1:x2]
        nb_sl = non_bead[:, x1:x2]
        r_sy = np.array([float(sy[y, x1:x2][nb_sl[y]].mean()) if nb_sl[y].any() else 0.0 for y in range(bh)])
        r_sx = sx[:, x1:x2].mean(axis=1)

        best_sc, best_pair = -1.0, None
        for y1 in range(top_s, bot_s - min_h):
            for y2 in range(y1 + min_h, min(bot_s, y1 + max_h)):
                if (m_sl[y1:y2] > 0).mean() > 0.14:
                    continue
                if (v_sl[y1:y2] < 130).mean() < 0.65:
                    continue
                edge_s = float(r_sy[max(0, y1 - 1):min(bh, y1 + 2)].max() + r_sy[max(0, y2 - 1):min(bh, y2 + 2)].max())
                int_sx = float(r_sx[y1 + 2:y2 - 2].mean()) if (y2 - y1) > 5 else 20.0
                # Prefer the lower solid bar band (closer to lower deck) over upper bead gap
                sc = (edge_s / (10.0 + int_sx)) + 0.08 * y2
                if sc > best_sc:
                    best_sc, best_pair = sc, (y1, y2)
        if best_pair is not None:
            xs.append(cx)
            y_tops.append(float(best_pair[0]))
            y_bots.append(float(best_pair[1]))

    if len(xs) >= 3:
        m_t, c_t = np.polyfit(xs, y_tops, 1)
        m_b, c_b = np.polyfit(xs, y_bots, 1)
        return (float(m_t), float(c_t)), (float(m_b), float(c_b))
    return (0.0, float(bar[0])), (0.0, float(bar[1]))


def _nms_boxes(boxes, iou_thresh=0.35, min_dy=None):
    """Apply Non-Maximum Suppression and vertical duplicate filtering on (x1, y1, x2, y2) boxes."""
    if len(boxes) <= 1:
        return list(boxes)

    # Sort by area descending so full bead detections take precedence over fragments
    ordered = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept = []
    for cand in ordered:
        cx1, cy1, cx2, cy2 = cand
        c_cy = 0.5 * (cy1 + cy2)
        c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
        duplicate = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k
            ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
            ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            k_area = max(1, (kx2 - kx1) * (ky2 - ky1))
            iou = inter / float(c_area + k_area - inter)
            if iou > iou_thresh:
                duplicate = True
                break
            if min_dy is not None:
                k_cy = 0.5 * (ky1 + ky2)
                h_overlap = max(0, ix2 - ix1) / float(max(1, min(cx2 - cx1, kx2 - kx1)))
                if h_overlap > 0.30 and abs(c_cy - k_cy) < min_dy:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(cand)
    return kept


def _split_wide_contour_by_rods(mask, x, y, w, h, rod_xs, rod_spacing):
    """Split a horizontal multi-rod merged contour along rod midpoint boundaries."""
    if w <= rod_spacing * 1.35:
        return [(x, y, w, h)]
    out = []
    for rx in rod_xs:
        x1 = max(x, int(round(rx - rod_spacing * 0.46)))
        x2 = min(x + w, int(round(rx + rod_spacing * 0.46)))
        if x2 - x1 < 18:
            continue
        sub = mask[y:y + h, x1:x2]
        if int((sub > 0).sum()) < 140:
            continue
        ys = np.where((sub > 0).any(axis=1))[0]
        if len(ys) == 0:
            continue
        sy1, sy2 = int(ys[0]), int(ys[-1]) + 1
        out.append((x1, y + sy1, x2 - x1, sy2 - sy1))
    return out if out else [(x, y, w, h)]


def _detect_rods_auto(board, mask, bar):
    """Detect rod positions and rod count automatically from bead contours and rod brightness."""
    bh, bw = board.shape[:2]
    min_w = max(14.0, bw * 0.02)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cxs = []
    for c in cnts:
        if cv2.contourArea(c) < 150:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if min_w <= w <= bw * 0.16 and h >= 10:
            cxs.append(x + 0.5 * w)

    # Cluster x-positions into distinct rod peaks
    clusters = []
    for cx in sorted(cxs):
        if not clusters or (cx - np.mean(clusters[-1])) > max(18.0, bw * 0.03):
            clusters.append([cx])
        else:
            clusters[-1].append(cx)
    peaks = [float(np.median(cl)) for cl in clusters if len(cl) >= 1]

    if len(peaks) >= 3:
        diffs = np.diff(peaks)
        # Filter out double-gaps when a rod had no contours
        valid_diffs = diffs[diffs < np.median(diffs) * 1.6] if len(diffs) > 1 else diffs
        est_spacing = float(np.median(valid_diffs)) if len(valid_diffs) else float(np.median(diffs))
        est_spacing = max(24.0, est_spacing)
        n_rods = int(round((peaks[-1] - peaks[0]) / est_spacing)) + 1
        n_rods = max(3, min(17, n_rods))

        best_err = 1e9
        best_grid = None
        for spacing in np.linspace(est_spacing * 0.90, est_spacing * 1.10, 41):
            offsets = []
            for cx in cxs:
                idx = int(np.clip(round((cx - peaks[0]) / spacing), 0, n_rods - 1))
                offsets.append(cx - idx * spacing)
            x0 = float(np.median(offsets))
            grid = [x0 + i * spacing for i in range(n_rods)]
            if grid[0] < 2 or grid[-1] > bw - 2:
                continue
            errs = [min(abs(cx - gx) for gx in grid) for cx in cxs]
            err = float(np.median(errs))
            if err < best_err:
                best_err = err
                best_grid = grid
        if best_grid is not None:
            return [int(round(gx)) for gx in best_grid], float((best_grid[-1] - best_grid[0]) / max(1, n_rods - 1))

    approx_spacing = (bw - 28) / 13.0
    all_rod_x = [int(round(14 + (i + 0.5) * approx_spacing)) for i in range(13)]
    return all_rod_x, approx_spacing


def _split_touching_beads(mask, bx, by, bw, bh, expected_bead_h):
    """Split a vertical stack of touching biconical beads into individual bounding boxes."""
    if bh <= expected_bead_h * 1.45:
        return [(bx, by, bx + bw, by + bh)]

    n_est = max(2, min(4, int(round(bh / max(12.0, expected_bead_h)))))
    roi = mask[by:by + bh, bx:bx + bw]
    widths = (roi > 0).sum(axis=1).astype(np.float32)
    if len(widths) >= 5:
        widths = np.convolve(widths, np.ones(3, dtype=np.float32) / 3.0, mode="same")

    cuts = [0]
    for k in range(1, n_est):
        approx = int(round(k * bh / n_est))
        win_lo = max(cuts[-1] + 8, approx - int(expected_bead_h * 0.35))
        win_hi = min(bh - 8, approx + int(expected_bead_h * 0.35))
        if win_lo < win_hi:
            local_min = win_lo + int(np.argmin(widths[win_lo:win_hi]))
            cuts.append(local_min)
        else:
            cuts.append(approx)
    cuts.append(bh)

    boxes = []
    for i in range(len(cuts) - 1):
        y1 = by + cuts[i]
        y2 = by + cuts[i + 1]
        if y2 - y1 >= 8:
            boxes.append((bx, y1, bx + bw, y2))
    return boxes if boxes else [(bx, by, bx + bw, by + bh)]


def _detect_upper_deck(board, bar, rod_xs, rod_spacing):
    """Independently detect upper-deck beads (above reckoning bar), max 1 per rod."""
    upper_roi = board[:bar[0], :]
    upper_mask = segment_orange_beads_hsv_lab(upper_roi, relax_dark=True)
    cnts, _ = cv2.findContours(upper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for c in cnts:
        if cv2.contourArea(c) < 160:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 18 or h < 10:
            continue
        for sx, sy, sw, sh in _split_wide_contour_by_rods(upper_mask, x, y, w, h, rod_xs, rod_spacing):
            candidates.append((sx, sy, sx + sw, sy + sh))

    candidates = _nms_boxes(candidates, iou_thresh=0.35)
    by_rod = {i: [] for i in range(len(rod_xs))}
    for (x1, y1, x2, y2) in candidates:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        if cy >= bar[0]:
            continue
        nearest = min(range(len(rod_xs)), key=lambda i: abs(rod_xs[i] - cx))
        if abs(rod_xs[nearest] - cx) <= rod_spacing * 0.45:
            by_rod[nearest].append((x1, y1, x2, y2))

    # Each rod has at most 1 upper bead; keep the best-centered one if duplicates remain
    for i in by_rod:
        if len(by_rod[i]) > 1:
            by_rod[i].sort(key=lambda b: abs(0.5 * (b[0] + b[2]) - rod_xs[i]))
            by_rod[i] = by_rod[i][:1]
    return by_rod, upper_mask


def _watershed_split_beads(roi_bgr, mask, bx, by, bw, bh, expected_bead_h):
    """Separate touching/overlapping beads using distance-transform Watershed + waist profile."""
    if bh <= expected_bead_h * 1.38:
        return [(bx, by, bx + bw, by + bh)]

    sub_mask = mask[by:by + bh, bx:bx + bw]
    sub_bgr = roi_bgr[by:by + bh, bx:bx + bw]
    dist = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
    if dist.shape[0] >= 3 and dist.shape[1] >= 3:
        dist = cv2.GaussianBlur(dist, (3, 3), 0)
    max_d = float(dist.max()) if dist.size else 0.0

    # Try Watershed when distance transform shows clear bead interior peaks
    if max_d > 2.5:
        row_peak = dist.max(axis=1)
        min_sep = max(9, int(round(expected_bead_h * 0.60)))
        peaks = []
        for y in range(2, len(row_peak) - 2):
            if row_peak[y] >= max_d * 0.30 and row_peak[y] >= row_peak[y - 1] and row_peak[y] >= row_peak[y + 1]:
                if not peaks or (y - peaks[-1]) >= min_sep:
                    peaks.append(y)
                elif row_peak[y] > row_peak[peaks[-1]]:
                    peaks[-1] = y

        if 2 <= len(peaks) <= 4:
            markers = np.zeros(sub_mask.shape, dtype=np.int32)
            markers[sub_mask == 0] = 1  # sure background
            for idx, py in enumerate(peaks, start=2):
                px = int(np.argmax(dist[py, :]))
                cv2.circle(markers, (px, py), max(2, int(min_sep * 0.22)), idx, -1)
            if sub_bgr.shape[0] >= 3 and sub_bgr.shape[1] >= 3:
                ws = cv2.watershed(sub_bgr.copy(), markers)
                boxes = []
                for idx in range(2, 2 + len(peaks)):
                    ys, xs = np.where(ws == idx)
                    if len(ys) >= 35:
                        x1, x2 = int(xs.min()), int(xs.max()) + 1
                        y1, y2 = int(ys.min()), int(ys.max()) + 1
                        if (x2 - x1) >= 14 and (y2 - y1) >= 9:
                            boxes.append((bx + x1, by + y1, bx + x2, by + y2))
                if len(boxes) == len(peaks):
                    boxes.sort(key=lambda b: b[1])
                    return boxes

    return _split_touching_beads(mask, bx, by, bw, bh, expected_bead_h)


def _detect_lower_deck(board, bar, rod_xs, rod_spacing, single_bead_h):
    """Independently detect lower-deck beads per rod ROI with Watershed + NMS (max 4 per rod)."""
    lower_roi = board[bar[1]:, :]
    lower_mask, hsv_m, lab_m = segment_orange_beads_hsv_lab(lower_roi, relax_dark=True, return_parts=True)
    lh, lw = lower_roi.shape[:2]

    # Horizontal-first close inside each isolated rod strip bridges wooden rod & glare splits
    half_w = max(14, int(round(rod_spacing * 0.46)))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 3))

    rod_masks = {}
    isolated_heights = []
    for i, rx in enumerate(rod_xs):
        rx1 = max(0, int(rx) - half_w)
        rx2 = min(lw, int(rx) + half_w)
        rm = cv2.morphologyEx(lower_mask[:, rx1:rx2], cv2.MORPH_CLOSE, k_close)
        rod_masks[i] = (rx1, rx2, rm)
        num_cc, _, stats, _ = cv2.connectedComponentsWithStats(rm, connectivity=8)
        for cc_id in range(1, num_cc):
            cw = int(stats[cc_id, cv2.CC_STAT_WIDTH])
            ch = int(stats[cc_id, cv2.CC_STAT_HEIGHT])
            area = int(stats[cc_id, cv2.CC_STAT_AREA])
            if area >= 100 and cw >= 14 and 12 <= ch <= 42:
                isolated_heights.append(ch)

    if isolated_heights:
        lower_bead_h = float(np.median(isolated_heights))
    else:
        lower_bead_h = min(single_bead_h * 0.80, max(16.0, lh / 6.2))
    by_rod = {i: [] for i in range(len(rod_xs))}

    for i, rx in enumerate(rod_xs):
        rx1, rx2, rm = rod_masks[i]
        rod_bgr = lower_roi[:, rx1:rx2]
        cnts, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 100:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if w < 14 or h < 9:
                continue
            for bx1, by1, bx2, by2 in _watershed_split_beads(rod_bgr, rm, x, y, w, h, lower_bead_h):
                by_rod[i].append((rx1 + bx1, by1 + bar[1], rx1 + bx2, by2 + bar[1]))

        by_rod[i] = _nms_boxes(by_rod[i], iou_thresh=0.45, min_dy=lower_bead_h * 0.42)
        by_rod[i].sort(key=lambda b: b[1])
        if len(by_rod[i]) > 4:
            logger.warning("Rod %d had %d lower bead candidates after NMS; capping at 4.", i + 1, len(by_rod[i]))
            by_rod[i] = by_rod[i][:4]

    return by_rod, lower_mask, hsv_m, lab_m


def _render_deck_debug(roi_bgr, bar_offset_y, rod_xs, boxes_by_rod, title):
    vis = roi_bgr.copy()
    h, w = vis.shape[:2]
    for idx, x in enumerate(rod_xs):
        cv2.line(vis, (int(x), 0), (int(x), h), (180, 180, 180), 1)
        for bi, (x1, y1, x2, y2) in enumerate(boxes_by_rod.get(idx, [])):
            ry1, ry2 = max(0, y1 - bar_offset_y), max(0, y2 - bar_offset_y)
            cv2.rectangle(vis, (x1, ry1), (x2, ry2), (0, 220, 0), 2)
            cv2.putText(vis, f"R{idx+1}#{bi+1}", (x1 + 2, min(h - 4, ry1 + 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    return vis


def render_debug_image(board, bar, rod_xs, rods_info, target_indices=None, full_number=None):
    """Draw green boxes ONLY on counted beads, each rod's value below it, and the full number."""
    vis = board.copy()
    bh, bw = vis.shape[:2]
    bar_center = int(round(0.5 * (bar[0] + bar[1])))
    cv2.line(vis, (0, bar_center), (bw, bar_center), (0, 220, 0), 1)

    for idx, rx in enumerate(rod_xs):
        info = rods_info.get(idx)
        if info is None:
            continue
        for box in info.get("boxes", []):
            if box.get("active"):
                cv2.rectangle(vis, (box["x1"], box["y1"]), (box["x2"], box["y2"]), (0, 220, 0), 2)
        val_txt = str(info["digit"]) if info.get("valid", True) else "?"
        cv2.putText(
            vis, val_txt, (max(2, int(rx) - 6), bh - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (0, 220, 0) if info.get("valid", True) else (0, 200, 255), 1, cv2.LINE_AA,
        )

    if full_number is not None:
        cv2.putText(
            vis, f"Number: {full_number}", (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA,
        )
    return vis


def _encode_debug_image_b64(vis_bgr):
    ok, buf = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _read_13rod_board(board, cal, num_rods=3, orig_img=None, touch_ratio=None):
    """Detect beads on a Soroban with automatic rod count, T*median_bead_h contact, and debug table."""
    bh, bw = board.shape[:2]
    full_mask, full_hsv, full_lab = segment_orange_beads_hsv_lab(board, relax_dark=True, return_parts=True)
    bar = _find_bar_13rod(board, full_mask)
    (m_top, c_top), (m_bot, c_bot) = _fit_bar_lines(board, full_mask, bar)
    all_rod_x, rod_spacing = _detect_rods_auto(board, full_mask, bar)
    n_rods = len(all_rod_x)

    upper_by_rod, _ = _detect_upper_deck(board, bar, all_rod_x, rod_spacing)
    upper_heights = [b[3] - b[1] for boxes in upper_by_rod.values() for b in boxes]
    est_bead_h = float(np.median(upper_heights)) if upper_heights else max(22.0, bh * 0.13)

    lower_by_rod, lower_mask, _, _ = _detect_lower_deck(board, bar, all_rod_x, rod_spacing, est_bead_h)

    all_single_heights = upper_heights + [
        (b[3] - b[1]) for boxes in lower_by_rod.values() for b in boxes
    ]
    median_bead_h = float(np.median(all_single_heights)) if all_single_heights else est_bead_h

    # "Touching" means gap < T * median_bead_h (default T = 0.25, adjustable)
    T = float(touch_ratio if touch_ratio is not None else cal.get("touch_ratio", 0.25))
    touch_thresh = T * median_bead_h
    uncertain_thresh = float(cal.get("uncertain_ratio", 0.36)) * median_bead_h
    rods_info = {}
    debug_table = []

    for idx in range(n_rods):
        rx = all_rod_x[idx]
        rod_bar_top = m_top * rx + c_top
        rod_bar_bot = m_bot * rx + c_bot
        u_boxes_raw = sorted(upper_by_rod.get(idx, []), key=lambda b: b[1])
        l_boxes_raw = sorted(lower_by_rod.get(idx, []), key=lambda b: b[1])

        u_active = 0
        u_box_dicts = []
        u_coords = []
        upper_gap = None
        for bi, (x1, y1, x2, y2) in enumerate(u_boxes_raw):
            gap = max(0.0, float(rod_bar_top - y2))
            if bi == 0:
                upper_gap = round(gap, 1)
            is_act = gap < touch_thresh
            is_unc = (not is_act) and (gap < uncertain_thresh)
            if is_act:
                u_active += 1
            u_coords.append([int((x1 + x2) / 2), int((y1 + y2) / 2)])
            u_box_dicts.append({
                "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                "active": bool(is_act),
                "state": "ACTIVE" if is_act else ("UNCERTAIN" if is_unc else "INACTIVE"),
                "label": f"U{bi + 1}:{'ON' if is_act else ('?' if is_unc else 'OFF')}",
            })

        l_active = 0
        l_box_dicts = []
        l_coords = []
        lower_gaps = []
        chain_ok = True
        prev_y2 = None
        for bi, (x1, y1, x2, y2) in enumerate(l_boxes_raw):
            gap = max(0.0, float(y1 - rod_bar_bot)) if bi == 0 else max(0.0, float(y1 - prev_y2))
            lower_gaps.append(round(gap, 1))
            if chain_ok and gap < touch_thresh:
                is_act = True
                is_unc = False
                l_active += 1
            elif chain_ok and gap < uncertain_thresh:
                is_act = False
                is_unc = True
                chain_ok = False
            else:
                is_act = False
                is_unc = False
                chain_ok = False  # Stop at the first gap
            prev_y2 = y2
            l_coords.append([int((x1 + x2) / 2), int((y1 + y2) / 2)])
            l_box_dicts.append({
                "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                "active": bool(is_act),
                "state": "ACTIVE" if is_act else ("UNCERTAIN" if is_unc else "INACTIVE"),
                "label": f"L{bi + 1}:{'ON' if is_act else ('?' if is_unc else 'OFF')}",
            })

        u_cnt = len(u_box_dicts)
        l_cnt = len(l_box_dicts)
        exact_5 = (u_cnt == 1 and l_cnt == 4)
        has_uncertain = any(b["state"] == "UNCERTAIN" for b in (u_box_dicts + l_box_dicts))
        valid = exact_5 and not has_uncertain
        rod_conf = 1.0 if valid else (0.5 if (u_cnt >= 1 and l_cnt >= 1) else 0.25)
        val = 5 * min(1, u_active) + min(4, l_active)
        all_boxes = u_box_dicts + l_box_dicts

        rods_info[idx] = {
            "rod_number": idx + 1,
            "upper_total": u_cnt,
            "lower_total": l_cnt,
            "upper_gap": upper_gap,
            "lower_gaps": lower_gaps,
            "upper_coords": u_coords,
            "lower_coords": l_coords,
            "upper": min(1, u_active),
            "lower": min(4, l_active),
            "digit": val,
            "confidence": round(rod_conf, 3),
            "centers": u_coords + l_coords,
            "boxes": all_boxes,
            "valid": valid,
            "status": "OK" if valid else "unclear",
            "u_region_top": 0,
        }
        debug_table.append({
            "rod": idx + 1,
            "upper_gap": upper_gap,
            "lower_gaps": lower_gaps,
            "value": val if valid else "unclear",
        })

    center_idx = 8 if n_rods == 15 else (6 if n_rods >= 7 else (n_rods - 1))
    start_idx = max(0, center_idx - num_rods + 1)
    active_indices = [i for i in range(center_idx + 1) if rods_info[i]["digit"] > 0]
    eff_start_idx = min(start_idx, min(active_indices)) if active_indices else start_idx
    target_indices = list(range(eff_start_idx, center_idx + 1))
    target_xs = [all_rod_x[i] for i in target_indices]
    places = abacus_engine.place_names_for_digits(len(target_indices))

    calculated_number = int("".join(str(rods_info[i]["digit"]) for i in target_indices)) if target_indices else 0
    active_rods = [
        {
            "rod_number": i + 1,
            "upper": rods_info[i]["upper"],
            "lower": rods_info[i]["lower"],
            "digit": rods_info[i]["digit"],
        }
        for i in range(center_idx + 1)
        if rods_info[i]["digit"] > 0
    ]
    full_num_str = str(calculated_number) if all(rods_info[i]["valid"] for i in target_indices) else "".join(
        str(rods_info[i]["digit"]) if rods_info[i]["valid"] else "?" for i in target_indices
    )

    # Build all debug visualizations
    abacus_vis = board.copy()
    cv2.line(abacus_vis, (0, bar[0]), (bw, bar[0]), (255, 220, 0), 2)
    cv2.line(abacus_vis, (0, bar[1]), (bw, bar[1]), (255, 220, 0), 2)
    for rx in all_rod_x:
        cv2.line(abacus_vis, (int(rx), 0), (int(rx), bh), (0, 200, 255), 1)

    upper_vis = _render_deck_debug(board[:bar[0], :], 0, all_rod_x, upper_by_rod, "Upper Deck")
    lower_vis = _render_deck_debug(board[bar[1]:, :], bar[1], all_rod_x, lower_by_rod, "Lower Deck")
    final_vis = render_debug_image(
        board, bar, all_rod_x, rods_info, target_indices=target_indices, full_number=full_num_str
    )

    debug_images = {
        "original": _encode_debug_image_b64(orig_img if orig_img is not None else board),
        "abacus_region": _encode_debug_image_b64(abacus_vis),
        "upper_deck": _encode_debug_image_b64(upper_vis),
        "lower_deck": _encode_debug_image_b64(lower_vis),
        "final_labeled": _encode_debug_image_b64(final_vis),
        "hsv_mask": _encode_debug_image_b64(cv2.cvtColor(full_hsv, cv2.COLOR_GRAY2BGR)),
        "lab_mask": _encode_debug_image_b64(cv2.cvtColor(full_lab, cv2.COLOR_GRAY2BGR)),
        "threshold_mask": _encode_debug_image_b64(cv2.cvtColor(full_mask, cv2.COLOR_GRAY2BGR)),
    }
    debug_b64 = debug_images["final_labeled"]

    beads = {}
    digits = []
    confs = []
    rod_details = []
    unclear_rods = []
    for idx, place in zip(target_indices, places):
        info = dict(rods_info[idx])
        info["place"] = place
        rod_details.append(info)
        if not info["valid"]:
            unclear_rods.append(
                f"Rod {idx + 1} ({place}): {info['upper_total']} upper, {info['lower_total']} lower"
            )
        beads[place] = info
        digits.append(info["digit"])
        confs.append(info["confidence"])

    if unclear_rods:
        detail = "; ".join(unclear_rods)
        logger.warning("Soroban rod missing/uncertain beads: %s | table=%s", detail, debug_table)
        exc = Unreadable(f"RESCAN REQUIRED: {detail}.")
        exc.debug_images = debug_images
        exc.rod_details = rod_details
        exc.debug_table = debug_table
        raise exc

    logger.info("13-rod detection OK: digits=%s calc=%s active_rods=%d bar=%s",
                digits, calculated_number, len(active_rods), bar)
    return (
        bar, target_xs, places, beads, digits, confs,
        debug_b64, debug_images, rod_details, debug_table,
        calculated_number, active_rods,
    )


def build_frame_overlays(img_shape, corners, board_size, bar_row, rod_details):
    """Project rectified board boxes and center bar back to normalized [0..1] camera frame coords."""
    ih, iw = img_shape[:2]
    bw, bh = board_size
    if iw <= 0 or ih <= 0 or bw <= 0 or bh <= 0:
        return {}

    src = np.float32([(0, 0), (bw - 1, 0), (bw - 1, bh - 1), (0, bh - 1)])
    dst = np.float32(corners)
    m_inv = cv2.getPerspectiveTransform(src, dst)

    def _proj(pts):
        arr = np.float32([pts])
        out = cv2.perspectiveTransform(arr, m_inv)[0]
        return [[round(float(p[0]) / iw, 4), round(float(p[1]) / ih, 4)] for p in out]

    bar_cy = 0.5 * (bar_row[0] + bar_row[1])
    bar_line = _proj([[0, bar_cy], [bw - 1, bar_cy]])

    active_boxes = []
    uncertain_boxes = []
    rod_labels = []
    for r in rod_details:
        boxes = r.get("boxes", [])
        if boxes:
            xs = [0.5 * (b["x1"] + b["x2"]) for b in boxes]
            rx = sum(xs) / len(xs)
            pt = _proj([[rx, max(10, bar_row[0] - 8)]])[0]
            rod_labels.append({
                "x": pt[0],
                "y": pt[1],
                "label": f"R{r['rod_number']}:{r['digit']}" if r.get("valid", True) else f"R{r['rod_number']}:?",
            })
        for b in boxes:
            state = b.get("state") or ("ACTIVE" if b.get("active") else "INACTIVE")
            if state == "INACTIVE":
                continue
            quad = _proj([[b["x1"], b["y1"]], [b["x2"], b["y1"]], [b["x2"], b["y2"]], [b["x1"], b["y2"]]])
            if state == "ACTIVE":
                active_boxes.append(quad)
            elif state == "UNCERTAIN":
                uncertain_boxes.append(quad)

    return {
        "bar_line": bar_line,
        "active_boxes": active_boxes,
        "uncertain_boxes": uncertain_boxes,
        "rod_labels": rod_labels,
    }


def _auto_orient_soroban(img):
    """If the uploaded photo is portrait (vertical abacus), rotate 90° CCW or CW so the upper deck is at the top."""
    h, w = img.shape[:2]
    if h <= w * 1.15:
        return img
    best_img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    best_score = -1.0
    for code in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
        cand = cv2.rotate(img, code)
        try:
            c_corners = find_frame(cand)
            cw = float(np.linalg.norm(c_corners[1] - c_corners[0]))
            ch = float(np.linalg.norm(c_corners[3] - c_corners[0]))
            board = rectify(cand, c_corners, 910, 280) if (cw / max(1.0, ch)) >= 2.0 else rectify(cand, c_corners, 480, 280)
            y1, y2 = find_bar(board)
            bar_cy = 0.5 * (y1 + y2) / board.shape[0]
            # Upper deck has 1 bead, lower deck has 4 beads -> bar is around 0.24..0.38 from top
            score = 1.0 - abs(bar_cy - 0.30) if 0.14 <= bar_cy <= 0.45 else -abs(bar_cy - 0.30)
            if score > best_score:
                best_score = score
                best_img = cand
        except Exception:
            continue
    return best_img


def read_detailed(img, calibration=None, num_rods=3, touch_ratio=None):
    """Multi-metric quality + adaptive enhancement + 3-rod/13-rod Soroban detection."""
    img = _auto_orient_soroban(img)
    cal = abacus_engine.normalize_calibration(calibration)
    quality = assess_image_quality(img)

    if min(quality["width"], quality["height"]) < 140:
        return {
            "status": "UNCLEAR",
            "confidence": 0.0,
            "quality": quality,
            "frame_detected": False,
            "message": "Please move the camera closer.",
            "reason": "Image resolution is too low.",
        }

    if quality["brightness"] < 28.0:
        return {
            "status": "UNCLEAR",
            "confidence": 0.0,
            "quality": quality,
            "frame_detected": False,
            "message": "Insufficient lighting. Improve the lighting.",
            "reason": "Image is too dark.",
        }

    # Only reject as severely blurred when BOTH Laplacian and Tenengrad fall below calibrated thresholds
    if quality["laplacian"] < 6.0 and quality["tenengrad"] < 2500.0:
        return {
            "status": "UNCLEAR",
            "confidence": 0.0,
            "quality": quality,
            "frame_detected": False,
            "message": "Image is blurry. Please hold the camera steady.",
            "reason": "Severe blur detected.",
        }

    # Enhance slightly blurred, dim, or noisy images before detection
    proc_img = enhance_abacus_image(img, quality) if quality["needs_enhancement"] else img

    try:
        frame_found = True
        is_13rod = False
        try:
            if cal.get("frame_bounds") is not None:
                corners = order_corners(np.float32(cal["frame_bounds"]))
            else:
                corners = find_frame(proc_img)
            w_est = float(np.linalg.norm(corners[1] - corners[0]))
            h_est = float(np.linalg.norm(corners[3] - corners[0]))
            is_13rod = (w_est / max(1.0, h_est)) >= 2.0
            if is_13rod:
                board = rectify(proc_img, corners, 910, 280)
            elif cal.get("perspective_correction", True):
                board = rectify(proc_img, corners, cal["width"], cal["height"])
            else:
                board = cv2.resize(proc_img, (cal["width"], cal["height"]))
        except Unreadable:
            frame_found = False
            ih, iw = proc_img.shape[:2]
            corners = np.float32([[0, 0], [iw, 0], [iw, ih], [0, ih]])
            is_13rod = (iw / max(1.0, float(ih))) >= 2.0
            board = cv2.resize(proc_img, (910, 280) if is_13rod else (cal["width"], cal["height"]))

        roi_quality = assess_image_quality(board)
        debug_b64 = None
        debug_images = {}
        rod_details = []
        debug_table = []
        calculated_number = 0
        active_rods = []

        if is_13rod:
            (
                bar, target_xs, _, beads, digits, rod_confs,
                debug_b64, debug_images, rod_details, debug_table,
                calculated_number, active_rods,
            ) = _read_13rod_board(
                board, cal, num_rods=num_rods, orig_img=img, touch_ratio=touch_ratio
            )
            board_size = [910, 280]
            rod_x_out = target_xs
        else:
            bar = find_bar(board, cal["bar_range"])
            mask = bead_mask(board, cal)
            beads = {}
            digits = []
            rod_confs = []
            rods_map = {}
            for idx, (place, x) in enumerate(zip(config.PLACES, cal["rod_x"])):
                rod_info = _read_rod_detailed(mask, x, bar, cal)
                beads[place] = rod_info
                digits.append(rod_info["digit"])
                rod_confs.append(rod_info["confidence"])
                rods_map[idx] = rod_info
                rod_details.append({
                    "rod_number": idx + 1,
                    "place": place,
                    "upper_total": 1,
                    "lower_total": 4,
                    "upper": rod_info["upper"],
                    "lower": rod_info["lower"],
                    "digit": rod_info["digit"],
                    "upper_coords": rod_info["centers"][:1],
                    "lower_coords": rod_info["centers"][1:],
                    "boxes": rod_info["boxes"],
                    "valid": True,
                })
                if rod_info["digit"] > 0:
                    active_rods.append({
                        "rod_number": idx + 1,
                        "upper": rod_info["upper"],
                        "lower": rod_info["lower"],
                        "digit": rod_info["digit"],
                    })
            calculated_number = int("".join(str(d) for d in digits)) if digits else 0
            board_size = [cal["width"], cal["height"]]
            rod_x_out = list(cal["rod_x"])
            debug_b64 = _encode_debug_image_b64(
                render_debug_image(board, bar, rod_x_out, rods_map, target_indices=list(range(len(rod_x_out))))
            )
            debug_images = {
                "original": _encode_debug_image_b64(img),
                "abacus_region": _encode_debug_image_b64(board),
                "final_labeled": debug_b64,
            }

        overall_conf = round(0.3 * roi_quality["quality_score"] + 0.7 * (sum(rod_confs) / len(rod_confs)), 3)

        if overall_conf < cal["confidence_threshold"]:
            logger.warning("Detection confidence %.3f below threshold %.3f", overall_conf, cal["confidence_threshold"])
            return {
                "status": "UNCLEAR",
                "confidence": overall_conf,
                "quality": quality,
                "roi_quality": roi_quality,
                "frame_detected": frame_found,
                "debug_image": debug_b64,
                "debug_images": debug_images,
                "rod_details": rod_details,
                "message": "Beads cannot be identified clearly.",
                "reason": f"Detection confidence {overall_conf:.2f} below threshold {cal['confidence_threshold']:.2f}.",
            }

        return {
            "status": "OK",
            "confidence": overall_conf,
            "sharpness": quality["laplacian"],
            "quality": quality,
            "roi_quality": roi_quality,
            "enhanced": quality["needs_enhancement"],
            "frame_detected": frame_found,
            "frame_corners": corners.tolist(),
            "bar_row": list(bar),
            "rod_x": rod_x_out,
            "board_size": board_size,
            "digits": digits,
            "calculated_number": calculated_number,
            "active_rod_count": len(active_rods),
            "active_rods": active_rods,
            "beads": beads,
            "rod_details": rod_details,
            "frame_overlays": build_frame_overlays(img.shape, corners, board_size, bar, rod_details),
            "debug_table": debug_table,
            "debug_image": debug_b64,
            "debug_images": debug_images,
            "message": "Image quality is good. Processing...",
        }
    except Unreadable as exc:
        logger.warning("Abacus read_detailed failed: %s", exc)
        dbg_imgs = getattr(exc, "debug_images", {})
        return {
            "status": "UNCLEAR",
            "confidence": 0.0,
            "quality": quality,
            "frame_detected": False,
            "debug_image": dbg_imgs.get("final_labeled"),
            "debug_images": dbg_imgs,
            "rod_details": getattr(exc, "rod_details", []),
            "debug_table": getattr(exc, "debug_table", []),
            "message": str(exc),
            "reason": str(exc),
        }


def detect_preview(img, calibration=None):
    """Live camera preview quality & alignment feedback."""
    cal = abacus_engine.normalize_calibration(calibration)
    q = assess_image_quality(img)
    if q["brightness"] < 28.0:
        return {
            "abacus_visible": False,
            "quality_sufficient": False,
            "quality": q,
            "sharpness": q["laplacian"],
            "confidence": 0.0,
            "guidance": "Insufficient lighting. Improve the lighting.",
        }
    if q["laplacian"] < 6.0 and q["tenengrad"] < 2500.0:
        return {
            "abacus_visible": False,
            "quality_sufficient": False,
            "quality": q,
            "sharpness": q["laplacian"],
            "confidence": 0.0,
            "guidance": "Image is blurry. Please hold the camera steady.",
        }
    try:
        corners = (order_corners(np.float32(cal["frame_bounds"]))
                   if cal.get("frame_bounds") is not None else find_frame(img))
        return {
            "abacus_visible": True,
            "quality_sufficient": True,
            "quality": q,
            "sharpness": q["laplacian"],
            "confidence": 0.88,
            "frame_corners": corners.tolist(),
            "guidance": "Image quality is good. Processing...",
        }
    except Unreadable:
        return {
            "abacus_visible": False,
            "quality_sufficient": q["quality_score"] >= 0.4,
            "quality": q,
            "sharpness": q["laplacian"],
            "confidence": 0.25,
            "guidance": "Abacus is not fully visible. Align inside the guide.",
        }
