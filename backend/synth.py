"""Draws a three-rod abacus (1 upper and 4 lower beads) for testing."""
import cv2
import numpy as np

import config

W, H = config.WIDTH, config.HEIGHT
BAR_TOP, BAR_BOTTOM = 112, 128
FRAME = 14
BEAD_W, BH = 96, config.BEAD_H


def bead(img, x, top, colour):
    """A bicone bead drawn as a six-sided shape."""
    pts = np.array([(x - BEAD_W // 2, top + BH // 2), (x - 22, top), (x + 22, top),
                    (x + BEAD_W // 2, top + BH // 2), (x + 22, top + BH - 1),
                    (x - 22, top + BH - 1)])
    cv2.fillPoly(img, [pts], colour, cv2.LINE_AA)


def bead_tops(digit):
    """Top row of the upper bead and of the four lower beads for one digit."""
    upper_on, lower_on = divmod(digit, 5)
    upper = BAR_TOP - BH if upper_on else FRAME
    lower = [BAR_BOTTOM + i * BH for i in range(lower_on)]
    lower += [H - FRAME - (4 - i) * BH for i in range(lower_on, 4)]
    return upper, lower


def abacus(value, colour=(35, 90, 170), stray=None):
    """Front view of the abacus. stray=(rod, pixels) leaves a bead half pushed."""
    img = np.full((H, W, 3), (205, 220, 228), np.uint8)
    for x in config.ROD_X:
        cv2.line(img, (x, 0), (x, H), (150, 150, 150), 7)
    for rod, (x, digit) in enumerate(zip(config.ROD_X, "%03d" % value)):
        upper, lower = bead_tops(int(digit))
        if stray and stray[0] == rod:
            upper += stray[1] if upper == FRAME else -stray[1]
        for top in [upper] + lower:
            bead(img, x, top, colour)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (30, 30, 30), FRAME * 2 - 1)
    cv2.rectangle(img, (0, BAR_TOP), (W - 1, BAR_BOTTOM - 1), (30, 30, 30), -1)
    return img


def soroban_13rod(value):
    """Draw a 13-rod black-frame, orange-bead physical-style soroban reference image."""
    total_rods = 13
    rw, rh = 910, 280
    frame = 14
    bar_top, bar_bot = 82, 95
    bw, bh = 54, 24
    spacing = (rw - 2 * frame) // total_rods

    img = np.full((rh, rw, 3), (255, 255, 255), np.uint8)
    s = f"{value:03d}" if value <= 999 else str(value)
    center_idx = total_rods // 2  # rod 6 (middle rod) = Ones; places go left
    digits = [0] * total_rods
    start_idx = max(0, center_idx - len(s) + 1)
    for offset, ch in enumerate(s[-(center_idx + 1):]):
        digits[start_idx + offset] = int(ch)

    for i, digit in enumerate(digits):
        x = frame + int((i + 0.5) * spacing)
        cv2.line(img, (x, frame), (x, rh - frame), (195, 215, 232), 6)  # cream wooden rod
        upper_on, lower_on = divmod(digit, 5)
        u_top = bar_top - bh if upper_on else frame
        l_tops = [bar_bot + j * bh for j in range(lower_on)]
        l_tops += [rh - frame - (4 - j) * bh for j in range(lower_on, 4)]
        for top in [u_top] + l_tops:
            pts = np.array([
                (x - bw // 2, top + bh // 2), (x - 14, top), (x + 14, top),
                (x + bw // 2, top + bh // 2), (x + 14, top + bh - 1), (x - 14, top + bh - 1),
            ])
            cv2.fillPoly(img, [pts], (31, 107, 217), cv2.LINE_AA)  # orange-brown in BGR
            cv2.polylines(img, [pts], True, (15, 55, 115), 1, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (rw - 1, rh - 1), (24, 24, 24), frame * 2 - 1)
    cv2.rectangle(img, (0, bar_top), (rw - 1, bar_bot), (20, 20, 20), -1)
    for i in range(total_rods):
        if (i - center_idx) % 3 == 0:
            x = frame + int((i + 0.5) * spacing)
            cv2.circle(img, (x, (bar_top + bar_bot) // 2), 4 if i == center_idx else 3, (20, 25, 230), -1)
    return img


def photograph(value, seed=0, condition="normal", **options):
    """Place the abacus on a table and imitate a camera picture."""
    rng = np.random.default_rng(seed)
    if condition == "pale":  # light wooden beads
        options["colour"] = (140, 180, 210)
    board = abacus(value, **options)
    canvas = np.full((520, 640, 3), (215, 215, 210), np.uint8)
    corners = np.float32([(0, 0), (W, 0), (W, H), (0, H)])
    base = corners + (80, 60)
    jitter = {"tilted": 28, "normal": 4}.get(condition, 4)
    target = np.float32(base + rng.uniform(-jitter, jitter, (4, 2)))
    matrix = cv2.getPerspectiveTransform(corners, target)
    warped = cv2.warpPerspective(board, matrix, (640, 520))
    inside = cv2.warpPerspective(np.full((H, W), 255, np.uint8), matrix, (640, 520))
    canvas[inside > 127] = warped[inside > 127]
    img = canvas.astype(np.float32) * rng.uniform(0.85, 1.05)
    if condition == "glare":  # a bright reflection somewhere on the abacus
        yy, xx = np.mgrid[0:520, 0:640]
        cx, cy = rng.uniform(150, 490), rng.uniform(110, 410)
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 45.0 ** 2))
        img += (255 - img) * spot[:, :, None] * 0.9
    if condition == "dim":
        img *= rng.uniform(0.35, 0.55)
    img += rng.normal(0, 14 if condition == "noisy" else 3, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if condition == "blurred":
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(3, 6))
    if condition == "hand":  # a skin-coloured shape reaching over one rod
        x = 80 + config.ROD_X[rng.integers(3)] + int(rng.integers(-25, 26))
        y = int(rng.integers(150, 400))
        cv2.ellipse(img, (x, y + 90), (42, 150), int(rng.integers(-20, 21)),
                    0, 360, (105, 140, 200), -1, cv2.LINE_AA)
    return img
