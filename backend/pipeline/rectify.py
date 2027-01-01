"""Perspective rectification and inverse warp mapping."""
# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np


def warp_board(img, corners, width=910, height=280):
    """Perspective-warp the 4 board corners into a fixed-size rectangular image."""
    src = np.float32(corners)
    dst = np.float32([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, mat, (width, height))


def inverse_warp_points(pts, corners, width=910, height=280):
    """Map points [[x, y], ...] from warped board back to original camera frame coordinates."""
    if not pts:
        return []
    src = np.float32([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])
    dst = np.float32(corners)
    m_inv = cv2.getPerspectiveTransform(src, dst)
    arr = np.float32([pts])
    out = cv2.perspectiveTransform(arr, m_inv)[0]
    return [[float(p[0]), float(p[1])] for p in out]

