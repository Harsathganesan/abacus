"""Board corner detection (YOLO26n-pose when trained, OpenCV contour or manual 4-tap fallback)."""
import os
# pyrefly: ignore[missing-import]
import numpy as np
import reader

POSE_WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models", "abacus_pose.pt")


def find_board_corners(img, manual_corners=None):
    """Return 4 ordered board corners [[tl], [tr], [br], [bl]] and source ('manual'|'yolo_pose'|'opencv')."""
    if manual_corners is not None and len(manual_corners) == 4:
        pts = reader.order_corners(np.float32(manual_corners))
        return pts, "manual"

    if os.path.isfile(POSE_WEIGHTS_PATH):
        try:
            # pyrefly: ignore[missing-import]
            from ultralytics import YOLO
            model = YOLO(POSE_WEIGHTS_PATH)
            preds = model.predict(img, verbose=False)
            for p in preds:
                kps = getattr(p, "keypoints", None)
                if kps is not None and len(kps.xy) > 0 and len(kps.xy[0]) >= 4:
                    pts = reader.order_corners(np.float32(kps.xy[0][:4].cpu().numpy()))
                    return pts, "yolo_pose"
        except Exception:
            pass

    corners = reader.find_frame(img)
    return corners, "opencv"


def corners_moved(prev_corners, curr_corners, tol_px=18.0):
    """Return True if camera/board moved beyond tolerance between frames."""
    if prev_corners is None or curr_corners is None:
        return True
    p1 = np.float32(prev_corners)
    p2 = np.float32(curr_corners)
    return float(np.max(np.linalg.norm(p1 - p2, axis=1))) > tol_px

