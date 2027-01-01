"""Unit tests for modular pipeline (contact.py, value.py, tracker.py) using synthetic masks."""
import os
import sys

# pyrefly: ignore[missing-import]
import numpy as np
# pyrefly: ignore[missing-import]
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

# pyrefly: ignore[missing-import]
from pipeline.contact import decide_rod_states
# pyrefly: ignore[missing-import]
from pipeline.tracker import TemporalBeadTracker
# pyrefly: ignore[missing-import]
from pipeline.value import compute_abacus_value


def _mask_inst(y1, y2, x1=10, x2=50, h=280, w=100):
    m = np.zeros((h, w), dtype=np.uint8)
    m[int(y1):int(y2), int(x1):int(x2)] = 255
    return {"mask": m, "bbox": (int(x1), int(y1), int(x2), int(y2)), "confidence": 0.99}


def _build_rod_masks(digit, bar_top=70, bar_bot=85, bead_h=30):
    """Build synthetic 1-upper + 4-lower bead masks for any digit 0-9."""
    u_active = 1 if digit >= 5 else 0
    l_active = digit - 5 if digit >= 5 else digit

    # Upper bead: touching bar_top if active, else 20px away (0.67 * bead_h)
    if u_active:
        upper = [_mask_inst(bar_top - bead_h - 1, bar_top - 1)]
    else:
        upper = [_mask_inst(bar_top - bead_h - 22, bar_top - 22)]

    # Lower beads 1..4: active ones packed touching bar_bot, inactive ones 25px below
    lower = []
    cur_y = bar_bot + 1
    for i in range(4):
        if i == l_active:
            cur_y += 24  # clear gap (> 0.38 * 30 = 11.4px)
        lower.append(_mask_inst(cur_y, cur_y + bead_h))
        cur_y += bead_h + 1
    return upper, lower


@pytest.mark.parametrize("digit", list(range(10)))
def test_contact_and_value_all_digits_0_to_9(digit):
    upper, lower = _build_rod_masks(digit)
    rod = decide_rod_states(upper, lower, bar_top=70, bar_bot=85, median_bead_h=30.0)
    assert rod["status"] == "OK"
    assert rod["upper_count"] == 1
    assert rod["lower_count"] == 4
    res = compute_abacus_value({0: rod}, units_rod_idx=0)
    assert res["status"] == "OK"
    assert res["number"] == digit


def test_near_touch_between_thresholds_is_uncertain_and_rescan():
    # Gap = 9.5px with median_bead_h = 30 -> 0.317 (between touch=0.25 and apart=0.38)
    upper = [_mask_inst(70 - 30 - 20, 70 - 20)]  # clearly apart
    lower = [
        _mask_inst(85 + 9.5, 85 + 9.5 + 30),
        _mask_inst(135, 165),
        _mask_inst(166, 196),
        _mask_inst(197, 227),
    ]
    rod = decide_rod_states(upper, lower, bar_top=70, bar_bot=85, median_bead_h=30.0)
    assert rod["has_uncertain"] is True
    assert rod["lower_beads"][0]["state"] == "UNCERTAIN"
    assert rod["status"] == "RESCAN_REQUIRED"

    val = compute_abacus_value({0: rod}, units_rod_idx=0)
    assert val["status"] == "RESCAN REQUIRED"
    assert val["number"] is None


def test_missing_bead_returns_rescan_required():
    upper = [_mask_inst(18, 48)]
    lower = [_mask_inst(130, 160), _mask_inst(161, 191), _mask_inst(192, 222)]  # only 3 lower
    rod = decide_rod_states(upper, lower, bar_top=70, bar_bot=85, median_bead_h=30.0)
    assert rod["structure_valid"] is False
    assert rod["status"] == "RESCAN_REQUIRED"
    assert compute_abacus_value({0: rod}, units_rod_idx=0)["status"] == "RESCAN REQUIRED"


def test_multi_rod_value_and_units_rod_selection():
    u5, l5 = _build_rod_masks(5)
    u3, l3 = _build_rod_masks(3)
    u7, l7 = _build_rod_masks(7)
    rods = {
        0: decide_rod_states(u5, l5, 70, 85, 30.0),
        1: decide_rod_states(u3, l3, 70, 85, 30.0),
        2: decide_rod_states(u7, l7, 70, 85, 30.0),
    }
    assert compute_abacus_value(rods, units_rod_idx=2)["number"] == 537
    assert compute_abacus_value(rods, units_rod_idx=1)["number"] == 53


def test_temporal_tracker_4_of_5_smoothing():
    tr = TemporalBeadTracker(window=5, agree_count=4)
    assert tr.update("r1_u0", "INACTIVE") == "INACTIVE"
    # 3 frames ACTIVE is not enough to flip (needs 4 of 5)
    assert tr.update("r1_u0", "ACTIVE") == "INACTIVE"
    assert tr.update("r1_u0", "ACTIVE") == "INACTIVE"
    assert tr.update("r1_u0", "ACTIVE") == "INACTIVE"
    # 4th frame ACTIVE flips state
    assert tr.update("r1_u0", "ACTIVE") == "ACTIVE"


def test_reconstruct_api_on_real_and_synthetic_photos():
    import io
    import re
    # pyrefly: ignore[missing-import]
    import cv2
    import app as backend_app
    # pyrefly: ignore[missing-import]
    import synth

    fl = backend_app.create_app()
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    ref_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "reference_soroban.jpg")
    with open(ref_path, "rb") as fh:
        raw = fh.read()

    up = cl.post(
        "/api/abacus/upload",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"photo": (io.BytesIO(raw), "ref.jpg")},
    )
    assert up.status_code == 200
    assert up.get_json()["uploaded"] is True

    rec_real = cl.post(
        "/api/abacus/reconstruct",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"photo": (io.BytesIO(raw), "ref.jpg")},
    )
    assert rec_real.status_code == 200
    rj = rec_real.get_json()
    assert rj["rod_count"] == 15
    assert len(rj["rods"]) == 15
    assert rj["status"] in ("OK", "UNCLEAR")

    ok, buf = cv2.imencode(".png", synth.soroban_13rod(247))
    assert ok
    rec_ok = cl.post(
        "/api/abacus/reconstruct",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"expected_answer": "247", "photo": (io.BytesIO(buf.tobytes()), "s247.png")},
    ).get_json()
    assert rec_ok["status"] == "OK"
    assert rec_ok["calculated_number"] == 247
    assert rec_ok["verification_status"] == "CORRECT"


def test_flask_model_status_analyze_and_live_frame():
    import io
    import re
    # pyrefly: ignore[missing-import]
    import cv2
    # pyrefly: ignore[missing-import]
    import app as backend_app
    # pyrefly: ignore[missing-import]
    import synth

    fl = backend_app.create_app()
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    ms = cl.get("/api/abacus/model-status")
    assert ms.status_code == 200
    ms_json = ms.get_json()
    assert ms_json["classes"] == ["upper_bead", "lower_bead", "rod", "center_bar", "frame"]
    assert "model_version" in ms_json
    assert "segmentation" in ms_json

    ok, buf = cv2.imencode(".png", synth.soroban_13rod(247))
    assert ok
    an = cl.post(
        "/api/abacus/analyze",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"expected_answer": "247", "photo": (io.BytesIO(buf.tobytes()), "s247.png")},
    )
    assert an.status_code == 200
    an_json = an.get_json()
    assert an_json["calculated_number"] == 247
    assert an_json["verification_status"] == "CORRECT"
    assert "model_version" in an_json

    lf = cl.post(
        "/api/abacus/live-frame",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"frame_id": "f42", "expected_answer": "247", "photo": (io.BytesIO(buf.tobytes()), "s247.png")},
    )
    assert lf.status_code == 200
    lf_json = lf.get_json()
    assert lf_json["frame_id"] == "f42"
    assert lf_json["calculated_number"] == 247
    assert "original_image" not in lf_json


def test_yolo_5class_segmentation_dataset_and_config():
    # pyrefly: ignore[missing-import]
    import yolo_detector

    assert yolo_detector.YOLO_CLASSES == ["upper_bead", "lower_bead", "rod", "center_bar", "frame"]
    yaml_path = yolo_detector.ensure_dataset_structure()
    assert os.path.isfile(yaml_path)
    for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test", "raw_sessions"):
        assert os.path.isdir(os.path.join(yolo_detector.DATASET_DIR, sub))
    with open(yaml_path, "r", encoding="utf-8") as fh:
        txt = fh.read()
    assert "test: images/test" in txt
    assert "4: frame" in txt


def test_vertical_portrait_soroban_auto_orientation():
    # pyrefly: ignore[missing-import]
    import cv2
    # pyrefly: ignore[missing-import]
    import reader

    ref_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "reference_soroban.jpg")
    img = cv2.imread(ref_path)
    assert img is not None
    portrait = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    res = reader.read_detailed(portrait)
    assert res["status"] == "OK"
    assert res["calculated_number"] == 0
    assert res["confidence"] >= 0.85


@pytest.mark.parametrize("target", [0, 5, 7, 10, 100, 1000, 1234])
def test_phase1_photo_check_values(target):
    import io
    import re
    # pyrefly: ignore[missing-import]
    import cv2
    # pyrefly: ignore[missing-import]
    import app as backend_app
    # pyrefly: ignore[missing-import]
    import synth

    fl = backend_app.create_app()
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    n_rods = max(3, len(str(target)))
    ok, buf = cv2.imencode(".png", synth.soroban_13rod(target))
    assert ok
    resp = cl.post(
        "/api/vision/detect",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"expected_answer": str(target), "photo": (io.BytesIO(buf.tobytes()), f"s{target}.png")},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "OK"
    assert data["calculated_number"] == target
    assert data["verification"]["all_correct"] is True
    assert len(data["rod_details"]) == n_rods


def test_abacus_calibration_not_trained_and_size_limit():
    import io
    import re
    # pyrefly: ignore[missing-import]
    import app as backend_app

    fl = backend_app.create_app()
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    ms = cl.get("/api/abacus/model-status").get_json()
    assert ms["training_status"] == "NOT_TRAINED"
    assert ms["segmentation"]["training_status"] == "NOT_TRAINED"

    cal_get = cl.get("/api/abacus/calibration")
    assert cal_get.status_code == 200
    assert "calibration" in cal_get.get_json()

    cal_post = cl.post(
        "/api/abacus/calibrate",
        headers={"X-CSRF-Token": csrf},
        json={"min_sharpness": 24.0},
    )
    assert cal_post.status_code == 200
    assert cal_post.get_json()["calibration"]["min_sharpness"] == 24.0

    # Reset calibration so other tests keep defaults
    cl.post("/api/abacus/calibrate", headers={"X-CSRF-Token": csrf}, json={"reset": True})

    # Oversized payload (> 8 MB) is rejected cleanly
    big = io.BytesIO(b"0" * (8 * 1024 * 1024 + 10))
    ov = cl.post(
        "/api/abacus/analyze",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"photo": (big, "huge.jpg")},
    )
    assert ov.status_code == 400
    assert "maximum allowed size" in ov.get_json()["message"]




def test_reconstruct_api_on_real_and_synthetic_photos():
    import io
    import re
    # pyrefly: ignore[missing-import]
    import cv2
    import app as backend_app
    # pyrefly: ignore[missing-import]
    import synth

    fl = backend_app.create_app()
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    ref_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "reference_soroban.jpg")
    with open(ref_path, "rb") as fh:
        raw = fh.read()

    up = cl.post(
        "/api/abacus/upload",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"photo": (io.BytesIO(raw), "ref.jpg")},
    )
    assert up.status_code == 200
    assert up.get_json()["uploaded"] is True

    rec_real = cl.post(
        "/api/abacus/reconstruct",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"photo": (io.BytesIO(raw), "ref.jpg")},
    )
    assert rec_real.status_code == 200
    rj = rec_real.get_json()
    assert rj["rod_count"] == 15
    assert len(rj["rods"]) == 15
    assert rj["status"] in ("OK", "UNCLEAR")

    ok, buf = cv2.imencode(".png", synth.soroban_13rod(247))
    assert ok
    rec_ok = cl.post(
        "/api/abacus/reconstruct",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"expected_answer": "247", "photo": (io.BytesIO(buf.tobytes()), "s247.png")},
    ).get_json()
    assert rec_ok["status"] == "OK"
    assert rec_ok["calculated_number"] == 247
    assert rec_ok["verification_status"] == "CORRECT"


def test_flask_model_status_analyze_and_live_frame():
    import io
    import re
    # pyrefly: ignore[missing-import]
    import cv2
    # pyrefly: ignore[missing-import]
    import app as backend_app
    # pyrefly: ignore[missing-import]
    import synth

    fl = backend_app.create_app()
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    ms = cl.get("/api/abacus/model-status")
    assert ms.status_code == 200
    ms_json = ms.get_json()
    assert ms_json["classes"] == ["upper_bead", "lower_bead", "rod", "center_bar", "frame"]
    assert "model_version" in ms_json
    assert "segmentation" in ms_json

    ok, buf = cv2.imencode(".png", synth.soroban_13rod(247))
    assert ok
    an = cl.post(
        "/api/abacus/analyze",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"expected_answer": "247", "photo": (io.BytesIO(buf.tobytes()), "s247.png")},
    )
    assert an.status_code == 200
    an_json = an.get_json()
    assert an_json["calculated_number"] == 247
    assert an_json["verification_status"] == "CORRECT"
    assert "model_version" in an_json

    lf = cl.post(
        "/api/abacus/live-frame",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"frame_id": "f42", "expected_answer": "247", "photo": (io.BytesIO(buf.tobytes()), "s247.png")},
    )
    assert lf.status_code == 200
    lf_json = lf.get_json()
    assert lf_json["frame_id"] == "f42"
    assert lf_json["calculated_number"] == 247
    assert "original_image" not in lf_json


def test_yolo_5class_segmentation_dataset_and_config():
    # pyrefly: ignore[missing-import]
    import yolo_detector

    assert yolo_detector.YOLO_CLASSES == ["upper_bead", "lower_bead", "rod", "center_bar", "frame"]
    yaml_path = yolo_detector.ensure_dataset_structure()
    assert os.path.isfile(yaml_path)
    for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test", "raw_sessions"):
        assert os.path.isdir(os.path.join(yolo_detector.DATASET_DIR, sub))
    with open(yaml_path, "r", encoding="utf-8") as fh:
        txt = fh.read()
    assert "test: images/test" in txt
    assert "4: frame" in txt


def test_vertical_portrait_soroban_auto_orientation():
    # pyrefly: ignore[missing-import]
    import cv2
    # pyrefly: ignore[missing-import]
    import reader

    ref_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "reference_soroban.jpg")
    img = cv2.imread(ref_path)
    assert img is not None
    portrait = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    res = reader.read_detailed(portrait)
    assert res["status"] == "OK"
    assert res["calculated_number"] == 0
    assert res["confidence"] >= 0.85


@pytest.mark.parametrize("target", [0, 5, 7, 10, 100, 1000, 1234])
def test_phase1_photo_check_values(target):
    import io
    import re
    # pyrefly: ignore[missing-import]
    import cv2
    # pyrefly: ignore[missing-import]
    import app as backend_app
    # pyrefly: ignore[missing-import]
    import synth

    fl = backend_app.create_app()
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    n_rods = max(3, len(str(target)))
    ok, buf = cv2.imencode(".png", synth.soroban_13rod(target))
    assert ok
    resp = cl.post(
        "/api/vision/detect",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"expected_answer": str(target), "photo": (io.BytesIO(buf.tobytes()), f"s{target}.png")},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "OK"
    assert data["calculated_number"] == target
    assert data["verification"]["all_correct"] is True
    assert len(data["rod_details"]) == n_rods


def test_abacus_calibration_not_trained_and_size_limit():
    import io
    import re
    # pyrefly: ignore[missing-import]
    import app as backend_app

    fl = backend_app.create_app()
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    ms = cl.get("/api/abacus/model-status").get_json()
    assert ms["training_status"] == "NOT_TRAINED"
    assert ms["segmentation"]["training_status"] == "NOT_TRAINED"

    cal_get = cl.get("/api/abacus/calibration")
    assert cal_get.status_code == 200
    assert "calibration" in cal_get.get_json()

    cal_post = cl.post(
        "/api/abacus/calibrate",
        headers={"X-CSRF-Token": csrf},
        json={"min_sharpness": 24.0},
    )
    assert cal_post.status_code == 200
    assert cal_post.get_json()["calibration"]["min_sharpness"] == 24.0

    # Reset calibration so other tests keep defaults
    cl.post("/api/abacus/calibrate", headers={"X-CSRF-Token": csrf}, json={"reset": True})

    # Oversized payload (> 8 MB) is rejected cleanly
    big = io.BytesIO(b"0" * (8 * 1024 * 1024 + 10))
    ov = cl.post(
        "/api/abacus/analyze",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"photo": (big, "huge.jpg")},
    )
    assert ov.status_code == 400
    assert "maximum allowed size" in ov.get_json()["message"]



