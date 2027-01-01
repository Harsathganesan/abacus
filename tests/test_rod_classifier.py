"""Unit & API tests for the alternative CNN rod-classification Abacus pipeline."""
import io
import os
import re
import sys

import cv2
import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BACKEND = os.path.join(_ROOT, "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)


def test_board_calibration_and_rod_extraction_on_real_photo():
    from rod_classifier.board_calibrator import detect_and_calibrate_board, verify_calibration_geometry
    from rod_classifier.rod_extractor import extract_rod_crops

    ref_path = os.path.join(_ROOT, "frontend", "static", "reference_soroban.jpg")
    img = cv2.imread(ref_path)
    assert img is not None

    cal = detect_and_calibrate_board(img)
    assert cal["status"] == "OK"
    assert cal["rod_count"] == 15
    assert cal["units_rod_index"] == 8
    assert verify_calibration_geometry(cal, *cal["board_size"], cal["rod_count"]) is True
    assert verify_calibration_geometry(cal, 480, 400, 3) is False

    crops = extract_rod_crops(cal["board"], cal["rod_x_list"], tuple(cal["bar_row"]))
    assert len(crops) == 15
    assert crops[0]["crop_bgr"].shape == (256, 128, 3)
    assert crops[0]["crop_preview"].startswith("data:image/jpeg;base64,")


def test_calculator_all_10_digits_and_uncertain_handling():
    from rod_classifier.calculator import calculate_abacus_from_rod_predictions

    for digit in range(10):
        rods = [
            {"rod_number": 1, "rod_index": 0, "digit": digit, "recognition_status": "RECOGNIZED", "confidence": 0.95}
        ]
        res = calculate_abacus_from_rod_predictions(rods, units_rod_index=0)
        assert res["status"] == "RECOGNIZED"
        assert res["calculated_number"] == digit

    # Multi-rod example: 7352
    rods_7352 = [
        {"rod_number": i + 1, "rod_index": i, "digit": d, "recognition_status": "RECOGNIZED", "confidence": 0.92}
        for i, d in enumerate([7, 3, 5, 2])
    ]
    res_7352 = calculate_abacus_from_rod_predictions(rods_7352, units_rod_index=3, counted_rod_count=4)
    assert res_7352["status"] == "RECOGNIZED"
    assert res_7352["calculated_number"] == 7352

    # Uncertain rod must NOT be silently substituted
    rods_unc = [
        {"rod_number": 1, "rod_index": 0, "digit": 7, "recognition_status": "RECOGNIZED", "confidence": 0.92},
        {"rod_number": 2, "rod_index": 1, "digit": None, "recognition_status": "UNCERTAIN", "confidence": 0.41},
    ]
    res_unc = calculate_abacus_from_rod_predictions(rods_unc, units_rod_index=1)
    assert res_unc["status"] == "UNCERTAIN"
    assert res_unc["calculated_number"] is None


def test_virtual_reconstruction_preserves_states():
    from rod_classifier.reconstructor import build_virtual_reconstruction

    preds = [
        {"rod_number": 1, "digit": 7, "recognition_status": "RECOGNIZED", "confidence": 0.94},
        {"rod_number": 2, "digit": None, "recognition_status": "UNCERTAIN", "confidence": 0.35},
    ]
    rec = build_virtual_reconstruction(preds, (68, 86), (910, 280), units_rod_index=1)
    assert rec["rod_count"] == 2
    assert rec["rods"][0]["upper"][0]["state"] == "ACTIVE"
    assert rec["rods"][0]["lower"][0]["state"] == "ACTIVE"
    assert rec["rods"][0]["lower"][2]["state"] == "INACTIVE"
    assert rec["rods"][1]["upper"][0]["state"] == "UNCERTAIN"


def test_dataset_tools_session_split_and_duplicate_audit(tmp_path):
    from rod_classifier.dataset_tools import split_sessions_to_dataset, validate_and_audit_dataset

    sessions = tmp_path / "sessions"
    ds_out = tmp_path / "dataset"
    for sid, val in [("s1", 40), ("s2", 90), ("s3", 140), ("s4", 190)]:
        d = sessions / sid / "5"
        d.mkdir(parents=True)
        img = np.full((128, 64, 3), val, dtype=np.uint8)
        cv2.line(img, (0, 20), (63, 100), (255, 255, 255), 2)
        cv2.imwrite(str(d / "rod.jpg"), img)

    split_res = split_sessions_to_dataset(str(sessions), str(ds_out))
    assert split_res["copied_counts"]["train"] >= 1
    assert split_res["copied_counts"]["validation"] >= 1

    audit = validate_and_audit_dataset(str(ds_out))
    assert audit["total_images"] == 4
    assert audit["distribution"]["train"]["5"] >= 1
    assert audit["ready_for_training"] is True


def test_fastapi_rod_classifier_endpoints_and_not_trained():
    import app as backend_app

    fl = backend_app.create_app(pin="2468")
    cl = fl.test_client()
    html = cl.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    ms = cl.get("/api/abacus/model-status").get_json()
    assert ms["rod_classifier"]["training_status"] == "NOT_TRAINED"

    mm = cl.get("/api/abacus/model-metrics").get_json()
    assert mm["training_status"] == "NOT_TRAINED"

    ref_path = os.path.join(_ROOT, "frontend", "static", "reference_soroban.jpg")
    with open(ref_path, "rb") as fh:
        raw = fh.read()
    resp = cl.post(
        "/api/abacus/classify-rods",
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
        data={"expected_answer": "0", "photo": (io.BytesIO(raw), "ref.jpg")},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["training_status"] == "NOT_TRAINED"
    assert body["rod_count"] == 15
    assert len(body["rods"]) == 15
    assert body["debug_images"]["original_with_boundary"].startswith("data:image/jpeg;base64,")

    # Login as teacher and confirm result
    cl.post("/login", data={"csrf": csrf, "pin": "2468"})
    csrf2 = re.search(r'name="csrf-token" content="([^"]+)"', cl.get("/checking").get_data(as_text=True)).group(1)
    conf = cl.post(
        "/api/abacus/confirm-result",
        headers={"X-CSRF-Token": csrf2},
        json={
            "expected_answer": 0,
            "detected_answer": None,
            "confirmed_answer": 0,
            "per_rod_predictions": [],
            "confidence_scores": [0.0],
            "recognition_status": "UNCERTAIN",
            "model_version": "NOT_TRAINED",
            "calibration_version": body["calibration_version"],
        },
    )
    assert conf.status_code == 201
    assert conf.get_json()["saved"] is True

