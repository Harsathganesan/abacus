"""Comprehensive tests for abacus verification engine, CV pipeline, and APIs."""
import io
import os
import re
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "backend"))
os.environ["DATA_DIR"] = tempfile.mkdtemp()

# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np
# pyrefly: ignore[missing-import]
import pytest

# pyrefly: ignore[missing-import]
import abacus_engine
# pyrefly: ignore[missing-import]
import database as db
# pyrefly: ignore[missing-import]
import reader
# pyrefly: ignore[missing-import]
import synth
from app import create_app


# ------------------------------------------------------------------
# 1. Numerical conversion & verification engine tests
# ------------------------------------------------------------------

@pytest.mark.parametrize("digit,upper,lower", [
    (0, 0, 0),
    (1, 0, 1),
    (4, 0, 4),
    (5, 1, 0),
    (7, 1, 2),
    (9, 1, 4),
])
def test_digit_to_beads(digit, upper, lower):
    res = abacus_engine.digit_to_beads(digit)
    assert res["upper"] == upper
    assert res["lower"] == lower


@pytest.mark.parametrize("value,expected", [
    (125, {"hundreds": (0, 1), "tens": (0, 2), "ones": (1, 0)}),
    (247, {"hundreds": (0, 2), "tens": (0, 4), "ones": (1, 2)}),
    (375, {"hundreds": (0, 3), "tens": (1, 2), "ones": (1, 0)}),
    (509, {"hundreds": (1, 0), "tens": (0, 0), "ones": (1, 4)}),
    (999, {"hundreds": (1, 4), "tens": (1, 4), "ones": (1, 4)}),
])
def test_complete_numbers_conversion(value, expected):
    beads = abacus_engine.number_to_beads(value)
    for place, (u, l) in expected.items():
        assert (beads[place]["upper"], beads[place]["lower"]) == (u, l)


def test_verification_exact_match():
    exp = abacus_engine.number_to_beads(247)
    det = abacus_engine.number_to_beads(247)
    res = abacus_engine.verify_configuration(exp, det)
    assert res["overall_status"] == "CORRECT"
    assert res["all_correct"] is True
    assert res["score"] == 100
    assert all(r["correct"] for r in res["rods"])


def test_verification_extra_lower_bead():
    # Expected: H U0 L2, T U1 L2, O U1 L0 (275)
    # Detected: H U0 L2, T U1 L2, O U1 L1 (276)
    exp = abacus_engine.number_to_beads(275)
    det = abacus_engine.number_to_beads(276)
    res = abacus_engine.verify_configuration(exp, det)
    assert res["overall_status"] == "WRONG"
    assert res["all_correct"] is False
    assert res["rods"][0]["correct"] is True
    assert res["rods"][1]["correct"] is True
    assert res["rods"][2]["correct"] is False
    assert "Ones place" in res["rods"][2]["message"]
    assert "Extra active lower bead" in res["rods"][2]["message"]


def test_verification_missing_bead_and_wrong_upper():
    exp = abacus_engine.number_to_beads(509)  # H: U1 L0, T: U0 L0, O: U1 L4
    det = abacus_engine.number_to_beads(407)  # H: U0 L4, T: U0 L0, O: U1 L2
    res = abacus_engine.verify_configuration(exp, det)
    assert res["overall_status"] == "WRONG"
    assert "Missing active upper bead" in res["rods"][0]["message"]
    assert res["rods"][1]["correct"] is True
    assert "Missing 2 active lower beads" in res["rods"][2]["message"]


# ------------------------------------------------------------------
# 2. Computer vision pipeline tests
# ------------------------------------------------------------------

@pytest.mark.parametrize("value", [125, 247, 375, 509, 999])
def test_cv_reads_complete_numbers(value):
    img = synth.photograph(value, seed=10)
    res = reader.read_detailed(img)
    assert res["status"] == "OK"
    assert int("".join(map(str, res["digits"]))) == value
    assert res["confidence"] >= 0.65


def test_cv_tilted_and_dim_conditions():
    for cond in ("tilted", "dim"):
        img = synth.photograph(247, seed=11, condition=cond)
        res = reader.read_detailed(img)
        assert res["status"] == "OK"
        assert res["digits"] == [2, 4, 7]


def test_cv_unclear_blurred_and_hidden_not_marked_wrong():
    blurred = cv2.GaussianBlur(synth.photograph(375, seed=3), (0, 0), 6)
    res_blur = reader.read_detailed(blurred)
    assert res_blur["status"] == "UNCLEAR"
    assert "Image is blurry" in res_blur["message"]

    # Partially hidden beads (cropped)
    cropped = synth.photograph(375, seed=3)[:220, :]
    res_crop = reader.read_detailed(cropped)
    assert res_crop["status"] == "UNCLEAR"


def test_cv_different_abacus_size_with_custom_calibration():
    # Scale an abacus image by 1.25x and pass matching calibration
    board = synth.abacus(509)
    scaled = cv2.resize(board, (600, 500), interpolation=cv2.INTER_AREA)
    # Place on a light canvas so find_frame detects outer dark frame
    canvas = np.full((620, 760, 3), (215, 215, 210), np.uint8)
    canvas[60:560, 80:680] = scaled
    cal = {
        "width": 600,
        "height": 500,
        "rod_x": [100, 300, 500],
        "bar_range": [100, 225],
        "bead_h": 45,
        "bead_w": 120,
    }
    res = reader.read_detailed(canvas, cal)
    assert res["status"] == "OK"
    assert res["digits"] == [5, 0, 9]


def test_preview_guidance():
    vis = reader.detect_preview(synth.photograph(125, seed=1))
    assert vis["abacus_visible"] is True
    blank = np.full((480, 640, 3), 220, np.uint8)
    no_vis = reader.detect_preview(blank)
    assert no_vis["abacus_visible"] is False


# ------------------------------------------------------------------
# 3. End-to-end API & role permission tests
# ------------------------------------------------------------------

@pytest.fixture
def client():
    return create_app(pin="2468").test_client()


def get_csrf(c, url="/login"):
    page = c.get(url).get_data(as_text=True)
    return re.search(r'name="csrf-token" content="(\w+)"', page).group(1)


def teacher_login(c):
    csrf = get_csrf(c, "/login")
    c.post("/login", data={"csrf": csrf, "pin": "2468"})
    return get_csrf(c, "/assessments")


def png_bytes(value, condition="normal"):
    return cv2.imencode(".png", synth.photograph(value, seed=5, condition=condition))[1].tobytes()


def test_teacher_role_required_for_assessment_apis(client):
    assert client.get("/api/assessments").status_code == 401
    assert client.get("/api/dashboard").status_code == 401


def test_full_teacher_to_student_workflow(client):
    csrf = teacher_login(client)
    hdrs = {"X-CSRF-Token": csrf}

    # Create & assign assessment for 247
    r = client.post("/api/assessments", headers=hdrs, json={
        "answer": 247,
        "question_text": "125 + 122 = ?",
        "difficulty": "medium",
        "student_id": 1,
    })
    assert r.status_code == 201
    aid = r.get_json()["id"]

    # Student fetches assigned assessments
    sr = client.get("/api/student/assessments?student_id=1")
    assert sr.status_code == 200
    items = sr.get_json()["assessments"]
    assert any(it["assessment_id"] == aid for it in items)
    assignment_id = next(it["assignment_id"] for it in items if it["assessment_id"] == aid)

    # 1. Unclear photo must return UNCLEAR and NOT record an attempt
    before_count = db.query_one("SELECT COUNT(*) AS n FROM assessment_attempts")["n"]
    res_unclear = client.post(
        "/api/verify",
        headers=hdrs,
        content_type="multipart/form-data",
        data={
            "assessment_id": aid,
            "assignment_id": assignment_id,
            "student_id": 1,
            "photo": (io.BytesIO(png_bytes(247, condition="blurred")), "blur.png"),
        },
    ).get_json()
    assert res_unclear["status"] == "UNCLEAR"
    assert db.query_one("SELECT COUNT(*) AS n FROM assessment_attempts")["n"] == before_count

    # 2. Wrong arrangement (248 instead of 247) -> WRONG with Ones error
    res_wrong = client.post(
        "/api/verify",
        headers=hdrs,
        content_type="multipart/form-data",
        data={
            "assessment_id": aid,
            "assignment_id": assignment_id,
            "student_id": 1,
            "photo": (io.BytesIO(png_bytes(248)), "wrong.png"),
        },
    ).get_json()
    assert res_wrong["status"] == "VERIFIED"
    assert res_wrong["verification"]["overall_status"] == "WRONG"
    assert "Ones place" in res_wrong["verification"]["summary"]

    # 3. Correct arrangement (247) -> CORRECT & marks assignment completed
    res_ok = client.post(
        "/api/verify",
        headers=hdrs,
        content_type="multipart/form-data",
        data={
            "assessment_id": aid,
            "assignment_id": assignment_id,
            "student_id": 1,
            "photo": (io.BytesIO(png_bytes(247)), "ok.png"),
        },
    ).get_json()
    assert res_ok["status"] == "VERIFIED"
    assert res_ok["verification"]["overall_status"] == "CORRECT"
    assert res_ok["attempt_number"] == 2

    # Teacher dashboard reflects attempts and place-wise errors
    dash = client.get("/api/dashboard").get_json()
    assert dash["totals"]["correct_attempts"] >= 1
    assert dash["totals"]["incorrect_attempts"] >= 1
    assert dash["place_errors"]["ones_errors"] >= 1

    # Teacher can update and delete assessment
    upd = client.put(f"/api/assessments/{aid}", headers=hdrs, json={"answer": 375})
    assert upd.status_code == 200
    assert upd.get_json()["expected_configuration"]["tens"]["upper"] == 1

    dlt = client.delete(f"/api/assessments/{aid}", headers=hdrs)
    assert dlt.status_code == 200


def test_calibration_api_roundtrip(client):
    csrf = get_csrf(client, "/calibration")
    hdrs = {"X-CSRF-Token": csrf}
    save = client.post("/api/calibration", headers=hdrs, json={
        "calibration": {"min_sharpness": 35.0, "confidence_threshold": 0.6}
    })
    assert save.status_code == 200
    assert save.get_json()["calibration"]["min_sharpness"] == 35.0

    reset = client.post("/api/calibration", headers=hdrs, json={"reset": True})
    assert reset.status_code == 200
    assert reset.get_json()["calibration"]["min_sharpness"] == 8.0


def test_cv_reads_digital_abacus_directly():
    res = reader.read_detailed(synth.abacus(247))
    assert res["status"] == "OK"
    assert res["digits"] == [2, 4, 7]


def test_unified_login_auto_sum_assign_all_and_students_module(client):
    # Main page is login page
    home = client.get("/")
    assert home.status_code == 200
    assert "Student" in home.get_data(as_text=True)
    assert "Teacher" in home.get_data(as_text=True)

    # Students page requires teacher login
    assert client.get("/students").status_code == 302

    csrf = teacher_login(client)
    hdrs = {"X-CSRF-Token": csrf}

    # Auto-calculate sum from question text
    ev = client.post("/api/evaluate-question", headers=hdrs, json={"question": "125 + 122"})
    assert ev.status_code == 200
    assert ev.get_json()["answer"] == 247

    # Create & assign to ALL students
    r = client.post("/api/assessments", headers=hdrs, json={
        "answer": 247,
        "question_text": "125 + 122",
        "difficulty": "easy",
        "assign_all": True,
    })
    assert r.status_code == 201
    aid = r.get_json()["id"]

    # Teacher Students module loads
    sp = client.get("/students")
    assert sp.status_code == 200
    assert "Students Management" in sp.get_data(as_text=True)

    # Teacher registers Karthik with DOB, logs out, then Karthik logs in with Name + DOB
    client.post("/api/students", headers=hdrs, json={"name": "Karthik", "dob": "2015-05-10"})
    client.post("/logout", data={"csrf": csrf})
    sc = get_csrf(client, "/")
    sl = client.post("/student-login", data={"csrf": sc, "student_name": "Karthik", "dob": "2015-05-10"})
    assert sl.status_code == 302
    assert "/student/dashboard" in sl.headers["Location"]


def test_infinite_digit_sums_supported(client):
    csrf = teacher_login(client)
    hdrs = {"X-CSRF-Token": csrf}

    ev = client.post("/api/evaluate-question", headers=hdrs, json={"question": "1250 + 3400"})
    assert ev.status_code == 200
    data = ev.get_json()
    assert data["answer"] == 4650
    assert list(data["expected"].keys()) == ["thousands", "hundreds", "tens", "ones"]
    assert data["expected"]["thousands"]["digit"] == 4

    r = client.post("/api/assessments", headers=hdrs, json={
        "answer": 54321,
        "question_text": "50000 + 4321",
        "difficulty": "medium",
        "assign_all": True,
    })
    assert r.status_code == 201
    assert r.get_json()["answer"] == 54321

    assert client.get("/student/dashboard").status_code == 200
    aid = None
    assert client.get(f"/student/solve/{aid}").status_code == 200
    assert client.get("/student/profile").status_code == 200
    # Existing students (e.g. student_id=1) also see the sum assigned to all
    sr = client.get("/api/student/assessments?student_id=1").get_json()["assessments"]
    assert any(it["assessment_id"] == aid for it in sr)


def test_ai_generate_sum_and_checking_history_pages(client):
    csrf = teacher_login(client)
    hdrs = {"X-CSRF-Token": csrf}

    for diff, lo, hi in [("easy", 1, 99), ("medium", 50, 499), ("hard", 200, 999)]:
        res = client.post("/api/ai-generate-sum", headers=hdrs, json={"difficulty": diff})
        assert res.status_code == 200
        data = res.get_json()
        assert lo <= data["answer"] <= hi
        assert data["difficulty"] == diff
        assert "expected" in data

    assert client.get("/checking").status_code == 200
    assert client.get("/history").status_code == 200


def test_teacher_register_and_student_dob_login(client):
    csrf = get_csrf(client, "/")
    reg = client.post("/teacher-register", data={
        "csrf": csrf,
        "username": "Priya",
        "email": "priya@school.edu",
        "password": "secret123",
    })
    assert reg.status_code == 302
    assert "/dashboard" in reg.headers["Location"]

    # Sign out and sign back in with email + password
    c2 = get_csrf(client, "/dashboard")
    client.post("/logout", data={"csrf": c2})
    c3 = get_csrf(client, "/")
    lin = client.post("/login", data={
        "csrf": c3,
        "identifier": "priya@school.edu",
        "password": "secret123",
    })
    assert lin.status_code == 302
    assert "/dashboard" in lin.headers["Location"]

    # Teacher registers Vikram with DOB, then Vikram logs in with username + dob
    ch = get_csrf(client, "/students")
    client.post("/api/students", headers={"X-CSRF-Token": ch}, json={"name": "Vikram", "dob": "2015-06-14"})
    client.post("/logout", data={"csrf": ch})
    c4 = get_csrf(client, "/")
    sl = client.post("/student-login", data={
        "csrf": c4,
        "student_name": "Vikram",
        "dob": "2015-06-14",
    })
    assert sl.status_code == 302
    assert "/student/dashboard" in sl.headers["Location"]

    # Unregistered student cannot log in
    client.post("/logout", data={"csrf": get_csrf(client, "/student/dashboard")})
    c5 = get_csrf(client, "/")
    bad_sl = client.post("/student-login", data={"csrf": c5, "student_name": "Unknown", "dob": "2015-01-01"})
    assert bad_sl.status_code == 302
    assert "/login" in bad_sl.headers["Location"]


def test_reference_abacus_png_and_teacher_reverify(client):
    csrf = teacher_login(client)
    hdrs = {"X-CSRF-Token": csrf}

    # Reference abacus PNG endpoint
    ref = client.get("/api/reference-abacus/247.png")
    assert ref.status_code == 200
    assert ref.mimetype == "image/png"
    assert ref.data[:4] == b"\x89PNG"

    # Create assessment & submit with student_answer
    r = client.post("/api/assessments", headers=hdrs, json={
        "answer": 247, "question_text": "125 + 122", "difficulty": "medium", "student_id": 1,
    })
    aid = r.get_json()["id"]
    ver = client.post(
        "/api/verify",
        headers=hdrs,
        content_type="multipart/form-data",
        data={
            "assessment_id": aid,
            "student_id": 1,
            "student_answer": "247",
            "photo": (io.BytesIO(png_bytes(247, condition="tilted")), "tilted.png"),
        },
    ).get_json()
    assert ver["status"] == "VERIFIED"
    assert ver["student_answer"] == "247"
    assert ver["verification"]["overall_status"] == "CORRECT"

    sub_id = db.query_one("SELECT MAX(id) AS n FROM assessment_attempts")["n"]
    detail_page = client.get(f"/history/submission/{sub_id}")
    assert detail_page.status_code == 200
    html = detail_page.get_data(as_text=True)
    assert "Reference Abacus" in html
    assert "Rod-by-Rod Bead Comparison" in html

    # Teacher re-verifies stored image
    reverify = client.post(f"/api/submissions/{sub_id}/verify", headers=hdrs)
    assert reverify.status_code == 200
    assert reverify.get_json()["verification"]["overall_status"] == "CORRECT"


def test_13rod_soroban_detection():
    for val, expected_digits in [
        (0, [0, 0, 0]),
        (1, [0, 0, 1]),
        (2, [0, 0, 2]),
        (3, [0, 0, 3]),
        (4, [0, 0, 4]),
        (5, [0, 0, 5]),
        (6, [0, 0, 6]),
        (9, [0, 0, 9]),
        (247, [2, 4, 7]),
        (736, [7, 3, 6]),
    ]:
        res = reader.read_detailed(synth.soroban_13rod(val), num_rods=3)
        assert res["status"] == "OK", f"Failed on {val}: {res}"
        assert res["digits"] == expected_digits

    res4 = reader.read_detailed(synth.soroban_13rod(1247), num_rods=4)
    assert res4["status"] == "OK"
    assert res4["digits"] == [1, 2, 4, 7]


def test_quality_enhancement_slight_blur_low_light_and_resolutions():
    # Slightly blurred image is enhanced & detected
    slight_blur = cv2.GaussianBlur(synth.photograph(247, seed=7), (0, 0), 1.5)
    res_slight = reader.read_detailed(slight_blur)
    assert res_slight["status"] == "OK"
    assert res_slight["digits"] == [2, 4, 7]
    assert "quality" in res_slight and "tenengrad" in res_slight["quality"]

    # Very dark image returns specific lighting message
    dark = np.full((480, 640, 3), 10, np.uint8)
    res_dark = reader.read_detailed(dark)
    assert res_dark["status"] == "UNCLEAR"
    assert "Insufficient lighting" in res_dark["message"]

    # Too small resolution returns move closer message
    tiny = np.full((100, 120, 3), 180, np.uint8)
    res_tiny = reader.read_detailed(tiny)
    assert res_tiny["status"] == "UNCLEAR"
    assert "move the camera closer" in res_tiny["message"]

    # Different higher camera resolution works
    hi_res = cv2.resize(synth.photograph(375, seed=8), (1280, 1040))
    res_hi = reader.read_detailed(hi_res)
    assert res_hi["status"] == "OK"
    assert res_hi["digits"] == [3, 7, 5]


def test_infinite_digit_sums_supported(client):
    csrf = teacher_login(client)
    hdrs = {"X-CSRF-Token": csrf}

    ev = client.post("/api/evaluate-question", headers=hdrs, json={"question": "1250 + 3400"})
    assert ev.status_code == 200
    data = ev.get_json()
    assert data["answer"] == 4650
    assert list(data["expected"].keys()) == ["thousands", "hundreds", "tens", "ones"]
    assert data["expected"]["thousands"]["digit"] == 4

    r = client.post("/api/assessments", headers=hdrs, json={
        "answer": 54321,
        "question_text": "50000 + 4321",
        "difficulty": "medium",
        "assign_all": True,
    })
    assert r.status_code == 201
    assert r.get_json()["answer"] == 54321


def test_real_uploaded_soroban_photograph_and_debug_image(client):
    ref_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "reference_soroban.jpg")
    img = cv2.imread(ref_path)
    assert img is not None

    res = reader.read_detailed(img, num_rods=3)
    assert res["status"] == "OK"
    assert res["frame_detected"] is True
    assert res["digits"] == [0, 0, 0]
    for place in ("hundreds", "tens", "ones"):
        assert res["beads"][place]["upper_total"] >= 1
        assert res["beads"][place]["lower_total"] >= 1
    assert res["debug_image"].startswith("data:image/jpeg;base64,")
    assert set(res["debug_images"].keys()) == {
        "original", "abacus_region", "upper_deck", "lower_deck", "final_labeled",
        "hsv_mask", "lab_mask", "threshold_mask",
    }
    assert len(res["rod_details"]) == 3
    for r in res["rod_details"]:
        assert r["upper_total"] >= 1 and r["lower_total"] >= 1
        assert len(r["upper_coords"]) >= 1 and len(r["lower_coords"]) >= 1

    csrf = teacher_login(client)
    with open(ref_path, "rb") as fh:
        resp = client.post(
            "/api/vision/detect",
            headers={"X-CSRF-Token": csrf},
            content_type="multipart/form-data",
            data={"photo": (io.BytesIO(fh.read()), "reference_soroban.jpg")},
        )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "OK"
    assert body["digits"] == [0, 0, 0]
    assert body["uploaded_image"].startswith("data:image/jpeg;base64,")
    assert body["debug_image"].startswith("data:image/jpeg;base64,")
    assert "bar_line" in body["frame_overlays"]
    assert isinstance(body["frame_overlays"]["active_boxes"], list)
    assert isinstance(body["frame_overlays"]["uncertain_boxes"], list)


def test_exif_orientation_decoding():
    # pyrefly: ignore[missing-import]
    from PIL import Image
    import app as backend_app

    # Landscape 200x100 image tagged with EXIF Orientation 6 (Rotate 90 CW -> 100x200 portrait)
    pil_img = Image.new("RGB", (200, 100), color=(255, 120, 40))
    exif = pil_img.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", exif=exif)

    decoded = backend_app._decode_bytes(buf.getvalue(), source="exif_test.jpg")
    h, w = decoded.shape[:2]
    assert h == 200 and w == 100


def test_calculate_from_rods_and_evaluate():
    calc = abacus_engine.calculate_from_rods([
        {"place": "ones", "upper": 1, "lower": 2},
        {"place": "tens", "upper": 0, "lower": 3},
        {"place": "hundreds", "upper": 1, "lower": 0},
    ])
    assert calc["number"] == 537
    assert calc["places"]["ones"]["digit"] == 7
    assert calc["places"]["tens"]["digit"] == 3
    assert calc["places"]["hundreds"]["digit"] == 5

    assert abacus_engine.evaluate_answer(537, 537, status="OK")["status"] == "CORRECT"
    assert abacus_engine.evaluate_answer(537, 538, status="OK")["status"] == "INCORRECT"
    assert abacus_engine.evaluate_answer(537, None, status="UNCLEAR")["status"] == "UNCLEAR"


def test_yolo_pipeline_status_dataset_and_opencv_baseline(tmp_path):
    # pyrefly: ignore[missing-import]
    import yolo_detector

    status = yolo_detector.get_model_status(str(tmp_path / "missing.pt"))
    assert status["model_loaded"] is False
    assert status["model_status"] == "pending_training"
    assert status["detection_mode"] == "opencv_baseline"

    yaml_path = yolo_detector.ensure_dataset_structure()
    assert os.path.isfile(yaml_path)

    ref_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "reference_soroban.jpg")
    img = cv2.imread(ref_path)
    det = yolo_detector.detect_abacus_and_beads(img, num_rods=3, weights_path=str(tmp_path / "missing.pt"))
    assert det["status"] == "OK"
    assert det["detection_mode"] == "opencv_baseline"
    assert det["yolo_status"] == "pending_training"
    assert det["digits"] == [0, 0, 0]


def test_brainygo_full_api_workflow(client):
    csrf = teacher_login(client)
    hdrs = {"X-CSRF-Token": csrf}

    # 1. Create assessment with title + multiple questions
    r = client.post("/api/assessment/create", headers=hdrs, json={
        "title": "Midterm Abacus",
        "difficulty": "medium",
        "assign_all": True,
        "questions": [
            {"question_text": "200 + 47", "answer": 247},
            {"question_text": "500 + 37", "answer": 537},
        ],
    })
    assert r.status_code == 201
    created = r.get_json()["created"]
    assert len(created) == 2
    aid = created[0]["id"]

    # 2. Calculate endpoint
    calc = client.post("/api/abacus/calculate", headers=hdrs, json={
        "rods": [
            {"place": "ones", "upper": 1, "lower": 2},
            {"place": "tens", "upper": 0, "lower": 3},
            {"place": "hundreds", "upper": 1, "lower": 0},
        ]
    }).get_json()
    assert calc["number"] == 537

    # 3. Evaluate endpoint (UNCLEAR never classified as INCORRECT)
    ev = client.post("/api/assessment/evaluate", headers=hdrs, json={
        "expected_answer": 537, "detected_answer": None, "status": "UNCLEAR", "confidence": 0.2
    }).get_json()
    assert ev["status"] == "UNCLEAR"

    # 4. Detect endpoint
    det = client.post(
        "/api/abacus/detect",
        headers=hdrs,
        content_type="multipart/form-data",
        data={"photo": (io.BytesIO(png_bytes(247)), "abacus.png")},
    ).get_json()
    assert det["status"] == "OK"
    assert det["digits"] == [2, 4, 7]

    # 5. Teacher scans student's physical abacus (correct + incorrect)
    scan_ok = client.post(
        f"/api/assessment/{aid}/scan",
        headers=hdrs,
        content_type="multipart/form-data",
        data={"student_name": "Meena", "photo": (io.BytesIO(png_bytes(247)), "ok.png")},
    ).get_json()
    assert scan_ok["status"] == "CORRECT"
    assert scan_ok["detected_answer"] == 247

    scan_bad = client.post(
        f"/api/assessment/{aid}/scan",
        headers=hdrs,
        content_type="multipart/form-data",
        data={"student_name": "Meena", "photo": (io.BytesIO(png_bytes(248)), "bad.png")},
    ).get_json()
    assert scan_bad["status"] == "INCORRECT"
    assert scan_bad["detected_answer"] == 248

    # 6. Results & history endpoints
    res = client.get(f"/api/assessment/{aid}/results").get_json()
    assert len(res["results"]) == 2
    hist = client.get("/api/assessment/history").get_json()
    assert len(hist["assessments"]) >= 2
    assert hist["yolo"]["model_status"] == "pending_training"


def test_virtual_abacus_student_submission_and_teacher_verify(client):
    csrf = teacher_login(client)
    hdrs = {"X-CSRF-Token": csrf}

    # Register student with DOB so student login succeeds
    s_resp = client.post("/api/students", headers=hdrs, json={"name": "Karthik", "dob": "2015-05-10"})
    s_json = s_resp.get_json()
    sid = s_json.get("id") or s_json["student"]["id"]

    # Teacher creates assessment
    r = client.post("/api/assessments", headers=hdrs, json={
        "question_text": "200 + 47",
        "answer": 247,
        "difficulty": "medium",
        "assign_all": True,
    })
    assert r.status_code == 201
    aid = r.get_json()["id"]

    # Student logs in and opens virtual solve page
    client.post("/logout", data={"csrf": csrf})
    sc = get_csrf(client, "/")
    sl = client.post("/student-login", data={"csrf": sc, "student_name": "Karthik", "dob": "2015-05-10"})
    assert sl.status_code == 302
    solve_page = client.get(f"/student/solve/{aid}")
    assert solve_page.status_code == 200
    html = solve_page.get_data(as_text=True)
    assert "Virtual Abacus" in html
    assert "thousands" in html
    assert "upload-photo" not in html

    # Student submits virtual bead configuration
    ver = client.post("/api/verify", headers={"X-CSRF-Token": sc}, json={
        "assessment_id": aid,
        "student_id": sid,
        "student_answer": "247",
        "beads": {
            "hundreds": {"upper": 0, "lower": 2},
            "tens": {"upper": 0, "lower": 4},
            "ones": {"upper": 1, "lower": 2},
        },
    }).get_json()
    assert ver["status"] == "VERIFIED"
    assert ver["mode"] == "virtual"
    assert ver["verification"]["overall_status"] == "CORRECT"

    subs_page = client.get("/student/submissions")
    assert subs_page.status_code == 200
    assert "My Submissions" in subs_page.get_data(as_text=True)

    # Teacher views verified submission in history detail
    sub_id = db.query_one("SELECT MAX(id) AS n FROM assessment_attempts")["n"]
    teacher_login(client)
    detail = client.get(f"/history/submission/{sub_id}")
    assert detail.status_code == 200
    assert "CORRECT!" in detail.get_data(as_text=True)




