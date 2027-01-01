"""FastAPI application for exercises, assessments, camera verification, calibration and dashboard."""
import base64
import io
import json
import logging
import os
import random
import re
import secrets
import sys
import urllib.request
from functools import wraps

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np
try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None

# pyrefly: ignore[missing-import]
from fastapi import FastAPI, Request
# pyrefly: ignore[missing-import]
from fastapi.middleware.cors import CORSMiddleware
# pyrefly: ignore[missing-import]
from fastapi.responses import JSONResponse, PlainTextResponse, Response
# pyrefly: ignore[missing-import]
from fastapi.staticfiles import StaticFiles
# pyrefly: ignore[missing-import]
from fastapi.templating import Jinja2Templates
# pyrefly: ignore[missing-import]
from starlette.middleware.sessions import SessionMiddleware

from fastapi_compat import (
    _CompatTestClient,
    _UploadedFileWrapper,
    abort,
    flash,
    get_flashed_messages,
    jsonify,
    make_render_template,
    make_url_for,
    redirect,
    request,
    reset_request_context,
    send_from_directory,
    session,
    set_request_context,
)

import abacus_engine
import config
import database as db
import exercise
import reader
import storage
import synth
import yolo_detector

logger = logging.getLogger(__name__)


def _decode_bytes(data, source="upload"):
    """Decode raw image bytes with size validation, EXIF orientation normalization, and logging."""
    if not data:
        raise reader.Unreadable("No picture was received. Capture again.")
    if len(data) > config.MAX_CONTENT_LENGTH:
        raise reader.Unreadable(f"Image exceeds maximum allowed size ({config.MAX_CONTENT_LENGTH // (1024 * 1024)} MB).")
    exif_orientation = None
    orig_mode = None
    img = None
    try:
        pil = Image.open(io.BytesIO(data))
        orig_mode = pil.mode
        exif = pil.getexif()
        exif_orientation = exif.get(274) if exif else None
        pil = ImageOps.exif_transpose(pil)
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        raise reader.Unreadable("No picture was received. Capture again.")

    h, w = img.shape[:2]
    ch = img.shape[2] if img.ndim == 3 else 1
    logger.info(
        "Decoded %s: %dx%d channels=%d mode=%s exif_orientation=%s",
        source, w, h, ch, orig_mode, exif_orientation,
    )
    side = max(h, w)
    if side > 1280:
        img = cv2.resize(img, None, fx=1280 / side, fy=1280 / side)
    return img


def _load_submission_image(img_ref):
    """Load stored submission image from data URL, Cloudinary URL, or local CAPTURE_DIR."""
    if not img_ref:
        return None
    if img_ref.startswith("data:image/") and "," in img_ref:
        try:
            raw = base64.b64decode(img_ref.split(",", 1)[1])
            return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None
    if img_ref.startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(img_ref, timeout=10) as resp:
                raw = resp.read()
            return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None
    path = os.path.join(config.CAPTURE_DIR, img_ref)
    return cv2.imread(path) if os.path.exists(path) else None


def decode(upload):
    data = upload.read() if upload else b""
    return _decode_bytes(data, source=getattr(upload, "filename", "upload") or "upload")


def decode_request_image():
    """Decode an image from multipart 'photo' file or JSON/form 'image_base64'."""
    if "photo" in request.files and request.files["photo"].filename != "":
        return decode(request.files["photo"])
    if "photo" in request.files:
        return decode(request.files["photo"])
    b64 = None
    if request.is_json:
        b64 = (request.get_json(silent=True) or {}).get("image_base64")
    else:
        b64 = request.form.get("image_base64")
    if b64:
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        try:
            raw = base64.b64decode(b64)
        except Exception as exc:
            raise reader.Unreadable("Invalid image data.") from exc
        return _decode_bytes(raw, source="base64")
    raise reader.Unreadable("No picture was received. Capture again.")


def create_app(pin=None):
    app = FastAPI(title="BrainyGo Abacus API")
    pin = pin or os.environ.get("TEACHER_PIN") or "%06d" % secrets.randbelow(10 ** 6)
    db_init_error = None
    try:
        db.init()
    except Exception as exc:
        db_init_error = str(exc)

    app.config = {
        "TEACHER_PIN": pin,
        "DB_INIT_ERROR": db_init_error,
    }
    app.state.TEACHER_PIN = pin
    app.state.DB_INIT_ERROR = db_init_error
    app.test_client = lambda: _CompatTestClient(app)

    templates = Jinja2Templates(directory=config.TEMPLATE_DIR)
    url_for = make_url_for(app)
    render_template = make_render_template(templates)

    def token():
        session.setdefault("csrf", secrets.token_hex(16))
        return session["csrf"]

    templates.env.globals["csrf_token"] = token
    templates.env.globals["get_flashed_messages"] = get_flashed_messages
    templates.env.globals["url_for"] = url_for

    app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(raw_request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", raw_request.url.path)
        return JSONResponse(
            content={"error": str(exc), "type": type(exc).__name__, "path": raw_request.url.path},
            status_code=500,
        )

    app.add_middleware(
        SessionMiddleware,
        secret_key=os.environ.get("SECRET_KEY") or "abacus-assessment-session-key-v1",
        same_site="lax",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _route(rule: str, methods=None):
        fastapi_path = re.sub(r"<int:([^>]+)>", r"{\1:int}", rule)
        fastapi_path = re.sub(r"<path:([^>]+)>", r"{\1:path}", fastapi_path)
        fastapi_path = re.sub(r"<([^:>]+)>", r"{\1}", fastapi_path)
        int_params = set(re.findall(r"<int:([^>]+)>", rule))

        def decorator(fn):
            async def endpoint(raw_request: Request):
                raw_body = await raw_request.body()
                form_dict = {}
                files_dict = {}
                ct = (raw_request.headers.get("content-type") or "").lower()
                if "multipart/form-data" in ct or "application/x-www-form-urlencoded" in ct:
                    try:
                        parsed_form = await raw_request.form()
                        for k, v in parsed_form.multi_items():
                            if hasattr(v, "read") and hasattr(v, "filename"):
                                files_dict[k] = _UploadedFileWrapper(v.filename, await v.read())
                            else:
                                form_dict[k] = v
                    except Exception:
                        pass

                tok = set_request_context(raw_request, form=form_dict, files=files_dict, raw_body=raw_body)
                try:
                    if raw_request.method in ("POST", "PUT", "PATCH", "DELETE"):
                        expected = raw_request.session.get("csrf")
                        provided = form_dict.get("csrf", "") or raw_request.headers.get("X-CSRF-Token", "")
                        if not expected or not secrets.compare_digest(str(provided).encode(), str(expected).encode()):
                            return PlainTextResponse("Bad Request", status_code=400)

                    kwargs = {}
                    for k, v in raw_request.path_params.items():
                        kwargs[k] = int(v) if k in int_params else v
                    res = fn(**kwargs)
                    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], int):
                        body, code = res
                        if isinstance(body, Response):
                            body.status_code = code
                            return body
                        return JSONResponse(content=body, status_code=code)
                    return res
                finally:
                    reset_request_context(tok)

            app.add_api_route(
                fastapi_path,
                endpoint=endpoint,
                methods=methods or ["GET"],
                name=fn.__name__,
            )
            return fn

        return decorator

    app.route = _route

    @app.route("/api/health")
    def api_health():
        return jsonify({
            "status": "error" if app.config["DB_INIT_ERROR"] else "ok",
            "use_mongo": db.use_mongo(),
            "db_error": app.config["DB_INIT_ERROR"],
            "cloudinary_configured": bool(
                config.CLOUDINARY_CLOUD_NAME and config.CLOUDINARY_API_KEY and config.CLOUDINARY_API_SECRET
            ),
        })

    def teacher_only(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not session.get("teacher"):
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Teacher authentication required"}), 401
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    def find(exercise_id):
        rows = db.query("SELECT * FROM exercises WHERE id=?", (exercise_id,))
        return rows[0] if rows else abort(404)

    # ------------------------------------------------------------------
    # Existing routes (preserved for backwards compatibility)
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        if session.get("teacher"):
            return redirect(url_for("dashboard_page"))
        if session.get("student_id"):
            return redirect(url_for("student_dashboard_page"))
        return render_template("login.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            submitted_pin = request.form.get("pin")
            if submitted_pin is not None:
                if secrets.compare_digest(submitted_pin.encode(), pin.encode()):
                    session.pop("student_id", None)
                    session.pop("student_name", None)
                    session["teacher"] = True
                    session["teacher_name"] = "Teacher"
                    return redirect(url_for("dashboard_page"))
                flash("Wrong PIN")
            else:
                identifier = (request.form.get("identifier") or "").strip()
                password = request.form.get("password") or ""
                if not identifier or not password:
                    flash("Enter your username/email and password.")
                else:
                    teacher = db.authenticate_teacher(identifier, password)
                    if teacher:
                        session.pop("student_id", None)
                        session.pop("student_name", None)
                        session["teacher"] = True
                        session["teacher_name"] = teacher["display_name"]
                        return redirect(url_for("dashboard_page"))
                    flash("Invalid username/email or password.")
        return render_template("login.html")

    @app.route("/teacher-register", methods=["POST"])
    def teacher_register():
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        if not username or not email or len(password) < 4:
            flash("Enter username, email, and a password (at least 4 characters).")
            return redirect(url_for("login"))
        try:
            teacher = db.register_teacher(username, email, password)
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("login"))
        session.pop("student_id", None)
        session.pop("student_name", None)
        session["teacher"] = True
        session["teacher_name"] = teacher["display_name"]
        return redirect(url_for("dashboard_page"))

    @app.route("/student-login", methods=["POST"])
    def student_login():
        sname = (request.form.get("student_name") or "").strip()
        dob = (request.form.get("dob") or "").strip()
        if not sname or not dob:
            flash("Enter your registered username and Date of Birth.")
            return redirect(url_for("login"))
        student = db.authenticate_student(sname, dob)
        if not student:
            flash("Invalid student name or Date of Birth. Ask your teacher to register you.")
            return redirect(url_for("login"))
        session.pop("teacher", None)
        session["student_id"] = student["id"]
        session["student_name"] = student["name"]
        session["learner"] = student["name"]
        return redirect(url_for("student_dashboard_page"))

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/teacher", methods=["GET", "POST"])
    @teacher_only
    def teacher():
        if request.method == "POST":
            text = request.form.get("text", "").strip()
            try:
                answer = exercise.evaluate(text)
            except ValueError as exc:
                flash(str(exc))
            else:
                db.execute("INSERT INTO exercises (text, answer) VALUES (?,?)",
                           (text, answer))
                flash("Exercise added")
            return redirect(url_for("teacher"))
        return render_template("teacher.html", progress=db.progress(),
                               history=db.history(), places=config.PLACES)

    @app.route("/practice/<int:exercise_id>", methods=["GET", "POST"])
    def practice(exercise_id):
        item = find(exercise_id)
        if request.method == "GET":
            return render_template("practice.html", item=item,
                                   learner=session.get("learner", ""))
        learner = " ".join(request.form.get("learner", "").split())[:40]
        if not learner:
            flash("Enter the learner's name")
            return redirect(url_for("practice", exercise_id=exercise_id))
        session["learner"] = learner
        try:
            img = decode(request.files.get("photo"))
            shown = reader.read(img)
        except reader.Unreadable as exc:
            flash(str(exc))     # nothing is recorded for an unclear picture
            return redirect(url_for("practice", exercise_id=exercise_id))
        columns = exercise.feedback(item["answer"], shown)
        value = int("".join(map(str, shown)))
        os.makedirs(config.CAPTURE_DIR, exist_ok=True)
        name = secrets.token_hex(8) + ".jpg"
        cv2.imwrite(os.path.join(config.CAPTURE_DIR, name), img)
        db.execute("INSERT INTO attempts (exercise_id, learner, reading, hundreds_ok, "
                   "tens_ok, ones_ok, image) VALUES (?,?,?,?,?,?,?)",
                   (exercise_id, learner, value,
                    *[int(c["correct"]) for c in columns], name))
        return render_template("feedback.html", item=item, learner=learner,
                               value=value, columns=columns,
                               all_correct=value == item["answer"])

    # ------------------------------------------------------------------
    # New Teacher, Student, Calibration & Dashboard Web Pages
    # ------------------------------------------------------------------

    @app.route("/assessments")
    @teacher_only
    def assessments_page():
        students = db.list_students_with_stats()
        classes = db.list_classes()
        return render_template("assessments.html", students=students, classes=classes)

    @app.route("/checking")
    @teacher_only
    def checking_page():
        return render_template("checking.html")

    @app.route("/history")
    @teacher_only
    def history_page():
        submissions = db.list_submissions(100)
        return render_template("history.html", submissions=submissions)

    @app.route("/history/sum/<int:assessment_id>")
    @teacher_only
    def history_sum_detail(assessment_id):
        assessment = db.get_assessment(assessment_id)
        if not assessment:
            abort(404)
        assign_count = db.count_assignments(assessment_id)
        expected = json.loads(assessment["expected_configuration"])
        return render_template(
            "history_detail.html",
            mode="sum",
            assessment=assessment,
            assign_count=assign_count,
            expected=expected,
        )

    @app.route("/history/submission/<int:attempt_id>")
    @teacher_only
    def history_submission_detail(attempt_id):
        sub = db.get_submission(attempt_id)
        if not sub:
            abort(404)
        expected = json.loads(sub["expected_configuration"])
        detected = json.loads(sub["detected_configuration"])
        verification = json.loads(sub["feedback_json"])
        debug_image = None
        rod_details = []
        img = _load_submission_image(sub.get("image"))
        if img is not None:
            cal = db.get_active_calibration()
            vision = reader.read_detailed(img, cal, num_rods=len(expected))
            debug_image = vision.get("debug_image")
            rod_details = vision.get("rod_details", [])
        return render_template(
            "history_detail.html",
            mode="submission",
            sub=sub,
            expected=expected,
            detected=detected,
            verification=verification,
            debug_image=debug_image,
            rod_details=rod_details,
        )

    @app.route("/dashboard")
    @teacher_only
    def dashboard_page():
        summary = db.dashboard_summary()
        return render_template("dashboard.html", summary=summary)

    @app.route("/students")
    @teacher_only
    def students_page():
        students = db.list_students_with_stats()
        submissions = db.list_submissions(100)
        classes = db.list_classes()
        return render_template("students.html", students=students,
                               submissions=submissions, classes=classes)

    @app.route("/uploads/<path:filename>")
    def uploaded_file(filename):
        if not (session.get("teacher") or session.get("student_id")):
            abort(401)
        if filename.startswith(("http://", "https://")):
            return redirect(filename)
        return send_from_directory(config.CAPTURE_DIR, filename)

    @app.route("/student/dashboard")
    def student_dashboard_page():
        sid = session.get("student_id")
        if not sid:
            return redirect(url_for("login"))
        student, assigned, stats = db.get_student_dashboard(sid)
        if not student:
            return redirect(url_for("login"))
        return render_template("student_dashboard.html", student=student,
                               assigned=assigned, stats=stats)

    @app.route("/student/solve/<int:assessment_id>")
    def student_solve_page(assessment_id):
        sid = session.get("student_id")
        if not sid:
            return redirect(url_for("login"))
        assessment, assignment_id, attempts = db.get_student_solve_context(assessment_id, sid)
        if not assessment:
            abort(404)
        place_names = list(json.loads(assessment["expected_configuration"]).keys())
        if len(place_names) < 4:
            place_names = abacus_engine.place_names_for_digits(4)
        return render_template(
            "student_solve.html",
            assessment=assessment,
            assignment_id=assignment_id,
            attempts=attempts,
            student_id=sid,
            place_names=place_names,
        )

    @app.route("/student/profile")
    def student_profile_page():
        sid = session.get("student_id")
        if not sid:
            return redirect(url_for("login"))
        student, _, stats = db.get_student_dashboard(sid)
        if not student:
            return redirect(url_for("login"))
        return render_template("student_profile.html", student=student, stats=stats)

    @app.route("/student/submissions")
    def student_submissions_page():
        sid = session.get("student_id")
        if not sid:
            return redirect(url_for("login"))
        assessments = db.get_student_assessments(sid) or []
        submissions = []
        for a in assessments:
            for at in (a.get("attempts") or []):
                submissions.append({
                    "question": a.get("question_text", ""),
                    "attempt_number": at.get("attempt_number"),
                    "created_at": (at.get("created_at") or "").split(" ")[0] or "-",
                })
        submissions.sort(key=lambda s: (s["created_at"], s["attempt_number"] or 0), reverse=True)
        return render_template("student_submissions.html", submissions=submissions)

    @app.route("/my-assessments")
    def my_assessments_page():
        students = db.list_students_with_stats()
        selected_student = session.get("student_id")
        if not selected_student and students:
            selected_student = students[0]["id"]
        return render_template(
            "my_assessments.html",
            students=students,
            selected_student=selected_student,
        )

    @app.route("/calibration")
    def calibration_page():
        cal = db.get_active_calibration()
        return render_template("calibration.html", calibration=cal)

    # ------------------------------------------------------------------
    # REST APIs
    # ------------------------------------------------------------------

    @app.route("/api/ai-generate-sum", methods=["POST"])
    @teacher_only
    def api_ai_generate_sum():
        data = request.get_json(silent=True) or {}
        difficulty = str(data.get("difficulty", "medium")).lower()
        if difficulty not in ("easy", "medium", "hard"):
            return jsonify({"error": "Difficulty must be easy, medium, or hard"}), 400

        for _ in range(50):
            if difficulty == "easy":
                a = random.randint(5, 45)
                b = random.randint(5, 45)
                if random.choice([True, False]) and a > b:
                    q = f"{a} - {b}"
                    ans = a - b
                else:
                    q = f"{a} + {b}"
                    ans = a + b
                if 1 <= ans <= 99:
                    break
            elif difficulty == "medium":
                a = random.randint(40, 290)
                b = random.randint(25, 220)
                c = random.randint(10, 60)
                pattern = random.choice(["add", "sub", "three"])
                if pattern == "add":
                    q, ans = f"{a} + {b}", a + b
                elif pattern == "sub" and a > b:
                    q, ans = f"{a} - {b}", a - b
                else:
                    q, ans = f"{a} + {b} - {c}", a + b - c
                if 50 <= ans <= 499:
                    break
            else:  # hard
                a = random.randint(180, 650)
                b = random.randint(120, 420)
                c = random.randint(45, 250)
                if random.choice([True, False]):
                    q, ans = f"{a} + {b} - {c}", a + b - c
                else:
                    q, ans = f"{a} - {b} + {c}", a - b + c
                if 200 <= ans <= 999:
                    break
        else:
            q, ans = "125 + 122", 247

        expected = abacus_engine.number_to_beads(ans)
        return jsonify({
            "question": q,
            "answer": ans,
            "difficulty": difficulty,
            "expected": expected,
        })

    @app.route("/api/evaluate-question", methods=["POST"])
    def api_evaluate_question():
        data = request.get_json(silent=True) or {}
        raw = str(data.get("question", "")).strip()
        if not raw:
            return jsonify({"error": "Enter a question or number"}), 400
        compact = raw.replace(" ", "")
        if not re.fullmatch(r"\d+([+-]\d+)*", compact):
            return jsonify({"error": "Write the sum like 125 + 122 or 1500 - 250"}), 400
        answer = sum(int(term) for term in re.findall(r"[+-]?\d+", compact))
        if answer < 0:
            return jsonify({"error": "Total answer must be 0 or greater"}), 400
        expected = abacus_engine.number_to_beads(answer)
        return jsonify({"question": raw, "answer": answer, "expected": expected})

    @app.route("/api/students", methods=["POST"])
    @teacher_only
    def api_add_student():
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()
        class_id = data.get("class_id")
        dob = str(data.get("dob", "")).strip() or None
        if not name or not dob:
            return jsonify({"error": "Student name and Date of Birth are required"}), 400
        s = db.get_or_create_student(name, int(class_id) if class_id else None, dob=dob)
        return jsonify({"student": dict(s)}), 201

    @app.route("/api/students/<int:student_id>", methods=["DELETE"])
    @teacher_only
    def api_delete_student(student_id):
        db.delete_student(student_id)
        return jsonify({"deleted": True, "id": student_id})

    @app.route("/api/expected-abacus", methods=["POST"])
    def api_expected_abacus():
        data = request.get_json(silent=True) or {}
        raw_answer = data.get("answer")
        try:
            answer = int(raw_answer)
            expected = abacus_engine.number_to_beads(answer)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"answer": answer, "expected": expected})

    @app.route("/api/assessments", methods=["GET"])
    @teacher_only
    def api_list_assessments():
        return jsonify({"assessments": db.list_assessments()})

    @app.route("/api/assessments", methods=["POST"])
    @teacher_only
    def api_create_assessment():
        data = request.get_json(silent=True) or {}
        question_text = str(data.get("question_text", "")).strip()[:120]
        difficulty = str(data.get("difficulty", "medium")).lower()
        if difficulty not in ("easy", "medium", "hard"):
            return jsonify({"error": "Difficulty must be easy, medium, or hard"}), 400
        try:
            answer = int(data.get("answer"))
            expected = abacus_engine.number_to_beads(answer)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        if not question_text:
            question_text = f"Show {answer} on the abacus"

        aid = db.create_assessment(
            question_text, answer, difficulty, expected,
            assign_all=bool(data.get("assign_all")),
            student_id=data.get("student_id"),
            class_id=data.get("class_id"),
        )

        return jsonify({
            "id": aid,
            "question_text": question_text,
            "answer": answer,
            "difficulty": difficulty,
            "expected_configuration": expected,
        }), 201

    @app.route("/api/assessments/<int:assessment_id>", methods=["PUT"])
    @teacher_only
    def api_update_assessment(assessment_id):
        existing = db.get_assessment(assessment_id)
        if not existing:
            return jsonify({"error": "Assessment not found"}), 404
        data = request.get_json(silent=True) or {}
        question_text = str(data.get("question_text", existing["question_text"])).strip()[:120]
        difficulty = str(data.get("difficulty", existing["difficulty"])).lower()
        if difficulty not in ("easy", "medium", "hard"):
            return jsonify({"error": "Difficulty must be easy, medium, or hard"}), 400
        try:
            answer = int(data.get("answer", existing["answer"]))
            expected = abacus_engine.number_to_beads(answer)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        db.update_assessment(assessment_id, question_text, answer, difficulty, expected)
        return jsonify({
            "id": assessment_id,
            "question_text": question_text,
            "answer": answer,
            "difficulty": difficulty,
            "expected_configuration": expected,
        })

    @app.route("/api/assessments/<int:assessment_id>", methods=["DELETE"])
    @teacher_only
    def api_delete_assessment(assessment_id):
        existing = db.get_assessment(assessment_id)
        if not existing:
            return jsonify({"error": "Assessment not found"}), 404
        db.delete_assessment(assessment_id)
        return jsonify({"deleted": True, "id": assessment_id})

    @app.route("/api/assessments/<int:assessment_id>/assign", methods=["POST"])
    @teacher_only
    def api_assign_assessment(assessment_id):
        existing = db.get_assessment(assessment_id)
        if not existing:
            return jsonify({"error": "Assessment not found"}), 404
        data = request.get_json(silent=True) or {}
        assign_all = bool(data.get("assign_all"))
        student_id = data.get("student_id")
        class_id = data.get("class_id")
        if not assign_all and not student_id and not class_id:
            return jsonify({"error": "Select a student, class, or All Students to assign"}), 400
        res = db.assign_assessment(assessment_id, assign_all=assign_all, student_id=student_id, class_id=class_id)
        return jsonify({**res, "assessment_id": assessment_id}), 201

    @app.route("/api/student/assessments", methods=["GET"])
    def api_student_assessments():
        student_id = request.args.get("student_id", type=int)
        student_name = request.args.get("student_name", "").strip()
        if student_name and not student_id:
            s = db.get_or_create_student(student_name)
            student_id = s["id"]
        items = db.get_student_assessments(student_id)
        if items is None:
            return jsonify({"error": "Student not found"}), 404
        if student_id:
            session["student_id"] = student_id
        return jsonify({"assessments": items})

    @app.route("/api/vision/preview", methods=["POST"])
    def api_vision_preview():
        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"abacus_visible": False, "confidence": 0.0, "guidance": str(exc)}), 200
        cal = db.get_active_calibration()
        return jsonify(reader.detect_preview(img, cal))

    @app.route("/api/vision/detect", methods=["POST"])
    def api_vision_detect():
        try:
            try:
                img = decode_request_image()
            except reader.Unreadable as exc:
                return jsonify({"status": "UNCLEAR", "confidence": 0.0, "message": str(exc)}), 400
            cal = db.get_active_calibration()
            assessment_id = request.form.get("assessment_id", type=int)
            expected_answer_raw = request.form.get("expected_answer", type=int)
            assessment = db.get_assessment(assessment_id) if assessment_id else None
            expected = json.loads(assessment["expected_configuration"]) if assessment else None
            if expected is None and expected_answer_raw is not None and expected_answer_raw >= 0:
                expected = abacus_engine.number_to_beads(expected_answer_raw)
            num_rods = len(expected) if expected else (request.form.get("num_rods", type=int) or 3)
            result = reader.read_detailed(img, cal, num_rods=num_rods)

            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                result["uploaded_image"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

            if expected and result.get("status") == "OK":
                detected = {
                    place: {
                        "upper": result["beads"][place]["upper"],
                        "lower": result["beads"][place]["lower"],
                        "digit": result["beads"][place]["digit"],
                    }
                    for place in expected.keys()
                    if place in result["beads"]
                }
                result["expected"] = expected
                result["detected"] = detected
                result["verification"] = abacus_engine.verify_configuration(expected, detected)
            return jsonify(result)
        except Exception as exc:
            logger.exception("Error in /api/vision/detect")
            return jsonify({"status": "UNCLEAR", "confidence": 0.0, "message": f"Analysis error: {exc}"}), 500

    @app.route("/api/verify", methods=["POST"])
    def api_verify():
        assessment_id = request.form.get("assessment_id", type=int)
        assignment_id = request.form.get("assignment_id", type=int)
        student_id = request.form.get("student_id", type=int)
        student_name = (request.form.get("student_name") or "").strip()
        student_answer = (request.form.get("student_answer") or "").strip() or None

        virtual_beads = None
        if request.is_json:
            body = request.get_json(silent=True) or {}
            assessment_id = assessment_id or body.get("assessment_id")
            assignment_id = assignment_id or body.get("assignment_id")
            student_id = student_id or body.get("student_id")
            student_name = student_name or str(body.get("student_name", "")).strip()
            student_answer = student_answer or (str(body.get("student_answer", "")).strip() or None)
            virtual_beads = body.get("beads") or body.get("detected")

        if not assessment_id:
            return jsonify({"error": "assessment_id is required"}), 400
        assessment = db.get_assessment(assessment_id)
        if not assessment:
            return jsonify({"error": "Assessment not found"}), 404

        if student_id:
            student = db.get_student(student_id)
            if not student:
                return jsonify({"error": "Student not found"}), 404
        elif student_name:
            student = db.get_or_create_student(student_name)
        else:
            return jsonify({"error": "student_id or student_name is required"}), 400

        expected = json.loads(assessment["expected_configuration"])

        # Virtual abacus submission (no photo required)
        if isinstance(virtual_beads, dict):
            try:
                all_places = list(expected.keys())
                if len(all_places) < 4 and "thousands" in virtual_beads:
                    th = virtual_beads.get("thousands") or {"upper": 0, "lower": 0}
                    if int(th.get("upper", 0)) or int(th.get("lower", 0)):
                        expected = {"thousands": {"upper": 0, "lower": 0, "digit": 0}, **expected}
                        all_places = list(expected.keys())
                detected = {}
                for place in all_places:
                    rod = virtual_beads.get(place) or {"upper": 0, "lower": 0}
                    u = int(rod.get("upper", 0))
                    l = int(rod.get("lower", 0))
                    detected[place] = {
                        "upper": u,
                        "lower": l,
                        "digit": abacus_engine.beads_to_digit(u, l),
                    }
            except (TypeError, ValueError) as exc:
                return jsonify({"error": f"Invalid bead configuration: {exc}"}), 400

            verification = abacus_engine.verify_configuration(expected, detected)
            det_num = int("".join(str(detected[p]["digit"]) for p in expected.keys()))
            img = synth.soroban_13rod(det_num)
            img_ref = storage.save_abacus_image(img)
            attempt_number = db.record_assessment_attempt(
                student["id"], student["name"], assessment_id, assignment_id,
                expected, detected, verification, 1.0, img_ref,
                student_answer=student_answer,
            )
            return jsonify({
                "status": "VERIFIED",
                "mode": "virtual",
                "attempt_number": attempt_number,
                "detection_confidence": 1.0,
                "student_answer": student_answer,
                "expected": expected,
                "detected": detected,
                "verification": verification,
            })

        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({
                "status": "UNCLEAR",
                "message": reader.UNCLEAR_MESSAGE,
                "reason": str(exc),
            }), 200

        cal = db.get_active_calibration()
        vision = reader.read_detailed(img, cal, num_rods=len(expected))
        ok_enc, enc_buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        uploaded_preview = (
            "data:image/jpeg;base64," + base64.b64encode(enc_buf.tobytes()).decode("ascii")
            if ok_enc else None
        )
        if vision["status"] != "OK":
            return jsonify({
                "status": "UNCLEAR",
                "confidence": vision.get("confidence", 0.0),
                "message": vision.get("message", reader.UNCLEAR_MESSAGE),
                "reason": vision.get("reason", ""),
                "uploaded_image": uploaded_preview,
                "debug_image": vision.get("debug_image"),
                "debug_images": vision.get("debug_images", {}),
                "rod_details": vision.get("rod_details", []),
            }), 200

        detected = {
            place: {
                "upper": vision["beads"][place]["upper"],
                "lower": vision["beads"][place]["lower"],
                "digit": vision["beads"][place]["digit"],
            }
            for place in expected.keys()
            if place in vision["beads"]
        }
        verification = abacus_engine.verify_configuration(expected, detected)

        img_ref = storage.save_abacus_image(img)
        attempt_number = db.record_assessment_attempt(
            student["id"], student["name"], assessment_id, assignment_id,
            expected, detected, verification, vision["confidence"], img_ref,
            student_answer=student_answer,
        )

        return jsonify({
            "status": "VERIFIED",
            "attempt_number": attempt_number,
            "detection_confidence": vision["confidence"],
            "student_answer": student_answer,
            "expected": expected,
            "detected": detected,
            "verification": verification,
            "uploaded_image": uploaded_preview,
            "debug_image": vision.get("debug_image"),
            "debug_images": vision.get("debug_images", {}),
            "rod_details": vision.get("rod_details", []),
        })

    @app.route("/api/reference-abacus/<int:value>.png")
    def api_reference_abacus_png(value):
        img = synth.soroban_13rod(value)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            abort(500)
        return Response(buf.tobytes(), media_type="image/png")

    @app.route("/api/submissions/<int:attempt_id>/verify", methods=["POST"])
    @teacher_only
    def api_reverify_submission(attempt_id):
        sub = db.get_submission(attempt_id)
        if not sub:
            return jsonify({"error": "Submission not found"}), 404
        img_ref = sub.get("image")
        if not img_ref:
            return jsonify({"status": "UNCLEAR", "message": "No image stored for this submission."}), 400

        img = _load_submission_image(sub.get("image"))
        if img is None:
            return jsonify({"status": "UNCLEAR", "message": "Could not load stored image."}), 400

        expected = json.loads(sub["expected_configuration"])
        cal = db.get_active_calibration()
        vision = reader.read_detailed(img, cal, num_rods=len(expected))
        if vision["status"] != "OK":
            return jsonify({
                "status": "UNCLEAR",
                "confidence": vision.get("confidence", 0.0),
                "message": vision.get("message", reader.UNCLEAR_MESSAGE),
                "reason": vision.get("reason", ""),
            }), 200

        detected = {
            place: {
                "upper": vision["beads"][place]["upper"],
                "lower": vision["beads"][place]["lower"],
                "digit": vision["beads"][place]["digit"],
            }
            for place in expected.keys()
            if place in vision["beads"]
        }
        verification = abacus_engine.verify_configuration(expected, detected)
        db.update_submission_verification(attempt_id, detected, verification, vision["confidence"])
        return jsonify({
            "status": "VERIFIED",
            "detection_confidence": vision["confidence"],
            "expected": expected,
            "detected": detected,
            "verification": verification,
            "debug_image": vision.get("debug_image"),
            "rod_details": vision.get("rod_details", []),
        })

    @app.route("/api/calibration", methods=["GET"])
    def api_get_calibration():
        return jsonify({"calibration": db.get_active_calibration()})

    @app.route("/api/abacus/calibration", methods=["GET"])
    def api_abacus_get_calibration():
        return jsonify({"calibration": db.get_active_calibration()})

    @app.route("/api/calibration", methods=["POST"])
    def api_save_calibration():
        data = request.get_json(silent=True) or {}
        if data.get("reset"):
            cfg = abacus_engine.normalize_calibration(None)
        else:
            cfg = abacus_engine.normalize_calibration(data.get("calibration") or data)
        owner = "teacher" if session.get("teacher") else "student"
        db.save_calibration(cfg, owner_role=owner)
        return jsonify({"saved": True, "calibration": cfg})

    @app.route("/api/abacus/calibrate", methods=["POST"])
    def api_abacus_calibrate():
        return api_save_calibration()

    @app.route("/api/calibration/test", methods=["POST"])
    def api_test_calibration():
        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"status": "UNCLEAR", "message": str(exc)}), 400
        raw_cal = request.form.get("calibration")
        cal_dict = json.loads(raw_cal) if raw_cal else db.get_active_calibration()
        cal = abacus_engine.normalize_calibration(cal_dict)
        result = reader.read_detailed(img, cal)
        return jsonify(result)

    @app.route("/api/dashboard", methods=["GET"])
    @teacher_only
    def api_dashboard():
        return jsonify(db.dashboard_summary())

    # ------------------------------------------------------------------
    # BrainyGo Camera-Based Assessment & YOLO/OpenCV Endpoints
    # ------------------------------------------------------------------

    @app.route("/api/assessment/create", methods=["POST"])
    @teacher_only
    def api_brainygo_create_assessment():
        data = request.get_json(silent=True) or {}
        title = (data.get("title") or "").strip()
        difficulty = str(data.get("difficulty", "medium")).lower()
        if difficulty not in ("easy", "medium", "hard"):
            difficulty = "medium"
        questions = data.get("questions")
        if not questions:
            questions = [{"question_text": data.get("question_text", ""), "answer": data.get("answer")}]

        created = []
        for idx, q in enumerate(questions):
            try:
                ans = int(q["answer"])
                expected = abacus_engine.number_to_beads(ans)
            except (KeyError, TypeError, ValueError) as exc:
                return jsonify({"error": f"Question {idx + 1}: {exc}"}), 400
            q_text = (q.get("question_text") or "").strip()
            if title and q_text:
                full_q = f"[{title}] {q_text}"
            elif title:
                full_q = f"[{title}] Solve {ans}"
            else:
                full_q = q_text or f"Show {ans}"
            aid = db.create_assessment(full_q, ans, difficulty, expected)
            if data.get("assign_all") or data.get("student_id") or data.get("class_id"):
                db.assign_assessment(
                    aid,
                    assign_all=bool(data.get("assign_all")),
                    student_id=data.get("student_id"),
                    class_id=data.get("class_id"),
                )
            created.append({"id": aid, "question_text": full_q, "answer": ans, "expected_configuration": expected})
        return jsonify({"created": created, "count": len(created)}), 201

    @app.route("/api/abacus/upload", methods=["POST"])
    def api_brainygo_abacus_upload():
        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"error": str(exc)}), 400
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        preview = ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")) if ok else None
        h, w = img.shape[:2]
        return jsonify({"uploaded": True, "width": int(w), "height": int(h), "preview": preview})

    @app.route("/api/abacus/reconstruct", methods=["POST"])
    def api_brainygo_abacus_reconstruct():
        from pipeline.reconstruct import reconstruct_virtual_abacus
        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"status": "UNCLEAR", "message": str(exc)}), 400

        expected_ans = request.form.get("expected_answer", type=int)
        units_rod = request.form.get("units_rod", type=int)
        units_idx = (units_rod - 1) if units_rod and units_rod >= 1 else None
        try:
            res = reconstruct_virtual_abacus(img, expected_answer=expected_ans, units_rod_idx=units_idx)
            return jsonify(res)
        except reader.Unreadable as exc:
            return jsonify({"status": "UNCLEAR", "verification_status": "UNCLEAR", "message": str(exc)}), 200
        except Exception as exc:
            logger.exception("Error in /api/abacus/reconstruct")
            return jsonify({"status": "UNCLEAR", "verification_status": "UNCLEAR", "message": str(exc)}), 500

    @app.route("/api/abacus/detect", methods=["POST"])
    def api_brainygo_abacus_detect():
        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"status": "UNCLEAR", "confidence": 0.0, "message": str(exc)}), 400
        cal = db.get_active_calibration()
        num_rods = request.form.get("num_rods", type=int) or 3
        res = yolo_detector.detect_abacus_and_beads(img, cal, num_rods=num_rods)
        return jsonify(res)

    @app.route("/api/abacus/calculate", methods=["POST"])
    def api_brainygo_abacus_calculate():
        data = request.get_json(silent=True) or {}
        rods = data.get("rods")
        try:
            calc = abacus_engine.calculate_from_rods(rods)
            return jsonify(calc)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/abacus/model-status", methods=["GET"])
    def api_abacus_model_status():
        from pipeline.beads import get_bead_model_status
        from rod_classifier.inference import get_classifier_status
        yolo_st = yolo_detector.get_model_status()
        seg_st = get_bead_model_status()
        clf_st = get_classifier_status()
        return jsonify({
            **yolo_st,
            "segmentation": seg_st,
            "rod_classifier": clf_st,
        })

    @app.route("/api/abacus/model-metrics", methods=["GET"])
    def api_abacus_model_metrics():
        from rod_classifier.inference import get_training_metrics
        return jsonify(get_training_metrics())

    @app.route("/api/abacus/classify-rods", methods=["POST"])
    def api_abacus_classify_rods():
        from rod_classifier.board_calibrator import detect_and_calibrate_board, verify_calibration_geometry
        from rod_classifier.rod_extractor import extract_rod_crops
        from rod_classifier.inference import classify_rod_crops
        from rod_classifier.calculator import calculate_abacus_from_rod_predictions
        from rod_classifier.reconstructor import build_virtual_reconstruction, render_calibration_and_rod_debug
        from rod_classifier.schemas import ClassifyRodsResponse

        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"status": "FAILED", "training_status": "NOT_TRAINED", "model_version": "NOT_TRAINED", "reason": str(exc)}), 400

        expected_ans = request.form.get("expected_answer", type=int)
        counted_rods = request.form.get("counted_rods", type=int)
        units_rod = request.form.get("units_rod", type=int)
        saved_cal = db.get_active_calibration()

        cal_res = detect_and_calibrate_board(img)
        if cal_res.get("status") != "OK":
            return jsonify({
                "status": "FAILED",
                "training_status": "NOT_TRAINED",
                "model_version": "NOT_TRAINED",
                "reason": cal_res.get("reason", "Board detection failed."),
            }), 200

        if verify_calibration_geometry(saved_cal, *cal_res["board_size"], cal_res["rod_count"]):
            cal_res["calibration_version"] = saved_cal.get("calibration_version", cal_res["calibration_version"])

        units_idx = (units_rod - 1) if (units_rod and 1 <= units_rod <= cal_res["rod_count"]) else cal_res["units_rod_index"]
        crops = extract_rod_crops(cal_res["board"], cal_res["rod_x_list"], tuple(cal_res["bar_row"]))
        clf_out = classify_rod_crops(crops)
        calc_out = calculate_abacus_from_rod_predictions(
            clf_out["rods"],
            units_rod_index=units_idx,
            counted_rod_count=counted_rods,
        )

        # Merge place names into rod predictions
        place_by_idx = {r["rod_index"]: r.get("place") for r in calc_out.get("counted_rods", [])}
        for r in clf_out["rods"]:
            r["place"] = place_by_idx.get(r["rod_index"])

        virtual_abacus = build_virtual_reconstruction(
            clf_out["rods"],
            tuple(cal_res["bar_row"]),
            tuple(cal_res["board_size"]),
            units_idx,
        )
        debug_imgs = render_calibration_and_rod_debug(
            cal_res["oriented_image"],
            cal_res["corners"],
            cal_res["board"],
            tuple(cal_res["bar_row"]),
            clf_out["rods"],
            units_idx,
        )

        calc_num = calc_out.get("calculated_number")
        ver_status = "UNCLEAR"
        if calc_out["status"] == "RECOGNIZED" and expected_ans is not None:
            ver_status = "CORRECT" if calc_num == expected_ans else "INCORRECT"
        elif calc_out["status"] == "RECOGNIZED":
            ver_status = "RECOGNIZED"

        payload = ClassifyRodsResponse(
            status=calc_out["status"],
            training_status=clf_out["training_status"],
            model_version=clf_out["model_version"],
            calibration_version=cal_res["calibration_version"],
            calculated_number=calc_num,
            expected_answer=expected_ans,
            verification_status=ver_status,
            rod_count=cal_res["rod_count"],
            units_rod_index=units_idx,
            rods=clf_out["rods"],
            virtual_abacus=virtual_abacus,
            debug_images=debug_imgs,
            reason=calc_out.get("reason"),
        ).model_dump()
        return jsonify(payload)

    @app.route("/api/abacus/confirm-result", methods=["POST"])
    @teacher_only
    def api_abacus_confirm_result():
        from rod_classifier.schemas import ConfirmResultRequest
        data = request.get_json(silent=True) or {}
        try:
            req = ConfirmResultRequest(**data)
        except Exception as exc:
            return jsonify({"error": f"Invalid payload: {exc}"}), 400
        saved = db.save_confirmed_abacus_result(session.get("teacher_name", "Teacher"), req.model_dump())
        return jsonify({"saved": True, "result": saved}), 201

    @app.route("/api/abacus/analyze", methods=["POST"])
    def api_abacus_analyze():
        from pipeline.reconstruct import reconstruct_virtual_abacus
        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"status": "UNCLEAR", "verification_status": "UNCLEAR", "message": str(exc)}), 400

        expected_ans = request.form.get("expected_answer", type=int)
        units_rod = request.form.get("units_rod", type=int)
        units_idx = (units_rod - 1) if units_rod and units_rod >= 1 else None
        model_info = yolo_detector.get_model_status()
        try:
            res = reconstruct_virtual_abacus(img, expected_answer=expected_ans, units_rod_idx=units_idx)
            res["model_version"] = model_info["model_version"]
            return jsonify(res)
        except reader.Unreadable as exc:
            return jsonify({
                "status": "UNCLEAR",
                "verification_status": "UNCLEAR",
                "model_version": model_info["model_version"],
                "detection_mode": model_info["detection_mode"],
                "message": str(exc),
            }), 200
        except Exception as exc:
            logger.exception("Error in /api/abacus/analyze")
            return jsonify({"status": "UNCLEAR", "verification_status": "UNCLEAR", "message": str(exc)}), 500

    @app.route("/api/abacus/live-frame", methods=["POST"])
    def api_abacus_live_frame():
        from pipeline.reconstruct import reconstruct_virtual_abacus
        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"status": "UNCLEAR", "verification_status": "UNCLEAR", "message": str(exc)}), 400

        frame_id = request.form.get("frame_id")
        expected_ans = request.form.get("expected_answer", type=int)
        units_rod = request.form.get("units_rod", type=int)
        units_idx = (units_rod - 1) if units_rod and units_rod >= 1 else None
        model_info = yolo_detector.get_model_status()
        try:
            res = reconstruct_virtual_abacus(img, expected_answer=expected_ans, units_rod_idx=units_idx)
            res["frame_id"] = frame_id
            res["model_version"] = model_info["model_version"]
            res.pop("original_image", None)
            return jsonify(res)
        except reader.Unreadable as exc:
            return jsonify({
                "frame_id": frame_id,
                "status": "UNCLEAR",
                "verification_status": "UNCLEAR",
                "model_version": model_info["model_version"],
                "detection_mode": model_info["detection_mode"],
                "message": str(exc),
            }), 200
        except Exception as exc:
            logger.exception("Error in /api/abacus/live-frame")
            return jsonify({"frame_id": frame_id, "status": "UNCLEAR", "verification_status": "UNCLEAR", "message": str(exc)}), 500

    @app.route("/api/assessment/evaluate", methods=["POST"])
    def api_brainygo_evaluate():
        data = request.get_json(silent=True) or {}
        try:
            expected_answer = int(data["expected_answer"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": "expected_answer must be an integer"}), 400
        detected_answer = data.get("detected_answer")
        status = str(data.get("status", "OK")).upper()
        confidence = float(data.get("confidence", 1.0))
        return jsonify(abacus_engine.evaluate_answer(expected_answer, detected_answer, status=status, confidence=confidence))

    @app.route("/api/assessment/<int:assessment_id>/scan", methods=["POST"])
    @teacher_only
    def api_brainygo_scan(assessment_id):
        assessment = db.get_assessment(assessment_id)
        if not assessment:
            return jsonify({"error": "Assessment not found"}), 404
        student_id = request.form.get("student_id", type=int)
        student_name = (request.form.get("student_name") or "").strip()
        if student_id:
            student = db.get_student(student_id)
            if not student:
                return jsonify({"error": "Student not found"}), 404
        elif student_name:
            student = db.get_or_create_student(student_name)
        else:
            students = db.list_students()
            if not students:
                return jsonify({"error": "student_id or student_name is required"}), 400
            student = students[0]

        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"status": "UNCLEAR", "message": str(exc)}), 400

        expected = json.loads(assessment["expected_configuration"])
        cal = db.get_active_calibration()
        vision = yolo_detector.detect_abacus_and_beads(img, cal, num_rods=len(expected))
        if vision["status"] != "OK":
            return jsonify({
                "status": "UNCLEAR",
                "detection_mode": vision.get("detection_mode"),
                "yolo_status": vision.get("yolo_status"),
                "confidence": vision.get("confidence", 0.0),
                "message": vision.get("message", reader.UNCLEAR_MESSAGE),
                "debug_image": vision.get("debug_image"),
                "rod_details": vision.get("rod_details", []),
            }), 200

        detected_rods = [
            {
                "place": place,
                "upper": vision["beads"][place]["upper"],
                "lower": vision["beads"][place]["lower"],
            }
            for place in expected.keys()
            if place in vision["beads"]
        ]
        calc = abacus_engine.calculate_from_rods(detected_rods)
        eval_res = abacus_engine.evaluate_answer(
            assessment["answer"],
            calc["number"],
            status="OK",
            confidence=vision["confidence"],
            expected_beads=expected,
            detected_beads=calc["places"],
        )
        img_ref = storage.save_abacus_image(img)
        attempt_number = db.record_assessment_attempt(
            student["id"], student["name"], assessment_id, None,
            expected, calc["places"], eval_res["verification"], vision["confidence"], img_ref,
        )
        return jsonify({
            "status": eval_res["status"],
            "attempt_number": attempt_number,
            "detection_mode": vision.get("detection_mode"),
            "yolo_status": vision.get("yolo_status"),
            "confidence": vision["confidence"],
            "expected_answer": assessment["answer"],
            "detected_answer": calc["number"],
            "rods": calc["rods"],
            "verification": eval_res["verification"],
            "debug_image": vision.get("debug_image"),
        })

    @app.route("/api/assessment/<int:assessment_id>/results", methods=["GET"])
    @teacher_only
    def api_brainygo_assessment_results(assessment_id):
        assessment = db.get_assessment(assessment_id)
        if not assessment:
            return jsonify({"error": "Assessment not found"}), 404
        subs = [s for s in db.list_submissions(200) if int(s["assessment_id"]) == assessment_id]
        return jsonify({"assessment": assessment, "results": subs})

    @app.route("/api/assessment/history", methods=["GET"])
    @teacher_only
    def api_brainygo_assessment_history():
        return jsonify({
            "assessments": db.list_assessments(),
            "submissions": db.list_submissions(100),
            "yolo": yolo_detector.get_model_status(),
        })

    return app


if __name__ == "__main__":
    # pyrefly: ignore[missing-import]
    import uvicorn
    application = create_app()
    print("Teacher PIN:", application.config["TEACHER_PIN"])
    uvicorn.run(application, host="0.0.0.0", port=5000)
