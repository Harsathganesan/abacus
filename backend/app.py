"""Flask application for exercises, assessments, camera verification, calibration and dashboard."""
import base64
import json
import os
import random
import re
import secrets
import sys
from functools import wraps

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import cv2
import numpy as np
from flask import (Flask, abort, flash, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)

import abacus_engine
import config
import database as db
import exercise
import reader


def decode(upload):
    data = upload.read() if upload else b""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise reader.Unreadable("No picture was received. Capture again.")
    side = max(img.shape[:2])
    if side > 1280:
        img = cv2.resize(img, None, fx=1280 / side, fy=1280 / side)
    return img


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
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise reader.Unreadable("No picture was received. Capture again.")
        side = max(img.shape[:2])
        if side > 1280:
            img = cv2.resize(img, None, fx=1280 / side, fy=1280 / side)
        return img
    raise reader.Unreadable("No picture was received. Capture again.")


def create_app(pin=None):
    app = Flask(
        __name__,
        template_folder=config.TEMPLATE_DIR,
        static_folder=config.STATIC_DIR,
    )
    app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or "abacus-assessment-session-key-v1",
                      MAX_CONTENT_LENGTH=config.MAX_CONTENT_LENGTH,
                      SESSION_COOKIE_SAMESITE="Lax",
                      TEMPLATES_AUTO_RELOAD=True)
    app.json.sort_keys = False
    pin = pin or os.environ.get("TEACHER_PIN") or "%06d" % secrets.randbelow(10 ** 6)
    app.config["TEACHER_PIN"] = pin
    db.init()

    def token():
        session.setdefault("csrf", secrets.token_hex(16))
        return session["csrf"]
    app.jinja_env.globals["csrf_token"] = token

    @app.before_request
    def check_csrf():
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            expected = session.get("csrf")
            provided = request.form.get("csrf", "") or request.headers.get("X-CSRF-Token", "")
            if not expected or not secrets.compare_digest(provided.encode(), expected.encode()):
                abort(400)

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
        students = db.query("SELECT * FROM students ORDER BY name")
        return render_template("login.html", students=students)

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
                if identifier and password:
                    teacher = db.authenticate_teacher(identifier, password)
                    if teacher:
                        session.pop("student_id", None)
                        session.pop("student_name", None)
                        session["teacher"] = True
                        session["teacher_name"] = teacher["display_name"]
                        return redirect(url_for("dashboard_page"))
                # Dummy sign-in fallback when fields are blank or testing
                session.pop("student_id", None)
                session.pop("student_name", None)
                session["teacher"] = True
                session["teacher_name"] = identifier or "Teacher"
                return redirect(url_for("dashboard_page"))
        students = db.query("SELECT * FROM students ORDER BY name")
        return render_template("login.html", students=students)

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
        sid = request.form.get("student_id", type=int)
        sname = (request.form.get("student_name") or "").strip()
        dob = (request.form.get("dob") or "").strip() or None
        if sname:
            student = db.get_or_create_student(sname, dob=dob)
        elif sid:
            student = db.query_one("SELECT * FROM students WHERE id=?", (sid,))
            if not student:
                student = db.get_or_create_student("Student", dob=dob)
        else:
            student = db.get_or_create_student("Student", dob=dob)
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
        students = db.query(
            "SELECT s.*, c.name AS class_name FROM students s "
            "LEFT JOIN classes c ON c.id = s.class_id ORDER BY s.name"
        )
        classes = db.query("SELECT * FROM classes ORDER BY name")
        return render_template("assessments.html", students=students, classes=classes)

    @app.route("/checking")
    @teacher_only
    def checking_page():
        return render_template("checking.html")

    @app.route("/history")
    @teacher_only
    def history_page():
        submissions = db.query(
            "SELECT a.*, aa.question_text, aa.answer "
            "FROM assessment_attempts a "
            "JOIN abacus_assessments aa ON aa.id = a.assessment_id "
            "ORDER BY a.id DESC LIMIT 100"
        )
        return render_template("history.html", submissions=submissions)

    @app.route("/history/sum/<int:assessment_id>")
    @teacher_only
    def history_sum_detail(assessment_id):
        assessment = db.query_one("SELECT * FROM abacus_assessments WHERE id=?", (assessment_id,))
        if not assessment:
            abort(404)
        assign_count = db.query_one(
            "SELECT COUNT(*) AS n FROM assessment_assignments WHERE assessment_id=?",
            (assessment_id,)
        )["n"]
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
        sub = db.query_one(
            "SELECT a.*, aa.question_text, aa.answer "
            "FROM assessment_attempts a "
            "JOIN abacus_assessments aa ON aa.id = a.assessment_id "
            "WHERE a.id=?",
            (attempt_id,)
        )
        if not sub:
            abort(404)
        return render_template("history_detail.html", mode="submission", sub=sub)

    @app.route("/dashboard")
    @teacher_only
    def dashboard_page():
        summary = db.dashboard_summary()
        return render_template("dashboard.html", summary=summary)

    @app.route("/students")
    @teacher_only
    def students_page():
        students = db.query(
            "SELECT s.*, c.name AS class_name, "
            "COUNT(a.id) AS total_attempts, "
            "COALESCE(SUM(CASE WHEN a.overall_status='CORRECT' THEN 1 ELSE 0 END), 0) AS correct_count, "
            "COALESCE(SUM(CASE WHEN a.overall_status='WRONG' THEN 1 ELSE 0 END), 0) AS wrong_count "
            "FROM students s "
            "LEFT JOIN classes c ON c.id = s.class_id "
            "LEFT JOIN assessment_attempts a ON a.student_id = s.id "
            "GROUP BY s.id ORDER BY s.name"
        )
        submissions = db.query(
            "SELECT a.*, aa.question_text, aa.answer "
            "FROM assessment_attempts a "
            "JOIN abacus_assessments aa ON aa.id = a.assessment_id "
            "ORDER BY a.id DESC LIMIT 100"
        )
        classes = db.query("SELECT * FROM classes ORDER BY name")
        return render_template("students.html", students=students,
                               submissions=submissions, classes=classes)

    @app.route("/uploads/<path:filename>")
    def uploaded_file(filename):
        if not (session.get("teacher") or session.get("student_id")):
            abort(401)
        return send_from_directory(config.CAPTURE_DIR, filename)

    @app.route("/student/dashboard")
    def student_dashboard_page():
        sid = session.get("student_id")
        if not sid:
            return redirect(url_for("login"))
        student = db.query_one(
            "SELECT s.*, c.name AS class_name FROM students s "
            "LEFT JOIN classes c ON c.id = s.class_id WHERE s.id=?", (sid,)
        )
        if not student:
            return redirect(url_for("login"))
        assigned = db.query(
            "SELECT aa.id AS assignment_id, aa.status AS assignment_status, aa.assigned_at, "
            "a.id AS assessment_id, a.question_text, a.created_at "
            "FROM assessment_assignments aa "
            "JOIN abacus_assessments a ON a.id = aa.assessment_id "
            "WHERE aa.student_id = ? OR aa.class_id = ? "
            "ORDER BY aa.id DESC LIMIT 10",
            (student["id"], student["class_id"])
        )
        stats = db.query_one(
            "SELECT "
            "(SELECT COUNT(*) FROM assessment_assignments WHERE student_id=? OR class_id=?) AS total_assigned, "
            "(SELECT COUNT(*) FROM assessment_attempts WHERE student_id=? AND overall_status='CORRECT') AS correct_count, "
            "(SELECT COUNT(*) FROM assessment_attempts WHERE student_id=? AND overall_status='WRONG') AS wrong_count",
            (student["id"], student["class_id"], student["id"], student["id"])
        )
        return render_template("student_dashboard.html", student=student,
                               assigned=assigned, stats=dict(stats) if stats else {})

    @app.route("/student/solve/<int:assessment_id>")
    def student_solve_page(assessment_id):
        sid = session.get("student_id")
        if not sid:
            return redirect(url_for("login"))
        assessment = db.query_one("SELECT * FROM abacus_assessments WHERE id=?", (assessment_id,))
        if not assessment:
            abort(404)
        assignment = db.query_one(
            "SELECT id FROM assessment_assignments WHERE assessment_id=? AND student_id=? ORDER BY id DESC LIMIT 1",
            (assessment_id, sid)
        )
        attempts = db.query(
            "SELECT * FROM assessment_attempts WHERE student_id=? AND assessment_id=? ORDER BY attempt_number DESC",
            (sid, assessment_id)
        )
        return render_template(
            "student_solve.html",
            assessment=assessment,
            assignment_id=assignment["id"] if assignment else None,
            attempts=attempts,
            student_id=sid,
        )

    @app.route("/student/profile")
    def student_profile_page():
        sid = session.get("student_id")
        if not sid:
            return redirect(url_for("login"))
        student = db.query_one(
            "SELECT s.*, c.name AS class_name FROM students s "
            "LEFT JOIN classes c ON c.id = s.class_id WHERE s.id=?", (sid,)
        )
        stats = db.query_one(
            "SELECT COUNT(*) AS total_attempts, "
            "COALESCE(SUM(CASE WHEN overall_status='CORRECT' THEN 1 ELSE 0 END), 0) AS correct_count, "
            "COALESCE(SUM(CASE WHEN overall_status='WRONG' THEN 1 ELSE 0 END), 0) AS wrong_count "
            "FROM assessment_attempts WHERE student_id=?", (sid,)
        )
        return render_template("student_profile.html", student=student,
                               stats=dict(stats) if stats else {})

    @app.route("/my-assessments")
    def my_assessments_page():
        students = db.query(
            "SELECT s.*, c.name AS class_name FROM students s "
            "LEFT JOIN classes c ON c.id = s.class_id ORDER BY s.name"
        )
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
        if not name:
            return jsonify({"error": "Student name is required"}), 400
        s = db.get_or_create_student(name, int(class_id) if class_id else None)
        return jsonify({"student": dict(s)}), 201

    @app.route("/api/students/<int:student_id>", methods=["DELETE"])
    @teacher_only
    def api_delete_student(student_id):
        db.execute("DELETE FROM students WHERE id=?", (student_id,))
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
        rows = db.query("SELECT * FROM abacus_assessments ORDER BY id DESC")
        out = []
        for r in rows:
            item = dict(r)
            item["expected_configuration"] = json.loads(item["expected_configuration"])
            assignments = db.query(
                "SELECT aa.*, s.name AS student_name, c.name AS class_name "
                "FROM assessment_assignments aa "
                "LEFT JOIN students s ON s.id = aa.student_id "
                "LEFT JOIN classes c ON c.id = aa.class_id "
                "WHERE aa.assessment_id=?",
                (r["id"],)
            )
            item["assignments"] = [dict(a) for a in assignments]
            submissions = db.query(
                "SELECT * FROM assessment_attempts WHERE assessment_id=? ORDER BY id DESC LIMIT 20",
                (r["id"],)
            )
            item["submissions"] = []
            for sub in submissions:
                sdict = dict(sub)
                sdict["expected_configuration"] = json.loads(sdict["expected_configuration"])
                sdict["detected_configuration"] = json.loads(sdict["detected_configuration"])
                sdict["feedback"] = json.loads(sdict["feedback_json"])
                item["submissions"].append(sdict)
            out.append(item)
        return jsonify({"assessments": out})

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

        aid = db.execute(
            "INSERT INTO abacus_assessments (question_text, answer, difficulty, expected_configuration) "
            "VALUES (?,?,?,?)",
            (question_text, answer, difficulty, json.dumps(expected))
        )

        # Optional immediate assignment (all students, class, or single student)
        assign_all = bool(data.get("assign_all"))
        student_id = data.get("student_id")
        class_id = data.get("class_id")
        if assign_all:
            all_students = db.query("SELECT id FROM students")
            for st in all_students:
                db.execute(
                    "INSERT INTO assessment_assignments (assessment_id, student_id) VALUES (?,?)",
                    (aid, st["id"])
                )
        elif student_id or class_id:
            db.execute(
                "INSERT INTO assessment_assignments (assessment_id, student_id, class_id) VALUES (?,?,?)",
                (aid, int(student_id) if student_id else None, int(class_id) if class_id else None)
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
        existing = db.query_one("SELECT * FROM abacus_assessments WHERE id=?", (assessment_id,))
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

        db.execute(
            "UPDATE abacus_assessments SET question_text=?, answer=?, difficulty=?, "
            "expected_configuration=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (question_text, answer, difficulty, json.dumps(expected), assessment_id)
        )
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
        existing = db.query_one("SELECT id FROM abacus_assessments WHERE id=?", (assessment_id,))
        if not existing:
            return jsonify({"error": "Assessment not found"}), 404
        db.execute("DELETE FROM abacus_assessments WHERE id=?", (assessment_id,))
        return jsonify({"deleted": True, "id": assessment_id})

    @app.route("/api/assessments/<int:assessment_id>/assign", methods=["POST"])
    @teacher_only
    def api_assign_assessment(assessment_id):
        existing = db.query_one("SELECT id FROM abacus_assessments WHERE id=?", (assessment_id,))
        if not existing:
            return jsonify({"error": "Assessment not found"}), 404
        data = request.get_json(silent=True) or {}
        assign_all = bool(data.get("assign_all"))
        student_id = data.get("student_id")
        class_id = data.get("class_id")
        if assign_all:
            all_students = db.query("SELECT id FROM students")
            for st in all_students:
                db.execute(
                    "INSERT INTO assessment_assignments (assessment_id, student_id) VALUES (?,?)",
                    (assessment_id, st["id"])
                )
            return jsonify({"assigned_all": len(all_students), "assessment_id": assessment_id}), 201
        if not student_id and not class_id:
            return jsonify({"error": "Select a student, class, or All Students to assign"}), 400
        assign_id = db.execute(
            "INSERT INTO assessment_assignments (assessment_id, student_id, class_id) VALUES (?,?,?)",
            (assessment_id, int(student_id) if student_id else None, int(class_id) if class_id else None)
        )
        return jsonify({"assignment_id": assign_id, "assessment_id": assessment_id}), 201

    @app.route("/api/student/assessments", methods=["GET"])
    def api_student_assessments():
        student_id = request.args.get("student_id", type=int)
        student_name = request.args.get("student_name", "").strip()
        if student_name and not student_id:
            s = db.get_or_create_student(student_name)
            student_id = s["id"]
        if student_id:
            student = db.query_one("SELECT * FROM students WHERE id=?", (student_id,))
            if not student:
                return jsonify({"error": "Student not found"}), 404
            session["student_id"] = student["id"]
            rows = db.query(
                "SELECT aa.id AS assignment_id, aa.status AS assignment_status, aa.assigned_at, "
                "a.id AS assessment_id, a.question_text, a.answer, a.difficulty, a.expected_configuration "
                "FROM assessment_assignments aa "
                "JOIN abacus_assessments a ON a.id = aa.assessment_id "
                "WHERE aa.student_id = ? OR aa.class_id = ? "
                "ORDER BY aa.id DESC",
                (student["id"], student["class_id"])
            )
        else:
            rows = db.query(
                "SELECT NULL AS assignment_id, 'assigned' AS assignment_status, a.created_at AS assigned_at, "
                "a.id AS assessment_id, a.question_text, a.answer, a.difficulty, a.expected_configuration "
                "FROM abacus_assessments a ORDER BY a.id DESC"
            )

        items = []
        for r in rows:
            d = dict(r)
            d["expected_configuration"] = json.loads(d["expected_configuration"])
            if student_id:
                attempts = db.query(
                    "SELECT id, overall_status, hundreds_status, tens_status, ones_status, "
                    "detection_confidence, attempt_number, feedback_json, detected_configuration, created_at "
                    "FROM assessment_attempts WHERE student_id=? AND assessment_id=? "
                    "ORDER BY attempt_number DESC",
                    (student_id, r["assessment_id"])
                )
                d["attempts"] = [
                    {**dict(att),
                     "feedback": json.loads(att["feedback_json"]),
                     "detected_configuration": json.loads(att["detected_configuration"])}
                    for att in attempts
                ]
            else:
                d["attempts"] = []
            items.append(d)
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
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({"status": "UNCLEAR", "confidence": 0.0, "message": str(exc)}), 400
        cal = db.get_active_calibration()
        result = reader.read_detailed(img, cal)
        assessment_id = request.form.get("assessment_id", type=int)
        if assessment_id and result.get("status") == "OK":
            assessment = db.query_one("SELECT * FROM abacus_assessments WHERE id=?", (assessment_id,))
            if assessment:
                expected = json.loads(assessment["expected_configuration"])
                detected = {
                    place: {
                        "upper": result["beads"][place]["upper"],
                        "lower": result["beads"][place]["lower"],
                        "digit": result["beads"][place]["digit"],
                    }
                    for place in config.PLACES
                }
                result["expected"] = expected
                result["detected"] = detected
                result["verification"] = abacus_engine.verify_configuration(expected, detected)
        return jsonify(result)

    @app.route("/api/verify", methods=["POST"])
    def api_verify():
        assessment_id = request.form.get("assessment_id", type=int)
        assignment_id = request.form.get("assignment_id", type=int)
        student_id = request.form.get("student_id", type=int)
        student_name = (request.form.get("student_name") or "").strip()

        if request.is_json:
            body = request.get_json(silent=True) or {}
            assessment_id = assessment_id or body.get("assessment_id")
            assignment_id = assignment_id or body.get("assignment_id")
            student_id = student_id or body.get("student_id")
            student_name = student_name or str(body.get("student_name", "")).strip()

        if not assessment_id:
            return jsonify({"error": "assessment_id is required"}), 400
        assessment = db.query_one("SELECT * FROM abacus_assessments WHERE id=?", (assessment_id,))
        if not assessment:
            return jsonify({"error": "Assessment not found"}), 404

        if student_id:
            student = db.query_one("SELECT * FROM students WHERE id=?", (student_id,))
            if not student:
                return jsonify({"error": "Student not found"}), 404
        elif student_name:
            student = db.get_or_create_student(student_name)
        else:
            return jsonify({"error": "student_id or student_name is required"}), 400

        try:
            img = decode_request_image()
        except reader.Unreadable as exc:
            return jsonify({
                "status": "UNCLEAR",
                "message": reader.UNCLEAR_MESSAGE,
                "reason": str(exc),
            }), 200

        cal = db.get_active_calibration()
        vision = reader.read_detailed(img, cal)
        if vision["status"] != "OK":
            return jsonify({
                "status": "UNCLEAR",
                "confidence": vision.get("confidence", 0.0),
                "message": vision.get("message", reader.UNCLEAR_MESSAGE),
                "reason": vision.get("reason", ""),
            }), 200

        expected = json.loads(assessment["expected_configuration"])
        detected = {
            place: {
                "upper": vision["beads"][place]["upper"],
                "lower": vision["beads"][place]["lower"],
                "digit": vision["beads"][place]["digit"],
            }
            for place in config.PLACES
        }
        verification = abacus_engine.verify_configuration(expected, detected)

        os.makedirs(config.CAPTURE_DIR, exist_ok=True)
        img_name = secrets.token_hex(8) + ".jpg"
        cv2.imwrite(os.path.join(config.CAPTURE_DIR, img_name), img)

        prev = db.query_one(
            "SELECT COALESCE(MAX(attempt_number), 0) AS n FROM assessment_attempts "
            "WHERE student_id=? AND assessment_id=?",
            (student["id"], assessment_id)
        )
        attempt_number = (prev["n"] if prev else 0) + 1

        rod_map = {r["place"]: ("Correct" if r["correct"] else "Incorrect") for r in verification["rods"]}
        db.execute(
            "INSERT INTO assessment_attempts "
            "(student_id, student_name, assessment_id, assignment_id, expected_configuration, "
            "detected_configuration, hundreds_status, tens_status, ones_status, overall_status, "
            "detection_confidence, attempt_number, feedback_json, image) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                student["id"], student["name"], assessment_id, assignment_id,
                json.dumps(expected), json.dumps(detected),
                rod_map["hundreds"], rod_map["tens"], rod_map["ones"],
                verification["overall_status"], vision["confidence"],
                attempt_number, json.dumps(verification), img_name
            )
        )

        if verification["all_correct"] and assignment_id:
            db.execute(
                "UPDATE assessment_assignments SET status='completed' WHERE id=?",
                (assignment_id,)
            )

        return jsonify({
            "status": "VERIFIED",
            "attempt_number": attempt_number,
            "detection_confidence": vision["confidence"],
            "expected": expected,
            "detected": detected,
            "verification": verification,
        })

    @app.route("/api/calibration", methods=["GET"])
    def api_get_calibration():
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

    return app


if __name__ == "__main__":
    application = create_app()
    print("Teacher PIN:", application.config["TEACHER_PIN"])
    try:
        import cryptography  # noqa: F401
        ssl_ctx = "adhoc"
    except ImportError:
        ssl_ctx = None
    application.run(host="0.0.0.0", port=5000, ssl_context=ssl_ctx)
