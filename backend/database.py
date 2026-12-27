"""SQLite practice, assessment, calibration, and analytics records."""
import json
import os
import sqlite3
from contextlib import contextmanager
from werkzeug.security import check_password_hash, generate_password_hash

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS exercises (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  text TEXT NOT NULL,
  answer INTEGER NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  exercise_id INTEGER NOT NULL REFERENCES exercises(id),
  learner TEXT NOT NULL,
  reading INTEGER NOT NULL,
  hundreds_ok INTEGER NOT NULL,
  tens_ok INTEGER NOT NULL,
  ones_ok INTEGER NOT NULL,
  image TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT UNIQUE NOT NULL,
  email TEXT UNIQUE,
  password_hash TEXT,
  role TEXT NOT NULL CHECK(role IN ('teacher', 'student')),
  display_name TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS classes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT UNIQUE NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS students (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  dob TEXT,
  class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
  user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS abacus_assessments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  question_text TEXT NOT NULL DEFAULT '',
  answer INTEGER NOT NULL CHECK(answer >= 0),
  difficulty TEXT NOT NULL DEFAULT 'medium' CHECK(difficulty IN ('easy', 'medium', 'hard')),
  expected_configuration TEXT NOT NULL,
  created_by INTEGER REFERENCES users(id),
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS assessment_assignments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  assessment_id INTEGER NOT NULL REFERENCES abacus_assessments(id) ON DELETE CASCADE,
  student_id INTEGER REFERENCES students(id) ON DELETE CASCADE,
  class_id INTEGER REFERENCES classes(id) ON DELETE CASCADE,
  status TEXT NOT NULL DEFAULT 'assigned' CHECK(status IN ('assigned', 'completed')),
  assigned_at TEXT DEFAULT CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS assessment_attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  student_id INTEGER REFERENCES students(id) ON DELETE SET NULL,
  student_name TEXT NOT NULL,
  assessment_id INTEGER NOT NULL REFERENCES abacus_assessments(id) ON DELETE CASCADE,
  assignment_id INTEGER REFERENCES assessment_assignments(id) ON DELETE SET NULL,
  expected_configuration TEXT NOT NULL,
  detected_configuration TEXT NOT NULL,
  hundreds_status TEXT NOT NULL,
  tens_status TEXT NOT NULL,
  ones_status TEXT NOT NULL,
  overall_status TEXT NOT NULL,
  detection_confidence REAL NOT NULL DEFAULT 0.0,
  attempt_number INTEGER NOT NULL DEFAULT 1,
  feedback_json TEXT NOT NULL,
  image TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS abacus_calibrations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  owner_role TEXT NOT NULL DEFAULT 'default',
  config_json TEXT NOT NULL,
  is_default INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


@contextmanager
def connect():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        with con:
            yield con
    finally:
        con.close()


def _seed_defaults(con):
    if con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        con.execute("INSERT INTO users (username, role, display_name) VALUES (?,?,?)",
                    ("teacher", "teacher", "Teacher"))
    if con.execute("SELECT COUNT(*) FROM classes").fetchone()[0] == 0:
        cls_id = con.execute("INSERT INTO classes (name) VALUES (?)", ("Class 1A",)).lastrowid
        for name in ("Meena", "Aarav", "Diya"):
            uid = con.execute(
                "INSERT INTO users (username, role, display_name) VALUES (?,?,?)",
                (name.lower(), "student", name)
            ).lastrowid
            con.execute(
                "INSERT INTO students (name, class_id, user_id) VALUES (?,?,?)",
                (name, cls_id, uid)
            )
    if con.execute("SELECT COUNT(*) FROM abacus_calibrations").fetchone()[0] == 0:
        con.execute(
            "INSERT INTO abacus_calibrations (name, owner_role, config_json, is_default) "
            "VALUES (?,?,?,?)",
            ("Default 3-Rod Soroban", "teacher", json.dumps(config.DEFAULT_CALIBRATION), 1)
        )


def _migrate_columns(con):
    u_cols = {r[1] for r in con.execute("PRAGMA table_info(users)").fetchall()}
    if "email" not in u_cols:
        con.execute("ALTER TABLE users ADD COLUMN email TEXT")
    if "password_hash" not in u_cols:
        con.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
    s_cols = {r[1] for r in con.execute("PRAGMA table_info(students)").fetchall()}
    if "dob" not in s_cols:
        con.execute("ALTER TABLE students ADD COLUMN dob TEXT")
    tbl = con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='abacus_assessments'"
    ).fetchone()
    if tbl and tbl[0] and "999" in tbl[0]:
        con.execute("PRAGMA foreign_keys = OFF")
        con.executescript("""
            CREATE TABLE abacus_assessments_new (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              question_text TEXT NOT NULL DEFAULT '',
              answer INTEGER NOT NULL CHECK(answer >= 0),
              difficulty TEXT NOT NULL DEFAULT 'medium' CHECK(difficulty IN ('easy', 'medium', 'hard')),
              expected_configuration TEXT NOT NULL,
              created_by INTEGER REFERENCES users(id),
              created_at TEXT DEFAULT CURRENT_TIMESTAMP,
              updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
            INSERT INTO abacus_assessments_new SELECT * FROM abacus_assessments;
            DROP TABLE abacus_assessments;
            ALTER TABLE abacus_assessments_new RENAME TO abacus_assessments;
        """)
        con.execute("PRAGMA foreign_keys = ON")


def init():
    with connect() as con:
        con.executescript(SCHEMA)
        _migrate_columns(con)
        _seed_defaults(con)


def query(sql, args=()):
    with connect() as con:
        return con.execute(sql, args).fetchall()


def query_one(sql, args=()):
    with connect() as con:
        return con.execute(sql, args).fetchone()


def execute(sql, args=()):
    with connect() as con:
        return con.execute(sql, args).lastrowid


def progress():
    """Attempts and wrong columns for each learner."""
    return query(
        "SELECT learner, COUNT(*) AS attempts, "
        "SUM(hundreds_ok AND tens_ok AND ones_ok) AS complete, "
        "SUM(1 - hundreds_ok) AS hundreds_wrong, SUM(1 - tens_ok) AS tens_wrong, "
        "SUM(1 - ones_ok) AS ones_wrong FROM attempts GROUP BY learner ORDER BY learner")


def history():
    return query(
        "SELECT a.*, e.text, e.answer FROM attempts a JOIN exercises e "
        "ON e.id = a.exercise_id ORDER BY a.id DESC LIMIT 200")


def get_active_calibration():
    row = query_one(
        "SELECT * FROM abacus_calibrations ORDER BY is_default DESC, id DESC LIMIT 1"
    )
    if not row:
        return dict(config.DEFAULT_CALIBRATION)
    return json.loads(row["config_json"])


def save_calibration(cfg, name="Custom Calibration", owner_role="teacher"):
    existing = query_one("SELECT id FROM abacus_calibrations WHERE is_default=1 LIMIT 1")
    payload = json.dumps(cfg)
    if existing:
        execute(
            "UPDATE abacus_calibrations SET name=?, owner_role=?, config_json=?, "
            "updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (name, owner_role, payload, existing["id"])
        )
        return existing["id"]
    return execute(
        "INSERT INTO abacus_calibrations (name, owner_role, config_json, is_default) "
        "VALUES (?,?,?,1)",
        (name, owner_role, payload)
    )


def get_or_create_student(name, class_id=None, dob=None):
    clean = " ".join(name.split())[:40]
    row = query_one("SELECT * FROM students WHERE LOWER(name)=LOWER(?)", (clean,))
    if row:
        if dob and row["dob"] != dob:
            execute("UPDATE students SET dob=? WHERE id=?", (dob, row["id"]))
            row = query_one("SELECT * FROM students WHERE id=?", (row["id"],))
        return row
    if class_id is None:
        cls = query_one("SELECT id FROM classes ORDER BY id LIMIT 1")
        class_id = cls["id"] if cls else None
    uname = clean.lower().replace(" ", "_")
    u = query_one("SELECT id FROM users WHERE username=?", (uname,))
    uid = u["id"] if u else execute(
        "INSERT INTO users (username, role, display_name) VALUES (?,?,?)",
        (uname, "student", clean)
    )
    sid = execute(
        "INSERT INTO students (name, dob, class_id, user_id) VALUES (?,?,?,?)",
        (clean, dob, class_id, uid)
    )
    return query_one("SELECT * FROM students WHERE id=?", (sid,))


def register_teacher(username, email, password):
    uname = username.strip()
    mail = email.strip().lower()
    if query_one("SELECT id FROM users WHERE LOWER(username)=LOWER(?) OR LOWER(email)=LOWER(?)",
                 (uname, mail)):
        raise ValueError("Username or email is already registered.")
    pw_hash = generate_password_hash(password)
    uid = execute(
        "INSERT INTO users (username, email, password_hash, role, display_name) VALUES (?,?,?,?,?)",
        (uname, mail, pw_hash, "teacher", uname)
    )
    return query_one("SELECT * FROM users WHERE id=?", (uid,))


def authenticate_teacher(identifier, password):
    ident = identifier.strip()
    user = query_one(
        "SELECT * FROM users WHERE role='teacher' AND (LOWER(username)=LOWER(?) OR LOWER(email)=LOWER(?))",
        (ident, ident)
    )
    if not user or not user["password_hash"]:
        return None
    if not check_password_hash(user["password_hash"], password):
        return None
    return user


def dashboard_summary():
    """Aggregated teacher performance dashboard metrics."""
    totals = query_one(
        "SELECT "
        "(SELECT COUNT(*) FROM assessment_assignments) AS total_assigned, "
        "(SELECT COUNT(*) FROM assessment_assignments WHERE status='completed') AS completed_assigned, "
        "(SELECT COUNT(*) FROM assessment_attempts) AS total_attempts, "
        "(SELECT COALESCE(SUM(CASE WHEN overall_status='CORRECT' THEN 1 ELSE 0 END), 0) "
        " FROM assessment_attempts) AS correct_attempts, "
        "(SELECT COALESCE(SUM(CASE WHEN overall_status='WRONG' THEN 1 ELSE 0 END), 0) "
        " FROM assessment_attempts) AS incorrect_attempts"
    )
    students_perf = query(
        "SELECT s.id AS student_id, s.name AS student_name, c.name AS class_name, "
        "COUNT(a.id) AS attempts, "
        "COALESCE(SUM(CASE WHEN a.overall_status='CORRECT' THEN 1 ELSE 0 END), 0) AS correct_count, "
        "COALESCE(SUM(CASE WHEN a.overall_status='WRONG' THEN 1 ELSE 0 END), 0) AS incorrect_count, "
        "MAX(a.created_at) AS last_submission "
        "FROM students s "
        "LEFT JOIN classes c ON c.id = s.class_id "
        "LEFT JOIN assessment_attempts a ON a.student_id = s.id "
        "GROUP BY s.id ORDER BY s.name"
    )
    place_errors = query_one(
        "SELECT "
        "COALESCE(SUM(CASE WHEN hundreds_status='Incorrect' THEN 1 ELSE 0 END), 0) AS hundreds_errors, "
        "COALESCE(SUM(CASE WHEN tens_status='Incorrect' THEN 1 ELSE 0 END), 0) AS tens_errors, "
        "COALESCE(SUM(CASE WHEN ones_status='Incorrect' THEN 1 ELSE 0 END), 0) AS ones_errors "
        "FROM assessment_attempts"
    )
    recent_submissions = query(
        "SELECT a.*, aa.question_text, aa.answer "
        "FROM assessment_attempts a "
        "JOIN abacus_assessments aa ON aa.id = a.assessment_id "
        "ORDER BY a.id DESC LIMIT 50"
    )
    return {
        "totals": dict(totals) if totals else {},
        "students": [dict(r) for r in students_perf],
        "place_errors": dict(place_errors) if place_errors else {},
        "recent_submissions": [dict(r) for r in recent_submissions],
    }
