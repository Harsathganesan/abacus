"""Database layer supporting MongoDB Atlas (production/.env) and SQLite (tests/fallback)."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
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
  student_answer TEXT,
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

_mongo_client = None


def use_mongo():
    return bool(config.MONGO_URI) and not os.environ.get("PYTEST_CURRENT_TEST")


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _mdb():
    global _mongo_client
    from pymongo import MongoClient
    if _mongo_client is None:
        _mongo_client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=8000)
    return _mongo_client[config.MONGO_DB_NAME]


def _next_id(col_name):
    from pymongo import ReturnDocument
    doc = _mdb().counters.find_one_and_update(
        {"_id": col_name},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return int(doc["seq"])


# ------------------------------------------------------------------
# SQLite helpers (kept for offline tests & quick-practice fallback)
# ------------------------------------------------------------------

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


def _seed_defaults_sqlite(con):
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
    a_cols = {r[1] for r in con.execute("PRAGMA table_info(assessment_attempts)").fetchall()}
    if "student_answer" not in a_cols:
        con.execute("ALTER TABLE assessment_attempts ADD COLUMN student_answer TEXT")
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
    if use_mongo():
        db = _mdb()
        if db.classes.count_documents({}) == 0:
            cid = _next_id("classes")
            db.classes.insert_one({"id": cid, "name": "Class 1A", "created_at": _now()})
        if db.abacus_calibrations.count_documents({}) == 0:
            db.abacus_calibrations.insert_one({
                "id": _next_id("abacus_calibrations"),
                "name": "Default 3-Rod Soroban",
                "owner_role": "teacher",
                "config_json": json.dumps(config.DEFAULT_CALIBRATION),
                "is_default": 1,
                "updated_at": _now(),
            })
        return
    with connect() as con:
        con.executescript(SCHEMA)
        _migrate_columns(con)
        _seed_defaults_sqlite(con)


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
    return query(
        "SELECT learner, COUNT(*) AS attempts, "
        "SUM(hundreds_ok AND tens_ok AND ones_ok) AS complete, "
        "SUM(1 - hundreds_ok) AS hundreds_wrong, SUM(1 - tens_ok) AS tens_wrong, "
        "SUM(1 - ones_ok) AS ones_wrong FROM attempts GROUP BY learner ORDER BY learner")


def history():
    return query(
        "SELECT a.*, e.text, e.answer FROM attempts a JOIN exercises e "
        "ON e.id = a.exercise_id ORDER BY a.id DESC LIMIT 200")


# ------------------------------------------------------------------
# Unified Repository Functions (MongoDB Atlas + SQLite)
# ------------------------------------------------------------------

def register_teacher(username, email, password):
    uname = username.strip()
    mail = email.strip().lower()
    pw_hash = generate_password_hash(password)
    if use_mongo():
        db = _mdb()
        existing = db.users.find_one({
            "$or": [
                {"username_lower": uname.lower()},
                {"email": mail},
            ]
        })
        if existing:
            raise ValueError("Username or email is already registered.")
        doc = {
            "id": _next_id("users"),
            "username": uname,
            "username_lower": uname.lower(),
            "email": mail,
            "password_hash": pw_hash,
            "role": "teacher",
            "display_name": uname,
            "created_at": _now(),
        }
        db.users.insert_one(doc)
        return doc
    if query_one("SELECT id FROM users WHERE LOWER(username)=LOWER(?) OR LOWER(email)=LOWER(?)",
                 (uname, mail)):
        raise ValueError("Username or email is already registered.")
    uid = execute(
        "INSERT INTO users (username, email, password_hash, role, display_name) VALUES (?,?,?,?,?)",
        (uname, mail, pw_hash, "teacher", uname)
    )
    return dict(query_one("SELECT * FROM users WHERE id=?", (uid,)))


def authenticate_teacher(identifier, password):
    ident = identifier.strip().lower()
    if use_mongo():
        user = _mdb().users.find_one({
            "role": "teacher",
            "$or": [{"username_lower": ident}, {"email": ident}],
        })
        if not user or not user.get("password_hash"):
            return None
        if not check_password_hash(user["password_hash"], password):
            return None
        return user
    user = query_one(
        "SELECT * FROM users WHERE role='teacher' AND (LOWER(username)=LOWER(?) OR LOWER(email)=LOWER(?))",
        (ident, ident)
    )
    if not user or not user["password_hash"]:
        return None
    if not check_password_hash(user["password_hash"], password):
        return None
    return dict(user)


def list_classes():
    if use_mongo():
        return list(_mdb().classes.find({}, {"_id": 0}).sort("name", 1))
    return [dict(r) for r in query("SELECT * FROM classes ORDER BY name")]


def get_or_create_student(name, class_id=None, dob=None):
    clean = " ".join(name.split())[:40]
    if use_mongo():
        db = _mdb()
        row = db.students.find_one({"name_lower": clean.lower()}, {"_id": 0})
        if row:
            updates = {}
            if dob is not None:
                updates["dob"] = dob
            if class_id is not None:
                updates["class_id"] = int(class_id)
            if updates:
                db.students.update_one({"id": row["id"]}, {"$set": updates})
                row.update(updates)
            return row
        if class_id is None:
            cls = db.classes.find_one({}, sort=[("id", 1)])
            class_id = cls["id"] if cls else 1
        sid = _next_id("students")
        doc = {
            "id": sid,
            "name": clean,
            "name_lower": clean.lower(),
            "dob": dob,
            "class_id": int(class_id) if class_id else None,
            "created_at": _now(),
        }
        db.students.insert_one(doc)
        return doc
    row = query_one("SELECT * FROM students WHERE LOWER(name)=LOWER(?)", (clean,))
    if row:
        if dob and row["dob"] != dob:
            execute("UPDATE students SET dob=? WHERE id=?", (dob, row["id"]))
            row = query_one("SELECT * FROM students WHERE id=?", (row["id"],))
        return dict(row)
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
    return dict(query_one("SELECT * FROM students WHERE id=?", (sid,)))


def authenticate_student(name, dob):
    clean = " ".join(name.split())
    if not clean or not dob:
        return None
    if use_mongo():
        return _mdb().students.find_one(
            {"name_lower": clean.lower(), "dob": dob.strip()},
            {"_id": 0},
        )
    row = query_one(
        "SELECT * FROM students WHERE LOWER(name)=LOWER(?) AND dob=?",
        (clean, dob.strip()),
    )
    return dict(row) if row else None


def get_student(student_id):
    if use_mongo():
        db = _mdb()
        s = db.students.find_one({"id": int(student_id)}, {"_id": 0})
        if not s:
            return None
        cls = db.classes.find_one({"id": s.get("class_id")}) if s.get("class_id") else None
        s["class_name"] = cls["name"] if cls else "Class 1A"
        return s
    row = query_one(
        "SELECT s.*, c.name AS class_name FROM students s "
        "LEFT JOIN classes c ON c.id = s.class_id WHERE s.id=?",
        (int(student_id),),
    )
    return dict(row) if row else None


def list_students_with_stats():
    if use_mongo():
        db = _mdb()
        classes = {c["id"]: c["name"] for c in db.classes.find({}, {"_id": 0})}
        students = list(db.students.find({}, {"_id": 0}).sort("name", 1))
        for s in students:
            s["class_name"] = classes.get(s.get("class_id"), "Class 1A")
            atts = list(db.assessment_attempts.find({"student_id": s["id"]}, {"overall_status": 1}))
            s["total_attempts"] = len(atts)
            s["correct_count"] = sum(1 for a in atts if a.get("overall_status") == "CORRECT")
            s["wrong_count"] = sum(1 for a in atts if a.get("overall_status") == "WRONG")
        return students
    rows = query(
        "SELECT s.*, c.name AS class_name, "
        "COUNT(a.id) AS total_attempts, "
        "COALESCE(SUM(CASE WHEN a.overall_status='CORRECT' THEN 1 ELSE 0 END), 0) AS correct_count, "
        "COALESCE(SUM(CASE WHEN a.overall_status='WRONG' THEN 1 ELSE 0 END), 0) AS wrong_count "
        "FROM students s "
        "LEFT JOIN classes c ON c.id = s.class_id "
        "LEFT JOIN assessment_attempts a ON a.student_id = s.id "
        "GROUP BY s.id ORDER BY s.name"
    )
    return [dict(r) for r in rows]


def delete_student(student_id):
    if use_mongo():
        db = _mdb()
        db.students.delete_one({"id": int(student_id)})
        db.assessment_assignments.delete_many({"student_id": int(student_id)})
        return
    execute("DELETE FROM students WHERE id=?", (int(student_id),))


def create_assessment(question_text, answer, difficulty, expected_config,
                      assign_all=False, student_id=None, class_id=None):
    if use_mongo():
        db = _mdb()
        aid = _next_id("abacus_assessments")
        now = _now()
        db.abacus_assessments.insert_one({
            "id": aid,
            "question_text": question_text,
            "answer": int(answer),
            "difficulty": difficulty,
            "expected_configuration": json.dumps(expected_config),
            "created_at": now,
            "updated_at": now,
        })
        if assign_all:
            for st in db.students.find({}, {"id": 1}):
                db.assessment_assignments.insert_one({
                    "id": _next_id("assessment_assignments"),
                    "assessment_id": aid,
                    "student_id": st["id"],
                    "class_id": None,
                    "status": "assigned",
                    "assigned_at": now,
                })
        elif student_id or class_id:
            db.assessment_assignments.insert_one({
                "id": _next_id("assessment_assignments"),
                "assessment_id": aid,
                "student_id": int(student_id) if student_id else None,
                "class_id": int(class_id) if class_id else None,
                "status": "assigned",
                "assigned_at": now,
            })
        return aid

    aid = execute(
        "INSERT INTO abacus_assessments (question_text, answer, difficulty, expected_configuration) "
        "VALUES (?,?,?,?)",
        (question_text, int(answer), difficulty, json.dumps(expected_config)),
    )
    if assign_all:
        for st in query("SELECT id FROM students"):
            execute(
                "INSERT INTO assessment_assignments (assessment_id, student_id) VALUES (?,?)",
                (aid, st["id"]),
            )
    elif student_id or class_id:
        execute(
            "INSERT INTO assessment_assignments (assessment_id, student_id, class_id) VALUES (?,?,?)",
            (aid, int(student_id) if student_id else None, int(class_id) if class_id else None),
        )
    return aid


def list_assessments():
    if use_mongo():
        db = _mdb()
        students = {s["id"]: s["name"] for s in db.students.find({}, {"id": 1, "name": 1})}
        classes = {c["id"]: c["name"] for c in db.classes.find({}, {"id": 1, "name": 1})}
        out = []
        for r in db.abacus_assessments.find({}, {"_id": 0}).sort("id", -1):
            r["expected_configuration"] = json.loads(r["expected_configuration"])
            assigns = list(db.assessment_assignments.find({"assessment_id": r["id"]}, {"_id": 0}))
            for a in assigns:
                a["student_name"] = students.get(a.get("student_id"))
                a["class_name"] = classes.get(a.get("class_id"))
            r["assignments"] = assigns
            subs = list(db.assessment_attempts.find({"assessment_id": r["id"]}, {"_id": 0}).sort("id", -1).limit(20))
            for s in subs:
                s["expected_configuration"] = json.loads(s["expected_configuration"])
                s["detected_configuration"] = json.loads(s["detected_configuration"])
                s["feedback"] = json.loads(s["feedback_json"])
            r["submissions"] = subs
            out.append(r)
        return out

    rows = query("SELECT * FROM abacus_assessments ORDER BY id DESC")
    out = []
    for r in rows:
        item = dict(r)
        item["expected_configuration"] = json.loads(item["expected_configuration"])
        assignments = query(
            "SELECT aa.*, s.name AS student_name, c.name AS class_name "
            "FROM assessment_assignments aa "
            "LEFT JOIN students s ON s.id = aa.student_id "
            "LEFT JOIN classes c ON c.id = aa.class_id "
            "WHERE aa.assessment_id=?",
            (r["id"],),
        )
        item["assignments"] = [dict(a) for a in assignments]
        submissions = query(
            "SELECT * FROM assessment_attempts WHERE assessment_id=? ORDER BY id DESC LIMIT 20",
            (r["id"],),
        )
        item["submissions"] = []
        for sub in submissions:
            sdict = dict(sub)
            sdict["expected_configuration"] = json.loads(sdict["expected_configuration"])
            sdict["detected_configuration"] = json.loads(sdict["detected_configuration"])
            sdict["feedback"] = json.loads(sdict["feedback_json"])
            item["submissions"].append(sdict)
        out.append(item)
    return out


def get_assessment(assessment_id):
    if use_mongo():
        doc = _mdb().abacus_assessments.find_one({"id": int(assessment_id)}, {"_id": 0})
        return doc
    row = query_one("SELECT * FROM abacus_assessments WHERE id=?", (int(assessment_id),))
    return dict(row) if row else None


def count_assignments(assessment_id):
    if use_mongo():
        return _mdb().assessment_assignments.count_documents({"assessment_id": int(assessment_id)})
    return query_one(
        "SELECT COUNT(*) AS n FROM assessment_assignments WHERE assessment_id=?",
        (int(assessment_id),),
    )["n"]


def update_assessment(assessment_id, question_text, answer, difficulty, expected_config):
    if use_mongo():
        _mdb().abacus_assessments.update_one(
            {"id": int(assessment_id)},
            {"$set": {
                "question_text": question_text,
                "answer": int(answer),
                "difficulty": difficulty,
                "expected_configuration": json.dumps(expected_config),
                "updated_at": _now(),
            }},
        )
        return
    execute(
        "UPDATE abacus_assessments SET question_text=?, answer=?, difficulty=?, "
        "expected_configuration=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
        (question_text, int(answer), difficulty, json.dumps(expected_config), int(assessment_id)),
    )


def delete_assessment(assessment_id):
    if use_mongo():
        db = _mdb()
        db.abacus_assessments.delete_one({"id": int(assessment_id)})
        db.assessment_assignments.delete_many({"assessment_id": int(assessment_id)})
        db.assessment_attempts.delete_many({"assessment_id": int(assessment_id)})
        return
    execute("DELETE FROM abacus_assessments WHERE id=?", (int(assessment_id),))


def assign_assessment(assessment_id, assign_all=False, student_id=None, class_id=None):
    if use_mongo():
        db = _mdb()
        now = _now()
        if assign_all:
            sts = list(db.students.find({}, {"id": 1}))
            for st in sts:
                db.assessment_assignments.insert_one({
                    "id": _next_id("assessment_assignments"),
                    "assessment_id": int(assessment_id),
                    "student_id": st["id"],
                    "class_id": None,
                    "status": "assigned",
                    "assigned_at": now,
                })
            return {"assigned_all": len(sts)}
        aid = _next_id("assessment_assignments")
        db.assessment_assignments.insert_one({
            "id": aid,
            "assessment_id": int(assessment_id),
            "student_id": int(student_id) if student_id else None,
            "class_id": int(class_id) if class_id else None,
            "status": "assigned",
            "assigned_at": now,
        })
        return {"assignment_id": aid}

    if assign_all:
        sts = query("SELECT id FROM students")
        for st in sts:
            execute(
                "INSERT INTO assessment_assignments (assessment_id, student_id) VALUES (?,?)",
                (int(assessment_id), st["id"]),
            )
        return {"assigned_all": len(sts)}
    assign_id = execute(
        "INSERT INTO assessment_assignments (assessment_id, student_id, class_id) VALUES (?,?,?)",
        (int(assessment_id), int(student_id) if student_id else None, int(class_id) if class_id else None),
    )
    return {"assignment_id": assign_id}


def get_student_assessments(student_id=None):
    if use_mongo():
        db = _mdb()
        items = []
        if student_id:
            st = get_student(student_id)
            if not st:
                return None
            assigns = list(db.assessment_assignments.find({
                "$or": [{"student_id": st["id"]}, {"class_id": st.get("class_id")}]
            }, {"_id": 0}).sort("id", -1))
            for asg in assigns:
                a = db.abacus_assessments.find_one({"id": asg["assessment_id"]}, {"_id": 0})
                if not a:
                    continue
                atts = list(db.assessment_attempts.find(
                    {"student_id": st["id"], "assessment_id": a["id"]}, {"_id": 0}
                ).sort("attempt_number", -1))
                for att in atts:
                    att["feedback"] = json.loads(att["feedback_json"])
                    att["detected_configuration"] = json.loads(att["detected_configuration"])
                items.append({
                    "assignment_id": asg["id"],
                    "assignment_status": asg["status"],
                    "assigned_at": asg["assigned_at"],
                    "assessment_id": a["id"],
                    "question_text": a["question_text"],
                    "answer": a["answer"],
                    "difficulty": a["difficulty"],
                    "expected_configuration": json.loads(a["expected_configuration"]),
                    "attempts": atts,
                })
        else:
            for a in db.abacus_assessments.find({}, {"_id": 0}).sort("id", -1):
                items.append({
                    "assignment_id": None,
                    "assignment_status": "assigned",
                    "assigned_at": a["created_at"],
                    "assessment_id": a["id"],
                    "question_text": a["question_text"],
                    "answer": a["answer"],
                    "difficulty": a["difficulty"],
                    "expected_configuration": json.loads(a["expected_configuration"]),
                    "attempts": [],
                })
        return items

    if student_id:
        student = query_one("SELECT * FROM students WHERE id=?", (int(student_id),))
        if not student:
            return None
        rows = query(
            "SELECT aa.id AS assignment_id, aa.status AS assignment_status, aa.assigned_at, "
            "a.id AS assessment_id, a.question_text, a.answer, a.difficulty, a.expected_configuration "
            "FROM assessment_assignments aa "
            "JOIN abacus_assessments a ON a.id = aa.assessment_id "
            "WHERE aa.student_id = ? OR aa.class_id = ? "
            "ORDER BY aa.id DESC",
            (student["id"], student["class_id"]),
        )
    else:
        rows = query(
            "SELECT NULL AS assignment_id, 'assigned' AS assignment_status, a.created_at AS assigned_at, "
            "a.id AS assessment_id, a.question_text, a.answer, a.difficulty, a.expected_configuration "
            "FROM abacus_assessments a ORDER BY a.id DESC"
        )
    items = []
    for r in rows:
        d = dict(r)
        d["expected_configuration"] = json.loads(d["expected_configuration"])
        if student_id:
            attempts = query(
                "SELECT id, overall_status, hundreds_status, tens_status, ones_status, "
                "detection_confidence, attempt_number, feedback_json, detected_configuration, created_at "
                "FROM assessment_attempts WHERE student_id=? AND assessment_id=? "
                "ORDER BY attempt_number DESC",
                (int(student_id), r["assessment_id"]),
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
    return items


def get_student_dashboard(student_id):
    st = get_student(student_id)
    if not st:
        return None, [], {}
    if use_mongo():
        db = _mdb()
        assigns = list(db.assessment_assignments.find({
            "$or": [{"student_id": st["id"]}, {"class_id": st.get("class_id")}]
        }, {"_id": 0}).sort("id", -1).limit(10))
        assigned_list = []
        for asg in assigns:
            a = db.abacus_assessments.find_one({"id": asg["assessment_id"]}, {"_id": 0})
            if a:
                assigned_list.append({
                    "assignment_id": asg["id"],
                    "assignment_status": asg["status"],
                    "assigned_at": asg["assigned_at"],
                    "assessment_id": a["id"],
                    "question_text": a["question_text"],
                    "created_at": a["created_at"],
                })
        total_assigned = db.assessment_assignments.count_documents({
            "$or": [{"student_id": st["id"]}, {"class_id": st.get("class_id")}]
        })
        correct_count = db.assessment_attempts.count_documents({"student_id": st["id"], "overall_status": "CORRECT"})
        wrong_count = db.assessment_attempts.count_documents({"student_id": st["id"], "overall_status": "WRONG"})
        return st, assigned_list, {
            "total_assigned": total_assigned,
            "correct_count": correct_count,
            "wrong_count": wrong_count,
        }

    assigned = query(
        "SELECT aa.id AS assignment_id, aa.status AS assignment_status, aa.assigned_at, "
        "a.id AS assessment_id, a.question_text, a.created_at "
        "FROM assessment_assignments aa "
        "JOIN abacus_assessments a ON a.id = aa.assessment_id "
        "WHERE aa.student_id = ? OR aa.class_id = ? "
        "ORDER BY aa.id DESC LIMIT 10",
        (st["id"], st["class_id"]),
    )
    stats = query_one(
        "SELECT "
        "(SELECT COUNT(*) FROM assessment_assignments WHERE student_id=? OR class_id=?) AS total_assigned, "
        "(SELECT COUNT(*) FROM assessment_attempts WHERE student_id=? AND overall_status='CORRECT') AS correct_count, "
        "(SELECT COUNT(*) FROM assessment_attempts WHERE student_id=? AND overall_status='WRONG') AS wrong_count",
        (st["id"], st["class_id"], st["id"], st["id"]),
    )
    return st, [dict(r) for r in assigned], dict(stats) if stats else {}


def get_student_solve_context(assessment_id, student_id):
    assessment = get_assessment(assessment_id)
    if not assessment:
        return None, None, []
    if use_mongo():
        db = _mdb()
        asg = db.assessment_assignments.find_one(
            {"assessment_id": int(assessment_id), "student_id": int(student_id)},
            {"_id": 0}, sort=[("id", -1)],
        )
        atts = list(db.assessment_attempts.find(
            {"student_id": int(student_id), "assessment_id": int(assessment_id)},
            {"_id": 0},
        ).sort("attempt_number", -1))
        return assessment, (asg["id"] if asg else None), atts
    assignment = query_one(
        "SELECT id FROM assessment_assignments WHERE assessment_id=? AND student_id=? ORDER BY id DESC LIMIT 1",
        (int(assessment_id), int(student_id)),
    )
    attempts = query(
        "SELECT * FROM assessment_attempts WHERE student_id=? AND assessment_id=? ORDER BY attempt_number DESC",
        (int(student_id), int(assessment_id)),
    )
    return assessment, (assignment["id"] if assignment else None), [dict(r) for r in attempts]


def record_assessment_attempt(student_id, student_name, assessment_id, assignment_id,
                              expected, detected, verification, confidence, image_ref,
                              student_answer=None):
    rod_map = {r["place"]: ("Correct" if r["correct"] else "Incorrect") for r in verification["rods"]}
    h_stat = rod_map.get("hundreds", "Correct")
    t_stat = rod_map.get("tens", "Correct")
    o_stat = rod_map.get("ones", "Correct")

    if use_mongo():
        db = _mdb()
        prev = db.assessment_attempts.find_one(
            {"student_id": int(student_id), "assessment_id": int(assessment_id)},
            sort=[("attempt_number", -1)],
        )
        attempt_number = (prev["attempt_number"] if prev else 0) + 1
        db.assessment_attempts.insert_one({
            "id": _next_id("assessment_attempts"),
            "student_id": int(student_id),
            "student_name": student_name,
            "assessment_id": int(assessment_id),
            "assignment_id": int(assignment_id) if assignment_id else None,
            "student_answer": str(student_answer) if student_answer is not None else None,
            "expected_configuration": json.dumps(expected),
            "detected_configuration": json.dumps(detected),
            "hundreds_status": h_stat,
            "tens_status": t_stat,
            "ones_status": o_stat,
            "overall_status": verification["overall_status"],
            "detection_confidence": float(confidence),
            "attempt_number": attempt_number,
            "feedback_json": json.dumps(verification),
            "image": image_ref,
            "created_at": _now(),
        })
        if verification["all_correct"] and assignment_id:
            db.assessment_assignments.update_one(
                {"id": int(assignment_id)},
                {"$set": {"status": "completed"}},
            )
        return attempt_number

    prev = query_one(
        "SELECT COALESCE(MAX(attempt_number), 0) AS n FROM assessment_attempts "
        "WHERE student_id=? AND assessment_id=?",
        (int(student_id), int(assessment_id)),
    )
    attempt_number = (prev["n"] if prev else 0) + 1
    execute(
        "INSERT INTO assessment_attempts "
        "(student_id, student_name, assessment_id, assignment_id, student_answer, expected_configuration, "
        "detected_configuration, hundreds_status, tens_status, ones_status, overall_status, "
        "detection_confidence, attempt_number, feedback_json, image) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            int(student_id), student_name, int(assessment_id),
            int(assignment_id) if assignment_id else None,
            str(student_answer) if student_answer is not None else None,
            json.dumps(expected), json.dumps(detected),
            h_stat, t_stat, o_stat,
            verification["overall_status"], float(confidence),
            attempt_number, json.dumps(verification), image_ref,
        ),
    )
    if verification["all_correct"] and assignment_id:
        execute("UPDATE assessment_assignments SET status='completed' WHERE id=?", (int(assignment_id),))
    return attempt_number


def update_submission_verification(attempt_id, detected, verification, confidence):
    rod_map = {r["place"]: ("Correct" if r["correct"] else "Incorrect") for r in verification["rods"]}
    h_stat = rod_map.get("hundreds", "Correct")
    t_stat = rod_map.get("tens", "Correct")
    o_stat = rod_map.get("ones", "Correct")
    if use_mongo():
        _mdb().assessment_attempts.update_one(
            {"id": int(attempt_id)},
            {"$set": {
                "detected_configuration": json.dumps(detected),
                "hundreds_status": h_stat,
                "tens_status": t_stat,
                "ones_status": o_stat,
                "overall_status": verification["overall_status"],
                "detection_confidence": float(confidence),
                "feedback_json": json.dumps(verification),
            }},
        )
        return
    execute(
        "UPDATE assessment_attempts SET detected_configuration=?, hundreds_status=?, "
        "tens_status=?, ones_status=?, overall_status=?, detection_confidence=?, "
        "feedback_json=? WHERE id=?",
        (
            json.dumps(detected), h_stat, t_stat, o_stat,
            verification["overall_status"], float(confidence),
            json.dumps(verification), int(attempt_id),
        ),
    )


def list_submissions(limit=100):
    if use_mongo():
        db = _mdb()
        assessments = {a["id"]: a for a in db.abacus_assessments.find({}, {"id": 1, "question_text": 1, "answer": 1})}
        subs = list(db.assessment_attempts.find({}, {"_id": 0}).sort("id", -1).limit(limit))
        for s in subs:
            a = assessments.get(s.get("assessment_id"), {})
            s["question_text"] = a.get("question_text", "")
            s["answer"] = a.get("answer", 0)
        return subs
    rows = query(
        "SELECT a.*, aa.question_text, aa.answer "
        "FROM assessment_attempts a "
        "JOIN abacus_assessments aa ON aa.id = a.assessment_id "
        "ORDER BY a.id DESC LIMIT ?",
        (limit,),
    )
    return [dict(r) for r in rows]


def get_submission(attempt_id):
    if use_mongo():
        db = _mdb()
        s = db.assessment_attempts.find_one({"id": int(attempt_id)}, {"_id": 0})
        if not s:
            return None
        a = db.abacus_assessments.find_one({"id": s.get("assessment_id")}, {"_id": 0}) or {}
        s["question_text"] = a.get("question_text", "")
        s["answer"] = a.get("answer", 0)
        return s
    row = query_one(
        "SELECT a.*, aa.question_text, aa.answer "
        "FROM assessment_attempts a "
        "JOIN abacus_assessments aa ON aa.id = a.assessment_id "
        "WHERE a.id=?",
        (int(attempt_id),),
    )
    return dict(row) if row else None


def get_active_calibration():
    if use_mongo():
        row = _mdb().abacus_calibrations.find_one({}, {"_id": 0}, sort=[("is_default", -1), ("id", -1)])
        return json.loads(row["config_json"]) if row else dict(config.DEFAULT_CALIBRATION)
    row = query_one("SELECT * FROM abacus_calibrations ORDER BY is_default DESC, id DESC LIMIT 1")
    if not row:
        return dict(config.DEFAULT_CALIBRATION)
    return json.loads(row["config_json"])


def save_calibration(cfg, name="Custom Calibration", owner_role="teacher"):
    payload = json.dumps(cfg)
    if use_mongo():
        db = _mdb()
        existing = db.abacus_calibrations.find_one({"is_default": 1})
        if existing:
            db.abacus_calibrations.update_one(
                {"id": existing["id"]},
                {"$set": {"name": name, "owner_role": owner_role, "config_json": payload, "updated_at": _now()}},
            )
            return existing["id"]
        cid = _next_id("abacus_calibrations")
        db.abacus_calibrations.insert_one({
            "id": cid, "name": name, "owner_role": owner_role,
            "config_json": payload, "is_default": 1, "updated_at": _now(),
        })
        return cid

    existing = query_one("SELECT id FROM abacus_calibrations WHERE is_default=1 LIMIT 1")
    if existing:
        execute(
            "UPDATE abacus_calibrations SET name=?, owner_role=?, config_json=?, "
            "updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (name, owner_role, payload, existing["id"]),
        )
        return existing["id"]
    return execute(
        "INSERT INTO abacus_calibrations (name, owner_role, config_json, is_default) VALUES (?,?,?,1)",
        (name, owner_role, payload),
    )


def dashboard_summary():
    if use_mongo():
        db = _mdb()
        total_assigned = db.assessment_assignments.count_documents({})
        completed_assigned = db.assessment_assignments.count_documents({"status": "completed"})
        total_attempts = db.assessment_attempts.count_documents({})
        correct_attempts = db.assessment_attempts.count_documents({"overall_status": "CORRECT"})
        incorrect_attempts = db.assessment_attempts.count_documents({"overall_status": "WRONG"})
        h_err = db.assessment_attempts.count_documents({"hundreds_status": "Incorrect"})
        t_err = db.assessment_attempts.count_documents({"tens_status": "Incorrect"})
        o_err = db.assessment_attempts.count_documents({"ones_status": "Incorrect"})
        return {
            "totals": {
                "total_assigned": total_assigned,
                "completed_assigned": completed_assigned,
                "total_attempts": total_attempts,
                "correct_attempts": correct_attempts,
                "incorrect_attempts": incorrect_attempts,
            },
            "students": list_students_with_stats(),
            "place_errors": {
                "hundreds_errors": h_err,
                "tens_errors": t_err,
                "ones_errors": o_err,
            },
            "recent_submissions": list_submissions(50),
        }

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
    return {
        "totals": dict(totals) if totals else {},
        "students": [dict(r) for r in students_perf],
        "place_errors": dict(place_errors) if place_errors else {},
        "recent_submissions": list_submissions(50),
    }


def save_confirmed_abacus_result(teacher_name: str, payload: dict) -> dict:
    """Persist teacher-confirmed rod-classification assessment result in MongoDB or SQLite."""
    import time
    record = {
        "teacher_name": teacher_name or "Teacher",
        "student_id": payload.get("student_id"),
        "assessment_id": payload.get("assessment_id"),
        "expected_answer": int(payload["expected_answer"]),
        "detected_answer": payload.get("detected_answer"),
        "confirmed_answer": int(payload["confirmed_answer"]),
        "per_rod_predictions": payload.get("per_rod_predictions") or [],
        "confidence_scores": payload.get("confidence_scores") or [],
        "recognition_status": payload.get("recognition_status") or "RECOGNIZED",
        "model_version": payload.get("model_version") or "NOT_TRAINED",
        "calibration_version": payload.get("calibration_version") or "default",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if use_mongo():
        res = _mdb()["confirmed_abacus_results"].insert_one(dict(record))
        record["id"] = str(res.inserted_id)
        return record

    with connect() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS confirmed_abacus_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                teacher_name TEXT,
                student_id INTEGER,
                assessment_id INTEGER,
                expected_answer INTEGER,
                detected_answer INTEGER,
                confirmed_answer INTEGER,
                per_rod_predictions_json TEXT,
                confidence_scores_json TEXT,
                recognition_status TEXT,
                model_version TEXT,
                calibration_version TEXT,
                created_at TEXT
            )"""
        )
        cur = c.execute(
            """INSERT INTO confirmed_abacus_results (
                teacher_name, student_id, assessment_id, expected_answer, detected_answer,
                confirmed_answer, per_rod_predictions_json, confidence_scores_json,
                recognition_status, model_version, calibration_version, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                record["teacher_name"],
                record["student_id"],
                record["assessment_id"],
                record["expected_answer"],
                record["detected_answer"],
                record["confirmed_answer"],
                json.dumps(record["per_rod_predictions"]),
                json.dumps(record["confidence_scores"]),
                record["recognition_status"],
                record["model_version"],
                record["calibration_version"],
                record["created_at"],
            ),
        )
        record["id"] = cur.lastrowid
    return record
