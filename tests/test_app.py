"""Run: python3 -m pytest -v"""
import io
import os
import re
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "backend"))
os.environ["DATA_DIR"] = tempfile.mkdtemp()

import cv2
import pytest

# pyrefly: ignore[missing-import]
import database as db
# pyrefly: ignore[missing-import]
import exercise
# pyrefly: ignore[missing-import]
import reader
# pyrefly: ignore[missing-import]
import synth
from app import create_app


def test_reads_every_digit_on_every_rod():
    for d in range(10):
        value = d * 100 + ((d + 3) % 10) * 10 + (d + 7) % 10
        assert reader.read_board(synth.abacus(value)) == exercise.digits(value)


def test_reads_photograph():
    assert reader.read(synth.photograph(47, seed=1)) == [0, 4, 7]


def test_half_pushed_bead_is_rejected():
    with pytest.raises(reader.Unreadable, match="between positions"):
        reader.read_board(synth.abacus(123, stray=(1, 30)))


def test_blurred_picture_is_rejected():
    with pytest.raises(reader.Unreadable, match="blurred"):
        reader.read(cv2.GaussianBlur(synth.photograph(5), (0, 0), 6))


def test_picture_without_abacus_is_rejected():
    with pytest.raises(reader.Unreadable):
        reader.read(synth.photograph(5)[:60])


def test_exercise_answers():
    assert exercise.evaluate("23 + 14") == 37
    assert exercise.evaluate("120 - 45 + 8") == 83


@pytest.mark.parametrize("text", ["__import__('os')", "5", "2*3", "1 - 9", "999 + 999"])
def test_bad_exercises(text):
    with pytest.raises(ValueError):
        exercise.evaluate(text)


def test_feedback_example_from_abstract():
    out = exercise.feedback(37, [0, 4, 7])
    assert [c["correct"] for c in out] == [True, False, True]
    assert out[1]["message"] == "Please check the tens column."


@pytest.fixture
def client():
    return create_app(pin="2468").test_client()


def token(c, url="/login"):
    page = c.get(url).get_data(as_text=True)
    return re.search(r'name="csrf" value="(\w+)"', page).group(1)


def add_exercise(c, text="23 + 14"):
    c.post("/login", data={"csrf": token(c), "pin": "2468"})
    c.post("/teacher", data={"csrf": token(c, "/teacher"), "text": text})
    return db.query("SELECT MAX(id) AS n FROM exercises")[0]["n"]


def send(c, number, image_bytes, learner="Meena"):
    return c.post("/practice/%d" % number, content_type="multipart/form-data",
                  data={"csrf": token(c, "/practice/%d" % number), "learner": learner,
                        "photo": (io.BytesIO(image_bytes), "a.png")})


def png(value):
    return cv2.imencode(".png", synth.photograph(value, seed=2))[1].tobytes()


def count():
    return db.query("SELECT COUNT(*) AS n FROM attempts")[0]["n"]


def test_attempt_is_checked_and_recorded(client):
    number = add_exercise(client)
    before = count()
    page = send(client, number, png(47)).get_data(as_text=True)
    assert "Please check the tens column." in page and count() == before + 1
    assert "Meena" in client.get("/teacher").get_data(as_text=True)


def test_unclear_picture_is_not_recorded(client):
    number = add_exercise(client)
    before = count()
    assert send(client, number, b"junk").status_code == 302
    assert count() == before


def test_teacher_page_needs_sign_in(client):
    assert client.get("/teacher").headers["Location"] == "/login"


def test_wrong_pin(client):
    r = client.post("/login", data={"csrf": token(client), "pin": "0000"})
    assert "Wrong PIN" in r.get_data(as_text=True)


def test_post_without_token(client):
    assert client.post("/login", data={"pin": "2468"}).status_code == 400
