Camera-Based Abacus Reading and Practice Assessment

Project Structure:
  abacus/
  ├── backend/                  Python Flask + OpenCV + SQLite backend
  │   ├── app.py                Web routes & REST APIs
  │   ├── config.py             Paths & default soroban calibration
  │   ├── database.py           SQLite schema, auth & analytics queries
  │   ├── abacus_engine.py      Bead conversion & rod-by-rod verification
  │   ├── reader.py             OpenCV frame, bar & bead detection
  │   ├── exercise.py           Sum parsing & column feedback
  │   ├── synth.py              Synthetic abacus image generator
  │   └── evaluate.py           Accuracy evaluation script
  ├── frontend/                 Web UI assets
  │   ├── templates/            Jinja2 HTML pages (Teacher, Student, Auth)
  │   └── static/               CSS, SVG abacus renderer, camera JS & images
  ├── tests/                    Automated pytest suite (47 tests)
  ├── app.py                    Root launcher
  └── requirements.txt          Python dependencies

Setup & Run:
  1. pip install -r requirements.txt
  2. pip install cryptography    (for HTTPS mobile camera access)
  3. python app.py               (or: python backend/app.py)
  4. Open https://127.0.0.1:5000 on PC or https://<LAN-IP>:5000 on mobile

Testing:
  python -m pytest -v
