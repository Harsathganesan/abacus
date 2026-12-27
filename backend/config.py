"""Application settings."""
import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
TEMPLATE_DIR = os.path.join(FRONTEND_DIR, "templates")
STATIC_DIR = os.path.join(FRONTEND_DIR, "static")
_DEFAULT_DATA = "/tmp/abacus_data" if os.environ.get("VERCEL") else os.path.join(BASE_DIR, "data")
DATA_DIR = os.environ.get("DATA_DIR", _DEFAULT_DATA)
DB_PATH = os.path.join(DATA_DIR, "practice.db")
CAPTURE_DIR = os.path.join(DATA_DIR, "captures")
MAX_CONTENT_LENGTH = 8 * 1024 * 1024

MONGO_URI = os.environ.get("MONGO_URI", "").strip()
MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "abacus_db").strip() or "abacus_db"

CLOUDINARY_CLOUD_NAME = os.environ.get("CLOUDINARY_CLOUD_NAME", "").strip()
CLOUDINARY_API_KEY = os.environ.get("CLOUDINARY_API_KEY", "").strip()
CLOUDINARY_API_SECRET = os.environ.get("CLOUDINARY_API_SECRET", "").strip()

PLACES = ("hundreds", "tens", "ones")
# rectified abacus, in pixels
WIDTH, HEIGHT = 480, 400
ROD_X = (80, 240, 400)
BAR_RANGE = (80, 180)      # rows searched for the central bar
BEAD_H = 36                # height of one bead
MIN_SHARPNESS = 40.0       # variance of Laplacian below this is "unclear"
SATURATION = 90            # bead colour threshold
VALUE = 70

DEFAULT_CALIBRATION = {
    "width": WIDTH,
    "height": HEIGHT,
    "rod_x": list(ROD_X),
    "bar_range": list(BAR_RANGE),
    "upper_region": [14, 112],
    "lower_region": [128, 386],
    "bead_h": BEAD_H,
    "bead_w": 96,
    "frame_bounds": None,
    "perspective_correction": True,
    "min_sharpness": MIN_SHARPNESS,
    "saturation_min": SATURATION,
    "value_min": VALUE,
    "hsv_lower": [0, SATURATION, VALUE],
    "hsv_upper": [180, 255, 255],
    "use_adaptive_color": False,
    "confidence_threshold": 0.65,
}
