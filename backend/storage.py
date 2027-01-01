"""Image storage helper: uploads to Cloudinary when configured, with data-URL/local fallback."""
import base64
import os
import secrets

import cv2

import config


def save_abacus_image(img):
    """Save an OpenCV image to Cloudinary, data URL (on Vercel), or local CAPTURE_DIR."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None

    if (not os.environ.get("PYTEST_CURRENT_TEST")
            and config.CLOUDINARY_CLOUD_NAME and config.CLOUDINARY_API_KEY and config.CLOUDINARY_API_SECRET):
        try:
            import cloudinary
            import cloudinary.uploader

            cloudinary.config(
                cloud_name=config.CLOUDINARY_CLOUD_NAME,
                api_key=config.CLOUDINARY_API_KEY,
                api_secret=config.CLOUDINARY_API_SECRET,
                secure=True,
            )
            res = cloudinary.uploader.upload(
                buf.tobytes(),
                folder="abacus_submissions",
                resource_type="image",
            )
            if res and res.get("secure_url"):
                return res["secure_url"]
        except Exception:
            pass

    if os.environ.get("VERCEL"):
        # Ephemeral /tmp files 404 across serverless containers; store compact data URL in DB
        h, w = img.shape[:2]
        scale = min(1.0, 900.0 / max(h, w))
        small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1.0 else img
        ok2, buf2 = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        if ok2:
            return "data:image/jpeg;base64," + base64.b64encode(buf2.tobytes()).decode("ascii")

    os.makedirs(config.CAPTURE_DIR, exist_ok=True)
    name = secrets.token_hex(8) + ".jpg"
    with open(os.path.join(config.CAPTURE_DIR, name), "wb") as f:
        f.write(buf.tobytes())
    return name

