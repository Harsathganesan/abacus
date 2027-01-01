"""Phase 5/6: Singleton PyTorch model loader & per-rod 10-class inference with NOT_TRAINED handling."""
import json
import logging
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from rod_classifier import trainer

logger = logging.getLogger(__name__)

_CACHED_BUNDLE: Optional[Dict[str, Any]] = None


def get_classifier_status() -> Dict[str, Any]:
    """Report whether trained rod-classifier weights exist (never pretend untrained models are trained)."""
    weights_exist = os.path.isfile(trainer.BEST_MODEL_PATH)
    cfg = {}
    if os.path.isfile(trainer.MODEL_CONFIG_PATH):
        try:
            with open(trainer.MODEL_CONFIG_PATH, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
        except Exception:
            cfg = {}
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        torch_installed = True
    except ImportError:
        torch_installed = False

    if weights_exist and torch_installed:
        return {
            "training_status": "TRAINED",
            "model_loaded": True,
            "model_version": cfg.get("model_version", "rod-clf-v1"),
            "arch": cfg.get("arch", "efficientnet_b0"),
            "confidence_threshold": cfg.get("confidence_threshold", 0.75),
            "torch_installed": True,
        }
    return {
        "training_status": "NOT_TRAINED",
        "model_loaded": False,
        "model_version": "NOT_TRAINED",
        "arch": cfg.get("arch", "efficientnet_b0"),
        "confidence_threshold": cfg.get("confidence_threshold", 0.75),
        "weights_available": weights_exist,
        "torch_installed": torch_installed,
    }


def get_training_metrics() -> Dict[str, Any]:
    if not os.path.isfile(trainer.TRAINING_METRICS_PATH):
        return {"training_status": "NOT_TRAINED", "message": "No training metrics found. Train model on annotated rod dataset first."}
    try:
        with open(trainer.TRAINING_METRICS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {"training_status": "TRAINED", **data}
    except Exception as exc:
        return {"training_status": "ERROR", "message": str(exc)}


def _load_model_once() -> Optional[Dict[str, Any]]:
    global _CACHED_BUNDLE
    status = get_classifier_status()
    if not status["model_loaded"]:
        return None
    if _CACHED_BUNDLE is not None:
        return _CACHED_BUNDLE

    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch = status["arch"]
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)
    else:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)

    model.load_state_dict(torch.load(trainer.BEST_MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    _CACHED_BUNDLE = {
        "model": model,
        "device": device,
        "transform": tf,
        "model_version": status["model_version"],
        "confidence_threshold": float(status["confidence_threshold"]),
    }
    return _CACHED_BUNDLE


def classify_rod_crops(
    rod_crops: List[Dict[str, Any]],
    confidence_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify each extracted rod crop into 0..9 with RECOGNIZED / UNCERTAIN / FAILED status."""
    bundle = _load_model_once()
    if bundle is None:
        results = []
        for rc in rod_crops:
            q = rc.get("quality", {})
            results.append({
                "rod_index": rc["rod_index"],
                "rod_number": rc["rod_number"],
                "digit": None,
                "probabilities": [],
                "confidence": 0.0,
                "quality_status": "OK" if q.get("laplacian", 0) >= 8.0 else "LOW_QUALITY",
                "recognition_status": "FAILED",
                "reason": "Classifier model is NOT_TRAINED.",
                "crop_preview": rc.get("crop_preview"),
                "bbox": rc.get("bbox"),
            })
        return {
            "training_status": "NOT_TRAINED",
            "model_version": "NOT_TRAINED",
            "rods": results,
        }

    import torch

    thresh = confidence_threshold if confidence_threshold is not None else bundle["confidence_threshold"]
    model = bundle["model"]
    device = bundle["device"]
    tf = bundle["transform"]

    results = []
    with torch.no_grad():
        for rc in rod_crops:
            q = rc.get("quality", {})
            q_ok = q.get("laplacian", 0.0) >= 6.0 and q.get("brightness", 0.0) >= 25.0
            rgb = cv2.cvtColor(rc["crop_bgr"], cv2.COLOR_BGR2RGB)
            tensor = tf(rgb).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
            pred_digit = int(np.argmax(probs))
            conf = float(probs[pred_digit])

            if not q_ok:
                rec_status = "FAILED"
                digit_out = None
                reason = "Rod image quality too low (blurred or dark)."
            elif conf < thresh:
                rec_status = "UNCERTAIN"
                digit_out = None
                reason = f"Confidence {conf:.2f} below threshold {thresh:.2f}."
            else:
                rec_status = "RECOGNIZED"
                digit_out = pred_digit
                reason = None

            results.append({
                "rod_index": rc["rod_index"],
                "rod_number": rc["rod_number"],
                "digit": digit_out,
                "probabilities": [round(float(p), 4) for p in probs],
                "confidence": round(conf, 4),
                "quality_status": "OK" if q_ok else "LOW_QUALITY",
                "recognition_status": rec_status,
                "reason": reason,
                "crop_preview": rc.get("crop_preview"),
                "bbox": rc.get("bbox"),
            })

    return {
        "training_status": "TRAINED",
        "model_version": bundle["model_version"],
        "rods": results,
    }

