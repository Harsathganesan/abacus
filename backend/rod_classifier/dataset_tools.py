"""Phase 4: Dataset preparation, quality checks, duplicate detection, session splitting & safe augmentation."""
import hashlib
import json
import os
import random
import shutil
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

import config
import reader

DATASET_ROOT = os.path.join(config.BASE_DIR, "dataset")
CLASSES = [str(i) for i in range(10)]
SPLITS = ("train", "validation", "test")
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def ensure_dataset_folders(dataset_dir: str = DATASET_ROOT) -> str:
    """Create dataset/{train,validation,test}/{0..9}/ directory tree."""
    for split in SPLITS:
        for cls in CLASSES:
            os.makedirs(os.path.join(dataset_dir, split, cls), exist_ok=True)
    return dataset_dir


def _dhash(img: np.ndarray, hash_size: int = 8) -> str:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return "".join("1" if v else "0" for v in diff.flatten())


def validate_and_audit_dataset(
    dataset_dir: str = DATASET_ROOT,
    min_laplacian: float = 8.0,
    min_brightness: float = 25.0,
) -> Dict[str, Any]:
    """Validate dataset structure, image quality, class distribution, and exact/near duplicates."""
    ensure_dataset_folders(dataset_dir)
    distribution: Dict[str, Dict[str, int]] = {s: {c: 0 for c in CLASSES} for s in SPLITS}
    md5_seen: Dict[str, str] = {}
    dhash_seen: Dict[str, str] = {}
    exact_duplicates: List[Tuple[str, str]] = []
    near_duplicates: List[Tuple[str, str]] = []
    low_quality: List[Dict[str, Any]] = []
    unreadable: List[str] = []
    total_images = 0

    for split in SPLITS:
        for cls in CLASSES:
            cls_dir = os.path.join(dataset_dir, split, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if not fname.lower().endswith(VALID_EXTS):
                    continue
                fpath = os.path.join(cls_dir, fname)
                rel = os.path.relpath(fpath, dataset_dir)
                img = cv2.imread(fpath)
                if img is None or img.size == 0:
                    unreadable.append(rel)
                    continue

                total_images += 1
                distribution[split][cls] += 1

                with open(fpath, "rb") as fh:
                    digest = hashlib.md5(fh.read()).hexdigest()
                if digest in md5_seen:
                    exact_duplicates.append((md5_seen[digest], rel))
                else:
                    md5_seen[digest] = rel

                dh = _dhash(img)
                if dh in dhash_seen:
                    near_duplicates.append((dhash_seen[dh], rel))
                else:
                    dhash_seen[dh] = rel

                q = reader.assess_image_quality(img)
                if q["laplacian"] < min_laplacian or q["brightness"] < min_brightness:
                    low_quality.append({
                        "file": rel,
                        "laplacian": q["laplacian"],
                        "brightness": q["brightness"],
                    })

    train_total = sum(distribution["train"].values())
    val_total = sum(distribution["validation"].values())
    test_total = sum(distribution["test"].values())
    return {
        "dataset_dir": dataset_dir,
        "total_images": total_images,
        "split_totals": {"train": train_total, "validation": val_total, "test": test_total},
        "distribution": distribution,
        "exact_duplicates": exact_duplicates,
        "near_duplicates": near_duplicates,
        "low_quality_images": low_quality,
        "unreadable_images": unreadable,
        "ready_for_training": train_total > 0 and val_total > 0,
    }


def split_sessions_to_dataset(
    sessions_dir: str,
    dataset_dir: str = DATASET_ROOT,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Split capture-session folders into train/validation/test without data leakage.

    Expected input layout:
        sessions_dir/<session_id>/<0..9>/*.jpg
    """
    if not os.path.isdir(sessions_dir):
        raise FileNotFoundError(f"Sessions directory not found: {sessions_dir}")
    ensure_dataset_folders(dataset_dir)

    session_ids = sorted(
        d for d in os.listdir(sessions_dir)
        if os.path.isdir(os.path.join(sessions_dir, d))
    )
    if not session_ids:
        raise RuntimeError(f"No capture session directories found in {sessions_dir}.")

    rng = random.Random(seed)
    rng.shuffle(session_ids)
    n = len(session_ids)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else (1 if n == 2 else 0)

    split_map = {
        "train": session_ids[:n_train],
        "validation": session_ids[n_train:n_train + n_val],
        "test": session_ids[n_train + n_val:],
    }

    copied = {"train": 0, "validation": 0, "test": 0}
    for split, sids in split_map.items():
        for sid in sids:
            for cls in CLASSES:
                src_cls = os.path.join(sessions_dir, sid, cls)
                if not os.path.isdir(src_cls):
                    continue
                dst_cls = os.path.join(dataset_dir, split, cls)
                for fname in sorted(os.listdir(src_cls)):
                    if not fname.lower().endswith(VALID_EXTS):
                        continue
                    shutil.copy2(os.path.join(src_cls, fname), os.path.join(dst_cls, f"{sid}_{fname}"))
                    copied[split] += 1

    return {"sessions": split_map, "copied_counts": copied}


def safe_augment_rod_crop(img: np.ndarray, brightness_delta: float = 18.0, contrast_alpha: float = 1.1) -> np.ndarray:
    """Apply label-preserving augmentation (lighting/contrast only; never flip or shift beads)."""
    aug = cv2.convertScaleAbs(img, alpha=contrast_alpha, beta=brightness_delta)
    return aug

