"""Phase 5: PyTorch transfer-learning trainer for the 10-class Soroban rod classifier."""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import config
from rod_classifier import dataset_tools

MODEL_DIR = os.path.join(config.BASE_DIR, "models", "abacus_classifier")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
MODEL_CONFIG_PATH = os.path.join(MODEL_DIR, "model_config.json")
TRAINING_METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.json")


def _compute_confusion_and_f1(y_true: List[int], y_pred: List[int], num_classes: int = 10) -> Dict[str, Any]:
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    per_class = {}
    for c in range(num_classes):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(num_classes) if r != c)
        fn = sum(cm[c][k] for k in range(num_classes) if k != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[str(c)] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(cm[c]),
        }
    return {"confusion_matrix": cm, "per_class": per_class}


def train_rod_classifier(
    dataset_dir: str = dataset_tools.DATASET_ROOT,
    arch: str = "efficientnet_b0",
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 3e-4,
    patience: int = 6,
    model_version: str = "rod-clf-v1",
) -> Dict[str, Any]:
    """Train EfficientNet-B0 or MobileNetV3-Small on real rod crops (0..9)."""
    audit = dataset_tools.validate_and_audit_dataset(dataset_dir)
    if not audit["ready_for_training"]:
        raise RuntimeError(
            "Dataset is empty or missing validation images. Collect and split real rod crops into "
            f"{dataset_dir}/train/<0..9> and {dataset_dir}/validation/<0..9> before training."
        )

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, models, transforms
    except ImportError as exc:
        raise RuntimeError("Install 'torch' and 'torchvision' to train the rod classifier.") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = (224, 224)

    train_tf = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(os.path.join(dataset_dir, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(dataset_dir, "validation"), transform=eval_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)
    else:
        arch = "efficientnet_b0"
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    os.makedirs(MODEL_DIR, exist_ok=True)
    best_val_acc = -1.0
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * x.size(0)
            tr_correct += int((out.argmax(1) == y).sum().item())
            tr_total += x.size(0)

        model.eval()
        val_loss = 0.0
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                val_loss += float(loss.item()) * x.size(0)
                y_true.extend(y.cpu().tolist())
                y_pred.extend(out.argmax(1).cpu().tolist())

        val_acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss / max(1, tr_total), 4),
            "train_acc": round(tr_correct / max(1, tr_total), 4),
            "val_loss": round(val_loss / max(1, len(y_true)), 4),
            "val_acc": round(val_acc, 4),
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Evaluate best checkpoint on test split if available
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model.eval()
    test_dir = os.path.join(dataset_dir, "test")
    eval_split = "test" if audit["split_totals"]["test"] > 0 else "validation"
    eval_ds = datasets.ImageFolder(os.path.join(dataset_dir, eval_split), transform=eval_tf)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)
    ev_true, ev_pred = [], []
    with torch.no_grad():
        for x, y in eval_loader:
            out = model(x.to(device))
            ev_true.extend(y.tolist())
            ev_pred.extend(out.argmax(1).cpu().tolist())

    eval_acc = sum(int(a == b) for a, b in zip(ev_true, ev_pred)) / max(1, len(ev_true))
    cm_metrics = _compute_confusion_and_f1(ev_true, ev_pred, 10)

    cfg = {
        "arch": arch,
        "num_classes": 10,
        "classes": dataset_tools.CLASSES,
        "input_size": list(input_size),
        "model_version": model_version,
        "confidence_threshold": 0.75,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    metrics = {
        "model_version": model_version,
        "arch": arch,
        "best_val_acc": round(best_val_acc, 4),
        "eval_split": eval_split,
        "eval_accuracy": round(eval_acc, 4),
        "history": history,
        **cm_metrics,
    }
    with open(MODEL_CONFIG_PATH, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    with open(TRAINING_METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train BrainyGo 10-class Soroban rod classifier.")
    p.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "mobilenet_v3_small"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    print(json.dumps(train_rod_classifier(arch=args.arch, epochs=args.epochs, batch_size=args.batch_size), indent=2))

