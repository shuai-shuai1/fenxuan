import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def seed_everything(seed: int = 3407) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"set all seed: {seed}")


def ensure_in_path(path: Path) -> None:
    import sys

    p = str(path.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def make_data(samples: List[List[np.ndarray]]) -> Tuple[torch.Tensor, torch.Tensor]:
    inputs = np.array([s[0] for s in samples], dtype=np.float32)
    targets = np.array([s[-1] for s in samples], dtype=np.int64) - 1
    return torch.from_numpy(inputs), torch.from_numpy(targets)


def plot_loss_curves(loss_record: Dict[str, List[float]], out_png: Path, title: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure()

    if "train" in loss_record and len(loss_record["train"]) > 0:
        x_train = np.arange(1, len(loss_record["train"]) + 1, dtype=np.int64)
        plt.plot(x_train, loss_record["train"], label="train", linestyle="-", marker=".", linewidth=1, alpha=0.6)
    if "vaild" in loss_record and len(loss_record["vaild"]) > 0:
        x_valid = np.arange(1, len(loss_record["vaild"]) + 1, dtype=np.int64)
        plt.plot(x_valid, loss_record["vaild"], label="vaild", linestyle="-", marker=".", linewidth=1, alpha=0.6)
    if "test" in loss_record and len(loss_record["test"]) > 0:
        x_test = np.arange(1, len(loss_record["test"]) + 1, dtype=np.int64)
        plt.plot(x_test, loss_record["test"], label="test", alpha=0.9)
    if "acc" in loss_record and len(loss_record["acc"]) > 0:
        x_acc = np.arange(1, len(loss_record["acc"]) + 1, dtype=np.int64)
        plt.plot(x_acc, loss_record["acc"], label="acc", alpha=0.9)

    epoch_len = 0
    for k in ["train", "vaild", "test", "acc"]:
        if k in loss_record and len(loss_record[k]) > 0:
            epoch_len = max(epoch_len, len(loss_record[k]))
    if epoch_len > 0:
        step = 10 if epoch_len > 20 else 5
        ticks = list(np.arange(1, epoch_len + 1, step, dtype=np.int64))
        if len(ticks) == 0 or ticks[-1] != epoch_len:
            ticks.append(epoch_len)
        plt.xticks(ticks)

    max_acc = max(loss_record["acc"]) if ("acc" in loss_record and len(loss_record["acc"]) > 0) else 0.0
    min_test = min(loss_record["test"]) if ("test" in loss_record and len(loss_record["test"]) > 0) else 0.0
    plt.grid()
    plt.ylim(0, 3)
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(f"{title}\nmax acc: {max_acc:.3f} min loss:{min_test:.5f}")
    plt.savefig(out_png, dpi=150)
    plt.close()


def save_confusion_figure(predictions: np.ndarray, targets: np.ndarray, out_png: Path, title: str) -> Dict[str, float]:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    acc = float(accuracy_score(targets, predictions))
    pre = float(precision_score(targets, predictions, average="weighted", zero_division=0))
    rec = float(recall_score(targets, predictions, average="weighted", zero_division=0))
    f1 = float(f1_score(targets, predictions, average="weighted", zero_division=0))
    log = f"Acc: {acc * 100:.3f}, Pre: {pre * 100:.3f}, Rec: {rec * 100:.3f}, F1: {f1 * 100:.3f} [weighted]"

    cm = confusion_matrix(targets, predictions)
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))
    n = cm.shape[0]

    plt.figure()
    plt.imshow(cm_norm)
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", color="blue")
    plt.title("confusion matrix")
    plt.xlabel("prediction")
    plt.ylabel("target")
    plt.colorbar()
    plt.title(f"{title}\n{log}")
    plt.savefig(out_png, dpi=180)
    plt.close()

    print(title)
    print(log)
    return {"acc": acc, "pre": pre, "rec": rec, "f1": f1}


def dump_json(payload: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalized_entropy(prob: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    p = np.clip(prob, eps, 1.0)
    h = -np.sum(p * np.log(p), axis=axis)
    n = prob.shape[axis]
    if n <= 1:
        return np.zeros_like(h)
    return h / np.log(float(n))


def summarize_numeric(arr: np.ndarray) -> Dict[str, float]:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size <= 0:
        return {
            "p01": 0.0,
            "p05": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "mean": 0.0,
            "std": 0.0,
        }
    return {
        "p01": float(np.quantile(x, 0.01)),
        "p05": float(np.quantile(x, 0.05)),
        "p50": float(np.quantile(x, 0.50)),
        "p95": float(np.quantile(x, 0.95)),
        "p99": float(np.quantile(x, 0.99)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
    }


def top2_margin(prob: np.ndarray) -> np.ndarray:
    p = np.asarray(prob, dtype=np.float32)
    if p.ndim != 2:
        raise ValueError(f"top2_margin expects rank-2 array, got {p.shape}")
    if p.shape[1] < 2:
        return np.zeros((p.shape[0],), dtype=np.float32)
    part = np.partition(p, kth=p.shape[1] - 2, axis=1)
    top2 = part[:, -2:]
    return (top2[:, 1] - top2[:, 0]).astype(np.float32)
