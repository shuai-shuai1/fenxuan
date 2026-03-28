import json
import os
from typing import Dict, Tuple

import numpy as np


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _window_inputs_path(root: str, split: str) -> str:
    return os.path.join(root, f"{split}_inputs.npy")


def _window_targets_path(root: str, split: str) -> str:
    return os.path.join(root, f"{split}_targets.npy")


def _prior_path(root: str, split: str) -> str:
    return os.path.join(root, f"{split}_priors.npy")


def save_window_split(root: str, split: str, inputs: np.ndarray, targets: np.ndarray) -> None:
    _ensure_dir(root)
    np.save(_window_inputs_path(root, split), np.asarray(inputs, dtype=np.float32))
    np.save(_window_targets_path(root, split), np.asarray(targets, dtype=np.int64))


def load_window_split(root: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
    x_path = _window_inputs_path(root, split)
    y_path = _window_targets_path(root, split)
    if not os.path.exists(x_path):
        raise FileNotFoundError(f"window inputs missing: {x_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"window targets missing: {y_path}")
    return np.load(x_path), np.load(y_path)


def save_prior_split(root: str, split: str, priors: np.ndarray) -> None:
    _ensure_dir(root)
    np.save(_prior_path(root, split), np.asarray(priors, dtype=np.float32))


def load_prior_split(root: str, split: str) -> np.ndarray:
    p_path = _prior_path(root, split)
    if not os.path.exists(p_path):
        raise FileNotFoundError(f"prior cache missing: {p_path}")
    return np.load(p_path)


def read_json(path: str) -> Dict[str, object]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, payload: Dict[str, object]) -> None:
    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def merge_json(path: str, update: Dict[str, object]) -> None:
    data = read_json(path)
    data.update(update)
    write_json(path, data)

