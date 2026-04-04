import json
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np

PathLike = Union[str, Path]


def _as_path(path: PathLike) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _ensure_dir(path: PathLike) -> None:
    _as_path(path).mkdir(parents=True, exist_ok=True)


def _window_inputs_path(root: PathLike, split: str) -> Path:
    return _as_path(root) / f"{split}_inputs.npy"


def _window_targets_path(root: PathLike, split: str) -> Path:
    return _as_path(root) / f"{split}_targets.npy"


def _prior_path(root: PathLike, split: str) -> Path:
    return _as_path(root) / f"{split}_priors.npy"


def _prior_vec_path(root: PathLike, split: str) -> Path:
    return _as_path(root) / f"{split}_prior_vec.npy"


def _quality_path(root: PathLike, split: str) -> Path:
    return _as_path(root) / f"{split}_q.npy"


def _meta_path(root: PathLike, filename: str = "meta.json") -> Path:
    return _as_path(root) / filename


def save_window_split(root: PathLike, split: str, inputs: np.ndarray, targets: np.ndarray) -> None:
    _ensure_dir(root)
    np.save(_window_inputs_path(root, split), np.asarray(inputs, dtype=np.float32))
    np.save(_window_targets_path(root, split), np.asarray(targets, dtype=np.int64))


def load_window_split(root: PathLike, split: str) -> Tuple[np.ndarray, np.ndarray]:
    x_path = _window_inputs_path(root, split)
    y_path = _window_targets_path(root, split)
    if not x_path.exists():
        raise FileNotFoundError(f"window inputs missing: {x_path}")
    if not y_path.exists():
        raise FileNotFoundError(f"window targets missing: {y_path}")
    return np.load(x_path), np.load(y_path)


def save_prior_split(root: PathLike, split: str, priors: np.ndarray) -> None:
    _ensure_dir(root)
    np.save(_prior_path(root, split), np.asarray(priors, dtype=np.float32))


def load_prior_split(root: PathLike, split: str) -> np.ndarray:
    p_path = _prior_path(root, split)
    if not p_path.exists():
        raise FileNotFoundError(f"prior cache missing: {p_path}")
    return np.load(p_path)


def save_prior_vec_split(root: PathLike, split: str, prior_vec: np.ndarray) -> None:
    _ensure_dir(root)
    np.save(_prior_vec_path(root, split), np.asarray(prior_vec, dtype=np.float32))


def load_prior_vec_split(root: PathLike, split: str) -> np.ndarray:
    p_path = _prior_vec_path(root, split)
    if not p_path.exists():
        raise FileNotFoundError(f"prior vec cache missing: {p_path}")
    return np.load(p_path)


def save_quality_split(root: PathLike, split: str, quality: np.ndarray) -> None:
    _ensure_dir(root)
    np.save(_quality_path(root, split), np.asarray(quality, dtype=np.float32))


def load_quality_split(root: PathLike, split: str) -> np.ndarray:
    q_path = _quality_path(root, split)
    if not q_path.exists():
        raise FileNotFoundError(f"quality cache missing: {q_path}")
    return np.load(q_path)


def read_json(path: PathLike) -> Dict[str, object]:
    path = _as_path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: PathLike, payload: Dict[str, object]) -> None:
    path = _as_path(path)
    if path.parent:
        _ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def merge_json(path: PathLike, update: Dict[str, object]) -> None:
    data = read_json(path)
    data.update(update)
    write_json(path, data)


def read_meta(root: PathLike, filename: str = "meta.json") -> Dict[str, object]:
    return read_json(_meta_path(root, filename))


def write_meta(root: PathLike, payload: Dict[str, object], filename: str = "meta.json") -> Path:
    target = _meta_path(root, filename)
    write_json(target, payload)
    return target


def meta_path(root: PathLike, filename: str = "meta.json") -> Path:
    return _meta_path(root, filename)
