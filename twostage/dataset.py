from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.utils.data as data

from config import NUM_CLASSES, resolve_paths
from utils import ensure_in_path


def _resolve_fmask(mode: str) -> Callable:
    if mode == "r":
        return lambda x: torch.rand_like(x) * 2 - 1
    if mode == "m":
        return lambda x: torch.mean(x, axis=0)
    if mode == "c":
        return lambda x: torch.zeros_like(x)
    raise ValueError(f"unsupported fmask mode: {mode}")


def _load_windows(split: str, windows_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    x = np.load(windows_dir / f"{split}_inputs.npy", allow_pickle=False)
    y = np.load(windows_dir / f"{split}_targets.npy", allow_pickle=False)
    return x, y


def _load_priors(split: str, priors_dir: Path):
    p = np.load(priors_dir / f"{split}_priors.npz", allow_pickle=False)
    prior_margin = p["prior_margin"] if "prior_margin" in p.files else np.zeros_like(p["prior_confidence"])
    largest_cluster_ratio = (
        p["largest_cluster_ratio"] if "largest_cluster_ratio" in p.files else np.zeros_like(p["prior_confidence"])
    )
    return {
        "prior_vec": p["prior_vec"],
        "prior_confidence": p["prior_confidence"],
        "prior_entropy": p["prior_entropy"],
        "prior_margin": prior_margin,
        "all_noise_flag": p["all_noise_flag"],
        "fallback_flag": p["fallback_flag"],
        "largest_cluster_ratio": largest_cluster_ratio,
    }


def _load_train_pool(pool_dir: Path):
    x = np.load(pool_dir / "train_inputs.npy", allow_pickle=False)
    y = np.load(pool_dir / "train_targets.npy", allow_pickle=False)
    p = np.load(pool_dir / "train_priors.npz", allow_pickle=False)
    prior_margin = p["prior_margin"] if "prior_margin" in p.files else np.zeros_like(p["prior_confidence"])
    largest_cluster_ratio = (
        p["largest_cluster_ratio"] if "largest_cluster_ratio" in p.files else np.zeros_like(p["prior_confidence"])
    )
    return x, y, {
        "prior_vec": p["prior_vec"],
        "prior_confidence": p["prior_confidence"],
        "prior_entropy": p["prior_entropy"],
        "prior_margin": prior_margin,
        "all_noise_flag": p["all_noise_flag"],
        "fallback_flag": p["fallback_flag"],
        "largest_cluster_ratio": largest_cluster_ratio,
    }


def _load_split_meta(windows_dir: Path):
    meta_path = windows_dir / "split_meta.json"
    if not meta_path.exists():
        return {}
    import json

    return json.loads(meta_path.read_text(encoding="utf-8"))


class TwoStageDataset(data.Dataset):
    def __init__(self, base_dataset: data.Dataset, prior_vec: np.ndarray, prior_meta: np.ndarray):
        self.base_dataset = base_dataset
        self.prior_vec = torch.as_tensor(prior_vec, dtype=torch.float32)
        self.prior_meta = torch.as_tensor(prior_meta, dtype=torch.float32)

        n = len(base_dataset)
        if int(self.prior_vec.shape[0]) != n:
            raise ValueError(f"prior_vec N mismatch: {self.prior_vec.shape[0]} != {n}")
        if int(self.prior_meta.shape[0]) != n:
            raise ValueError(f"prior_meta N mismatch: {self.prior_meta.shape[0]} != {n}")
        if int(self.prior_vec.shape[1]) != NUM_CLASSES:
            raise ValueError(f"prior_vec C mismatch: {self.prior_vec.shape[1]} != {NUM_CLASSES}")

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        x, y = self.base_dataset[idx]
        return x, self.prior_vec[idx], self.prior_meta[idx], y


def load_split_dataset(
    split: str,
    learnable_emb: bool = False,
    hard: Optional[float] = None,
    fmask: str = "r",
    train_pool_id: Optional[int] = None,
):
    paths = resolve_paths()
    ensure_in_path(paths.baseline_root)

    from my_datastes import MyDataSet, MyDataSet_woEmb

    split_meta = _load_split_meta(paths.windows_dir)
    if split == "train" and train_pool_id is not None:
        pool_dir = paths.windows_dir / "train_pools" / f"pool_{int(train_pool_id):02d}"
        if pool_dir.exists():
            x, y, p = _load_train_pool(pool_dir)
        elif int(train_pool_id) == 0:
            # Backward compatibility: allow pool_00 to fall back to canonical train cache.
            x, y = _load_windows(split, paths.windows_dir)
            p = _load_priors(split, paths.priors_dir)
        else:
            raise FileNotFoundError(f"train pool not found: {pool_dir}")
    else:
        x, y = _load_windows(split, paths.windows_dir)
        p = _load_priors(split, paths.priors_dir)

    if split in split_meta:
        expected = int(split_meta[split].get("n_windows", x.shape[0]))
        if int(x.shape[0]) != expected:
            raise ValueError(f"split {split}: windows size mismatch with split_meta ({x.shape[0]} != {expected})")
    if x.shape[0] != p["prior_vec"].shape[0]:
        raise ValueError(f"split {split}: windows/prior size mismatch")

    prior_meta = np.stack(
        [
            p["prior_confidence"],
            p["prior_entropy"],
            p["all_noise_flag"],
            p["fallback_flag"],
            p["prior_margin"],
            p["largest_cluster_ratio"],
        ],
        axis=1,
    ).astype(np.float32)

    x_t = torch.from_numpy(x.astype(np.float32))
    y_t = torch.from_numpy(y.astype(np.int64))

    if learnable_emb:
        base = MyDataSet_woEmb(x_t, y_t, hard=hard)
    else:
        base = MyDataSet(x_t, y_t, hard=hard, f_mask=_resolve_fmask(fmask))

    ds = TwoStageDataset(base_dataset=base, prior_vec=p["prior_vec"], prior_meta=prior_meta)
    return ds


def make_loader(
    split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    learnable_emb: bool = False,
    hard: Optional[float] = None,
    fmask: str = "r",
    train_pool_id: Optional[int] = None,
):
    ds = load_split_dataset(
        split=split,
        learnable_emb=learnable_emb,
        hard=hard,
        fmask=fmask,
        train_pool_id=train_pool_id,
    )
    return data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
