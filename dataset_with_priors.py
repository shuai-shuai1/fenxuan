from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.utils.data as Data

from my_datastes import MyDataSet, MyDataSet_woEmb
from presort_ebdsc.prior_io import (
    load_prior_vec_split,
    load_quality_split,
    load_window_split,
    meta_path,
)


def resolve_fmask(mode: str) -> Callable:
    if mode == "r":
        return lambda x: torch.rand_like(x) * 2 - 1
    if mode == "m":
        return lambda x: torch.mean(x, axis=0)
    if mode == "c":
        return lambda x: torch.zeros_like(x)
    raise ValueError(f"unsupported fmask mode: {mode}")


def _shape_nlp(x: np.ndarray) -> Tuple[int, int, int]:
    if x.ndim == 3:
        return int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if x.ndim == 2:
        return int(x.shape[0]), int(x.shape[1]), -1
    return int(x.shape[0]) if x.ndim > 0 else -1, -1, -1


def _existing_meta_paths(windows_dir: str, prior_dir: str) -> str:
    candidates = [meta_path(windows_dir), meta_path(prior_dir)]
    existing = [str(Path(p).resolve()) for p in candidates if Path(p).exists()]
    return ", ".join(existing) if existing else "none"


def _raise_split_shape_mismatch(
    split: str,
    windows: np.ndarray,
    prior_vec: np.ndarray,
    quality: np.ndarray,
    windows_dir: str,
    prior_dir: str,
) -> None:
    wn, wl, wf = _shape_nlp(windows)
    vn, vd, _ = _shape_nlp(prior_vec)
    qn, qd, _ = _shape_nlp(quality)
    w_path = Path(windows_dir) / f"{split}_inputs.npy"
    v_path = Path(prior_dir) / f"{split}_prior_vec.npy"
    q_path = Path(prior_dir) / f"{split}_q.npy"
    raise ValueError(
        f"[{split}] windows/prior_vec/q shape mismatch\n"
        f"  windows  : shape={tuple(windows.shape)} (N={wn}, L={wl}, F={wf}) path={w_path.resolve()}\n"
        f"  prior_vec: shape={tuple(prior_vec.shape)} (N={vn}, D={vd}) path={v_path.resolve()}\n"
        f"  q        : shape={tuple(quality.shape)} (N={qn}, D={qd}) path={q_path.resolve()}\n"
        f"  meta.json: {_existing_meta_paths(windows_dir, prior_dir)}"
    )


class DatasetWithPriors(Data.Dataset):
    """
    Wrap baseline dataset output with aligned window-level prior vectors and quality vectors.

    Output:
      x_main: [L, 5, 128] or [L, 5]
      prior_vec: [6]
      q: [8]
      y: [L, 1]
    """

    def __init__(self, base_dataset: Data.Dataset, prior_vec: np.ndarray, quality: np.ndarray):
        self.base_dataset = base_dataset
        self.prior_vec = torch.as_tensor(prior_vec, dtype=torch.float32)
        self.quality = torch.as_tensor(quality, dtype=torch.float32)
        if len(self.base_dataset) != self.prior_vec.shape[0]:
            raise ValueError(
                "dataset length mismatch (prior_vec): "
                f"base_N={len(self.base_dataset)} prior_vec_N={self.prior_vec.shape[0]} "
                f"prior_vec_shape={tuple(self.prior_vec.shape)}"
            )
        if len(self.base_dataset) != self.quality.shape[0]:
            raise ValueError(
                "dataset length mismatch (q): "
                f"base_N={len(self.base_dataset)} q_N={self.quality.shape[0]} "
                f"q_shape={tuple(self.quality.shape)}"
            )

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        x_main, y = self.base_dataset[idx]
        prior_vec = self.prior_vec[idx]
        q = self.quality[idx]
        if prior_vec.ndim != 1:
            raise ValueError(f"prior_vec must be [D], got {tuple(prior_vec.shape)}")
        if q.ndim != 1:
            raise ValueError(f"q must be [D], got {tuple(q.shape)}")
        if y.ndim < 1:
            raise ValueError(f"y must have sequence dimension, got {tuple(y.shape)}")
        return x_main, prior_vec, q, y


def _build_base_dataset(
    inputs: np.ndarray,
    targets: np.ndarray,
    learnable_emb: bool,
    hard: Optional[float],
    fmask: str,
):
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.long)
    if learnable_emb:
        return MyDataSet_woEmb(x, y, hard=hard)
    return MyDataSet(x, y, hard=hard, f_mask=resolve_fmask(fmask))


def _load_split_arrays(
    windows_dir: str,
    prior_dir: str,
    split: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inputs, targets = load_window_split(windows_dir, split)
    prior_vec = load_prior_vec_split(prior_dir, split)
    quality = load_quality_split(prior_dir, split)

    ok = True
    ok = ok and inputs.shape[0] == targets.shape[0]
    ok = ok and inputs.shape[0] == prior_vec.shape[0]
    ok = ok and inputs.shape[0] == quality.shape[0]
    if not ok:
        _raise_split_shape_mismatch(
            split=split,
            windows=inputs,
            prior_vec=prior_vec,
            quality=quality,
            windows_dir=windows_dir,
            prior_dir=prior_dir,
        )

    if prior_vec.ndim != 2:
        raise ValueError(f"[{split}] prior_vec must be rank-2 [N,6], got {tuple(prior_vec.shape)}")
    if quality.ndim != 2:
        raise ValueError(f"[{split}] q must be rank-2 [N,8], got {tuple(quality.shape)}")
    return inputs, targets, prior_vec, quality


def load_soft_fusion_split_dataset(
    windows_dir: str,
    prior_dir: str,
    split: str,
    learnable_emb: bool = False,
    hard: Optional[float] = None,
    fmask: str = "r",
) -> Tuple[DatasetWithPriors, int, int]:
    inputs, targets, prior_vec, quality = _load_split_arrays(
        windows_dir=windows_dir,
        prior_dir=prior_dir,
        split=split,
    )
    base_dataset = _build_base_dataset(
        inputs,
        targets,
        learnable_emb=learnable_emb,
        hard=hard,
        fmask=fmask,
    )
    ds = DatasetWithPriors(base_dataset, prior_vec=prior_vec, quality=quality)
    return ds, int(prior_vec.shape[1]), int(quality.shape[1])


def make_soft_fusion_loader_for_split(
    windows_dir: str,
    prior_dir: str,
    split: str,
    batch_size: int,
    shuffle: bool,
    learnable_emb: bool = False,
    hard: Optional[float] = None,
    fmask: str = "r",
    num_workers: int = 0,
    pin_memory: bool = False,
):
    dataset, prior_dim, quality_dim = load_soft_fusion_split_dataset(
        windows_dir=windows_dir,
        prior_dir=prior_dir,
        split=split,
        learnable_emb=learnable_emb,
        hard=hard,
        fmask=fmask,
    )
    loader = Data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader, prior_dim, quality_dim


def make_soft_fusion_loaders(
    windows_dir: str,
    prior_dir: str,
    batch_size: int,
    learnable_emb: bool = False,
    train_hard: float = 0.8,
    fmask: str = "r",
    num_workers: int = 0,
    pin_memory: bool = False,
    eval_splits: Iterable[str] = ("valid1", "valid2", "valid3", "targetmini"),
):
    train_ds, prior_dim, quality_dim = load_soft_fusion_split_dataset(
        windows_dir=windows_dir,
        prior_dir=prior_dir,
        split="train",
        learnable_emb=learnable_emb,
        hard=train_hard,
        fmask=fmask,
    )
    train_loader = Data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    eval_loaders: Dict[str, Data.DataLoader] = {}
    for split in eval_splits:
        eval_ds, prior_dim_i, quality_dim_i = load_soft_fusion_split_dataset(
            windows_dir=windows_dir,
            prior_dir=prior_dir,
            split=split,
            learnable_emb=learnable_emb,
            hard=None,
            fmask=fmask,
        )
        if prior_dim_i != prior_dim or quality_dim_i != quality_dim:
            raise ValueError(
                f"dim mismatch on split={split}: prior_dim {prior_dim_i}!={prior_dim}, "
                f"quality_dim {quality_dim_i}!={quality_dim}"
            )
        eval_loaders[split] = Data.DataLoader(
            eval_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return train_loader, eval_loaders, prior_dim, quality_dim
