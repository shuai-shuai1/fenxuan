from typing import Callable, Tuple

import numpy as np
import torch
import torch.utils.data as Data

from my_datastes import MyDataSet, MyDataSet_woEmb
from presort_ebdsc.prior_io import load_prior_split, load_window_split


def resolve_fmask(mode: str) -> Callable:
    if mode == "r":
        return lambda x: torch.rand_like(x) * 2 - 1
    if mode == "m":
        return lambda x: torch.mean(x, axis=0)
    if mode == "c":
        return lambda x: torch.zeros_like(x)
    raise ValueError(f"unsupported fmask mode: {mode}")


class DatasetWithPriors(Data.Dataset):
    """
    Wrap baseline dataset output with aligned token-level priors.

    Output:
      x_main: [L, 5, 128] or [L, 5]
      x_prior: [L, P]
      y: [L, 1]
    """

    def __init__(self, base_dataset: Data.Dataset, priors: np.ndarray):
        self.base_dataset = base_dataset
        self.priors = torch.as_tensor(priors, dtype=torch.float32)
        if len(self.base_dataset) != self.priors.shape[0]:
            raise ValueError(
                f"dataset length mismatch: base={len(self.base_dataset)} priors={self.priors.shape[0]}"
            )

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        x_main, y = self.base_dataset[idx]
        x_prior = self.priors[idx]
        if x_prior.ndim != 2:
            raise ValueError(f"x_prior must be [L, P], got {x_prior.shape}")
        if y.shape[0] != x_prior.shape[0]:
            raise ValueError(f"L mismatch at idx={idx}: y={y.shape}, prior={x_prior.shape}")
        return x_main, x_prior, y


def _build_base_dataset(
    inputs: np.ndarray,
    targets: np.ndarray,
    learnable_emb: bool,
    hard: float,
    fmask: str,
):
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.long)
    if learnable_emb:
        return MyDataSet_woEmb(x, y, hard=hard)
    return MyDataSet(x, y, hard=hard, f_mask=resolve_fmask(fmask))


def load_soft_fusion_datasets(
    windows_dir: str,
    prior_dir: str,
    learnable_emb: bool = False,
    train_hard: float = 0.8,
    fmask: str = "r",
) -> Tuple[DatasetWithPriors, DatasetWithPriors, int]:
    train_inputs, train_targets = load_window_split(windows_dir, "train")
    valid_inputs, valid_targets = load_window_split(windows_dir, "valid")
    train_priors = load_prior_split(prior_dir, "train")
    valid_priors = load_prior_split(prior_dir, "valid")

    if train_inputs.shape[:2] != train_priors.shape[:2]:
        raise ValueError(
            f"train shape mismatch: windows={train_inputs.shape} priors={train_priors.shape}"
        )
    if valid_inputs.shape[:2] != valid_priors.shape[:2]:
        raise ValueError(
            f"valid shape mismatch: windows={valid_inputs.shape} priors={valid_priors.shape}"
        )

    train_base = _build_base_dataset(
        train_inputs,
        train_targets,
        learnable_emb=learnable_emb,
        hard=train_hard,
        fmask=fmask,
    )
    valid_base = _build_base_dataset(
        valid_inputs,
        valid_targets,
        learnable_emb=learnable_emb,
        hard=None,
        fmask=fmask,
    )

    train_ds = DatasetWithPriors(train_base, train_priors)
    valid_ds = DatasetWithPriors(valid_base, valid_priors)
    prior_dim = int(train_priors.shape[-1])
    return train_ds, valid_ds, prior_dim


def make_soft_fusion_loaders(
    windows_dir: str,
    prior_dir: str,
    batch_size: int,
    learnable_emb: bool = False,
    train_hard: float = 0.8,
    fmask: str = "r",
    num_workers: int = 0,
    pin_memory: bool = False,
):
    train_ds, valid_ds, prior_dim = load_soft_fusion_datasets(
        windows_dir=windows_dir,
        prior_dir=prior_dir,
        learnable_emb=learnable_emb,
        train_hard=train_hard,
        fmask=fmask,
    )
    train_loader = Data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    valid_loader = Data.DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, valid_loader, prior_dim

