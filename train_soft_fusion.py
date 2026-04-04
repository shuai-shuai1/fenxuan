import argparse
import datetime
import json
import os
import sys
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

_plot_mode_parser = argparse.ArgumentParser(add_help=False)
_plot_mode_parser.add_argument(
    "--plot_mode", type=str, default="save_only", choices=["save_only", "show"]
)
_plot_mode_args, _ = _plot_mode_parser.parse_known_args(sys.argv[1:])
if _plot_mode_args.plot_mode == "save_only":
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data
from sklearn.metrics import accuracy_score, confusion_matrix as sk_confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from tqdm import tqdm

from dataset_with_priors import load_soft_fusion_split_dataset
from model_soft_fusion import SoftFusionTCN
from my_tools import seed_everything
from presort_ebdsc.prior_io import read_meta

NUM_CLASSES = 12


def save_checkpoint(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str,
    extra: Optional[Dict[str, object]] = None,
):
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if extra:
        state.update(extra)
    torch.save(state, path)


def criterion(outputs: torch.Tensor, targets: torch.Tensor):
    return nn.CrossEntropyLoss()(outputs.view(-1, NUM_CLASSES), targets.view(-1))


def resolve_amp_mode(requested: str, device: torch.device):
    if device.type != "cuda" or requested == "off":
        return False, torch.float16, "off"
    if requested == "fp16":
        return True, torch.float16, "fp16"
    if requested == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, "bf16"
        warnings.warn("bf16 is not supported on this GPU, falling back to fp16.", RuntimeWarning)
        return True, torch.float16, "fp16"
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, "bf16"
    return True, torch.float16, "fp16"


def _safe_mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _present_class_labels(t: np.ndarray, num_classes: int) -> np.ndarray:
    if t.size <= 0:
        return np.arange(num_classes, dtype=np.int64)
    labels = np.unique(t.astype(np.int64))
    labels = labels[(labels >= 0) & (labels < int(num_classes))]
    if labels.size <= 0:
        return np.arange(num_classes, dtype=np.int64)
    return labels.astype(np.int64)


def _calc_cls_metrics(
    t: np.ndarray,
    p: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    if p.size <= 0 or t.size <= 0:
        return {
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "acc": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "present_macro_f1": 0.0,
            "present_weighted_f1": 0.0,
            "present_precision_macro": 0.0,
            "present_recall_macro": 0.0,
            "present_num_classes": 0.0,
        }

    labels_present = _present_class_labels(t=t, num_classes=num_classes)
    return {
        "macro_f1": float(f1_score(t, p, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(t, p, average="weighted", zero_division=0)),
        "acc": float(accuracy_score(t, p)),
        "precision_macro": float(precision_score(t, p, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(t, p, average="macro", zero_division=0)),
        "present_macro_f1": float(
            f1_score(
                t,
                p,
                labels=labels_present,
                average="macro",
                zero_division=0,
            )
        ),
        "present_weighted_f1": float(
            f1_score(
                t,
                p,
                labels=labels_present,
                average="weighted",
                zero_division=0,
            )
        ),
        "present_precision_macro": float(
            precision_score(
                t,
                p,
                labels=labels_present,
                average="macro",
                zero_division=0,
            )
        ),
        "present_recall_macro": float(
            recall_score(
                t,
                p,
                labels=labels_present,
                average="macro",
                zero_division=0,
            )
        ),
        "present_num_classes": float(labels_present.size),
    }


def _resolve_num_known_classes(prior_dir: str, arg_value: int) -> Tuple[int, str]:
    if int(arg_value) > 0:
        return int(arg_value), "arg"

    meta = read_meta(prior_dir, filename="meta.json")
    if not meta:
        meta = read_meta(prior_dir, filename="prior_cache_meta.json")

    if isinstance(meta, dict):
        if "num_known_classes" in meta:
            try:
                return int(meta["num_known_classes"]), "meta.num_known_classes"
            except Exception:
                pass
        ext = meta.get("extractor_config", {})
        if isinstance(ext, dict) and "num_known_classes" in ext:
            try:
                return int(ext["num_known_classes"]), "meta.extractor_config.num_known_classes"
            except Exception:
                pass

    warnings.warn("num_known_classes missing in arg/meta; fallback to default 12", RuntimeWarning)
    return 12, "fallback_default"


def _load_eval_loader(
    split: str,
    windows_dir: str,
    prior_dir: str,
    batch_size: int,
    learnable_emb: bool,
    fmask: str,
    num_workers: int,
    pin_memory: bool,
) -> Tuple[Optional[Data.DataLoader], Optional[int], Optional[int]]:
    try:
        ds, prior_dim, q_dim = load_soft_fusion_split_dataset(
            windows_dir=windows_dir,
            prior_dir=prior_dir,
            split=split,
            learnable_emb=learnable_emb,
            hard=None,
            fmask=fmask,
        )
    except FileNotFoundError:
        return None, None, None
    loader = Data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader, prior_dim, q_dim


def _build_complexity_sampler_weights(
    quality: torch.Tensor,
    high_mid_low: Tuple[float, float, float],
) -> Tuple[torch.Tensor, Dict[str, object]]:
    q = quality.detach().cpu().numpy().astype(np.float32)
    if q.ndim != 2 or q.shape[1] < 8:
        raise ValueError(f"quality tensor must be [N,8], got {tuple(q.shape)}")
    n = q.shape[0]
    if n <= 0:
        raise ValueError("empty training set")

    all_noise = q[:, 0]
    fb_umap = q[:, 1]
    fb_hdb = q[:, 2]
    largest_ratio = q[:, 4]
    prior_entropy = q[:, 5]
    prior_margin = q[:, 6]
    boundary_ratio = q[:, 7]

    complexity_score = (
        0.35 * (1.0 - largest_ratio)
        + 0.25 * prior_entropy
        + 0.20 * (1.0 - prior_margin)
        + 0.10 * boundary_ratio
        + 0.05 * all_noise
        + 0.025 * fb_umap
        + 0.025 * fb_hdb
    )

    low_ratio = float(high_mid_low[2])
    mid_ratio = float(high_mid_low[1])
    thr_low = float(np.quantile(complexity_score, low_ratio))
    thr_mid = float(np.quantile(complexity_score, low_ratio + mid_ratio))

    # 0=low, 1=mid, 2=high
    bucket = np.zeros((n,), dtype=np.int64)
    bucket[complexity_score > thr_low] = 1
    bucket[complexity_score > thr_mid] = 2

    counts = {0: int(np.sum(bucket == 0)), 1: int(np.sum(bucket == 1)), 2: int(np.sum(bucket == 2))}
    target = {0: low_ratio, 1: mid_ratio, 2: float(high_mid_low[0])}

    weights = np.zeros((n,), dtype=np.float64)
    for b in [0, 1, 2]:
        idx = bucket == b
        if counts[b] > 0:
            weights[idx] = target[b] / float(counts[b])

    if not np.isfinite(weights).all() or np.sum(weights) <= 0:
        weights = np.ones((n,), dtype=np.float64)

    return torch.as_tensor(weights, dtype=torch.double), {
        "threshold_low": thr_low,
        "threshold_mid": thr_mid,
        "counts": counts,
        "target_ratio": {"high": float(high_mid_low[0]), "mid": float(high_mid_low[1]), "low": float(high_mid_low[2])},
        "mode": "complex_sampler",
    }


def _make_train_loader(
    train_ds,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    high_mid_low: Tuple[float, float, float],
):
    weights, stats = _build_complexity_sampler_weights(train_ds.quality, high_mid_low=high_mid_low)
    sampler = Data.WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )
    loader = Data.DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader, stats


def _make_plain_train_loader(
    train_ds,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
):
    loader = Data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader, {
        "mode": "plain_shuffle",
        "counts": None,
        "target_ratio": None,
        "threshold_low": None,
        "threshold_mid": None,
    }


def _warmstart_group_of_key(key: str) -> str:
    if key.startswith("main_model.stem.") or key.startswith("main_model.embedding."):
        return "stem"
    if key.startswith("main_model.stages."):
        return "stages"
    if key.startswith("main_model.classificationhead."):
        return "head"
    return "other"


def _to_main_model_key(key: str) -> str:
    if key.startswith("main_model."):
        return key
    return f"main_model.{key}"


def _audit_warmstart_load(
    model: nn.Module,
    ckpt_path: str,
    device: torch.device,
    audit_path: str,
) -> Dict[str, object]:
    ckpt = torch.load(ckpt_path, map_location=device)
    raw_state = ckpt.get("model_state_dict", ckpt)
    if not isinstance(raw_state, dict):
        raise ValueError(f"warm-start checkpoint is invalid state dict: {ckpt_path}")

    model_state = model.state_dict()
    mapped_state: Dict[str, torch.Tensor] = {}
    unexpected_keys: List[str] = []
    for k, v in raw_state.items():
        mk = _to_main_model_key(str(k))
        if mk in model_state and isinstance(v, torch.Tensor):
            if tuple(v.shape) == tuple(model_state[mk].shape):
                mapped_state[mk] = v
            else:
                unexpected_keys.append(f"{k} (shape {tuple(v.shape)} -> expected {tuple(model_state[mk].shape)})")
        else:
            unexpected_keys.append(str(k))

    incompatible = model.load_state_dict(mapped_state, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = unexpected_keys + list(incompatible.unexpected_keys)

    target_keys = [k for k in model_state.keys() if k.startswith("main_model.")]
    loaded_keys = set(mapped_state.keys())
    groups = ["stem", "stages", "head"]
    by_group: Dict[str, Dict[str, object]] = {}
    for grp in groups:
        grp_keys = [k for k in target_keys if _warmstart_group_of_key(k) == grp]
        grp_loaded = [k for k in grp_keys if k in loaded_keys]
        grp_missing = [k for k in grp_keys if k not in loaded_keys]
        by_group[grp] = {
            "loaded": int(len(grp_loaded)),
            "total": int(len(grp_keys)),
            "rate": float(len(grp_loaded) / max(1, len(grp_keys))),
            "missing_keys": grp_missing,
            "unexpected_keys": [k for k in unexpected_keys if _warmstart_group_of_key(k) == grp],
        }

    audit = {
        "ckpt_path": ckpt_path,
        "loaded_main_model": int(len([k for k in target_keys if k in loaded_keys])),
        "total_main_model": int(len(target_keys)),
        "rate_main_model": float(len([k for k in target_keys if k in loaded_keys]) / max(1, len(target_keys))),
        "groups": by_group,
        "missing_keys_all": missing_keys,
        "unexpected_keys_all": unexpected_keys,
    }
    os.makedirs(os.path.dirname(audit_path), exist_ok=True)
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    return audit


def _print_warmstart_audit(audit: Dict[str, object], preview_k: int = 20) -> None:
    loaded = int(audit.get("loaded_main_model", 0))
    total = int(audit.get("total_main_model", 0))
    rate = float(audit.get("rate_main_model", 0.0))
    print(f"warm-start main_model: loaded={loaded}/{total} rate={rate:.4f}")
    groups = audit.get("groups", {})
    for grp in ("stem", "stages", "head"):
        g = groups.get(grp, {}) if isinstance(groups, dict) else {}
        g_loaded = int(g.get("loaded", 0))
        g_total = int(g.get("total", 0))
        g_rate = float(g.get("rate", 0.0))
        g_missing = list(g.get("missing_keys", [])) if isinstance(g, dict) else []
        g_unexpected = list(g.get("unexpected_keys", [])) if isinstance(g, dict) else []
        print(
            f"warm-start {grp}: loaded={g_loaded}/{g_total} rate={g_rate:.4f} "
            f"missing={len(g_missing)} unexpected={len(g_unexpected)}"
        )
        if g_missing:
            print(f"  {grp}.missing(head{preview_k}): {g_missing[:preview_k]}")
        if g_unexpected:
            print(f"  {grp}.unexpected(head{preview_k}): {g_unexpected[:preview_k]}")

    missing_all = list(audit.get("missing_keys_all", []))
    unexpected_all = list(audit.get("unexpected_keys_all", []))
    print(f"warm-start missing_all={len(missing_all)} unexpected_all={len(unexpected_all)}")
    if missing_all:
        print(f"  missing_all(head{preview_k}): {missing_all[:preview_k]}")
    if unexpected_all:
        print(f"  unexpected_all(head{preview_k}): {unexpected_all[:preview_k]}")


def _set_main_model_requires_grad(model: SoftFusionTCN, requires_grad: bool) -> None:
    for p in model.main_model.parameters():
        p.requires_grad = bool(requires_grad)


def _build_optimizer_for_phase_a(
    model: SoftFusionTCN,
    fusion_lr: float,
    backbone_lr: float,
    backbone_trainable: bool,
) -> torch.optim.Optimizer:
    fusion_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("main_model.")]
    groups = []
    if fusion_params:
        groups.append({"params": fusion_params, "lr": float(fusion_lr), "name": "fusion"})
    if backbone_trainable:
        backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("main_model.")]
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(backbone_lr), "name": "backbone"})
    if not groups:
        raise RuntimeError("no trainable parameters for optimizer")
    return torch.optim.AdamW(groups)


def _apply_prior_perturbation(
    prior_vec: torch.Tensor,
    prior_dropout_p: float,
    prior_corruption_p: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = int(prior_vec.shape[0])
    device = prior_vec.device

    masked = torch.rand((bsz,), device=device) < float(prior_dropout_p)
    corrupted = (~masked) & (torch.rand((bsz,), device=device) < float(prior_corruption_p))

    out = prior_vec.clone()

    if masked.any():
        out[masked] = 0.0

    if corrupted.any():
        perm = torch.randperm(bsz, device=device)
        shuffled = prior_vec[perm]
        out[corrupted] = 0.7 * prior_vec[corrupted] + 0.3 * shuffled[corrupted]
        out[corrupted] = out[corrupted] + 0.05 * torch.randn_like(out[corrupted])
        out[corrupted] = torch.clamp(out[corrupted], 0.0, 1.0)

    return out, masked.float(), corrupted.float()


def _build_q_ext(
    q: torch.Tensor,
    prior_masked_flag: torch.Tensor,
    prior_corrupted_flag: torch.Tensor,
) -> torch.Tensor:
    return torch.cat(
        [
            q,
            prior_masked_flag.unsqueeze(-1),
            prior_corrupted_flag.unsqueeze(-1),
        ],
        dim=-1,
    )


def _save_confusion_figure(
    preds: np.ndarray,
    tgts: np.ndarray,
    fig_path: str,
    title: str,
    num_classes: int = NUM_CLASSES,
) -> None:
    if preds.size <= 0 or tgts.size <= 0:
        return
    cm = sk_confusion_matrix(tgts, preds, labels=np.arange(num_classes))
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))

    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(num_classes):
        for j in range(num_classes):
            val = int(cm[i, j])
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=7, color="black")
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Target")
    ax.set_title(title)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def _save_valid_overview_figure(
    pred_cache: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fig_path: str,
    title: str,
    splits: Sequence[str] = ("valid1", "valid2", "valid3"),
    num_classes: int = NUM_CLASSES,
) -> None:
    keys = [s for s in splits if s in pred_cache and pred_cache[s][0].size > 0 and pred_cache[s][1].size > 0]
    if not keys:
        return
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.8))
    if len(keys) == 1:
        axes = [axes]
    for ax, split in zip(axes, keys):
        p, t = pred_cache[split]
        cm = sk_confusion_matrix(t, p, labels=np.arange(num_classes))
        cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(split)
        ax.set_xlabel("Pred")
        ax.set_ylabel("True")
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        for i in range(num_classes):
            for j in range(num_classes):
                val = int(cm[i, j])
                if val > 0:
                    ax.text(j, i, str(val), ha="center", va="center", fontsize=6, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def _save_curve_figure(history: Dict[str, List[Dict[str, float]]], fig_path: str, title: str) -> None:
    if not history.get("train") or not history.get("valid3"):
        return
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    epochs = [d["epoch"] for d in history["train"]]
    train_loss = [float(d.get("loss", 0.0)) for d in history["train"]]
    valid3_loss = [float(d.get("loss", 0.0)) for d in history["valid3"]]
    valid3_macro_f1 = [float(d.get("macro_f1", 0.0)) for d in history["valid3"]]
    valid3_acc = [float(d.get("acc", 0.0)) for d in history["valid3"]]
    valid3_weighted_f1 = [float(d.get("weighted_f1", 0.0)) for d in history["valid3"]]

    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    ax.plot(epochs, train_loss, label="train_loss", linewidth=1.4)
    ax.plot(epochs, valid3_loss, label="valid3_loss", linewidth=1.4)
    ax.plot(epochs, valid3_macro_f1, label="valid3_macro_f1", linewidth=1.4)
    ax.plot(epochs, valid3_acc, label="valid3_acc", linewidth=1.4)
    ax.plot(epochs, valid3_weighted_f1, label="valid3_weighted_f1", linewidth=1.4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Metric")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def _evaluate_split(
    model: SoftFusionTCN,
    loader: Data.DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype,
    return_arrays: bool = False,
):
    model.eval()
    preds = []
    tgts = []
    losses: List[float] = []
    g_means: List[float] = []

    with torch.no_grad():
        for x_main, prior_vec, q, y in loader:
            x_main = x_main.to(device)
            prior_vec = prior_vec.to(device)
            q = q.to(device)
            y = y.to(device)

            zeros = torch.zeros((q.shape[0],), dtype=q.dtype, device=device)
            q_ext = _build_q_ext(q=q, prior_masked_flag=zeros, prior_corrupted_flag=zeros)

            with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
                logits = model(
                    x_main=x_main,
                    prior_vec=prior_vec,
                    q_ext=q_ext,
                    force_g_zero=False,
                )
                loss = criterion(logits, y)

            losses.append(float(loss.item()))
            p = torch.argmax(logits.view(-1, NUM_CLASSES), dim=-1).cpu().numpy()
            t = y.view(-1).cpu().numpy()
            preds.append(p)
            tgts.append(t)
            g_means.append(float(model.last_gate_window.mean().item()))

    p = np.concatenate(preds) if preds else np.array([], dtype=np.int64)
    t = np.concatenate(tgts) if tgts else np.array([], dtype=np.int64)

    cls_metrics = _calc_cls_metrics(t=t, p=p, num_classes=NUM_CLASSES)

    metrics = {
        "loss": _safe_mean(losses),
        "macro_f1": cls_metrics["macro_f1"],
        "weighted_f1": cls_metrics["weighted_f1"],
        "acc": cls_metrics["acc"],
        "precision_macro": cls_metrics["precision_macro"],
        "recall_macro": cls_metrics["recall_macro"],
        "present_macro_f1": cls_metrics["present_macro_f1"],
        "present_weighted_f1": cls_metrics["present_weighted_f1"],
        "present_precision_macro": cls_metrics["present_precision_macro"],
        "present_recall_macro": cls_metrics["present_recall_macro"],
        "present_num_classes": cls_metrics["present_num_classes"],
        "g_mean_clean": _safe_mean(g_means),
        "g_mean_masked": None,
        "g_mean_corrupted": None,
    }
    if return_arrays:
        return metrics, p, t
    return metrics


def _train_one_epoch(
    model: SoftFusionTCN,
    loader: Data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype,
    use_grad_scaler: bool,
    scaler,
    prior_dropout_p: float,
    prior_corruption_p: float,
    consistency_weight: float,
) -> Dict[str, float]:
    model.train()
    loss_vals: List[float] = []
    ce_vals: List[float] = []
    cons_vals: List[float] = []

    g_clean: List[float] = []
    g_masked: List[float] = []
    g_corrupted: List[float] = []

    masked_ratio_vals: List[float] = []
    corrupted_ratio_vals: List[float] = []

    for x_main, prior_vec, q, y in loader:
        x_main = x_main.to(device)
        prior_vec = prior_vec.to(device)
        q = q.to(device)
        y = y.to(device)

        prior_used, masked_flag, corrupted_flag = _apply_prior_perturbation(
            prior_vec=prior_vec,
            prior_dropout_p=prior_dropout_p,
            prior_corruption_p=prior_corruption_p,
        )
        q_ext = _build_q_ext(
            q=q,
            prior_masked_flag=masked_flag,
            prior_corrupted_flag=corrupted_flag,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
            logits = model(
                x_main=x_main,
                prior_vec=prior_used,
                q_ext=q_ext,
                force_g_zero=False,
            )
            ce = criterion(logits, y)

            bad_mask = (masked_flag > 0.5) | (corrupted_flag > 0.5)
            if bad_mask.any():
                logits_ref = model.last_logits_main.detach()
                cons = F.mse_loss(logits[bad_mask], logits_ref[bad_mask])
            else:
                cons = torch.zeros((), device=device, dtype=ce.dtype)

            loss = ce + float(consistency_weight) * cons

        if use_grad_scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        g = model.last_gate_window.detach().view(-1)
        clean_mask = (masked_flag < 0.5) & (corrupted_flag < 0.5)
        if clean_mask.any():
            g_clean.append(float(g[clean_mask].mean().item()))
        if (masked_flag > 0.5).any():
            g_masked.append(float(g[masked_flag > 0.5].mean().item()))
        if (corrupted_flag > 0.5).any():
            g_corrupted.append(float(g[corrupted_flag > 0.5].mean().item()))

        loss_vals.append(float(loss.item()))
        ce_vals.append(float(ce.item()))
        cons_vals.append(float(cons.item()))
        masked_ratio_vals.append(float(masked_flag.mean().item()))
        corrupted_ratio_vals.append(float(corrupted_flag.mean().item()))

    return {
        "loss": _safe_mean(loss_vals),
        "ce": _safe_mean(ce_vals),
        "cons": _safe_mean(cons_vals),
        "g_mean_clean": _safe_mean(g_clean),
        "g_mean_masked": _safe_mean(g_masked),
        "g_mean_corrupted": _safe_mean(g_corrupted),
        "masked_ratio": _safe_mean(masked_ratio_vals),
        "corrupted_ratio": _safe_mean(corrupted_ratio_vals),
    }


def _normalize_ratio_triplet(raw: str) -> Tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"complex_mix_ratio must be 'high,mid,low', got: {raw}")
    vals = [float(v) for v in parts]
    if any(v <= 0 for v in vals):
        raise ValueError(f"complex_mix_ratio must be positive, got: {vals}")
    s = sum(vals)
    return vals[0] / s, vals[1] / s, vals[2] / s


def _extract_final_report(payload: Dict[str, object]) -> Dict[str, object]:
    if not isinstance(payload, dict):
        return {}
    fr = payload.get("final_report")
    if isinstance(fr, dict):
        return fr
    return payload


def _load_json_file(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"json root must be object: {path}")
    return payload


def _phase_a_gate_decision(
    two_stage_report: Dict[str, Dict[str, float]],
    baseline_report_payload: Dict[str, object],
    margin_main: float,
    margin_valid3: float,
) -> Dict[str, object]:
    baseline_report = _extract_final_report(baseline_report_payload)
    per_split: Dict[str, Dict[str, float]] = {}
    passed = True

    for split in ("valid1", "valid2", "valid3"):
        if split not in two_stage_report:
            raise ValueError(f"phase-A gate missing split in two-stage report: {split}")
        if split not in baseline_report:
            raise ValueError(f"phase-A gate missing split in baseline report: {split}")

        ts = two_stage_report[split]
        bs = baseline_report[split]

        ts_present = float(ts.get("present_macro_f1", ts.get("macro_f1", 0.0)))
        bs_present = float(bs.get("present_macro_f1", bs.get("macro_f1", 0.0)))
        delta = ts_present - bs_present
        req = -float(margin_valid3 if split == "valid3" else margin_main)
        ok = bool(delta >= req)
        passed = passed and ok
        per_split[split] = {
            "two_stage_present_macro_f1": ts_present,
            "baseline_present_macro_f1": bs_present,
            "delta_present_macro_f1": float(delta),
            "required_min_delta": float(req),
            "passed": float(ok),
        }

    return {
        "passed": float(passed),
        "margin_main": float(margin_main),
        "margin_valid3": float(margin_valid3),
        "per_split": per_split,
    }


def main():
    parser = argparse.ArgumentParser(description="Train strict residual soft-fusion model.")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--windows_dir", type=str, required=True)
    parser.add_argument("--prior_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=50)
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--ratio", type=int, default=2)
    parser.add_argument("--ls", type=int, default=51)
    parser.add_argument("--ss", type=int, default=5)
    parser.add_argument("--dp", type=float, default=0.5)
    parser.add_argument("--hard", type=int, default=80)
    parser.add_argument("--max_epoch", type=int, default=400)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--lr_step_size", type=int, default=0)
    parser.add_argument("--fmask", type=str, default="r")
    parser.add_argument("--learnable_emb", action="store_true", default=False)
    parser.add_argument("--prior_hidden", type=int, default=64)
    parser.add_argument("--gate_hidden", type=int, default=32)
    parser.add_argument("--gate_bias_init", type=float, default=-2.0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--plot_mode", type=str, default="save_only", choices=["save_only", "show"])
    parser.add_argument(
        "--artifact_every",
        type=int,
        default=10,
        help="Export valid3 confusion matrix and curve every N epochs.",
    )
    parser.add_argument(
        "--skip_post_eval",
        action="store_true",
        default=False,
        help="Compatibility flag. Final report is always generated from fixed splits.",
    )
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader workers. default: Windows=0, Linux=4")
    parser.add_argument(
        "--amp",
        type=str,
        default="auto",
        choices=["auto", "off", "fp16", "bf16"],
        help="Mixed precision mode. auto chooses bf16 when supported, else fp16.",
    )

    parser.add_argument(
        "--complex_mix_ratio",
        type=str,
        default="55,30,15",
        help="Sampling ratio high,mid,low complexity windows.",
    )
    parser.add_argument("--prior_dropout_p", type=float, default=0.15)
    parser.add_argument("--prior_corruption_p", type=float, default=0.10)
    parser.add_argument("--consistency_weight", type=float, default=0.5)
    parser.add_argument(
        "--num_known_classes",
        type=int,
        default=0,
        help="0 means resolve from prior meta and fallback to 12.",
    )
    parser.add_argument(
        "--warm_start_ckpt",
        type=str,
        default="",
        help="Optional engineering warm-start checkpoint; not part of method definition.",
    )
    parser.add_argument(
        "--phase_a_mode",
        action="store_true",
        default=False,
        help="Enable phase-A recovery training (freeze then unfreeze with strict warm-start).",
    )
    parser.add_argument(
        "--phase_a_freeze_epochs",
        type=int,
        default=20,
        help="Epochs for frozen-main-model stage in phase A.",
    )
    parser.add_argument(
        "--phase_a_backbone_lr",
        type=float,
        default=5e-5,
        help="Backbone learning rate after unfreeze in phase A.",
    )
    parser.add_argument(
        "--phase_a_fusion_lr",
        type=float,
        default=4e-4,
        help="Fusion/gate learning rate in phase A.",
    )
    parser.add_argument(
        "--disable_complex_sampler",
        action="store_true",
        default=False,
        help="Use plain shuffle loader instead of complexity weighted sampler.",
    )
    parser.add_argument(
        "--phase_a_baseline_report",
        type=str,
        default="",
        help="Baseline normalized final_report.json path for phase-A pass gate.",
    )
    parser.add_argument(
        "--phase_a_gate_margin_main",
        type=float,
        default=0.3,
        help="Phase-A gate: present_macro_f1 must be >= baseline - margin (all valid splits).",
    )
    parser.add_argument(
        "--phase_a_gate_margin_valid3",
        type=float,
        default=0.1,
        help="Phase-A gate: valid3 present_macro_f1 must be >= baseline - margin.",
    )

    args = parser.parse_args()

    if args.num_workers is not None and args.num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {args.num_workers}")
    if args.artifact_every <= 0:
        raise ValueError(f"artifact_every must be > 0, got {args.artifact_every}")
    if args.phase_a_freeze_epochs < 0:
        raise ValueError(f"phase_a_freeze_epochs must be >=0, got {args.phase_a_freeze_epochs}")
    if args.phase_a_backbone_lr <= 0:
        raise ValueError(f"phase_a_backbone_lr must be >0, got {args.phase_a_backbone_lr}")
    if args.phase_a_fusion_lr <= 0:
        raise ValueError(f"phase_a_fusion_lr must be >0, got {args.phase_a_fusion_lr}")

    complex_ratio = _normalize_ratio_triplet(args.complex_mix_ratio)
    if args.phase_a_mode:
        if not args.warm_start_ckpt:
            raise ValueError("phase_a_mode requires --warm_start_ckpt")
        args.disable_complex_sampler = True
        args.prior_dropout_p = 0.0
        args.prior_corruption_p = 0.0
        args.consistency_weight = 0.0

    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    dataloader_workers = args.num_workers if args.num_workers is not None else (0 if os.name == "nt" else 4)

    num_known_classes, num_known_src = _resolve_num_known_classes(
        prior_dir=args.prior_dir,
        arg_value=args.num_known_classes,
    )
    print(f"num_known_classes={num_known_classes} (source={num_known_src})")

    train_ds, prior_dim, q_dim = load_soft_fusion_split_dataset(
        windows_dir=args.windows_dir,
        prior_dir=args.prior_dir,
        split="train",
        learnable_emb=args.learnable_emb,
        hard=args.hard * 0.01,
        fmask=args.fmask,
    )

    if args.disable_complex_sampler:
        train_loader, complexity_stats = _make_plain_train_loader(
            train_ds=train_ds,
            batch_size=args.batch_size,
            num_workers=dataloader_workers,
            pin_memory=pin_memory,
        )
    else:
        train_loader, complexity_stats = _make_train_loader(
            train_ds=train_ds,
            batch_size=args.batch_size,
            num_workers=dataloader_workers,
            pin_memory=pin_memory,
            high_mid_low=complex_ratio,
        )

    eval_splits_train = ("valid1", "valid2", "valid3")
    eval_loaders: Dict[str, Data.DataLoader] = {}
    for split in eval_splits_train:
        loader, p_dim, q_dim_i = _load_eval_loader(
            split=split,
            windows_dir=args.windows_dir,
            prior_dir=args.prior_dir,
            batch_size=args.batch_size,
            learnable_emb=args.learnable_emb,
            fmask=args.fmask,
            num_workers=dataloader_workers,
            pin_memory=pin_memory,
        )
        if loader is None:
            raise FileNotFoundError(
                f"required eval split missing: {split}. expected files under {args.windows_dir} / {args.prior_dir}"
            )
        if p_dim != prior_dim or q_dim_i != q_dim:
            raise ValueError(
                f"dim mismatch split={split}: prior_dim {p_dim}!={prior_dim}, q_dim {q_dim_i}!={q_dim}"
            )
        eval_loaders[split] = loader

    targetmini_loader, p_dim_tm, q_dim_tm = _load_eval_loader(
        split="targetmini",
        windows_dir=args.windows_dir,
        prior_dir=args.prior_dir,
        batch_size=args.batch_size,
        learnable_emb=args.learnable_emb,
        fmask=args.fmask,
        num_workers=dataloader_workers,
        pin_memory=pin_memory,
    )
    if targetmini_loader is not None and (p_dim_tm != prior_dim or q_dim_tm != q_dim):
        raise ValueError(
            f"dim mismatch split=targetmini: prior_dim {p_dim_tm}!={prior_dim}, q_dim {q_dim_tm}!={q_dim}"
        )

    q_ext_dim = int(q_dim + 2)
    model = SoftFusionTCN(
        prior_dim=prior_dim,
        q_ext_dim=q_ext_dim,
        prior_hidden=args.prior_hidden,
        gate_hidden=args.gate_hidden,
        gate_bias_init=args.gate_bias_init,
        num_classes=NUM_CLASSES,
        input_channels=5,
        d_model=128,
        ffn_ratio=args.ratio,
        num_layers=args.num_layers,
        large_sizes=args.ls,
        small_size=args.ss,
        backbone_dropout=0.0,
        head_dropout=args.dp,
        stem=args.learnable_emb,
    ).to(device)

    now = datetime.datetime.now().strftime("%m%d_%H-%M")
    name = (
        f"SoftFusionResGate_TCN_{args.ls}KS{args.ss}_128D{args.num_layers}L{args.ratio}R"
        f"{args.dp * 10:.0f}dp_h{args.hard}_{now}"
    )
    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("saved_figs", exist_ok=True)

    best_ckpt_path = f"saved_models/{name}_best_valid3f1.pth"
    final_ckpt_path = f"saved_models/{name}_final.pth"
    history_path = f"logs/{name}_history.json"
    report_path = f"logs/{name}_final_report.json"
    warmstart_audit_path = f"logs/{name}_warmstart_audit.json"

    warmstart_audit: Optional[Dict[str, object]] = None
    if args.warm_start_ckpt:
        warmstart_audit = _audit_warmstart_load(
            model=model,
            ckpt_path=args.warm_start_ckpt,
            device=device,
            audit_path=warmstart_audit_path,
        )
        _print_warmstart_audit(warmstart_audit)

    phase_state = "normal"
    if args.phase_a_mode and args.phase_a_freeze_epochs > 0:
        _set_main_model_requires_grad(model, requires_grad=False)
        phase_state = "phaseA_frozen"
    else:
        _set_main_model_requires_grad(model, requires_grad=True)
        if args.phase_a_mode:
            phase_state = "phaseA_unfrozen"

    if args.phase_a_mode:
        optimizer = _build_optimizer_for_phase_a(
            model=model,
            fusion_lr=args.phase_a_fusion_lr,
            backbone_lr=args.phase_a_backbone_lr,
            backbone_trainable=(phase_state != "phaseA_frozen"),
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    if args.lr_step_size > 0:
        step_size = args.lr_step_size
    else:
        ref_batch = 50
        ref_step_epoch = 50
        step_size = max(1, round(ref_step_epoch * args.batch_size / ref_batch))
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)

    amp_enabled, amp_dtype, amp_effective = resolve_amp_mode(args.amp, device)
    use_grad_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    sample_x, sample_prior_vec, sample_q, _sample_y = next(iter(train_loader))
    sample_x = sample_x.to(device)
    sample_prior_vec = sample_prior_vec.to(device)
    sample_q = sample_q.to(device)
    sample_zero = torch.zeros((sample_q.shape[0],), dtype=sample_q.dtype, device=device)
    sample_q_ext = _build_q_ext(sample_q, sample_zero, sample_zero)
    degrade_check = model.verify_force_zero_degrade(
        x_main=sample_x,
        prior_vec=sample_prior_vec,
        q_ext=sample_q_ext,
        atol=1e-6,
    )
    if degrade_check["passed"] < 0.5:
        raise RuntimeError(
            "strict degrade check failed: force_g_zero does not match baseline main branch "
            f"(max_abs={degrade_check['max_abs']:.6e})"
        )
    print(f"strict degrade check passed: max_abs={degrade_check['max_abs']:.3e}")

    print(f"train_size={len(train_loader.dataset)}")
    for split in eval_splits_train:
        print(f"{split}_size={len(eval_loaders[split].dataset)}")
    if targetmini_loader is not None:
        print(f"targetmini_size={len(targetmini_loader.dataset)}")

    print(
        f"complex_sampler target_ratio(high/mid/low)={complexity_stats['target_ratio']} "
        f"counts={complexity_stats['counts']}"
    )
    print(f"StepLR step_size={step_size}")
    print(f"AMP mode: requested={args.amp}, effective={amp_effective}")
    print(f"phase_state_init={phase_state}")
    if warmstart_audit is not None:
        print(f"warmstart_audit_json={warmstart_audit_path}")

    history: Dict[str, List[Dict[str, float]]] = {
        "train": [],
        "valid1": [],
        "valid2": [],
        "valid3": [],
    }

    best_valid3_macro_f1 = -1.0
    best_epoch = -1

    loop = tqdm(range(args.max_epoch), ncols=130)
    for epoch in loop:
        if args.phase_a_mode and phase_state == "phaseA_frozen" and epoch >= args.phase_a_freeze_epochs:
            _set_main_model_requires_grad(model, requires_grad=True)
            optimizer = _build_optimizer_for_phase_a(
                model=model,
                fusion_lr=args.phase_a_fusion_lr,
                backbone_lr=args.phase_a_backbone_lr,
                backbone_trainable=True,
            )
            lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)
            phase_state = "phaseA_unfrozen"
            print(
                f"[phase-A] switched to unfreeze @ epoch={epoch + 1}; "
                f"fusion_lr={args.phase_a_fusion_lr} backbone_lr={args.phase_a_backbone_lr}"
            )

        train_stats = _train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            use_grad_scaler=use_grad_scaler,
            scaler=scaler,
            prior_dropout_p=args.prior_dropout_p,
            prior_corruption_p=args.prior_corruption_p,
            consistency_weight=args.consistency_weight,
        )
        lr_scheduler.step()

        artifact_due = ((epoch + 1) % args.artifact_every) == 0
        eval_stats: Dict[str, Dict[str, float]] = {}
        pred_cache_epoch: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for split in eval_splits_train:
            if artifact_due:
                metrics, p, t = _evaluate_split(
                    model=model,
                    loader=eval_loaders[split],
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    return_arrays=True,
                )
                eval_stats[split] = metrics
                pred_cache_epoch[split] = (p, t)
            else:
                eval_stats[split] = _evaluate_split(
                    model=model,
                    loader=eval_loaders[split],
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )

        for split in eval_splits_train:
            history[split].append({"epoch": epoch + 1, **eval_stats[split]})
        history["train"].append(
            {
                "epoch": epoch + 1,
                **train_stats,
                "valid_source_loss": None,
                "phase_stage": phase_state,
                "lr_fusion": float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0,
                "lr_backbone": float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else 0.0,
            }
        )

        valid3_macro = float(eval_stats["valid3"]["macro_f1"])
        if valid3_macro > best_valid3_macro_f1:
            best_valid3_macro_f1 = valid3_macro
            best_epoch = epoch + 1
            save_checkpoint(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                path=best_ckpt_path,
                extra={
                    "name": name,
                    "best_valid3_macro_f1": best_valid3_macro_f1,
                    "best_epoch": best_epoch,
                    "prior_dim": prior_dim,
                    "q_dim": q_dim,
                    "q_ext_dim": q_ext_dim,
                    "num_known_classes": num_known_classes,
                    "complexity_sampler": complexity_stats,
                    "prior_dropout_p": args.prior_dropout_p,
                    "prior_corruption_p": args.prior_corruption_p,
                    "consistency_weight": args.consistency_weight,
                    "targetmini_final_only": True,
                    "phase_state": phase_state,
                    "phase_a_mode": bool(args.phase_a_mode),
                },
            )

        if artifact_due:
            valid3_preds, valid3_tgts = pred_cache_epoch.get(
                "valid3",
                (np.array([], dtype=np.int64), np.array([], dtype=np.int64)),
            )
            _save_confusion_figure(
                preds=valid3_preds,
                tgts=valid3_tgts,
                fig_path=f"saved_figs/{name}_valid3_ep{epoch + 1}.png",
                title=f"{name} valid3 confusion @ epoch {epoch + 1}",
            )
            _save_curve_figure(
                history=history,
                fig_path=f"saved_figs/{name}_curves_ep{epoch + 1}.png",
                title=f"{name} curves @ epoch {epoch + 1}",
            )

        loop.set_description(
            " ".join(
                [
                    f"E{epoch + 1}",
                    f"phase={phase_state}",
                    f"train={train_stats['loss']:.4f}",
                    f"v1_f1={eval_stats['valid1']['macro_f1']:.4f}",
                    f"v2_f1={eval_stats['valid2']['macro_f1']:.4f}",
                    f"v3_acc={eval_stats['valid3']['acc']:.4f}",
                    f"v3_f1={eval_stats['valid3']['macro_f1']:.4f}",
                    f"v3_pf1={eval_stats['valid3']['present_macro_f1']:.4f}",
                    f"v3_wf1={eval_stats['valid3']['weighted_f1']:.4f}",
                    f"v3_loss={eval_stats['valid3']['loss']:.4f}",
                    f"g_clean={train_stats['g_mean_clean']:.3f}",
                    f"g_mask={train_stats['g_mean_masked']:.3f}",
                    f"g_corr={train_stats['g_mean_corrupted']:.3f}",
                ]
            )
        )

        if epoch % 50 == 49:
            save_checkpoint(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                path=f"saved_models/{name}_cp-{epoch}.pth",
                extra={
                    "name": name,
                    "prior_dim": prior_dim,
                    "q_dim": q_dim,
                    "q_ext_dim": q_ext_dim,
                    "phase_state": phase_state,
                },
            )

    save_checkpoint(
        epoch=args.max_epoch - 1,
        model=model,
        optimizer=optimizer,
        path=final_ckpt_path,
        extra={
            "name": name,
            "prior_dim": prior_dim,
            "q_dim": q_dim,
            "q_ext_dim": q_ext_dim,
            "num_known_classes": num_known_classes,
            "phase_state": phase_state,
            "phase_a_mode": bool(args.phase_a_mode),
        },
    )

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": name,
                "best_valid3_macro_f1": best_valid3_macro_f1,
                "best_epoch": best_epoch,
                "history": history,
                "config": vars(args),
                "num_known_classes": num_known_classes,
                "num_known_classes_source": num_known_src,
                "complexity_sampler": complexity_stats,
                "artifact_every": args.artifact_every,
                "phase_a_mode": bool(args.phase_a_mode),
                "phase_state_final": phase_state,
                "warm_start_ckpt": args.warm_start_ckpt,
                "warmstart_audit_path": warmstart_audit_path if warmstart_audit is not None else None,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    _save_curve_figure(
        history=history,
        fig_path=f"saved_figs/{name}_curves_final.png",
        title=f"{name} curves final",
    )

    # Final report: load best(valid3) checkpoint and report valid1/valid2/valid3/targetmini.
    if os.path.exists(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

    final_report: Dict[str, Dict[str, float]] = {}
    final_pred_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for split in eval_splits_train:
        metrics, p, t = _evaluate_split(
            model=model,
            loader=eval_loaders[split],
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            return_arrays=True,
        )
        final_report[split] = metrics
        final_pred_cache[split] = (p, t)

    if targetmini_loader is not None:
        metrics_tm, p_tm, t_tm = _evaluate_split(
            model=model,
            loader=targetmini_loader,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            return_arrays=True,
        )
        final_report["targetmini"] = metrics_tm
        final_pred_cache["targetmini"] = (p_tm, t_tm)
    else:
        final_report["targetmini"] = {"missing": 1.0}

    for split in ["valid1", "valid2", "valid3", "targetmini"]:
        if split not in final_pred_cache:
            continue
        p, t = final_pred_cache[split]
        _save_confusion_figure(
            preds=p,
            tgts=t,
            fig_path=f"saved_figs/{name}_best_{split}.png",
            title=f"{name} best(valid3) {split} confusion",
        )

    phase_a_gate: Optional[Dict[str, object]] = None
    if args.phase_a_mode:
        if not args.phase_a_baseline_report:
            raise ValueError("phase_a_mode requires --phase_a_baseline_report for pass gate")
        baseline_payload = _load_json_file(args.phase_a_baseline_report)
        phase_a_gate = _phase_a_gate_decision(
            two_stage_report=final_report,
            baseline_report_payload=baseline_payload,
            margin_main=args.phase_a_gate_margin_main,
            margin_valid3=args.phase_a_gate_margin_valid3,
        )
        per_split = phase_a_gate.get("per_split", {})
        for split in ("valid1", "valid2", "valid3"):
            row = per_split.get(split, {})
            print(
                f"[phase-A gate][{split}] two-stage={float(row.get('two_stage_present_macro_f1', 0.0)):.4f} "
                f"baseline={float(row.get('baseline_present_macro_f1', 0.0)):.4f} "
                f"delta={float(row.get('delta_present_macro_f1', 0.0)):.4f} "
                f"required>={float(row.get('required_min_delta', 0.0)):.4f} "
                f"pass={int(float(row.get('passed', 0.0)) > 0.5)}"
            )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": name,
                "selected_by": "valid3_macro_f1",
                "best_epoch": best_epoch,
                "best_valid3_macro_f1": best_valid3_macro_f1,
                "targetmini_final_only": True,
                "artifact_every": args.artifact_every,
                "final_report": final_report,
                "phase_a_mode": bool(args.phase_a_mode),
                "phase_a_gate": phase_a_gate,
                "warm_start_ckpt": args.warm_start_ckpt,
                "warmstart_audit_path": warmstart_audit_path if warmstart_audit is not None else None,
                "g_logs": {
                    "train_last": history["train"][-1] if history["train"] else {},
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("soft fusion training finished")
    print(f"best checkpoint selected by valid3 macro-f1: {best_valid3_macro_f1:.4f} at epoch {best_epoch}")
    for split in ["valid1", "valid2", "valid3", "targetmini"]:
        m = final_report.get(split, {})
        if "missing" in m:
            print(f"[{split}] missing")
            continue
        print(
            f"[{split}] loss={m['loss']:.4f} acc={m['acc']:.4f} "
            f"macro_f1={m['macro_f1']:.4f} present_macro_f1={m.get('present_macro_f1', 0.0):.4f} "
            f"weighted_f1={m['weighted_f1']:.4f} g_mean={m['g_mean_clean']:.4f}"
        )
    print(f"history saved: {history_path}")
    print(f"final report: {report_path}")
    if phase_a_gate is not None:
        print(f"phase-a gate passed={int(float(phase_a_gate.get('passed', 0.0)) > 0.5)}")
    if phase_a_gate is not None and float(phase_a_gate.get("passed", 0.0)) < 0.5:
        raise RuntimeError(
            "Phase-A gate failed: two-stage present_macro_f1 is still materially below baseline. "
            "Please keep iterating in Phase A before entering Phase B/C."
        )


if __name__ == "__main__":
    main()
