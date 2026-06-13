import argparse
import atexit
import datetime
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Sampler, Subset, WeightedRandomSampler
from tqdm import tqdm

from config import NUM_CLASSES, USE_ATTENTION_DEFAULT, resolve_paths
from dataset import make_loader
from model import TwoStageFusionModel
from utils import dump_json, plot_loss_curves, save_confusion_figure, seed_everything


def criterion(outputs: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    return nn.CrossEntropyLoss(label_smoothing=float(max(0.0, label_smoothing)))(
        outputs.view(-1, NUM_CLASSES), targets.view(-1)
    )


def scaled_lr_step(base_step: int, batch_size: int, base_batch_size: int = 50) -> int:
    return max(1, int(round(base_step * base_batch_size / max(1, batch_size))))


def display_epoch(epoch_idx: int) -> int:
    return int(epoch_idx) + 1


def planned_step_decay_epochs(max_epoch: int, step_size: int) -> List[int]:
    if step_size <= 0:
        return []
    return [int(e) for e in range(int(step_size), int(max_epoch) + 1, int(step_size))]


def parse_lr_milestones(raw: str) -> List[int]:
    if raw is None:
        return []
    milestones: List[int] = []
    for tok in str(raw).split(","):
        t = tok.strip()
        if not t:
            continue
        milestones.append(int(t))
    return sorted({m for m in milestones if m > 0})


def _setup_train_logger(paths, args):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = paths.logs_dir / f"two_stage_train_{ts}.log"
    fp = log_path.open("a", encoding="utf-8", buffering=1)

    def _log(message: str, *, console: bool = True) -> None:
        text = str(message)
        fp.write(text + "\n")
        fp.flush()
        if console:
            tqdm.write(text)

    atexit.register(fp.close)
    _log(f"[train] start: {datetime.datetime.now().strftime('%F %T')}")
    _log(f"[train] log_file: {log_path}")
    _log(f"[train] argv: {' '.join(sys.argv)}")
    _log(f"[train] args_json: {json.dumps(vars(args), ensure_ascii=False, sort_keys=True)}")
    return _log, log_path, fp


class FixedIndexSampler(Sampler[int]):
    def __init__(self, indices: Sequence[int]):
        self.indices = [int(i) for i in indices]

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def _parse_pair_list(raw: str, directed: bool) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    if raw is None:
        return pairs
    for tok in str(raw).split(","):
        t = tok.strip()
        if not t:
            continue
        m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", t)
        if not m:
            raise ValueError(f"Invalid pair token: {t}")
        a = int(m.group(1))
        b = int(m.group(2))
        if a < 0 or a >= NUM_CLASSES or b < 0 or b >= NUM_CLASSES or a == b:
            raise ValueError(f"Pair out of range or same class: {a}-{b}")
        if (not directed) and a > b:
            a, b = b, a
        if (a, b) not in pairs:
            pairs.append((a, b))
    return pairs


def _extract_train_targets_and_priors(train_loader) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    ds = getattr(train_loader, "dataset", None)
    if ds is None:
        raise ValueError("train loader has no dataset")
    base = getattr(ds, "base_dataset", None)
    targets = getattr(base, "targets", None)
    if targets is None:
        raise ValueError("train dataset has no base targets")
    if torch.is_tensor(targets):
        y = targets.detach().cpu().numpy().astype(np.int64, copy=False)
    else:
        y = np.asarray(targets, dtype=np.int64)

    prior_vec = getattr(ds, "prior_vec", None)
    if prior_vec is None:
        return y, None
    if torch.is_tensor(prior_vec):
        p = prior_vec.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        p = np.asarray(prior_vec, dtype=np.float32)
    return y, p


def _pair_candidate_indices(
    y: np.ndarray,
    a: int,
    b: int,
    directed: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    if directed:
        idx = np.where(y == a)[0]
        pair_tgt = np.full(idx.shape[0], b, dtype=np.int64)
    else:
        idx = np.where((y == a) | (y == b))[0]
        pair_tgt = np.where(y[idx] == a, b, a).astype(np.int64, copy=False)
    return idx.astype(np.int64, copy=False), pair_tgt


def _compute_pair_margin_prior(
    prior_vec: Optional[np.ndarray],
    idx: np.ndarray,
    y_true: np.ndarray,
    y_pair: np.ndarray,
) -> Optional[np.ndarray]:
    if prior_vec is None:
        return None
    if idx.size <= 0:
        return np.zeros((0,), dtype=np.float32)
    m = prior_vec[idx, y_true[idx]] - prior_vec[idx, y_pair]
    m = np.asarray(m, dtype=np.float32)
    if m.shape[0] != idx.shape[0]:
        return None
    if not np.isfinite(m).all():
        return None
    return m


@torch.no_grad()
def _compute_pair_margin_model(
    model: TwoStageFusionModel,
    dataset,
    idx: np.ndarray,
    y_pair: np.ndarray,
    device: torch.device,
    amp_enabled: bool,
    batch_size: int,
) -> Optional[np.ndarray]:
    if idx.size <= 0:
        return np.zeros((0,), dtype=np.float32)
    sub = Subset(dataset, [int(i) for i in idx.tolist()])
    loader = DataLoader(
        sub,
        batch_size=max(16, min(int(batch_size), 256)),
        shuffle=False,
        num_workers=0,
        pin_memory=bool(device.type == "cuda"),
    )
    was_training = bool(model.training)
    model.eval()
    out: List[np.ndarray] = []
    off = 0
    try:
        for x_main, prior_vec, prior_meta, y in loader:
            x_main = x_main.to(device)
            prior_vec = prior_vec.to(device)
            prior_meta = prior_meta.to(device)
            y = y.to(device)
            bsz = int(y.shape[0])
            pair_b = torch.as_tensor(y_pair[off : off + bsz], dtype=torch.long, device=device)
            with autocast(enabled=amp_enabled):
                aux = model(x_main=x_main, prior_vec=prior_vec, prior_meta=prior_meta, return_aux=True)
                logits = aux["logits"].view(-1, NUM_CLASSES)
                probs = torch.softmax(logits, dim=-1)
            p_true = probs.gather(1, y.view(-1, 1)).squeeze(1)
            p_pair = probs.gather(1, pair_b.view(-1, 1)).squeeze(1)
            out.append((p_true - p_pair).detach().cpu().numpy().astype(np.float32, copy=False))
            off += bsz
        margins = np.concatenate(out) if out else np.zeros((0,), dtype=np.float32)
        if margins.shape[0] != idx.shape[0]:
            return None
        if not np.isfinite(margins).all():
            return None
        return margins
    except Exception:
        return None
    finally:
        if was_training:
            model.train()


def _build_pair_sampler_profile(
    model: TwoStageFusionModel,
    train_loader,
    device: torch.device,
    amp_enabled: bool,
    batch_size: int,
    score_mode: str,
    undirected_pairs: List[Tuple[int, int]],
    directed_pairs: List[Tuple[int, int]],
    hard_q: float,
    base_boost: float,
    hard_boost: float,
    weight_cap: float,
) -> Dict[str, object]:
    y, prior_vec = _extract_train_targets_and_priors(train_loader)
    n = int(y.shape[0])
    weights = np.ones((n,), dtype=np.float64)
    hard_global = np.zeros((n,), dtype=bool)
    pair_masks: Dict[str, np.ndarray] = {}
    pair_details: Dict[str, Dict[str, object]] = {}

    hq = float(np.clip(hard_q, 0.01, 0.50))
    b_boost = float(max(1.0, base_boost))
    h_boost = float(max(b_boost, hard_boost))
    w_cap = float(max(h_boost, weight_cap))

    pair_defs: List[Tuple[int, int, bool, str]] = []
    pair_defs += [(a, b, False, f"{a}-{b}") for a, b in undirected_pairs]
    pair_defs += [(a, b, True, f"{a}->{b}") for a, b in directed_pairs]

    for a, b, directed, key in pair_defs:
        idx, y_pair = _pair_candidate_indices(y, a, b, directed=directed)
        mask = np.zeros((n,), dtype=bool)
        if idx.size > 0:
            mask[idx] = True
        pair_masks[key] = mask

        if idx.size <= 0:
            pair_details[key] = {
                "score_source": "none",
                "candidate_count": 0,
                "hard_count": 0,
                "hard_ratio": 0.0,
                "margin_q": None,
                "margin_mean": None,
            }
            continue

        margins: Optional[np.ndarray] = None
        source = "none"
        if score_mode in {"auto", "model"}:
            margins = _compute_pair_margin_model(
                model=model,
                dataset=train_loader.dataset,
                idx=idx,
                y_pair=y_pair,
                device=device,
                amp_enabled=amp_enabled,
                batch_size=batch_size,
            )
            if margins is not None:
                source = "model_output"
        if margins is None:
            if score_mode == "model":
                raise RuntimeError(f"pair_sampler model scoring failed for pair={key}")
            margins = _compute_pair_margin_prior(prior_vec=prior_vec, idx=idx, y_true=y, y_pair=y_pair)
            if margins is None:
                raise RuntimeError(f"pair_sampler fallback prior scoring failed for pair={key}")
            source = "prior_proxy_fallback"

        qv = float(np.quantile(margins, hq))
        hard_local = margins <= qv
        hard_idx = idx[hard_local]

        weights[idx] = np.maximum(weights[idx], b_boost)
        if hard_idx.size > 0:
            weights[hard_idx] = np.maximum(weights[hard_idx], h_boost)
            hard_global[hard_idx] = True

        pair_details[key] = {
            "score_source": source,
            "candidate_count": int(idx.size),
            "hard_count": int(hard_idx.size),
            "hard_ratio": float(hard_idx.size / max(1, idx.size)),
            "margin_q": qv,
            "margin_mean": float(np.mean(margins)),
        }

    weights = np.minimum(weights, w_cap)
    w_mean = float(np.mean(weights)) if weights.size > 0 else 1.0
    if w_mean > 1e-12:
        weights = weights / w_mean
    else:
        weights[:] = 1.0

    return {
        "weights": torch.as_tensor(weights, dtype=torch.double),
        "targets": y,
        "hard_mask": hard_global,
        "pair_masks": pair_masks,
        "pair_details": pair_details,
    }


def _sample_train_indices(profile: Dict[str, object], seed: int) -> Tuple[List[int], Dict[str, object]]:
    weights: torch.Tensor = profile["weights"]
    y: np.ndarray = profile["targets"]
    hard_mask: np.ndarray = profile["hard_mask"]
    pair_masks: Dict[str, np.ndarray] = profile["pair_masks"]

    n = int(len(y))
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    wrs = WeightedRandomSampler(weights=weights, num_samples=n, replacement=True, generator=gen)
    sampled = [int(i) for i in wrs]
    sampled_np = np.asarray(sampled, dtype=np.int64)
    uniq = int(np.unique(sampled_np).size) if sampled_np.size > 0 else 0
    unique_ratio = float(uniq / max(1, n))
    repeat_ratio = float(1.0 - unique_ratio)
    hard_subset_ratio = float(np.mean(hard_mask[sampled_np])) if sampled_np.size > 0 else 0.0
    pair_sampled_counts = {
        k: int(np.sum(v[sampled_np])) if sampled_np.size > 0 else 0 for k, v in pair_masks.items()
    }
    stats = {
        "sampler_unique_ratio": unique_ratio,
        "sampler_repeat_ratio": repeat_ratio,
        "hard_subset_ratio": hard_subset_ratio,
        "pair_sampled_counts": pair_sampled_counts,
    }
    return sampled, stats


def _build_sampled_loader(base_loader, sampled_indices: Sequence[int]):
    return DataLoader(
        base_loader.dataset,
        batch_size=base_loader.batch_size,
        shuffle=False,
        sampler=FixedIndexSampler(sampled_indices),
        num_workers=base_loader.num_workers,
        pin_memory=base_loader.pin_memory,
        drop_last=base_loader.drop_last,
        persistent_workers=bool(getattr(base_loader, "persistent_workers", False)) if base_loader.num_workers > 0 else False,
    )


def _metrics_from_preds(loss: float, preds: np.ndarray, tgts: np.ndarray) -> Dict[str, object]:
    acc = float((preds == tgts).mean()) if preds.size > 0 else 0.0
    return {
        "loss": float(loss),
        "acc": float(acc),
        "preds": preds,
        "tgts": tgts,
    }


@torch.no_grad()
def eval_epoch(
    model: TwoStageFusionModel,
    loader,
    device: torch.device,
    amp_enabled: bool,
) -> Dict[str, Dict[str, object]]:
    model.eval()
    total_loss_fused = 0.0
    total_loss_anchor = 0.0
    total_loss_attn = 0.0
    preds_fused = []
    preds_anchor = []
    preds_attn = []
    tgts = []

    for x_main, prior_vec, prior_meta, y in loader:
        x_main = x_main.to(device)
        prior_vec = prior_vec.to(device)
        prior_meta = prior_meta.to(device)
        y = y.to(device)

        with autocast(enabled=amp_enabled):
            aux = model(
                x_main=x_main,
                prior_vec=prior_vec,
                prior_meta=prior_meta,
                return_aux=True,
            )
            out_fused = aux["logits"]
            out_anchor = aux["logits_anchor"]
            out_attn = aux["logits_main_attn"]
            loss_fused = criterion(out_fused, y)
            loss_anchor = criterion(out_anchor, y)
            loss_attn = criterion(out_attn, y)

        total_loss_fused += float(loss_fused.item())
        total_loss_anchor += float(loss_anchor.item())
        total_loss_attn += float(loss_attn.item())
        preds_fused.append(torch.argmax(out_fused.view(-1, NUM_CLASSES), dim=-1).cpu().numpy())
        preds_anchor.append(torch.argmax(out_anchor.view(-1, NUM_CLASSES), dim=-1).cpu().numpy())
        preds_attn.append(torch.argmax(out_attn.view(-1, NUM_CLASSES), dim=-1).cpu().numpy())
        tgts.append(y.view(-1).cpu().numpy())

    p_fused = np.concatenate(preds_fused) if preds_fused else np.array([], dtype=np.int64)
    p_anchor = np.concatenate(preds_anchor) if preds_anchor else np.array([], dtype=np.int64)
    p_attn = np.concatenate(preds_attn) if preds_attn else np.array([], dtype=np.int64)
    tgts = np.concatenate(tgts) if tgts else np.array([], dtype=np.int64)
    return {
        "fused": _metrics_from_preds(total_loss_fused / max(1, len(loader)), p_fused, tgts),
        "anchor": _metrics_from_preds(total_loss_anchor / max(1, len(loader)), p_anchor, tgts),
        "attn": _metrics_from_preds(total_loss_attn / max(1, len(loader)), p_attn, tgts),
    }


def summarize_prior_health(loader) -> Dict[str, float]:
    ds = getattr(loader, "dataset", None)
    prior_meta = getattr(ds, "prior_meta", None)
    if prior_meta is None:
        return {}
    pm = prior_meta.detach().cpu().numpy()
    if pm.ndim != 2 or pm.shape[0] <= 0 or pm.shape[1] < 4:
        return {}
    finite_ratio = float(np.mean(np.isfinite(pm[:, :4]).all(axis=1)))
    conf = np.nan_to_num(pm[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
    ent = np.nan_to_num(pm[:, 1], nan=1.0, posinf=1.0, neginf=1.0)
    all_noise = np.nan_to_num(pm[:, 2], nan=1.0, posinf=1.0, neginf=1.0)
    fallback = np.nan_to_num(pm[:, 3], nan=1.0, posinf=1.0, neginf=1.0)
    return {
        "n": int(pm.shape[0]),
        "finite_ratio": finite_ratio,
        "conf_mean": float(np.mean(conf)),
        "entropy_mean": float(np.mean(ent)),
        "all_noise_ratio": float(np.mean(all_noise > 0.5)),
        "fallback_ratio": float(np.mean(fallback > 0.5)),
        "uniform_like_ratio": float(np.mean(ent > 0.98)),
    }


def save_checkpoint(
    path: Path,
    epoch: int,
    model,
    optimizer,
    loss_record: Dict[str, list],
    best_infer_mode: str = "fused",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss_record": loss_record,
            "best_infer_mode": str(best_infer_mode),
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="twostage train (baseline-source-aligned protocol)")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=40)
    parser.add_argument(
        "--lr",
        type=float,
        default=-1.0,
        help="learning rate; <=0 means auto scale from base 4e-3 by batch_size/50",
    )
    parser.add_argument(
        "--lr_scheduler_mode",
        type=str,
        default="fixed",
        choices=["fixed", "scaled"],
        help="StepLR step_size mode: fixed uses lr_step_size directly; scaled keeps legacy batch-size scaling",
    )
    parser.add_argument("--lr_step_size", type=int, default=50)
    parser.add_argument(
        "--lr_milestones",
        type=str,
        default="",
        help="optional comma-separated 1-based LR decay epochs; when set, overrides StepLR with MultiStepLR",
    )
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--ratio", type=int, default=2)
    parser.add_argument("--ls", type=int, default=51)
    parser.add_argument("--ss", type=int, default=5)
    parser.add_argument("--dp", type=float, default=0.5)
    parser.add_argument("--hard", type=int, default=80)
    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--train_pool_count", type=int, default=1)
    parser.add_argument("--pool_cycle_epochs", type=int, default=4)
    parser.add_argument("--pool_warmup_epochs", type=int, default=0)
    parser.add_argument("--learnable_emb", action="store_true", default=False)
    parser.add_argument("--fmask", type=str, default="r", choices=["r", "m", "c"])
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--amp", type=str, default="off", choices=["auto", "off"])
    parser.add_argument("--use_attention", type=int, default=USE_ATTENTION_DEFAULT, choices=[0, 1])
    parser.add_argument("--gate_bias_init", type=float, default=-1.2)
    parser.add_argument("--gate_attn_bias_init", type=float, default=-0.2)
    parser.add_argument("--quality_floor", type=float, default=0.15)
    parser.add_argument("--quality_conf_weight", type=float, default=0.6)
    parser.add_argument("--quality_margin_weight", type=float, default=0.4)
    parser.add_argument("--prior_suppress_floor", type=float, default=0.05)
    parser.add_argument("--attn_suppress_floor", type=float, default=0.30)
    parser.add_argument("--g_attn_floor", type=float, default=0.01)
    parser.add_argument("--g_prior_cap", type=float, default=0.22)
    parser.add_argument("--g_attn_cap", type=float, default=0.25)
    parser.add_argument("--enable_rcvg", type=int, default=1, choices=[0, 1])
    parser.add_argument("--rcvg_cutoff", type=float, default=0.70)
    parser.add_argument("--rcvg_temp", type=float, default=0.12)
    parser.add_argument("--rcvg_max_suppress", type=float, default=0.08)
    parser.add_argument("--rcvg_min_keep", type=float, default=0.92)
    parser.add_argument("--anchor_loss_weight", type=float, default=0.7)
    parser.add_argument("--attn_loss_weight", type=float, default=0.25)
    parser.add_argument("--label_smoothing", type=float, default=0.02)
    parser.add_argument("--best_mode_policy", type=str, default="no_harm", choices=["fused", "anchor", "no_harm"])
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--nonfinite_policy", type=str, default="skip", choices=["stop", "skip"])
    parser.add_argument("--early_stop_patience", type=int, default=20)
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--early_stop_min_epoch", type=int, default=25)
    parser.add_argument(
        "--checkpoint_select",
        type=str,
        default="joint",
        choices=["joint", "mini_loss"],
        help="joint: J=wv*valid+wm*mini with optional targetmini soft guard; mini_loss: legacy mini-loss best",
    )
    parser.add_argument("--joint_valid_weight", type=float, default=0.55)
    parser.add_argument("--joint_mini_weight", type=float, default=0.45)
    parser.add_argument("--targetmini_soft_guard", type=int, default=1, choices=[0, 1])
    parser.add_argument("--targetmini_loss_guard", type=float, default=0.02)
    parser.add_argument("--targetmini_acc_guard", type=float, default=0.005)
    parser.add_argument("--fused_prefer_enable", type=int, default=1, choices=[0, 1])
    parser.add_argument("--fused_prefer_loss_tol", type=float, default=0.0015)
    parser.add_argument("--fused_prefer_acc_tol", type=float, default=0.0003)
    parser.add_argument("--pair_sampler_enable", type=int, default=0, choices=[0, 1])
    parser.add_argument("--pair_sampler_pairs", type=str, default="2-9,3-4,7-10")
    parser.add_argument("--pair_sampler_directed_pairs", type=str, default="11-7,11-8")
    parser.add_argument("--pair_sampler_hard_q", type=float, default=0.22)
    parser.add_argument("--pair_sampler_base_boost", type=float, default=1.08)
    parser.add_argument("--pair_sampler_hard_boost", type=float, default=1.40)
    parser.add_argument("--pair_sampler_weight_cap", type=float, default=1.80)
    parser.add_argument("--pair_sampler_score_mode", type=str, default="auto", choices=["auto", "model", "prior"])
    parser.add_argument("--pair_sampler_refresh_epochs", type=int, default=2)
    args = parser.parse_args()

    paths = resolve_paths()
    seed_everything(args.seed)
    log, train_log_path, train_log_fp = _setup_train_logger(paths, args)

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp == "auto" and device.type == "cuda")

    log(f"CUDA Available: {torch.cuda.is_available()} use: {device}")
    log(f"amp: {'on' if amp_enabled else 'off'}")
    log(f"use_attention: {bool(args.use_attention)}")
    log(f"enable_rcvg: {bool(args.enable_rcvg)}")
    log(f"nonfinite_policy: {args.nonfinite_policy}")
    log(
        "train_pool: "
        + str(
            {
                "count": int(args.train_pool_count),
                "cycle_epochs": int(args.pool_cycle_epochs),
                "warmup_epochs": int(args.pool_warmup_epochs),
            }
        )
    )
    log(
        "anchor_loss_weight: "
        + str(float(args.anchor_loss_weight))
        + " attn_loss_weight: "
        + str(float(args.attn_loss_weight))
        + " label_smoothing: "
        + str(float(args.label_smoothing))
        + " best_mode_policy: "
        + str(args.best_mode_policy)
    )
    log(
        "early_stop: "
        + str(
            {
                "patience": int(args.early_stop_patience),
                "min_delta": float(args.early_stop_min_delta),
                "min_epoch": int(args.early_stop_min_epoch),
            }
        )
    )
    log(
        "best_select_cfg: "
        + str(
            {
                "checkpoint_select": str(args.checkpoint_select),
                "joint_valid_weight": float(args.joint_valid_weight),
                "joint_mini_weight": float(args.joint_mini_weight),
                "targetmini_soft_guard": bool(int(args.targetmini_soft_guard)),
                "targetmini_loss_guard": float(args.targetmini_loss_guard),
                "targetmini_acc_guard": float(args.targetmini_acc_guard),
                "fused_prefer_enable": bool(int(args.fused_prefer_enable)),
                "fused_prefer_loss_tol": float(args.fused_prefer_loss_tol),
                "fused_prefer_acc_tol": float(args.fused_prefer_acc_tol),
            }
        )
    )
    log(
        "gate_cfg: "
        + str(
            {
                "gate_bias_init": float(args.gate_bias_init),
                "gate_attn_bias_init": float(args.gate_attn_bias_init),
                "quality_floor": float(args.quality_floor),
                "quality_conf_weight": float(args.quality_conf_weight),
                "quality_margin_weight": float(args.quality_margin_weight),
                "prior_suppress_floor": float(args.prior_suppress_floor),
                "attn_suppress_floor": float(args.attn_suppress_floor),
                "g_attn_floor": float(args.g_attn_floor),
                "g_prior_cap": float(args.g_prior_cap),
                "g_attn_cap": float(args.g_attn_cap),
                "enable_rcvg": bool(args.enable_rcvg),
                "rcvg_cutoff": float(args.rcvg_cutoff),
                "rcvg_temp": float(args.rcvg_temp),
                "rcvg_max_suppress": float(args.rcvg_max_suppress),
                "rcvg_min_keep": float(args.rcvg_min_keep),
            }
        )
    )

    pair_sampler_enabled = bool(int(args.pair_sampler_enable))
    pair_sampler_pairs: List[Tuple[int, int]] = []
    pair_sampler_directed_pairs: List[Tuple[int, int]] = []
    if pair_sampler_enabled:
        pair_sampler_pairs = _parse_pair_list(str(args.pair_sampler_pairs), directed=False)
        pair_sampler_directed_pairs = _parse_pair_list(str(args.pair_sampler_directed_pairs), directed=True)
        log(
            "pair_sampler_cfg: "
            + str(
                {
                    "enabled": True,
                    "pairs": [f"{a}-{b}" for a, b in pair_sampler_pairs],
                    "directed_pairs": [f"{a}->{b}" for a, b in pair_sampler_directed_pairs],
                    "score_mode": str(args.pair_sampler_score_mode),
                    "hard_q": float(args.pair_sampler_hard_q),
                    "base_boost": float(args.pair_sampler_base_boost),
                    "hard_boost": float(args.pair_sampler_hard_boost),
                    "weight_cap": float(args.pair_sampler_weight_cap),
                    "refresh_epochs": int(args.pair_sampler_refresh_epochs),
                }
            )
        )

    base_lr = 4e-3
    learn_rate = float(args.lr) if float(args.lr) > 0 else float(base_lr * (args.batch_size / 50.0))
    log(f"learn_rate: {learn_rate} " + ("(base=0.004, auto_scale=yes)" if float(args.lr) <= 0 else "(manual)"))

    def _make_train_loader(pool_id: int | None):
        try:
            return (
                make_loader(
                    split="train",
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    pin_memory=True,
                    learnable_emb=args.learnable_emb,
                    hard=args.hard * 0.01,
                    fmask=args.fmask,
                    train_pool_id=pool_id,
                ),
                int(pool_id) if pool_id is not None else 0,
            )
        except FileNotFoundError as exc:
            if pool_id in (None, 0):
                raise
            log(f"[TrainPool] {exc}; fallback to pool=0")
            return (
                make_loader(
                    split="train",
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    pin_memory=True,
                    learnable_emb=args.learnable_emb,
                    hard=args.hard * 0.01,
                    fmask=args.fmask,
                    train_pool_id=0,
                ),
                0,
            )

    train_pool_count = int(max(1, args.train_pool_count))
    current_train_pool = 0 if train_pool_count > 1 else None
    train_loader, current_train_pool_int = _make_train_loader(current_train_pool)
    current_train_pool = int(current_train_pool_int)
    valid_loader = make_loader(
        split="valid",
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        learnable_emb=args.learnable_emb,
        hard=None,
        fmask=args.fmask,
    )
    testing_loader_mini = make_loader(
        split="testing_loader_mini",
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        learnable_emb=args.learnable_emb,
        hard=None,
        fmask=args.fmask,
    )
    testing_loader = make_loader(
        split="testing_loader",
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        learnable_emb=args.learnable_emb,
        hard=None,
        fmask=args.fmask,
    )
    targetmini_loader = make_loader(
        split="targetmini",
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        learnable_emb=args.learnable_emb,
        hard=None,
        fmask=args.fmask,
    )

    model = TwoStageFusionModel(
        input_channels=5,
        d_model=128,
        ffn_ratio=args.ratio,
        num_layers=args.num_layers,
        large_sizes=args.ls,
        small_size=args.ss,
        head_dropout=args.dp,
        stem=args.learnable_emb,
        use_attention=bool(args.use_attention),
        gate_bias_init=float(args.gate_bias_init),
        gate_attn_bias_init=float(args.gate_attn_bias_init),
        quality_floor=float(args.quality_floor),
        quality_conf_weight=float(args.quality_conf_weight),
        quality_margin_weight=float(args.quality_margin_weight),
        prior_suppress_floor=float(args.prior_suppress_floor),
        attn_suppress_floor=float(args.attn_suppress_floor),
        g_attn_floor=float(args.g_attn_floor),
        g_prior_cap=float(args.g_prior_cap),
        g_attn_cap=float(args.g_attn_cap),
        enable_rcvg=bool(args.enable_rcvg),
        rcvg_cutoff=float(args.rcvg_cutoff),
        rcvg_temp=float(args.rcvg_temp),
        rcvg_max_suppress=float(args.rcvg_max_suppress),
        rcvg_min_keep=float(args.rcvg_min_keep),
    ).to(device)

    for split_name, loader in [
        ("train", train_loader),
        ("testing_loader_mini", testing_loader_mini),
        ("targetmini", targetmini_loader),
    ]:
        health = summarize_prior_health(loader)
        if health:
            log(
                f"[prior_health:{split_name}] n={health['n']} finite={health['finite_ratio']:.3f} "
                f"conf={health['conf_mean']:.3f} ent={health['entropy_mean']:.3f} "
                f"noise={health['all_noise_ratio']:.3f} fallback={health['fallback_ratio']:.3f} "
                f"uniform={health['uniform_like_ratio']:.3f}"
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learn_rate)
    lr_gamma = float(args.lr_gamma)
    step_size: Optional[int] = None
    lr_milestones = parse_lr_milestones(args.lr_milestones)
    if lr_milestones:
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=lr_milestones,
            gamma=lr_gamma,
        )
        decay_epochs = [int(e) for e in lr_milestones if int(e) <= int(args.max_epoch)]
        scheduler_meta = {
            "type": "MultiStepLR",
            "mode": str(args.lr_scheduler_mode),
            "milestones": [int(e) for e in lr_milestones],
            "gamma": float(lr_gamma),
            "decay_epochs_1based": decay_epochs,
        }
    else:
        if str(args.lr_scheduler_mode) == "scaled":
            step_size = scaled_lr_step(base_step=int(args.lr_step_size), batch_size=args.batch_size)
        else:
            step_size = max(1, int(args.lr_step_size))
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=lr_gamma)
        decay_epochs = planned_step_decay_epochs(max_epoch=int(args.max_epoch), step_size=step_size)
        scheduler_meta = {
            "type": "StepLR",
            "mode": str(args.lr_scheduler_mode),
            "step_size": int(step_size),
            "gamma": float(lr_gamma),
            "decay_epochs_1based": decay_epochs,
        }
    log(
        "lr_scheduler: "
        + str(scheduler_meta)
    )
    scaler = GradScaler(enabled=amp_enabled)

    now = datetime.datetime.now().strftime("%m%d_%H-%M")
    name = f"TSF_{args.ls}KS{args.ss}_128D{args.num_layers}L{args.ratio}R{args.dp*10:.0f}dp_PosAll{args.hard}Hr"

    log(
        f"trainable_params={sum(p.numel() for p in model.parameters() if p.requires_grad)} "
        f"run_name={name} start_epoch_display=1"
    )

    loss_record = {
        "train": [],
        "train_anchor": [],
        "train_attn": [],
        "pool_id": [],
        "vaild": [],
        "vaild_anchor": [],
        "vaild_attn": [],
        "test": [],
        "test_anchor": [],
        "test_attn": [],
        "acc": [],
        "acc_anchor": [],
        "acc_attn": [],
        "targetmini": [],
        "targetmini_anchor": [],
        "targetmini_attn": [],
        "targetmini_acc": [],
        "targetmini_acc_anchor": [],
        "targetmini_acc_attn": [],
        "joint_score": [],
        "best_mode": [],
        "sampler_unique_ratio": [],
        "sampler_repeat_ratio": [],
        "sampler_hard_subset_ratio": [],
        "sampler_score_source_model_ratio": [],
    }
    pair_sampler_epoch_stats: List[Dict[str, object]] = []
    pair_sampler_cache: Optional[Dict[str, object]] = None
    pair_sampler_last_refresh_epoch = -10**9
    pair_sampler_last_pool = -1
    joint_valid_weight = float(args.joint_valid_weight)
    joint_mini_weight = float(args.joint_mini_weight)
    weight_sum = joint_valid_weight + joint_mini_weight
    if weight_sum <= 1e-8:
        joint_valid_weight, joint_mini_weight = 0.55, 0.45
        weight_sum = 1.0
    joint_valid_weight /= weight_sum
    joint_mini_weight /= weight_sum
    targetmini_loss_guard = float(args.targetmini_loss_guard)
    targetmini_acc_guard = float(args.targetmini_acc_guard)
    use_targetmini_soft_guard = bool(int(args.targetmini_soft_guard)) and str(args.checkpoint_select) == "joint"
    fused_prefer_enable = bool(int(args.fused_prefer_enable))
    fused_prefer_loss_tol = float(max(0.0, args.fused_prefer_loss_tol))
    fused_prefer_acc_tol = float(max(0.0, args.fused_prefer_acc_tol))
    test_loss_min = float("inf")
    best_select_score = float("inf")
    best_valid_loss = float("inf")
    best_targetmini_loss = float("inf")
    best_targetmini_acc = float("-inf")
    best_ckpt = paths.saved_models_dir / f"{name}_{now}_mloss.pth"
    loss_fig_path = paths.saved_figs_dir / f"{name}_{now}_loss.png"
    best_infer_mode = "fused"
    best_epoch = -1
    best_selected_with_fused_prefer = False
    best_fused_prefer_detail: Dict[str, object] = {}
    no_improve_epochs = 0
    last_epoch = -1

    loop = tqdm(
        range(args.max_epoch),
        desc="Epoch",
        dynamic_ncols=True,
        mininterval=0.5,
    )
    for epoch in loop:
        epoch_disp = display_epoch(epoch)
        pool_switched = False
        if train_pool_count > 1 and int(args.pool_cycle_epochs) > 0 and epoch >= int(args.pool_warmup_epochs):
            next_pool = int(((epoch - int(args.pool_warmup_epochs)) // int(args.pool_cycle_epochs)) % train_pool_count)
            if next_pool != current_train_pool:
                train_loader, actual_pool = _make_train_loader(next_pool)
                current_train_pool = int(actual_pool)
                pool_switched = True
                health = summarize_prior_health(train_loader)
                log(f"[TrainPool] switch epoch={epoch_disp} -> pool={current_train_pool} health={health}")

        eval_valid = eval_epoch(model, valid_loader, device, amp_enabled)
        eval_mini = eval_epoch(model, testing_loader_mini, device, amp_enabled)
        eval_targetmini = eval_epoch(model, targetmini_loader, device, amp_enabled)

        v_loss_fused = float(eval_valid["fused"]["loss"])
        v_acc_fused = float(eval_valid["fused"]["acc"])
        v_loss_anchor = float(eval_valid["anchor"]["loss"])
        v_acc_anchor = float(eval_valid["anchor"]["acc"])
        v_loss_attn = float(eval_valid["attn"]["loss"])
        v_acc_attn = float(eval_valid["attn"]["acc"])
        mini_loss_fused = float(eval_mini["fused"]["loss"])
        mini_acc_fused = float(eval_mini["fused"]["acc"])
        mini_loss_anchor = float(eval_mini["anchor"]["loss"])
        mini_acc_anchor = float(eval_mini["anchor"]["acc"])
        mini_loss_attn = float(eval_mini["attn"]["loss"])
        mini_acc_attn = float(eval_mini["attn"]["acc"])
        targetmini_loss_fused = float(eval_targetmini["fused"]["loss"])
        targetmini_acc_fused = float(eval_targetmini["fused"]["acc"])
        targetmini_loss_anchor = float(eval_targetmini["anchor"]["loss"])
        targetmini_acc_anchor = float(eval_targetmini["anchor"]["acc"])
        targetmini_loss_attn = float(eval_targetmini["attn"]["loss"])
        targetmini_acc_attn = float(eval_targetmini["attn"]["acc"])
        v_loss_attn_ok = bool(np.isfinite(v_loss_attn))
        mini_loss_attn_ok = bool(np.isfinite(mini_loss_attn))
        targetmini_loss_attn_ok = bool(np.isfinite(targetmini_loss_attn))

        fused_ok = bool(
            np.isfinite(v_loss_fused) and np.isfinite(mini_loss_fused) and np.isfinite(targetmini_loss_fused)
        )
        anchor_ok = bool(
            np.isfinite(v_loss_anchor) and np.isfinite(mini_loss_anchor) and np.isfinite(targetmini_loss_anchor)
        )

        if (not fused_ok) and anchor_ok:
            eval_mode = "anchor"
        elif fused_ok and (not anchor_ok):
            eval_mode = "fused"
        elif args.best_mode_policy == "fused":
            eval_mode = "fused"
        elif args.best_mode_policy == "anchor":
            eval_mode = "anchor"
        else:
            eval_mode = "fused" if mini_loss_fused <= mini_loss_anchor else "anchor"

        mini_loss_gap = float(abs(mini_loss_fused - mini_loss_anchor))
        mini_acc_gap = float(abs(mini_acc_fused - mini_acc_anchor))
        near_tie = bool(
            fused_ok
            and anchor_ok
            and (mini_loss_gap <= fused_prefer_loss_tol)
            and (mini_acc_gap <= fused_prefer_acc_tol)
        )
        fused_prefer_applied_now = False
        if fused_prefer_enable and near_tie and eval_mode == "anchor":
            eval_mode = "fused"
            fused_prefer_applied_now = True
            log(
                f"[fused_prefer] epoch={epoch_disp} near-tie => force fused "
                f"(mini_loss_gap={mini_loss_gap:.6f} <= {fused_prefer_loss_tol:.6f}, "
                f"mini_acc_gap={mini_acc_gap:.6f} <= {fused_prefer_acc_tol:.6f})"
            )

        if eval_mode == "fused":
            v_loss = v_loss_fused
            mini_loss = mini_loss_fused
            mini_acc = mini_acc_fused
            targetmini_loss = targetmini_loss_fused
            targetmini_acc = targetmini_acc_fused
        else:
            v_loss = v_loss_anchor
            mini_loss = mini_loss_anchor
            mini_acc = mini_acc_anchor
            targetmini_loss = targetmini_loss_anchor
            targetmini_acc = targetmini_acc_anchor

        joint_score = float(joint_valid_weight * v_loss + joint_mini_weight * mini_loss)
        if str(args.checkpoint_select) == "joint":
            checkpoint_score = float(joint_score)
            checkpoint_score_name = "joint_score"
        else:
            checkpoint_score = float(mini_loss)
            checkpoint_score_name = "mini_loss"

        if (not anchor_ok) and (not fused_ok):
            msg = (
                f"Non-finite eval loss at epoch={epoch_disp}: "
                f"vaild_fused={v_loss_fused}, vaild_anchor={v_loss_anchor}, "
                f"mini_fused={mini_loss_fused}, mini_anchor={mini_loss_anchor}, "
                f"targetmini_fused={targetmini_loss_fused}, targetmini_anchor={targetmini_loss_anchor}, "
                f"vaild_attn={v_loss_attn}, mini_attn={mini_loss_attn}, targetmini_attn={targetmini_loss_attn}"
            )
            if args.nonfinite_policy == "stop":
                raise FloatingPointError(msg)
            log(f"[Warning] {msg}")
        elif (not fused_ok) and anchor_ok:
            log(
                f"[Info] epoch={epoch_disp} fused eval non-finite; fallback to anchor mode. "
                f"vaild_anchor={v_loss_anchor:.6f}, mini_anchor={mini_loss_anchor:.6f}, "
                f"targetmini_anchor={targetmini_loss_anchor:.6f}"
            )
        if (not v_loss_attn_ok) or (not mini_loss_attn_ok) or (not targetmini_loss_attn_ok):
            log(
                f"[Info] epoch={epoch_disp} attention eval non-finite detected. "
                f"vaild_attn={v_loss_attn}, mini_attn={mini_loss_attn}, targetmini_attn={targetmini_loss_attn}"
            )

        loss_record["vaild"].append(v_loss)
        loss_record["vaild_anchor"].append(v_loss_anchor)
        loss_record["vaild_attn"].append(v_loss_attn)
        loss_record["test"].append(mini_loss)
        loss_record["test_anchor"].append(mini_loss_anchor)
        loss_record["test_attn"].append(mini_loss_attn)
        loss_record["acc"].append(mini_acc)
        loss_record["acc_anchor"].append(mini_acc_anchor)
        loss_record["acc_attn"].append(mini_acc_attn)
        loss_record["targetmini"].append(targetmini_loss)
        loss_record["targetmini_anchor"].append(targetmini_loss_anchor)
        loss_record["targetmini_attn"].append(targetmini_loss_attn)
        loss_record["targetmini_acc"].append(targetmini_acc)
        loss_record["targetmini_acc_anchor"].append(targetmini_acc_anchor)
        loss_record["targetmini_acc_attn"].append(targetmini_acc_attn)
        loss_record["joint_score"].append(joint_score)
        loss_record["best_mode"].append(eval_mode)

        best_updated = False
        if np.isfinite(checkpoint_score) and checkpoint_score < (best_select_score - float(args.early_stop_min_delta)):
            soft_ok = True
            soft_reasons = []
            if use_targetmini_soft_guard and best_epoch >= 0:
                loss_degrade = float(targetmini_loss - best_targetmini_loss)
                acc_drop = float(best_targetmini_acc - targetmini_acc)
                if loss_degrade > float(targetmini_loss_guard):
                    soft_ok = False
                    soft_reasons.append(
                        f"targetmini_loss degrade={loss_degrade:.6f} > +{float(targetmini_loss_guard):.6f}"
                    )
                if acc_drop > float(targetmini_acc_guard):
                    soft_ok = False
                    soft_reasons.append(
                        f"targetmini_acc drop={acc_drop:.6f} > {float(targetmini_acc_guard):.6f}"
                    )
            if soft_ok:
                best_select_score = checkpoint_score
                best_valid_loss = v_loss
                test_loss_min = mini_loss
                best_targetmini_loss = targetmini_loss
                best_targetmini_acc = targetmini_acc
                best_infer_mode = str(eval_mode)
                best_epoch = int(epoch)
                best_selected_with_fused_prefer = bool(fused_prefer_applied_now)
                best_fused_prefer_detail = {
                    "applied": bool(fused_prefer_applied_now),
                    "epoch": int(epoch),
                    "epoch_display": int(epoch_disp),
                    "mini_loss_gap": float(mini_loss_gap),
                    "mini_acc_gap": float(mini_acc_gap),
                }
                no_improve_epochs = 0
                best_updated = True
                log(
                    f"Epoch {epoch_disp} best {checkpoint_score_name} {best_select_score:.6f} "
                    f"(valid={best_valid_loss:.6f}, mini={test_loss_min:.6f}, targetmini_loss={best_targetmini_loss:.6f}, "
                    f"targetmini_acc={best_targetmini_acc:.4f}, mode={best_infer_mode})"
                )
                save_checkpoint(best_ckpt, epoch, model, optimizer, loss_record, best_infer_mode=best_infer_mode)
            else:
                log(
                    f"[BestBlock] epoch={epoch_disp} {checkpoint_score_name} improved to {checkpoint_score:.6f} but blocked by targetmini soft guard: "
                    + "; ".join(soft_reasons)
                )
        if not best_updated:
            no_improve_epochs += 1

        sampler_epoch_stat: Dict[str, object] = {
            "enabled": bool(pair_sampler_enabled),
            "epoch": int(epoch),
            "epoch_display": int(epoch_disp),
            "pool_id": int(current_train_pool) if current_train_pool is not None else 0,
            "sampler_unique_ratio": 1.0,
            "sampler_repeat_ratio": 0.0,
            "hard_subset_ratio": 0.0,
            "pair_sampled_counts": {},
            "score_source_model_ratio": 0.0,
            "refreshed": False,
        }
        if pair_sampler_enabled:
            refresh_every = int(max(1, args.pair_sampler_refresh_epochs))
            need_refresh = bool(pair_sampler_cache is None)
            if pool_switched:
                need_refresh = True
            if (not need_refresh) and (int(epoch) - int(pair_sampler_last_refresh_epoch) >= refresh_every):
                need_refresh = True

            if need_refresh:
                pair_sampler_cache = _build_pair_sampler_profile(
                    model=model,
                    train_loader=train_loader,
                    device=device,
                    amp_enabled=amp_enabled,
                    batch_size=int(args.batch_size),
                    score_mode=str(args.pair_sampler_score_mode),
                    undirected_pairs=pair_sampler_pairs,
                    directed_pairs=pair_sampler_directed_pairs,
                    hard_q=float(args.pair_sampler_hard_q),
                    base_boost=float(args.pair_sampler_base_boost),
                    hard_boost=float(args.pair_sampler_hard_boost),
                    weight_cap=float(args.pair_sampler_weight_cap),
                )
                pair_sampler_last_refresh_epoch = int(epoch)
                pair_sampler_last_pool = int(current_train_pool) if current_train_pool is not None else 0
                sampler_epoch_stat["refreshed"] = True
                log(
                    f"[PairSampler] refreshed epoch={epoch_disp} pool={pair_sampler_last_pool} "
                    f"pair_details={pair_sampler_cache.get('pair_details', {})}"
                )

            sampled_indices, sampled_stats = _sample_train_indices(
                profile=pair_sampler_cache,
                seed=int(args.seed) * 1000003 + int(epoch) * 97 + int(pair_sampler_last_pool),
            )
            train_loader = _build_sampled_loader(train_loader, sampled_indices)
            pair_details = pair_sampler_cache.get("pair_details", {})
            src_vals = [
                1.0 if str(v.get("score_source", "")) == "model_output" else 0.0
                for v in pair_details.values()
                if int(v.get("candidate_count", 0)) > 0
            ]
            src_model_ratio = float(np.mean(src_vals)) if len(src_vals) > 0 else 0.0
            sampler_epoch_stat.update(
                {
                    "sampler_unique_ratio": float(sampled_stats["sampler_unique_ratio"]),
                    "sampler_repeat_ratio": float(sampled_stats["sampler_repeat_ratio"]),
                    "hard_subset_ratio": float(sampled_stats["hard_subset_ratio"]),
                    "pair_sampled_counts": dict(sampled_stats["pair_sampled_counts"]),
                    "score_source_model_ratio": src_model_ratio,
                    "pair_details": pair_details,
                }
            )
            log(
                f"[PairSampler] epoch={epoch_disp} unique={sampler_epoch_stat['sampler_unique_ratio']:.4f} "
                f"repeat={sampler_epoch_stat['sampler_repeat_ratio']:.4f} "
                f"hard={sampler_epoch_stat['hard_subset_ratio']:.4f} "
                f"score_model_ratio={sampler_epoch_stat['score_source_model_ratio']:.4f} "
                f"pair_sampled_counts={sampler_epoch_stat['pair_sampled_counts']}"
            )

        pair_sampler_epoch_stats.append(sampler_epoch_stat)

        model.train()
        running_loss = 0.0
        running_loss_anchor = 0.0
        running_loss_attn = 0.0
        skipped_nonfinite = 0
        anchor_only_steps = 0
        updated_steps = 0
        batch_loop = tqdm(
            train_loader,
            desc=f"B{epoch + 1}/{args.max_epoch}",
            leave=False,
            dynamic_ncols=True,
            mininterval=0.3,
        )
        for x_main, prior_vec, prior_meta, y in batch_loop:
            x_main = x_main.to(device)
            prior_vec = prior_vec.to(device)
            prior_meta = prior_meta.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=amp_enabled):
                aux = model(
                    x_main=x_main,
                    prior_vec=prior_vec,
                    prior_meta=prior_meta,
                    return_aux=True,
                )
                out = aux["logits"]
                out_anchor = aux["logits_anchor"]
                out_attn = aux["logits_main_attn"]
                loss_fused = criterion(out, y)
                loss_anchor = criterion(out_anchor, y)
                loss_attn = criterion(out_attn, y, label_smoothing=float(args.label_smoothing))
                fused_loss_finite = bool(torch.isfinite(loss_fused).item())
                anchor_loss_finite = bool(torch.isfinite(loss_anchor).item())
                attn_loss_finite = bool(torch.isfinite(loss_attn).item())

                loss_terms = []
                if fused_loss_finite:
                    loss_terms.append(loss_fused)
                if anchor_loss_finite and float(args.anchor_loss_weight) > 0:
                    loss_terms.append(float(args.anchor_loss_weight) * loss_anchor)
                if attn_loss_finite and float(args.attn_loss_weight) > 0:
                    loss_terms.append(float(args.attn_loss_weight) * loss_attn)

                if len(loss_terms) <= 0:
                    loss = loss_fused
                else:
                    loss = sum(loss_terms)

            fused_loss_finite = bool(torch.isfinite(loss_fused).item())
            anchor_loss_finite = bool(torch.isfinite(loss_anchor).item())
            attn_loss_finite = bool(torch.isfinite(loss_attn).item())
            total_loss_finite = bool(torch.isfinite(loss).item())
            if (not total_loss_finite) or ((not fused_loss_finite) and (not anchor_loss_finite) and (not attn_loss_finite)):
                msg = (
                    f"Non-finite train loss at epoch={epoch_disp} "
                    f"(fused={float(loss_fused.detach().item())}, anchor={float(loss_anchor.detach().item())}, attn={float(loss_attn.detach().item())})"
                )
                if args.nonfinite_policy == "stop":
                    raise FloatingPointError(msg)
                skipped_nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip))
            bad_grad = False
            for p in model.parameters():
                if p.grad is not None and (not torch.isfinite(p.grad).all()):
                    bad_grad = True
                    break
            if bad_grad:
                msg = f"Non-finite gradients at epoch={epoch_disp}"
                if args.nonfinite_policy == "stop":
                    raise FloatingPointError(msg)
                skipped_nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue
            scaler.step(optimizer)
            scaler.update()
            updated_steps += 1

            if fused_loss_finite:
                running_loss += float(loss_fused.item())
            elif anchor_loss_finite:
                running_loss += float(loss_anchor.item())
            elif attn_loss_finite:
                running_loss += float(loss_attn.item())
            if anchor_loss_finite:
                running_loss_anchor += float(loss_anchor.item())
            elif fused_loss_finite:
                running_loss_anchor += float(loss_fused.item())
            elif attn_loss_finite:
                running_loss_anchor += float(loss_attn.item())
            if attn_loss_finite:
                running_loss_attn += float(loss_attn.item())
            elif fused_loss_finite:
                running_loss_attn += float(loss_fused.item())
            elif anchor_loss_finite:
                running_loss_attn += float(loss_anchor.item())
            if (not fused_loss_finite) and anchor_loss_finite:
                anchor_only_steps += 1
            gate_stats = model.debug_gate_stats()
            if fused_loss_finite:
                disp_fused = float(loss_fused.detach().item())
            elif anchor_loss_finite:
                disp_fused = float(loss_anchor.detach().item())
            else:
                disp_fused = float(loss_attn.detach().item())
            if anchor_loss_finite:
                disp_anchor = float(loss_anchor.detach().item())
            elif fused_loss_finite:
                disp_anchor = float(loss_fused.detach().item())
            else:
                disp_anchor = float(loss_attn.detach().item())
            if attn_loss_finite:
                disp_attn = float(loss_attn.detach().item())
            elif fused_loss_finite:
                disp_attn = float(loss_fused.detach().item())
            else:
                disp_attn = float(loss_anchor.detach().item())
            loop.set_description(
                f"E{epoch + 1}/{args.max_epoch} p={int(current_train_pool) if current_train_pool is not None else 0} "
                f"loss={disp_fused:.3f} v={v_loss:.3f} m={mini_loss:.3f} mode={eval_mode}"
            )
            loop.set_postfix_str(
                f"acc={mini_acc:.3f} sk={skipped_nonfinite}",
                refresh=False,
            )
            batch_loop.set_postfix_str(
                f"loss={disp_fused:.3f} la={disp_anchor:.3f} lat={disp_attn:.3f}",
                refresh=False,
            )
        batch_loop.close()

        lr_scheduler.step()
        loss_record["train"].append(running_loss / max(1, updated_steps))
        loss_record["train_anchor"].append(running_loss_anchor / max(1, updated_steps))
        loss_record["train_attn"].append(running_loss_attn / max(1, updated_steps))
        loss_record["pool_id"].append(int(current_train_pool) if current_train_pool is not None else 0)
        loss_record["sampler_unique_ratio"].append(float(sampler_epoch_stat.get("sampler_unique_ratio", 1.0)))
        loss_record["sampler_repeat_ratio"].append(float(sampler_epoch_stat.get("sampler_repeat_ratio", 0.0)))
        loss_record["sampler_hard_subset_ratio"].append(float(sampler_epoch_stat.get("hard_subset_ratio", 0.0)))
        loss_record["sampler_score_source_model_ratio"].append(
            float(sampler_epoch_stat.get("score_source_model_ratio", 0.0))
        )

        if skipped_nonfinite > 0:
            log(f"[Warning] epoch={epoch_disp} skipped non-finite batches: {skipped_nonfinite}")
        if anchor_only_steps > 0:
            log(f"[Info] epoch={epoch_disp} anchor-only recovery steps: {anchor_only_steps}")

        log(
            f"[EpochSummary] epoch={epoch_disp} pool={int(current_train_pool) if current_train_pool is not None else 0} "
            f"mode={eval_mode} train={loss_record['train'][-1]:.6f} valid={v_loss:.6f} mini={mini_loss:.6f} "
            f"targetmini={targetmini_loss:.6f} acc={mini_acc:.4f} best_score={best_select_score:.6f}"
        )

        # Refresh loss figure periodically (every 5 epochs) for runtime monitoring.
        if (epoch + 1) % 5 == 0:
            plot_loss_curves(loss_record, loss_fig_path, title=f"{name}_{now}")

        if epoch % 50 == 49:
            save_checkpoint(
                paths.saved_models_dir / f"{name}_{now}_cp-{epoch}.pth",
                epoch,
                model,
                optimizer,
                loss_record,
                best_infer_mode=best_infer_mode,
            )

        last_epoch = int(epoch)
        if (
            int(args.early_stop_patience) > 0
            and (epoch + 1) >= int(args.early_stop_min_epoch)
            and no_improve_epochs >= int(args.early_stop_patience)
        ):
            best_epoch_disp = display_epoch(best_epoch) if best_epoch >= 0 else None
            log(
                f"[EarlyStop] stop at epoch={epoch_disp}, best_epoch={best_epoch_disp}, "
                f"no_improve_epochs={no_improve_epochs}, best_select_score={best_select_score:.6f}, "
                f"checkpoint_select={args.checkpoint_select}, "
                f"best_valid_loss={best_valid_loss:.6f}, best_mini_loss={test_loss_min:.6f}, "
                f"best_targetmini_loss={best_targetmini_loss:.6f}, best_targetmini_acc={best_targetmini_acc:.4f}"
            )
            break

    log("Finished Training")
    final_epoch = int(last_epoch if last_epoch >= 0 else args.max_epoch - 1)
    final_ckpt = paths.saved_models_dir / f"{name}_{now}_cp-{final_epoch}.pth"
    save_checkpoint(final_ckpt, final_epoch, model, optimizer, loss_record, best_infer_mode=best_infer_mode)

    # Final refresh to ensure the latest epoch is reflected in the figure.
    plot_loss_curves(loss_record, loss_fig_path, title=f"{name}_{now}")

    if not best_ckpt.exists():
        raise RuntimeError(
            "No valid best checkpoint (*_mloss.pth) was saved. "
            "Training likely produced non-finite joint selection metrics."
        )
    ckpt_path = best_ckpt
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    best_infer_mode = str(ckpt.get("best_infer_mode", best_infer_mode))
    if best_infer_mode not in {"fused", "anchor"}:
        best_infer_mode = "fused"
    log(f"[best_infer_mode] {best_infer_mode}")
    model.eval()

    eval_outputs = {}
    for split_name, loader in [
        ("valid", valid_loader),
        ("testing_loader", testing_loader),
        ("targetmini", targetmini_loader),
    ]:
        eval_pack = eval_epoch(model, loader, device, amp_enabled)
        fused_pack = eval_pack["fused"]
        anchor_pack = eval_pack["anchor"]
        attn_pack = eval_pack["attn"]
        active_pack = eval_pack[best_infer_mode]
        loss = float(active_pack["loss"])
        if not np.isfinite(loss):
            raise FloatingPointError(f"Non-finite eval loss on split={split_name}: {loss}")
        fig_name = f"{name}_{now}_mloss{loss:.3f}_{split_name}_{best_infer_mode}.png"
        metrics = save_confusion_figure(
            active_pack["preds"],
            active_pack["tgts"],
            paths.saved_figs_dir / fig_name,
            f"{name}_{now}_{split_name}_{best_infer_mode}",
        )
        log(
            f"Average loss({best_infer_mode}): {loss} | "
            f"fused={float(fused_pack['loss']):.6f}, anchor={float(anchor_pack['loss']):.6f}, "
            f"attn={float(attn_pack['loss']):.6f}"
        )
        eval_outputs[split_name] = {
            "active_mode": best_infer_mode,
            "loss": float(loss),
            "loss_fused": float(fused_pack["loss"]),
            "loss_anchor": float(anchor_pack["loss"]),
            "loss_attn": float(attn_pack["loss"]),
            "acc_fused": float(fused_pack["acc"]),
            "acc_anchor": float(anchor_pack["acc"]),
            "acc_attn": float(attn_pack["acc"]),
            **metrics,
        }

    report = {
        "name": name,
        "protocol": "baseline-source-aligned",
        "use_attention": bool(args.use_attention),
        "learn_rate": float(learn_rate),
        "scheduler": {
            **scheduler_meta,
        },
        "label_smoothing": float(args.label_smoothing),
        "anchor_loss_weight": float(args.anchor_loss_weight),
        "attn_loss_weight": float(args.attn_loss_weight),
        "best_mode_policy": str(args.best_mode_policy),
        "train_pool": {
            "count": int(train_pool_count),
            "cycle_epochs": int(args.pool_cycle_epochs),
            "warmup_epochs": int(args.pool_warmup_epochs),
            "pool_last": int(current_train_pool) if current_train_pool is not None else 0,
        },
        "pair_sampler": {
            "enabled": bool(pair_sampler_enabled),
            "score_mode": str(args.pair_sampler_score_mode),
            "pairs": [f"{a}-{b}" for a, b in pair_sampler_pairs],
            "directed_pairs": [f"{a}->{b}" for a, b in pair_sampler_directed_pairs],
            "hard_q": float(args.pair_sampler_hard_q),
            "base_boost": float(args.pair_sampler_base_boost),
            "hard_boost": float(args.pair_sampler_hard_boost),
            "weight_cap": float(args.pair_sampler_weight_cap),
            "refresh_epochs": int(args.pair_sampler_refresh_epochs),
            "epoch_stats": pair_sampler_epoch_stats,
        },
        "best_infer_mode": str(best_infer_mode),
        "best_epoch": int(best_epoch),
        "best_epoch_display": int(display_epoch(best_epoch)) if best_epoch >= 0 else None,
        "final_epoch": int(final_epoch),
        "final_epoch_display": int(display_epoch(final_epoch)) if final_epoch >= 0 else None,
        "early_stop": {
            "patience": int(args.early_stop_patience),
            "min_delta": float(args.early_stop_min_delta),
            "min_epoch": int(args.early_stop_min_epoch),
            "triggered": bool(int(last_epoch) < int(args.max_epoch - 1)),
            "no_improve_epochs_last": int(no_improve_epochs),
        },
        "gate_config": {
            "gate_bias_init": float(args.gate_bias_init),
            "gate_attn_bias_init": float(args.gate_attn_bias_init),
            "quality_floor": float(args.quality_floor),
            "quality_conf_weight": float(args.quality_conf_weight),
            "quality_margin_weight": float(args.quality_margin_weight),
            "prior_suppress_floor": float(args.prior_suppress_floor),
            "attn_suppress_floor": float(args.attn_suppress_floor),
            "g_attn_floor": float(args.g_attn_floor),
            "g_prior_cap": float(args.g_prior_cap),
            "g_attn_cap": float(args.g_attn_cap),
            "enable_rcvg": bool(args.enable_rcvg),
            "rcvg_cutoff": float(args.rcvg_cutoff),
            "rcvg_temp": float(args.rcvg_temp),
            "rcvg_max_suppress": float(args.rcvg_max_suppress),
            "rcvg_min_keep": float(args.rcvg_min_keep),
        },
        "stage2_attention": "prior-guided cross-attention on main token features"
        if bool(args.use_attention)
        else "off",
        "selected_by": (
            "joint_score(valid_loss+testing_loader_mini_loss)+targetmini_soft_guard"
            if str(args.checkpoint_select) == "joint" and use_targetmini_soft_guard
            else (
                "joint_score(valid_loss+testing_loader_mini_loss)"
                if str(args.checkpoint_select) == "joint"
                else "testing_loader_mini_loss(legacy)"
            )
        )
        + (
            "+fused_prefer_near_tie"
            if bool(best_selected_with_fused_prefer)
            else ""
        ),
        "selection_rule": {
            "checkpoint_select": str(args.checkpoint_select),
            "joint_valid_weight": float(joint_valid_weight),
            "joint_mini_weight": float(joint_mini_weight),
            "targetmini_soft_guard": bool(use_targetmini_soft_guard),
            "targetmini_loss_max_degrade": float(targetmini_loss_guard),
            "targetmini_acc_max_drop": float(targetmini_acc_guard),
            "fused_prefer_enable": bool(fused_prefer_enable),
            "fused_prefer_loss_tol": float(fused_prefer_loss_tol),
            "fused_prefer_acc_tol": float(fused_prefer_acc_tol),
            "fused_prefer_applied_on_best": bool(best_selected_with_fused_prefer),
            "fused_prefer_best_detail": best_fused_prefer_detail,
        },
        "best_checkpoint": str(ckpt_path),
        "best_select_score": float(best_select_score),
        "best_joint_score": float(best_select_score) if str(args.checkpoint_select) == "joint" else None,
        "best_valid_loss": float(best_valid_loss),
        "best_test_loss": float(test_loss_min),
        "best_targetmini_loss": float(best_targetmini_loss),
        "best_targetmini_acc": float(best_targetmini_acc),
        "train_loss_last": float(loss_record["train"][-1]) if loss_record["train"] else None,
        "train_anchor_loss_last": float(loss_record["train_anchor"][-1]) if loss_record["train_anchor"] else None,
        "train_attn_loss_last": float(loss_record["train_attn"][-1]) if loss_record["train_attn"] else None,
        "vaild_loss_last": float(loss_record["vaild"][-1]) if loss_record["vaild"] else None,
        "vaild_anchor_loss_last": float(loss_record["vaild_anchor"][-1]) if loss_record["vaild_anchor"] else None,
        "vaild_attn_loss_last": float(loss_record["vaild_attn"][-1]) if loss_record["vaild_attn"] else None,
        "test_loss_last": float(loss_record["test"][-1]) if loss_record["test"] else None,
        "test_anchor_loss_last": float(loss_record["test_anchor"][-1]) if loss_record["test_anchor"] else None,
        "test_attn_loss_last": float(loss_record["test_attn"][-1]) if loss_record["test_attn"] else None,
        "targetmini_loss_last": float(loss_record["targetmini"][-1]) if loss_record["targetmini"] else None,
        "targetmini_anchor_loss_last": float(loss_record["targetmini_anchor"][-1])
        if loss_record["targetmini_anchor"]
        else None,
        "targetmini_attn_loss_last": float(loss_record["targetmini_attn"][-1]) if loss_record["targetmini_attn"] else None,
        "joint_score_last": float(loss_record["joint_score"][-1]) if loss_record["joint_score"] else None,
        "acc_last": float(loss_record["acc"][-1]) if loss_record["acc"] else None,
        "acc_anchor_last": float(loss_record["acc_anchor"][-1]) if loss_record["acc_anchor"] else None,
        "acc_attn_last": float(loss_record["acc_attn"][-1]) if loss_record["acc_attn"] else None,
        "targetmini_acc_last": float(loss_record["targetmini_acc"][-1]) if loss_record["targetmini_acc"] else None,
        "targetmini_acc_anchor_last": float(loss_record["targetmini_acc_anchor"][-1])
        if loss_record["targetmini_acc_anchor"]
        else None,
        "targetmini_acc_attn_last": float(loss_record["targetmini_acc_attn"][-1])
        if loss_record["targetmini_acc_attn"]
        else None,
        "eval": eval_outputs,
    }
    report_path = paths.saved_models_dir / f"{name}_{now}_final_report.json"
    dump_json(report, report_path)
    log(f"[train] best_checkpoint: {ckpt_path}")
    log(f"[train] final_checkpoint: {final_ckpt}")
    log(f"[train] final_report: {report_path}")
    log(f"[train] train_log: {train_log_path}")
    log(f"learn_rate={learn_rate} batch_size={args.batch_size}")
    log(f"dataset_sizes: train={len(train_loader.dataset)} valid={len(valid_loader.dataset)}")
    log(f"loader_sizes: train={len(train_loader)} valid={len(valid_loader)}")
    log(
        "loss_last: "
        + str(
            {
                "train": (loss_record["train"][-1] if loss_record["train"] else None),
                "valid": (loss_record["vaild"][-1] if loss_record["vaild"] else None),
                "mini": (loss_record["test"][-1] if loss_record["test"] else None),
            }
        )
    )
    log(f"trainable_params={sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    log(f"[train] end: {datetime.datetime.now().strftime('%F %T')}")
    train_log_fp.close()


if __name__ == "__main__":
    main()
