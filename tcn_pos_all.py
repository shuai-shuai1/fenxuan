import argparse
import datetime
import importlib
import json
import os
import warnings
from typing import Dict, List, Tuple

if "--plot_mode" in os.sys.argv and "save_only" in os.sys.argv:
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.utils.data as Data
from joblib import parallel_backend
from sklearn.metrics import accuracy_score, confusion_matrix as sk_confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from tqdm import tqdm

from ModernTCN import ModernTCNnew
from my_datastes import MyDataSet, MyDataSet_woEmb
from my_tools import save_checkpoint, seed_everything


TAG_LEN = 12
D = 128
INPUT_CHANNELS = 5
PARALLEL_BACKEND = "threading" if os.name == "nt" else "loky"


def resolve_amp_mode(requested: str, run_device: torch.device):
    if run_device.type != "cuda" or requested == "off":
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


def _resolve_mix_module(manual: bool, pri: bool):
    if manual:
        return importlib.import_module("mix_data_pos_all_manual")
    if pri:
        return importlib.import_module("mix_data_pos_all_PRI")
    return importlib.import_module("mix_data_pos_all")


def _build_name(args, data_name: str) -> str:
    name = f"{data_name}{args.hard}Hr{args.fmask}{args.rg}R"
    if args.mix_test:
        name += "_MT"
    if args.learnable_emb:
        name += "_LEmb"
    if args.model == "modernTCN":
        name = (
            f"TCN_{args.ls}KS{args.ss}_{D}D{args.num_layers}L{args.ratio}R"
            f"{args.dp * 10:.0f}dp_{name}"
        )
    return name


def _resolve_fmask(mode: str):
    if mode == "r":
        return lambda x: torch.rand_like(x) * 2 - 1
    if mode == "m":
        return lambda x: torch.mean(x, axis=0)
    if mode == "c":
        return lambda x: torch.zeros_like(x)
    raise ValueError(f"unsupported fmask mode: {mode}")


def _make_data(d: List[List[np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    if not d:
        return (
            np.empty((0, 1024, 5), dtype=np.float32),
            np.empty((0, 1024, 1), dtype=np.int64),
        )
    inputs = np.array([i[0] for i in d], dtype=np.float32)
    targets = np.array([i[-1] for i in d], dtype=np.int64) - 1
    return inputs, targets


def _build_full_windows_from_df(mix_module, df) -> List[List[np.ndarray]]:
    windows: List[List[np.ndarray]] = []
    window_size = int(getattr(mix_module, "WINDOW_SIZE", 1024))
    if df.shape[0] < window_size:
        return windows
    for i in range(0, df.shape[0] - window_size + 1, window_size):
        df_window = df.iloc[i : i + window_size, :]
        m2, m3 = mix_module.to_dict(df_window, reshap=False)
        windows.append([m2, m3])
    return windows


def _build_loader(
    inputs: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    learnable_emb: bool,
    hard,
    fmask: str,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
):
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.long)
    if learnable_emb:
        ds = MyDataSet_woEmb(x, y, hard=hard)
    else:
        ds = MyDataSet(x, y, hard=hard, f_mask=_resolve_fmask(fmask))
    return Data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def criterion(outputs: torch.Tensor, targets: torch.Tensor):
    return nn.CrossEntropyLoss()(outputs.view(-1, TAG_LEN), targets.view(-1))


def _save_confusion_figure(
    preds: np.ndarray,
    tgts: np.ndarray,
    fig_path: str,
    title: str,
    num_classes: int = TAG_LEN,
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


def evaluate_split(
    model: nn.Module,
    loader: Data.DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype,
    return_arrays: bool = False,
):
    model.eval()
    losses = []
    preds = []
    tgts = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)
            losses.append(float(loss.item()))
            preds.append(torch.argmax(logits.view(-1, TAG_LEN), dim=-1).cpu().numpy())
            tgts.append(y.view(-1).cpu().numpy())

    if preds:
        p = np.concatenate(preds)
        t = np.concatenate(tgts)
        macro_f1 = float(f1_score(t, p, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(t, p, average="weighted", zero_division=0))
        acc = float(accuracy_score(t, p))
        pre_macro = float(precision_score(t, p, average="macro", zero_division=0))
        rec_macro = float(recall_score(t, p, average="macro", zero_division=0))
    else:
        p = np.array([], dtype=np.int64)
        t = np.array([], dtype=np.int64)
        macro_f1 = 0.0
        weighted_f1 = 0.0
        acc = 0.0
        pre_macro = 0.0
        rec_macro = 0.0

    metrics = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "acc": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "precision_macro": pre_macro,
        "recall_macro": rec_macro,
        "g_mean_clean": None,
        "g_mean_masked": None,
        "g_mean_corrupted": None,
    }
    if return_arrays:
        return metrics, p, t
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Baseline ModernTCN trainer (valid3 macro-f1 model selection)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--ratio", type=int, default=2)
    parser.add_argument("--ls", type=int, default=51)
    parser.add_argument("--ss", type=int, default=5)
    parser.add_argument("--dp", type=float, default=0.5)
    parser.add_argument("--hard", type=int, default=80)
    parser.add_argument("--rg", type=int, default=1)
    parser.add_argument("--max_epoch", type=int, default=400)
    parser.add_argument("--lr_step_size", type=int, default=0)
    parser.add_argument(
        "--artifact_every",
        type=int,
        default=10,
        help="Export valid3 confusion matrix and curve every N epochs.",
    )
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--mix_n_jobs", type=int, default=None)
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "off", "fp16", "bf16"])
    parser.add_argument("--mix_test", action="store_true", default=False)
    parser.add_argument("--plot_mode", type=str, default="save_only", choices=["save_only", "show"])
    parser.add_argument("--learnable_emb", action="store_true", default=False)

    parser.add_argument("--model", type=str, default="modernTCN")
    parser.add_argument("--manual", action="store_true", default=False)
    parser.add_argument("--pri", action="store_true", default=False)
    parser.add_argument("--fmask", type=str, default="r")

    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--targetmini_size1", type=int, default=10)
    parser.add_argument("--targetmini_size2", type=int, default=100)

    args = parser.parse_args()

    if args.model != "modernTCN":
        raise ValueError("this baseline protocol script currently supports --model modernTCN only")
    if args.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {args.batch_size}")
    if args.artifact_every <= 0:
        raise ValueError(f"artifact_every must be > 0, got {args.artifact_every}")

    seed_everything(args.seed)

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    dataloader_workers = args.num_workers if args.num_workers is not None else (0 if os.name == "nt" else 4)
    mix_n_jobs = args.mix_n_jobs if args.mix_n_jobs is not None else (1 if os.name == "nt" else -1)

    amp_enabled, amp_dtype, amp_effective = resolve_amp_mode(args.amp, device)
    use_grad_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    mix_module = _resolve_mix_module(args.manual, args.pri)
    data_name = getattr(mix_module, "DATA_NAME", "PosAll")
    name = _build_name(args, data_name)
    now = datetime.datetime.now().strftime("%m%d_%H-%M")

    model = ModernTCNnew(
        INPUT_CHANNELS,
        TAG_LEN,
        D=D,
        ffn_ratio=args.ratio,
        num_layers=args.num_layers,
        large_sizes=args.ls,
        small_size=args.ss,
        backbone_dropout=0.0,
        head_dropout=args.dp,
        stem=args.learnable_emb,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3)
    if args.lr_step_size > 0:
        step_size = args.lr_step_size
    else:
        ref_batch = 50
        ref_step_epoch = 50
        step_size = max(1, round(ref_step_epoch * args.batch_size / ref_batch))
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)

    with parallel_backend(PARALLEL_BACKEND):
        df_list, test_df_list = mix_module.read_dfs()

    train_loader = None

    def regenerate_train_and_source_valid(epoch_idx: int):
        with parallel_backend(PARALLEL_BACKEND):
            d_train = mix_module.mix_data_gen(
                df_list,
                100,
                100,
                n_jobs=mix_n_jobs,
                if_time_reshap=True,
            )
            d_valid_source = mix_module.mix_data_gen(
                df_list,
                20,
                50,
                n_jobs=mix_n_jobs,
                if_time_reshap=True,
            )
        train_inputs, train_targets = _make_data(d_train)
        valid_inputs, valid_targets = _make_data(d_valid_source)

        tr_loader = _build_loader(
            train_inputs,
            train_targets,
            batch_size=args.batch_size,
            learnable_emb=args.learnable_emb,
            hard=args.hard * 0.01,
            fmask=args.fmask,
            shuffle=True,
            num_workers=dataloader_workers,
            pin_memory=pin_memory,
        )
        valid_source_loader = _build_loader(
            valid_inputs,
            valid_targets,
            batch_size=args.batch_size,
            learnable_emb=args.learnable_emb,
            hard=None,
            fmask=args.fmask,
            shuffle=False,
            num_workers=dataloader_workers,
            pin_memory=pin_memory,
        )
        print(
            f"[regen@epoch={epoch_idx}] train={len(tr_loader.dataset)} valid_source={len(valid_source_loader.dataset)}"
        )
        return tr_loader, valid_source_loader

    # Fixed evaluation splits.
    valid1_windows = _build_full_windows_from_df(mix_module, test_df_list[0]) if len(test_df_list) > 0 else []
    valid2_windows = _build_full_windows_from_df(mix_module, test_df_list[1]) if len(test_df_list) > 1 else []
    valid3_windows = _build_full_windows_from_df(mix_module, test_df_list[2]) if len(test_df_list) > 2 else []

    with parallel_backend(PARALLEL_BACKEND):
        targetmini_windows = (
            mix_module.target_domain_data_gen(
                test_df_list[2],
                args.targetmini_size1,
                args.targetmini_size2,
                n_jobs=mix_n_jobs,
            )
            if len(test_df_list) > 2
            else []
        )

    valid_loaders = {}
    for split, windows in [
        ("valid1", valid1_windows),
        ("valid2", valid2_windows),
        ("valid3", valid3_windows),
        ("targetmini", targetmini_windows),
    ]:
        inp, tgt = _make_data(windows)
        if inp.shape[0] <= 0:
            print(f"[{split}] empty split")
            valid_loaders[split] = None
            continue
        valid_loaders[split] = _build_loader(
            inp,
            tgt,
            batch_size=args.batch_size,
            learnable_emb=args.learnable_emb,
            hard=None,
            fmask=args.fmask,
            shuffle=False,
            num_workers=dataloader_workers,
            pin_memory=pin_memory,
        )
        print(f"[{split}] windows={len(valid_loaders[split].dataset)}")

    if valid_loaders["valid3"] is None:
        raise RuntimeError("valid3 split is required for model selection, but no valid3 windows were generated")

    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    best_ckpt_path = f"saved_models/{name}_{now}_best_valid3f1.pth"
    final_ckpt_path = f"saved_models/{name}_{now}_final.pth"
    history_path = f"logs/{name}_history.json"
    report_path = f"logs/{name}_final_report.json"

    history: Dict[str, List[Dict[str, float]]] = {
        "train": [],
        "valid1": [],
        "valid2": [],
        "valid3": [],
    }

    best_valid3_macro_f1 = -1.0
    best_epoch = -1

    loop = tqdm(range(args.max_epoch), ncols=120)
    for epoch in loop:
        if (epoch % args.rg == 0) or (train_loader is None):
            train_loader, valid_source_loader = regenerate_train_and_source_valid(epoch)

        model.train()
        train_losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)
            if use_grad_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            train_losses.append(float(loss.item()))

        lr_scheduler.step()

        valid_source_metrics = evaluate_split(
            model=model,
            loader=valid_source_loader,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        artifact_due = ((epoch + 1) % args.artifact_every) == 0
        eval_stats: Dict[str, Dict[str, float]] = {}
        valid3_preds = np.array([], dtype=np.int64)
        valid3_tgts = np.array([], dtype=np.int64)
        for split in ("valid1", "valid2", "valid3"):
            loader = valid_loaders[split]
            if split == "valid3" and artifact_due:
                metrics, p, t = evaluate_split(
                    model=model,
                    loader=loader,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    return_arrays=True,
                )
                eval_stats[split] = metrics
                valid3_preds = p
                valid3_tgts = t
            else:
                eval_stats[split] = evaluate_split(
                    model=model,
                    loader=loader,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        history["train"].append(
            {
                "epoch": epoch + 1,
                "loss": train_loss,
                "ce": train_loss,
                "cons": 0.0,
                "g_mean_clean": None,
                "g_mean_masked": None,
                "g_mean_corrupted": None,
                "masked_ratio": None,
                "corrupted_ratio": None,
                "valid_source_loss": float(valid_source_metrics["loss"]),
            }
        )
        for split in ("valid1", "valid2", "valid3"):
            history[split].append({"epoch": epoch + 1, **eval_stats[split]})

        if eval_stats["valid3"]["macro_f1"] > best_valid3_macro_f1:
            best_valid3_macro_f1 = eval_stats["valid3"]["macro_f1"]
            best_epoch = epoch + 1
            save_checkpoint(
                epoch,
                history,
                model,
                optimizer,
                best_ckpt_path,
            )

        if artifact_due:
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
                    f"train={train_loss:.4f}",
                    f"v3_acc={eval_stats['valid3']['acc']:.4f}",
                    f"v3_f1={eval_stats['valid3']['macro_f1']:.4f}",
                    f"v3_wf1={eval_stats['valid3']['weighted_f1']:.4f}",
                    f"v3_loss={eval_stats['valid3']['loss']:.4f}",
                ]
            )
        )

        if epoch % 50 == 49:
            save_checkpoint(
                epoch,
                history,
                model,
                optimizer,
                f"saved_models/{name}_{now}_cp-{epoch}.pth",
            )

    save_checkpoint(
        args.max_epoch - 1,
        history,
        model,
        optimizer,
        final_ckpt_path,
    )
    _save_curve_figure(
        history=history,
        fig_path=f"saved_figs/{name}_curves_final.png",
        title=f"{name} curves final",
    )

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": name,
                "best_valid3_macro_f1": best_valid3_macro_f1,
                "best_epoch": best_epoch,
                "history": history,
                "config": vars(args),
                "artifact_every": args.artifact_every,
                "g_logs": {"available": False},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Final report uses best(valid3) checkpoint and includes targetmini only here.
    if os.path.exists(best_ckpt_path):
        checkpoint = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    final_report: Dict[str, Dict[str, float]] = {}
    final_pred_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for split in ["valid1", "valid2", "valid3", "targetmini"]:
        loader = valid_loaders.get(split)
        if loader is None:
            final_report[split] = {"missing": 1.0}
            continue
        metrics, p, t = evaluate_split(
            model=model,
            loader=loader,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            return_arrays=True,
        )
        final_report[split] = metrics
        final_pred_cache[split] = (p, t)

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
                "g_logs": {"train_last": history["train"][-1] if history["train"] else {}},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("baseline training finished")
    print(f"best selected by valid3 macro-f1: {best_valid3_macro_f1:.4f} @ epoch {best_epoch}")
    for split in ["valid1", "valid2", "valid3", "targetmini"]:
        m = final_report[split]
        if "missing" in m:
            print(f"[{split}] missing")
            continue
        print(
            f"[{split}] loss={m['loss']:.4f} acc={m['acc']:.4f} "
            f"macro_f1={m['macro_f1']:.4f} weighted_f1={m['weighted_f1']:.4f}"
        )
    print(f"history saved: {history_path}")
    print(f"final report: {report_path}")


if __name__ == "__main__":
    main()
