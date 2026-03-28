import argparse
import datetime
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from dataset_with_priors import make_soft_fusion_loaders
from model_soft_fusion import SoftFusionTCN
from my_tools import seed_everything


def save_checkpoint(
    epoch: int,
    loss_record: Dict[str, List[float]],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str,
    extra: Dict[str, object] = None,
):
    state = {
        "epoch": epoch,
        "loss_record": loss_record,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if extra:
        state.update(extra)
    torch.save(state, path)


def plot_loss(loss_record: Dict[str, List[float]], name: str):
    plt.figure()
    plt.plot(loss_record["train"], label="train", linestyle="-", marker=".", linewidth=1, alpha=0.7)
    plt.plot(loss_record["valid"], label="valid", linestyle="-", marker=".", linewidth=1, alpha=0.7)
    plt.plot(loss_record["acc"], label="acc", linestyle="-", linewidth=1.5, alpha=0.9)
    plt.grid()
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss/acc")
    plt.title(
        f"{name}\nmax acc={max(loss_record['acc']):.4f} min valid={min(loss_record['valid']):.4f}"
    )
    os.makedirs("saved_figs", exist_ok=True)
    plt.savefig(f"saved_figs/{name}_softfusion_loss.png")
    plt.close()


def criterion(outputs: torch.Tensor, targets: torch.Tensor):
    return nn.CrossEntropyLoss()(outputs.view(-1, 12), targets.view(-1))


def evaluate(model: nn.Module, loader, device: torch.device):
    model.eval()
    total_loss = 0.0
    preds = []
    tgts = []
    with torch.no_grad():
        for x_main, x_prior, y in loader:
            x_main = x_main.to(device)
            x_prior = x_prior.to(device)
            y = y.to(device)
            logits = model(x_main, x_prior)
            total_loss += criterion(logits, y).item()
            preds.append(torch.argmax(logits.view(-1, 12), dim=-1).cpu().numpy())
            tgts.append(y.view(-1).cpu().numpy())
    total_loss /= max(1, len(loader))
    p = np.concatenate(preds) if preds else np.array([], dtype=np.int64)
    t = np.concatenate(tgts) if tgts else np.array([], dtype=np.int64)
    acc = float(np.mean(p == t)) if p.size > 0 else 0.0
    return total_loss, acc


def main():
    parser = argparse.ArgumentParser(description="Train soft prior fusion model on fixed baseline windows.")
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
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--plot_mode", type=str, default="save_only", choices=["save_only", "show"])
    args = parser.parse_args()

    if args.plot_mode == "save_only":
        import matplotlib

        matplotlib.use("Agg")

    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    dataloader_workers = 0 if os.name == "nt" else 4

    train_loader, valid_loader, prior_dim = make_soft_fusion_loaders(
        windows_dir=args.windows_dir,
        prior_dir=args.prior_dir,
        batch_size=args.batch_size,
        learnable_emb=args.learnable_emb,
        train_hard=args.hard * 0.01,
        fmask=args.fmask,
        num_workers=dataloader_workers,
        pin_memory=pin_memory,
    )

    model = SoftFusionTCN(
        prior_dim=prior_dim,
        prior_hidden=args.prior_hidden,
        num_classes=12,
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

    sample_x, sample_p, _sample_y = next(iter(train_loader))
    token_dim = model.probe_and_build_heads(sample_x.to(device))
    print(f"dynamic token feature dim = {token_dim}, prior_dim = {prior_dim}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if args.lr_step_size > 0:
        step_size = args.lr_step_size
    else:
        ref_batch = 50
        ref_step_epoch = 50
        step_size = max(1, round(ref_step_epoch * args.batch_size / ref_batch))
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)
    print(f"StepLR step_size={step_size}")

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    now = datetime.datetime.now().strftime("%m%d_%H-%M")
    name = (
        f"SoftFusion_TCN_{args.ls}KS{args.ss}_128D{args.num_layers}L{args.ratio}R"
        f"{args.dp * 10:.0f}dp_h{args.hard}_{now}"
    )
    os.makedirs("saved_models", exist_ok=True)

    loss_record = {"train": [], "valid": [], "acc": []}
    best_valid = float("inf")

    loop = tqdm(range(args.max_epoch), ncols=110)
    for epoch in loop:
        valid_loss, valid_acc = evaluate(model, valid_loader, device)
        loss_record["valid"].append(valid_loss)
        loss_record["acc"].append(valid_acc)

        if valid_loss < best_valid:
            best_valid = valid_loss
            save_checkpoint(
                epoch,
                loss_record,
                model,
                optimizer,
                f"saved_models/{name}_best.pth",
                extra={"token_feature_dim": token_dim, "prior_dim": prior_dim},
            )

        model.train()
        running = 0.0
        for x_main, x_prior, y in train_loader:
            x_main = x_main.to(device)
            x_prior = x_prior.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(x_main, x_prior)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item())

        train_loss = running / max(1, len(train_loader))
        loss_record["train"].append(train_loss)
        lr_scheduler.step()

        loop.set_description(
            f"E{epoch + 1} train={train_loss:.4f} valid={valid_loss:.4f} acc={valid_acc:.4f}"
        )

        if epoch % 50 == 49:
            save_checkpoint(
                epoch,
                loss_record,
                model,
                optimizer,
                f"saved_models/{name}_cp-{epoch}.pth",
                extra={"token_feature_dim": token_dim, "prior_dim": prior_dim},
            )
        if (epoch + 1) % 5 == 0:
            plot_loss(loss_record, name)

    save_checkpoint(
        args.max_epoch - 1,
        loss_record,
        model,
        optimizer,
        f"saved_models/{name}_final.pth",
        extra={"token_feature_dim": token_dim, "prior_dim": prior_dim},
    )
    plot_loss(loss_record, name)
    model.close()
    print("soft fusion training finished")
    print(f"best valid loss = {best_valid:.6f}")
    print(f"train size = {len(train_loader.dataset)}, valid size = {len(valid_loader.dataset)}")


if __name__ == "__main__":
    main()

