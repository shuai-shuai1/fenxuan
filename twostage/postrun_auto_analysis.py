import argparse
import datetime as dt
import json
import math
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from config import NUM_CLASSES, USE_ATTENTION_DEFAULT, resolve_paths
from dataset import make_loader
from eval import eval_epoch
from model import TwoStageFusionModel
from utils import dump_json, seed_everything


BASELINE_REF = {
    "valid": {"acc": 96.921, "loss": 0.07866},
    "testing_loader": {"acc": 79.021, "loss": 1.09560},
    "targetmini": {"acc": 83.015, "loss": 0.47432},
}

STABLE_0411_REF = {
    "valid": {"acc": 96.055, "f1": 96.044, "loss": 0.152030},
    "testing_loader": {"acc": 79.333, "f1": 79.160, "loss": 1.074367},
    "targetmini": {"acc": 86.987, "f1": 86.903, "loss": 0.361230},
}

REGRESSION_GUARD = {
    "valid": {"acc_min": 95.90, "loss_max": 0.17},
    "testing_loader": {"acc_min": 79.00, "loss_max": 1.10},
    "targetmini": {"acc_min": 86.50, "loss_max": 0.39},
}

FOCUS_PAIRS = [(2, 9), (3, 4), (7, 10), (11, 7), (11, 8)]


def _read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_latest(path: Path, pattern: str) -> Optional[Path]:
    items = sorted(path.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return items[0] if items else None


def _resolve_current_final_report(paths) -> Path:
    p = _find_latest(paths.saved_models_dir, "*_final_report.json")
    if p is None:
        raise FileNotFoundError("No *_final_report.json found under saved_models")
    return p


def _resolve_prefix(final_report: Path) -> str:
    m = re.match(r"(.+)_final_report\.json$", final_report.name)
    if not m:
        raise ValueError(f"Unexpected final_report filename: {final_report.name}")
    return m.group(1)


def _resolve_ckpts(paths, run_prefix: str, final_report: Dict) -> Tuple[Path, Optional[Path]]:
    best_ckpt = Path(final_report.get("best_checkpoint", "")).expanduser()
    if not best_ckpt.exists():
        best_ckpt = paths.saved_models_dir / f"{run_prefix}_mloss.pth"
    if not best_ckpt.exists():
        raise FileNotFoundError(f"best checkpoint not found: {best_ckpt}")

    cp_list = sorted(paths.saved_models_dir.glob(f"{run_prefix}_cp-*.pth"))
    if cp_list:
        def _epoch_of(p: Path) -> int:
            m = re.search(r"_cp-(\d+)\.pth$", p.name)
            return int(m.group(1)) if m else -1
        cp_list.sort(key=_epoch_of, reverse=True)
        final_ckpt = cp_list[0]
    else:
        final_ckpt = None
    return best_ckpt, final_ckpt


def _parse_model_hparams(run_prefix: str) -> Dict[str, float]:
    # Example: TSF_51KS5_128D24L2R5dp_PosAll80Hr_0411_02-01
    m = re.search(r"TSF_(\d+)KS(\d+)_128D(\d+)L(\d+)R(\d+)dp_", run_prefix)
    if not m:
        return {"ls": 51, "ss": 5, "num_layers": 24, "ratio": 2, "dp": 0.5}
    ls, ss, num_layers, ratio, dp10 = [int(x) for x in m.groups()]
    return {
        "ls": ls,
        "ss": ss,
        "num_layers": num_layers,
        "ratio": ratio,
        "dp": float(dp10) / 10.0,
    }


def _build_model(device, hp: Dict[str, float], use_attention: int, gate_cfg: Dict) -> TwoStageFusionModel:
    return TwoStageFusionModel(
        input_channels=5,
        d_model=128,
        ffn_ratio=int(hp["ratio"]),
        num_layers=int(hp["num_layers"]),
        large_sizes=int(hp["ls"]),
        small_size=int(hp["ss"]),
        head_dropout=float(hp["dp"]),
        stem=False,
        use_attention=bool(use_attention),
        gate_bias_init=float(gate_cfg.get("gate_bias_init", -1.2)),
        gate_attn_bias_init=float(gate_cfg.get("gate_attn_bias_init", -0.2)),
        quality_floor=float(gate_cfg.get("quality_floor", 0.15)),
        quality_conf_weight=float(gate_cfg.get("quality_conf_weight", 0.6)),
        quality_margin_weight=float(gate_cfg.get("quality_margin_weight", 0.4)),
        prior_suppress_floor=float(gate_cfg.get("prior_suppress_floor", 0.05)),
        attn_suppress_floor=float(gate_cfg.get("attn_suppress_floor", 0.30)),
        g_attn_floor=float(gate_cfg.get("g_attn_floor", 0.01)),
        g_prior_cap=float(gate_cfg.get("g_prior_cap", 0.22)),
        g_attn_cap=float(gate_cfg.get("g_attn_cap", 0.25)),
    ).to(device)


def _eval_ckpt(
    ckpt_path: Path,
    infer_mode: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    use_attention: int,
    hp: Dict[str, float],
    gate_cfg: Dict,
    cuda: int,
    amp: str,
) -> Dict:
    seed_everything(seed)
    device = torch.device(f"cuda:{cuda}" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(amp == "auto" and device.type == "cuda")

    model = _build_model(device=device, hp=hp, use_attention=use_attention, gate_cfg=gate_cfg)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if infer_mode not in {"fused", "anchor"}:
        infer_mode = str(ckpt.get("best_infer_mode", "fused"))
    if infer_mode not in {"fused", "anchor"}:
        infer_mode = "fused"

    loaders = {
        "valid": make_loader("valid", batch_size, True, num_workers, True, False, None, "r"),
        "testing_loader": make_loader("testing_loader", batch_size, True, num_workers, True, False, None, "r"),
        "targetmini": make_loader("targetmini", batch_size, True, num_workers, True, False, None, "r"),
    }

    out = {"inference_mode": infer_mode, "splits": {}}
    for split, loader in loaders.items():
        pack = eval_epoch(model, loader, device, amp_enabled)
        active = pack[infer_mode]
        out["splits"][split] = {
            "loss": float(active["loss"]),
            "loss_fused": float(pack["fused"]["loss"]),
            "loss_anchor": float(pack["anchor"]["loss"]),
            "loss_attn": float(pack["attn"]["loss"]),
            "acc_fused": float(pack["fused"]["acc"]),
            "acc_anchor": float(pack["anchor"]["acc"]),
            "acc_attn": float(pack["attn"]["acc"]),
            "preds": active["preds"].astype(np.int64),
            "targets": active["tgts"].astype(np.int64),
        }
    return out


def _safe_pct(x: float) -> float:
    return float(x) * 100.0


def _ema(vals: List[float], alpha: float = 0.9) -> List[float]:
    if len(vals) <= 0:
        return []
    out = [float(vals[0])]
    for v in vals[1:]:
        out.append(alpha * out[-1] + (1.0 - alpha) * float(v))
    return out


def _plot_loss(loss_record: Dict, out_raw: Path, out_smooth: Path, title: str) -> None:
    keys = ["train", "vaild", "test", "acc"]
    series = {k: [float(x) for x in loss_record.get(k, [])] for k in keys}
    n = max((len(v) for v in series.values()), default=0)
    if n <= 0:
        return

    x = np.arange(n)
    plt.figure(figsize=(9, 6))
    for k in keys:
        if len(series[k]) > 0:
            plt.plot(np.arange(len(series[k])), series[k], label=k, linewidth=1.2, alpha=0.85)
    plt.grid(alpha=0.25)
    plt.xlabel("epoch")
    plt.ylabel("value")
    plt.title(f"{title} (raw)")
    plt.legend()
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_raw, dpi=180)
    plt.close()

    plt.figure(figsize=(9, 6))
    for k in keys:
        if len(series[k]) > 0:
            sm = _ema(series[k], alpha=0.9)
            plt.plot(np.arange(len(sm)), sm, label=f"{k}_ema", linewidth=1.6, alpha=0.95)
    plt.grid(alpha=0.25)
    plt.xlabel("epoch")
    plt.ylabel("value")
    plt.title(f"{title} (smoothed)")
    plt.legend()
    plt.savefig(out_smooth, dpi=180)
    plt.close()


def _plot_cm(cm: np.ndarray, out_png: Path, title: str, normalize: bool) -> None:
    if normalize:
        den = np.maximum(1, cm.sum(axis=1, keepdims=True))
        view = cm / den
    else:
        view = cm.astype(np.float64)
    n = cm.shape[0]
    plt.figure(figsize=(8, 7))
    plt.imshow(view, cmap="viridis")
    for i in range(n):
        for j in range(n):
            txt = f"{view[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            plt.text(j, i, txt, ha="center", va="center", color="white" if view[i, j] > (view.max() * 0.6) else "black", fontsize=8)
    plt.xlabel("prediction")
    plt.ylabel("target")
    plt.title(title)
    plt.colorbar()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close()


def _plot_cm_diff(curr_cm: np.ndarray, ref_cm: np.ndarray, out_png: Path, title: str) -> None:
    curr = curr_cm / np.maximum(1, curr_cm.sum(axis=1, keepdims=True))
    ref = ref_cm / np.maximum(1, ref_cm.sum(axis=1, keepdims=True))
    diff = curr - ref
    n = diff.shape[0]
    vmax = float(np.max(np.abs(diff))) if diff.size > 0 else 1.0
    vmax = max(vmax, 1e-6)
    plt.figure(figsize=(8, 7))
    plt.imshow(diff, cmap="bwr", vmin=-vmax, vmax=vmax)
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f"{diff[i, j]:+.2f}", ha="center", va="center", color="black", fontsize=8)
    plt.xlabel("prediction")
    plt.ylabel("target")
    plt.title(title)
    plt.colorbar()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close()


def _per_class_metrics(targets: np.ndarray, preds: np.ndarray) -> List[Dict]:
    p, r, f1, sup = precision_recall_fscore_support(
        targets,
        preds,
        labels=np.arange(NUM_CLASSES),
        zero_division=0,
    )
    out = []
    for c in range(NUM_CLASSES):
        out.append(
            {
                "class": int(c),
                "precision": float(p[c]),
                "recall": float(r[c]),
                "f1": float(f1[c]),
                "support": int(sup[c]),
            }
        )
    return out


def _topk_confusions(cm: np.ndarray, k: int) -> List[Dict]:
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            v = int(cm[i, j])
            if v > 0:
                pairs.append({"from": int(i), "to": int(j), "count": v})
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[: max(1, k)]


def _focus_pair_values(cm: np.ndarray) -> Dict[str, int]:
    out = {}
    for a, b in FOCUS_PAIRS:
        out[f"{a}->{b}"] = int(cm[a, b])
    return out


def _copy_if_exists(src: Optional[Path], dst_dir: Path) -> Optional[str]:
    if src is None:
        return None
    if not src.exists():
        return None
    dst = dst_dir / src.name
    shutil.copy2(src, dst)
    return str(dst)


def _regression_guard(curr_eval: Dict) -> Dict:
    checks = {}
    for split in ["valid", "testing_loader", "targetmini"]:
        acc = float(curr_eval[split]["acc"]) * 100.0
        loss = float(curr_eval[split]["loss"])
        checks[f"{split}_acc_floor"] = bool(acc >= REGRESSION_GUARD[split]["acc_min"])
        checks[f"{split}_loss_cap"] = bool(loss <= REGRESSION_GUARD[split]["loss_max"])
    passed = all(checks.values())
    return {"pass": bool(passed), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-run auto analysis and paper-ready figure pack")
    parser.add_argument("--run-log", type=str, default="")
    parser.add_argument("--final-report", type=str, default="")
    parser.add_argument("--data-audit", type=str, default="")
    parser.add_argument("--stable-report", type=str, default="")
    parser.add_argument("--stable-ckpt", type=str, default="")
    parser.add_argument("--topk", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "off"])
    parser.add_argument("--out-root", type=str, default="")
    args = parser.parse_args()

    paths = resolve_paths()
    now = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    final_report_path = Path(args.final_report) if args.final_report else _resolve_current_final_report(paths)
    final_report = _read_json(final_report_path)
    run_prefix = _resolve_prefix(final_report_path)

    out_root = (
        Path(args.out_root)
        if args.out_root
        else (paths.twostage_root / "artifacts" / "experiments" / f"postrun_analysis_{run_prefix}_{now}")
    )
    out_root.mkdir(parents=True, exist_ok=True)
    fig_root = out_root / "figs"
    fig_root.mkdir(parents=True, exist_ok=True)

    best_ckpt, final_ckpt = _resolve_ckpts(paths, run_prefix, final_report)
    gate_cfg = final_report.get("gate_config", {})
    hp = _parse_model_hparams(run_prefix)
    use_attention = int(1 if bool(final_report.get("use_attention", False)) else USE_ATTENTION_DEFAULT)
    best_mode = str(final_report.get("best_infer_mode", "fused"))

    curr_eval_pack = _eval_ckpt(
        ckpt_path=best_ckpt,
        infer_mode=best_mode,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        seed=int(args.seed),
        use_attention=use_attention,
        hp=hp,
        gate_cfg=gate_cfg,
        cuda=int(args.cuda),
        amp=str(args.amp),
    )

    # Loss curves from final checkpoint preferred; fallback to best checkpoint.
    ckpt_for_curve = final_ckpt if final_ckpt is not None else best_ckpt
    curve_ckpt = torch.load(str(ckpt_for_curve), map_location="cpu")
    loss_record = curve_ckpt.get("loss_record", {})
    _plot_loss(
        loss_record=loss_record,
        out_raw=fig_root / "loss_raw.png",
        out_smooth=fig_root / "loss_smooth.png",
        title=run_prefix,
    )

    # Confusion + error analysis for each split.
    split_analysis = {}
    cm_curr = {}
    for split, split_pack in curr_eval_pack["splits"].items():
        preds = split_pack["preds"]
        tgts = split_pack["targets"]
        cm = confusion_matrix(tgts, preds, labels=np.arange(NUM_CLASSES))
        cm_curr[split] = cm
        _plot_cm(cm, fig_root / f"{split}_cm_raw.png", f"{run_prefix} {split} confusion (raw)", normalize=False)
        _plot_cm(cm, fig_root / f"{split}_cm_row_norm.png", f"{run_prefix} {split} confusion (row-normalized)", normalize=True)
        split_analysis[split] = {
            "per_class": _per_class_metrics(tgts, preds),
            "topk_confusions": _topk_confusions(cm, int(args.topk)),
            "focus_pairs": _focus_pair_values(cm),
        }

    # Optional 4.11 reference class-level compare and diff maps.
    stable_report_path = Path(args.stable_report) if args.stable_report else None
    if stable_report_path is None or not stable_report_path.exists():
        candidate = _find_latest(paths.saved_models_dir, "*0411_02-01_final_report.json")
        stable_report_path = candidate if candidate is not None else None
    stable_report = _read_json(stable_report_path) if (stable_report_path and stable_report_path.exists()) else None

    stable_ckpt_path = Path(args.stable_ckpt) if args.stable_ckpt else None
    if (stable_ckpt_path is None or not stable_ckpt_path.exists()) and stable_report is not None:
        p = Path(stable_report.get("best_checkpoint", ""))
        if p.exists():
            stable_ckpt_path = p

    stable_eval_pack = None
    if stable_ckpt_path is not None and stable_ckpt_path.exists():
        stable_mode = "anchor"
        if stable_report is not None:
            stable_mode = str(stable_report.get("best_infer_mode", "anchor"))
        stable_eval_pack = _eval_ckpt(
            ckpt_path=stable_ckpt_path,
            infer_mode=stable_mode,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            seed=int(args.seed),
            use_attention=int(1 if bool((stable_report or {}).get("use_attention", False)) else USE_ATTENTION_DEFAULT),
            hp=hp,
            gate_cfg=(stable_report or {}).get("gate_config", gate_cfg),
            cuda=int(args.cuda),
            amp=str(args.amp),
        )
        for split in ["valid", "testing_loader", "targetmini"]:
            ref_cm = confusion_matrix(
                stable_eval_pack["splits"][split]["targets"],
                stable_eval_pack["splits"][split]["preds"],
                labels=np.arange(NUM_CLASSES),
            )
            _plot_cm_diff(
                cm_curr[split],
                ref_cm,
                fig_root / f"{split}_cm_diff_vs_0411.png",
                f"{run_prefix} {split} row-norm diff vs 4.11",
            )
            ref_pc = _per_class_metrics(
                stable_eval_pack["splits"][split]["targets"],
                stable_eval_pack["splits"][split]["preds"],
            )
            ref_map = {int(x["class"]): x for x in ref_pc}
            for cur_row in split_analysis[split]["per_class"]:
                c = int(cur_row["class"])
                rr = ref_map.get(c)
                if rr is None:
                    continue
                cur_row["delta_vs_0411_recall"] = float(cur_row["recall"] - rr["recall"])
                cur_row["delta_vs_0411_f1"] = float(cur_row["f1"] - rr["f1"])
            split_analysis[split]["focus_pairs_vs_0411"] = {
                k: int(split_analysis[split]["focus_pairs"][k] - int(ref_cm[int(k.split("->")[0]), int(k.split("->")[1])]))
                for k in split_analysis[split]["focus_pairs"].keys()
            }

    # Structured metrics summary.
    curr_eval_summary = {}
    fused_anchor_delta = {}
    for split in ["valid", "testing_loader", "targetmini"]:
        fr = final_report["eval"][split]
        curr_eval_summary[split] = {
            "acc": float(fr["acc"]) * 100.0,
            "f1": float(fr["f1"]) * 100.0,
            "loss": float(fr["loss"]),
            "active_mode": str(fr.get("active_mode", final_report.get("best_infer_mode", "anchor"))),
        }
        fused_anchor_delta[split] = {
            "acc_fused_minus_anchor": float(fr["acc_fused"] - fr["acc_anchor"]) * 100.0,
            "loss_fused_minus_anchor": float(fr["loss_fused"] - fr["loss_anchor"]),
        }

    regression = _regression_guard(final_report["eval"])
    reg_lines = [
        "regression_guard",
        f"pass={regression['pass']}",
        f"checks={regression['checks']}",
    ]
    (out_root / "regression_guard.txt").write_text("\n".join(reg_lines) + "\n", encoding="utf-8")

    report_json = {
        "run_prefix": run_prefix,
        "final_report": str(final_report_path.resolve()),
        "best_checkpoint": str(best_ckpt.resolve()),
        "final_checkpoint": str(final_ckpt.resolve()) if final_ckpt else None,
        "best_epoch": int(final_report.get("best_epoch", -1)),
        "final_epoch": int(final_report.get("final_epoch", -1)),
        "best_infer_mode": str(final_report.get("best_infer_mode", "anchor")),
        "current_eval": curr_eval_summary,
        "fused_vs_anchor_delta": fused_anchor_delta,
        "delta_vs_0411_overall": {
            split: {
                "acc": float(curr_eval_summary[split]["acc"] - STABLE_0411_REF[split]["acc"]),
                "f1": float(curr_eval_summary[split]["f1"] - STABLE_0411_REF[split]["f1"]),
                "loss": float(curr_eval_summary[split]["loss"] - STABLE_0411_REF[split]["loss"]),
            }
            for split in ["valid", "testing_loader", "targetmini"]
        },
        "delta_vs_baseline_overall": {
            split: {
                "acc": float(curr_eval_summary[split]["acc"] - BASELINE_REF[split]["acc"]),
                "loss": float(curr_eval_summary[split]["loss"] - BASELINE_REF[split]["loss"]),
            }
            for split in ["valid", "testing_loader", "targetmini"]
        },
        "regression_guard": regression,
        "error_analysis": split_analysis,
        "focus_pairs": [f"{a}->{b}" for a, b in FOCUS_PAIRS],
        "stable_ref_used": bool(stable_eval_pack is not None),
        "stable_report_path": str(stable_report_path.resolve()) if (stable_report_path and stable_report_path.exists()) else None,
        "stable_ckpt_path": str(stable_ckpt_path.resolve()) if (stable_ckpt_path and stable_ckpt_path.exists()) else None,
    }
    dump_json(report_json, out_root / "analysis_report.json")

    # Copy key artifacts.
    copied = {}
    copied["final_report_json"] = _copy_if_exists(final_report_path, out_root)
    if args.data_audit:
        copied["data_audit_latest_json"] = _copy_if_exists(Path(args.data_audit), out_root)
    else:
        copied["data_audit_latest_json"] = _copy_if_exists(paths.logs_dir / "data_audit_latest.json", out_root)
    copied["run_log"] = _copy_if_exists(Path(args.run_log), out_root) if args.run_log else None

    # Write summary.txt
    lines = []
    lines.append("summary")
    lines.append(f"run_prefix: {run_prefix}")
    lines.append(f"best_epoch: {final_report.get('best_epoch')}")
    lines.append(f"final_epoch: {final_report.get('final_epoch')}")
    lines.append(f"best_infer_mode: {final_report.get('best_infer_mode')}")
    lines.append(f"regression_guard_pass: {regression['pass']}")
    lines.append(f"regression_guard_checks: {regression['checks']}")
    lines.append("")
    lines.append("metrics_current")
    for split in ["valid", "testing_loader", "targetmini"]:
        x = curr_eval_summary[split]
        lines.append(
            f"{split}: acc={x['acc']:.3f}, f1={x['f1']:.3f}, loss={x['loss']:.6f}, active_mode={x['active_mode']}"
        )
    lines.append("")
    lines.append("fused_vs_anchor_delta")
    for split in ["valid", "testing_loader", "targetmini"]:
        x = fused_anchor_delta[split]
        lines.append(
            f"{split}: d_acc={x['acc_fused_minus_anchor']:+.3f}, d_loss={x['loss_fused_minus_anchor']:+.6f}"
        )
    lines.append("")
    lines.append("delta_vs_0411")
    for split in ["valid", "testing_loader", "targetmini"]:
        x = report_json["delta_vs_0411_overall"][split]
        lines.append(f"{split}: d_acc={x['acc']:+.3f}, d_f1={x['f1']:+.3f}, d_loss={x['loss']:+.6f}")
    lines.append("")
    lines.append("delta_vs_baseline")
    for split in ["valid", "testing_loader", "targetmini"]:
        x = report_json["delta_vs_baseline_overall"][split]
        lines.append(f"{split}: d_acc={x['acc']:+.3f}, d_loss={x['loss']:+.6f}")
    lines.append("")
    lines.append("focus_pairs_current_counts")
    for split in ["valid", "testing_loader", "targetmini"]:
        lines.append(f"{split}: {split_analysis[split]['focus_pairs']}")
    if stable_eval_pack is not None:
        lines.append("")
        lines.append("focus_pairs_delta_vs_0411")
        for split in ["valid", "testing_loader", "targetmini"]:
            lines.append(f"{split}: {split_analysis[split].get('focus_pairs_vs_0411', {})}")
    lines.append("")
    lines.append("topk_confusions")
    for split in ["valid", "testing_loader", "targetmini"]:
        lines.append(f"{split}: {split_analysis[split]['topk_confusions'][: int(min(10, args.topk))]}")
    lines.append("")
    lines.append("copied_artifacts")
    lines.append(str(copied))

    (out_root / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[postrun] done: {out_root}")


if __name__ == "__main__":
    main()
