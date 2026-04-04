import argparse
import ast
import datetime
import importlib
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.utils.data as Data
from joblib import parallel_backend

from ModernTCN import ModernTCNnew
from my_datastes import MyDataSet, MyDataSet_woEmb
from my_tools import seed_everything
from presort_ebdsc.build_prior_cache import (
    CACHE_VERSION,
    DEFAULT_MAX_ALL_NOISE_RATIO,
    DEFAULT_MAX_HDBSCAN_FALLBACK_RATIO,
    DEFAULT_MAX_UMAP_FALLBACK_RATIO,
    FEATURE_CONFIG,
    build_and_save_priors_for_split,
    ensure_prior_dependencies,
    evaluate_prior_quality_gate,
    make_quality_thresholds,
    quality_gate_error_message,
)
from presort_ebdsc.prior_io import save_window_split, write_json, write_meta


D = 128
TAG_LEN = 12
INPUT_CHANNELS = 5
PARALLEL_BACKEND = "threading" if os.name == "nt" else "loky"
MIX_N_JOBS = 1 if os.name == "nt" else -1


def _read_tcn_defaults(path: str) -> Dict[str, object]:
    raw = Path(path).read_bytes()
    # Use utf-8-sig so BOM at file head (common after Windows edits) is removed.
    text = raw.decode("utf-8-sig", errors="replace")
    tree = ast.parse(text)
    defaults: Dict[str, object] = {}
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        if not (isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"):
            continue
        if not n.args:
            continue
        if not isinstance(n.args[0], ast.Constant):
            continue
        key = str(n.args[0].value).lstrip("-")
        val = None
        for kw in n.keywords:
            if kw.arg == "default":
                if isinstance(kw.value, ast.Constant):
                    val = kw.value.value
                else:
                    val = ast.get_source_segment(text, kw.value)
        defaults[key] = val
    return defaults


def _resolve_mix_module(manual: bool, pri: bool):
    if manual:
        return importlib.import_module("mix_data_pos_all_manual")
    if pri:
        return importlib.import_module("mix_data_pos_all_PRI")
    return importlib.import_module("mix_data_pos_all")


def _build_baseline_name(args, data_name: str) -> str:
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
    elif args.model == "Transformer":
        d_model = (128 * 2) if args.learnable_emb else (128 * 5)
        name = f"TF_{d_model}D{args.num_layers}L{args.ratio}R{args.dp * 10:.0f}dp_{name}"
    elif args.model == "iTransformer":
        name = f"iTransformer_{args.num_layers}L{args.ratio}R{args.dp * 10:.0f}dp_{name}"
    elif args.model == "TimesNet":
        name = f"TimesNet_{D}D{args.num_layers}L{args.ratio}R{args.dp * 10:.0f}dp_{name}"
    return name


def _make_data(d: List[List[np.ndarray]]) -> Tuple[torch.FloatTensor, torch.LongTensor]:
    if not d:
        return (
            torch.empty((0, 1024, 5), dtype=torch.float32),
            torch.empty((0, 1024, 1), dtype=torch.long),
        )
    inputs = np.array([i[0] for i in d], dtype=np.float32)
    targets = np.array([i[-1] for i in d], dtype=np.int64) - 1
    return torch.FloatTensor(inputs), torch.LongTensor(targets)


def _f_mask(name: str):
    if name == "r":
        return lambda x: torch.rand_like(x) * 2 - 1
    if name == "m":
        return lambda x: torch.mean(x, axis=0)
    if name == "c":
        return lambda x: torch.zeros_like(x)
    raise ValueError(f"unsupported fmask: {name}")


def _create_model(args):
    if args.model != "modernTCN":
        raise ValueError("audit_baseline_structure currently supports --model modernTCN only.")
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
    )
    return model


def _shape_probe(model: torch.nn.Module, batch_x: torch.Tensor, device: torch.device):
    token_shape = {"value": None}

    def _hook(_module, inp, _out):
        token_shape["value"] = tuple(inp[0].shape)

    if not hasattr(model, "classificationhead"):
        raise RuntimeError("model has no classificationhead for token feature hook.")

    handle = model.classificationhead.register_forward_hook(_hook)
    model = model.to(device).eval()
    with torch.no_grad():
        logits = model(batch_x.to(device))
    handle.remove()
    return token_shape["value"], tuple(logits.shape)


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


def main():
    defaults = _read_tcn_defaults("tcn_pos_all.py")

    parser = argparse.ArgumentParser(description="Audit baseline structure and export fixed windows.")
    parser.add_argument("--cuda", type=int, default=int(defaults.get("cuda", 0)))
    parser.add_argument("--num_layers", type=int, default=int(defaults.get("num_layers", 24)))
    parser.add_argument("--batch_size", type=int, default=int(defaults.get("batch_size", 50)))
    parser.add_argument("--ratio", type=int, default=int(defaults.get("ratio", 2)))
    parser.add_argument("--ls", type=int, default=int(defaults.get("ls", 51)))
    parser.add_argument("--ss", type=int, default=int(defaults.get("ss", 5)))
    parser.add_argument("--dp", type=float, default=float(defaults.get("dp", 0.5)))
    parser.add_argument("--hard", type=int, default=int(defaults.get("hard", 80)))
    parser.add_argument("--rg", type=int, default=int(defaults.get("rg", 1)))
    parser.add_argument("--mix_test", action="store_true", default=bool(defaults.get("mix_test", False)))
    parser.add_argument("--learnable_emb", action="store_true", default=bool(defaults.get("learnable_emb", False)))
    parser.add_argument("--model", type=str, default=str(defaults.get("model", "modernTCN")))
    parser.add_argument("--manual", action="store_true", default=bool(defaults.get("manual", False)))
    parser.add_argument("--pri", action="store_true", default=bool(defaults.get("pri", False)))
    parser.add_argument("--fmask", type=str, default=str(defaults.get("fmask", "r")))

    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num_known_classes", type=int, default=12)
    parser.add_argument("--train_size1", type=int, default=100)
    parser.add_argument("--train_size2", type=int, default=100)
    parser.add_argument("--valid_size1", type=int, default=20)
    parser.add_argument("--valid_size2", type=int, default=50)
    parser.add_argument(
        "--targetmini_size1",
        type=int,
        default=10,
        help="Random target-mini sampling size_1 for split targetmini.",
    )
    parser.add_argument(
        "--targetmini_size2",
        type=int,
        default=100,
        help="Random target-mini sampling size_2 for split targetmini.",
    )
    parser.add_argument("--dump_windows", type=str, required=True, help="Directory to dump fixed [N,L,5] windows.")
    parser.add_argument("--with_priors", action="store_true", default=False, help="Build and dump priors in the same pass.")
    parser.add_argument("--prior_out_dir", type=str, default="", help="Directory to dump *_priors.npy when --with_priors is enabled.")
    parser.add_argument("--prior_n_jobs", type=int, default=1)
    parser.add_argument("--prior_chunk_size", type=int, default=50)
    parser.add_argument(
        "--prior_backend",
        type=str,
        default=PARALLEL_BACKEND,
        choices=["threading", "loky"],
        help="Parallel backend for prior extraction.",
    )
    parser.add_argument("--prior_umap_n_neighbors", type=int, default=30)
    parser.add_argument("--prior_umap_min_dist", type=float, default=0.1)
    parser.add_argument("--prior_umap_n_components", type=int, default=2)
    parser.add_argument("--prior_hdbscan_min_cluster_size", type=int, default=30)
    parser.add_argument("--prior_hdbscan_min_samples", type=int, default=10)
    parser.add_argument("--prior_conf_cluster_ref_size", type=int, default=64)
    parser.add_argument("--prior_density_k", type=int, default=10)
    parser.add_argument("--prior_random_state", type=int, default=3407)
    parser.add_argument(
        "--prior_max_umap_fallback_ratio",
        type=float,
        default=DEFAULT_MAX_UMAP_FALLBACK_RATIO,
        help="Quality gate threshold for fallback UMAP ratio per split.",
    )
    parser.add_argument(
        "--prior_max_hdb_fallback_ratio",
        type=float,
        default=DEFAULT_MAX_HDBSCAN_FALLBACK_RATIO,
        help="Quality gate threshold for fallback HDBSCAN ratio per split.",
    )
    parser.add_argument(
        "--prior_max_all_noise_ratio",
        type=float,
        default=DEFAULT_MAX_ALL_NOISE_RATIO,
        help="Quality gate threshold for all-noise window ratio per split.",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    mix_module = _resolve_mix_module(args.manual, args.pri)
    data_name = getattr(mix_module, "DATA_NAME", "PosAll")
    name = _build_baseline_name(args, data_name)

    with parallel_backend(PARALLEL_BACKEND):
        df_list, test_df_list = mix_module.read_dfs()
        d_train = mix_module.mix_data_gen(
            df_list,
            args.train_size1,
            args.train_size2,
            n_jobs=MIX_N_JOBS,
            if_time_reshap=True,
        )
        d_valid = mix_module.mix_data_gen(
            df_list,
            args.valid_size1,
            args.valid_size2,
            n_jobs=MIX_N_JOBS,
            if_time_reshap=True,
        )
        valid1_windows = _build_full_windows_from_df(mix_module, test_df_list[0]) if len(test_df_list) > 0 else []
        valid2_windows = _build_full_windows_from_df(mix_module, test_df_list[1]) if len(test_df_list) > 1 else []
        valid3_windows = _build_full_windows_from_df(mix_module, test_df_list[2]) if len(test_df_list) > 2 else []
        targetmini_windows = (
            mix_module.target_domain_data_gen(
                test_df_list[2],
                args.targetmini_size1,
                args.targetmini_size2,
                n_jobs=MIX_N_JOBS,
            )
            if len(test_df_list) > 2
            else []
        )

    train_inputs, train_targets = _make_data(d_train)
    valid_inputs, valid_targets = _make_data(d_valid)
    valid1_inputs, valid1_targets = _make_data(valid1_windows)
    valid2_inputs, valid2_targets = _make_data(valid2_windows)
    valid3_inputs, valid3_targets = _make_data(valid3_windows)
    targetmini_inputs, targetmini_targets = _make_data(targetmini_windows)

    dump_windows_dir = Path(args.dump_windows)
    dump_windows_dir.mkdir(parents=True, exist_ok=True)
    split_tensors = {
        "train": (train_inputs.numpy(), train_targets.numpy()),
        "valid": (valid_inputs.numpy(), valid_targets.numpy()),
        "valid1": (valid1_inputs.numpy(), valid1_targets.numpy()),
        "valid2": (valid2_inputs.numpy(), valid2_targets.numpy()),
        "valid3": (valid3_inputs.numpy(), valid3_targets.numpy()),
        "targetmini": (targetmini_inputs.numpy(), targetmini_targets.numpy()),
    }
    for split, (inputs_np, targets_np) in split_tensors.items():
        save_window_split(dump_windows_dir, split, inputs_np, targets_np)

    prior_summary = None
    prior_gate = None
    if args.with_priors:
        if not args.prior_out_dir:
            raise ValueError("--prior_out_dir is required when --with_priors is enabled.")

        ensure_prior_dependencies()
        prior_out_dir = Path(args.prior_out_dir)
        prior_out_dir.mkdir(parents=True, exist_ok=True)
        extractor_cfg = {
            "umap_n_neighbors": args.prior_umap_n_neighbors,
            "umap_min_dist": args.prior_umap_min_dist,
            "umap_n_components": args.prior_umap_n_components,
            "hdbscan_min_cluster_size": args.prior_hdbscan_min_cluster_size,
            "hdbscan_min_samples": args.prior_hdbscan_min_samples,
            "conf_cluster_ref_size": args.prior_conf_cluster_ref_size,
            "density_k": args.prior_density_k,
            "random_state": args.prior_random_state,
            "num_known_classes": args.num_known_classes,
        }
        quality_thresholds = make_quality_thresholds(
            max_umap_fallback_ratio=args.prior_max_umap_fallback_ratio,
            max_hdbscan_fallback_ratio=args.prior_max_hdb_fallback_ratio,
            max_all_noise_ratio=args.prior_max_all_noise_ratio,
        )

        prior_stats_by_split: Dict[str, Dict[str, object]] = {}
        for split, (inputs_np, _targets_np) in split_tensors.items():
            prior_stats_by_split[split] = build_and_save_priors_for_split(
                inputs=inputs_np,
                out_dir=prior_out_dir,
                split=split,
                extractor_cfg=extractor_cfg,
                n_jobs=args.prior_n_jobs,
                chunk_size=args.prior_chunk_size,
                parallel_backend=args.prior_backend,
            )
        quality_splits = {
            k: v for k, v in prior_stats_by_split.items() if k != "targetmini"
        }
        prior_gate = evaluate_prior_quality_gate(quality_splits, quality_thresholds)

        prior_summary = {
            "cache_version": CACHE_VERSION,
            "window_source": str(dump_windows_dir.resolve()),
            "seed": args.prior_random_state,
            "num_known_classes": args.num_known_classes,
            "feature_config": FEATURE_CONFIG,
            "umap_config": {
                "n_neighbors": args.prior_umap_n_neighbors,
                "min_dist": args.prior_umap_min_dist,
                "n_components": args.prior_umap_n_components,
                "random_state": args.prior_random_state,
            },
            "hdbscan_config": {
                "min_cluster_size": args.prior_hdbscan_min_cluster_size,
                "min_samples": args.prior_hdbscan_min_samples,
                "conf_cluster_ref_size": args.prior_conf_cluster_ref_size,
                "density_k": args.prior_density_k,
            },
            "extractor_config": {
                **extractor_cfg,
                "n_jobs": args.prior_n_jobs,
                "chunk_size": args.prior_chunk_size,
                "parallel_backend": args.prior_backend,
            },
            "splits": {k: {"split": k, **v} for k, v in prior_stats_by_split.items()},
            "quality_thresholds": quality_thresholds,
            "quality_gate": prior_gate,
        }
        write_meta(prior_out_dir, prior_summary, filename="meta.json")
        write_meta(prior_out_dir, prior_summary, filename="prior_cache_meta.json")
        if not prior_gate["passed"]:
            raise RuntimeError(quality_gate_error_message(prior_gate))

    dataset_cls = MyDataSet_woEmb if args.learnable_emb else MyDataSet
    train_dataset = dataset_cls(
        train_inputs,
        train_targets,
        hard=args.hard * 0.01,
        f_mask=_f_mask(args.fmask),
    )
    loader = Data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    batch_x, batch_y = next(iter(loader))

    model = _create_model(args)
    token_shape, logits_shape = _shape_probe(model, batch_x, device)

    now = datetime.datetime.now().strftime("%m%d_%H-%M")
    ckpt_template = f"saved_models/{name}_{now}_cp-{{epoch}}.pth"
    minloss_template = f"saved_models/{name}_{now}_mloss.pth"

    print("\n=== Baseline Structure Audit ===")
    print("[defaults_from_tcn_pos_all.py]")
    for k in sorted(defaults.keys()):
        print(f"  {k} = {defaults[k]}")

    print("\n[data_flow]")
    print("  source: read_dfs() -> mix_data_gen() -> make_data() -> MyDataSet() -> DataLoader")
    print(f"  train_windows = {args.train_size1} * {args.train_size2} = {train_inputs.shape[0]}")
    print(f"  valid_windows = {args.valid_size1} * {args.valid_size2} = {valid_inputs.shape[0]}")
    print(f"  valid1_windows = {valid1_inputs.shape[0]}")
    print(f"  valid2_windows = {valid2_inputs.shape[0]}")
    print(f"  valid3_windows = {valid3_inputs.shape[0]}")
    print(
        f"  targetmini_windows = {args.targetmini_size1} * {args.targetmini_size2} = {targetmini_inputs.shape[0]}"
    )
    if prior_summary is not None:
        prior_dir = Path(args.prior_out_dir).resolve()
        print(f"  priors: enabled -> {prior_dir}")
        if prior_gate is not None:
            print(f"  prior_quality_gate: {'PASS' if prior_gate['passed'] else 'FAIL'}")

    print("\n[shapes]")
    print(f"  train_inputs_all: {tuple(train_inputs.shape)}")
    print(f"  train_targets_all: {tuple(train_targets.shape)}")
    print(f"  valid_inputs_all: {tuple(valid_inputs.shape)}")
    print(f"  valid_targets_all: {tuple(valid_targets.shape)}")
    print(f"  valid1_inputs_all: {tuple(valid1_inputs.shape)}")
    print(f"  valid2_inputs_all: {tuple(valid2_inputs.shape)}")
    print(f"  valid3_inputs_all: {tuple(valid3_inputs.shape)}")
    print(f"  targetmini_inputs_all: {tuple(targetmini_inputs.shape)}")
    print(f"  one_batch_x: {tuple(batch_x.shape)}")
    print(f"  one_batch_y: {tuple(batch_y.shape)}")
    print(f"  backbone_token_feature: {token_shape}")
    print(f"  logits: {logits_shape}")

    print("\n[checkpoint_template]")
    print(f"  minloss: {minloss_template}")
    print(f"  periodic: {ckpt_template}")

    meta = {
        "created_at": datetime.datetime.now().isoformat(),
        "seed": args.seed,
        "device": str(device),
        "num_known_classes": args.num_known_classes,
        "windows_dir": str(dump_windows_dir.resolve()),
        "defaults_from_tcn": defaults,
        "audit_args": vars(args),
        "data_name": data_name,
        "name": name,
        "shapes": {
            "train_inputs_all": list(train_inputs.shape),
            "train_targets_all": list(train_targets.shape),
            "valid_inputs_all": list(valid_inputs.shape),
            "valid_targets_all": list(valid_targets.shape),
            "valid1_inputs_all": list(valid1_inputs.shape),
            "valid2_inputs_all": list(valid2_inputs.shape),
            "valid3_inputs_all": list(valid3_inputs.shape),
            "targetmini_inputs_all": list(targetmini_inputs.shape),
            "one_batch_x": list(batch_x.shape),
            "one_batch_y": list(batch_y.shape),
            "backbone_token_feature": list(token_shape) if token_shape is not None else None,
            "logits": list(logits_shape),
        },
        "checkpoint_template": {
            "minloss": minloss_template,
            "periodic": ckpt_template,
        },
        "with_priors": bool(prior_summary is not None),
        "prior_out_dir": str(Path(args.prior_out_dir).resolve()) if prior_summary is not None else None,
        "prior_export": prior_summary,
    }
    window_meta_path = dump_windows_dir / "window_meta.json"
    write_json(window_meta_path, meta)
    print(f"\nfixed windows dumped to: {dump_windows_dir.resolve()}")
    print(f"meta: {window_meta_path.resolve()}")
    if prior_summary is not None:
        print(f"priors dumped to: {Path(args.prior_out_dir).resolve()}")


if __name__ == "__main__":
    main()
