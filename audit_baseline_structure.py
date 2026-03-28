import argparse
import ast
import datetime
import importlib
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.utils.data as Data
from joblib import parallel_backend

from ModernTCN import ModernTCNnew
from my_datastes import MyDataSet, MyDataSet_woEmb
from my_tools import seed_everything
from presort_ebdsc.prior_io import save_window_split, write_json


D = 128
TAG_LEN = 12
INPUT_CHANNELS = 5
PARALLEL_BACKEND = "threading" if os.name == "nt" else "loky"
MIX_N_JOBS = 1 if os.name == "nt" else -1


def _read_tcn_defaults(path: str) -> Dict[str, object]:
    text = open(path, "r", encoding="utf-8", errors="replace").read()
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
    parser.add_argument("--train_size1", type=int, default=100)
    parser.add_argument("--train_size2", type=int, default=100)
    parser.add_argument("--valid_size1", type=int, default=20)
    parser.add_argument("--valid_size2", type=int, default=50)
    parser.add_argument("--dump_windows", type=str, required=True, help="Directory to dump fixed [N,L,5] windows.")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    mix_module = _resolve_mix_module(args.manual, args.pri)
    data_name = getattr(mix_module, "DATA_NAME", "PosAll")
    name = _build_baseline_name(args, data_name)

    with parallel_backend(PARALLEL_BACKEND):
        df_list, _test_df_list = mix_module.read_dfs()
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

    train_inputs, train_targets = _make_data(d_train)
    valid_inputs, valid_targets = _make_data(d_valid)

    os.makedirs(args.dump_windows, exist_ok=True)
    save_window_split(args.dump_windows, "train", train_inputs.numpy(), train_targets.numpy())
    save_window_split(args.dump_windows, "valid", valid_inputs.numpy(), valid_targets.numpy())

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

    print("\n[shapes]")
    print(f"  train_inputs_all: {tuple(train_inputs.shape)}")
    print(f"  train_targets_all: {tuple(train_targets.shape)}")
    print(f"  valid_inputs_all: {tuple(valid_inputs.shape)}")
    print(f"  valid_targets_all: {tuple(valid_targets.shape)}")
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
        "defaults_from_tcn": defaults,
        "audit_args": vars(args),
        "data_name": data_name,
        "name": name,
        "shapes": {
            "train_inputs_all": list(train_inputs.shape),
            "train_targets_all": list(train_targets.shape),
            "valid_inputs_all": list(valid_inputs.shape),
            "valid_targets_all": list(valid_targets.shape),
            "one_batch_x": list(batch_x.shape),
            "one_batch_y": list(batch_y.shape),
            "backbone_token_feature": list(token_shape) if token_shape is not None else None,
            "logits": list(logits_shape),
        },
        "checkpoint_template": {
            "minloss": minloss_template,
            "periodic": ckpt_template,
        },
    }
    write_json(os.path.join(args.dump_windows, "window_meta.json"), meta)
    print(f"\nfixed windows dumped to: {os.path.abspath(args.dump_windows)}")
    print(f"meta: {os.path.abspath(os.path.join(args.dump_windows, 'window_meta.json'))}")


if __name__ == "__main__":
    main()

