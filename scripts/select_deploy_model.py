import argparse
import json
from pathlib import Path
from typing import Dict, Tuple


def _load_json(path: str) -> Dict[str, object]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"json file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"json root must be object: {p}")
    return data


def _final_report(payload: Dict[str, object]) -> Dict[str, object]:
    fr = payload.get("final_report")
    if isinstance(fr, dict):
        return fr
    return payload


def _metric_pair(split_payload: Dict[str, object]) -> Tuple[float, float]:
    present = float(split_payload.get("present_macro_f1", split_payload.get("macro_f1", 0.0)))
    all12 = float(split_payload.get("macro_f1", 0.0))
    return present, all12


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select deploy candidate between baseline and two-stage with non-degradation guard.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--baseline_report", type=str, required=True)
    parser.add_argument("--two_stage_report", type=str, required=True)
    parser.add_argument("--out", type=str, default="logs/deploy_decision.json")
    parser.add_argument("--all12_guard_margin", type=float, default=0.2)
    args = parser.parse_args()

    baseline = _final_report(_load_json(args.baseline_report))
    two_stage = _final_report(_load_json(args.two_stage_report))

    per_split = {}
    all_present_ok = True
    all_guard_ok = True
    for split in ("valid1", "valid2", "valid3"):
        if split not in baseline or split not in two_stage:
            raise ValueError(f"missing split in report: {split}")
        b_present, b_all12 = _metric_pair(baseline[split])
        t_present, t_all12 = _metric_pair(two_stage[split])
        present_ok = bool(t_present >= b_present)
        guard_ok = bool(t_all12 >= (b_all12 - float(args.all12_guard_margin)))
        all_present_ok = all_present_ok and present_ok
        all_guard_ok = all_guard_ok and guard_ok
        per_split[split] = {
            "baseline_present_macro_f1": b_present,
            "two_stage_present_macro_f1": t_present,
            "delta_present_macro_f1": float(t_present - b_present),
            "baseline_macro_f1_all12": b_all12,
            "two_stage_macro_f1_all12": t_all12,
            "delta_macro_f1_all12": float(t_all12 - b_all12),
            "present_non_degrade_pass": float(present_ok),
            "all12_guard_pass": float(guard_ok),
        }

    choose_two_stage = bool(all_present_ok and all_guard_ok)
    decision = {
        "policy": {
            "present_non_degrade_required": True,
            "all12_guard_margin": float(args.all12_guard_margin),
        },
        "inputs": {
            "baseline_report": str(Path(args.baseline_report).resolve()),
            "two_stage_report": str(Path(args.two_stage_report).resolve()),
        },
        "result": {
            "deploy": "two_stage" if choose_two_stage else "baseline",
            "present_non_degrade_pass": float(all_present_ok),
            "all12_guard_pass": float(all_guard_ok),
        },
        "per_split": per_split,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(decision, f, ensure_ascii=False, indent=2)

    print(
        f"deploy_decision={decision['result']['deploy']} "
        f"present_pass={int(all_present_ok)} guard_pass={int(all_guard_ok)}"
    )
    print(f"decision_json={out.resolve()}")


if __name__ == "__main__":
    main()
