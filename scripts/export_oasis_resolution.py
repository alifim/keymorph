r"""Compile the OASIS resolution experiment (group A/B spacings, KM vs RKM) into a table.

Reads Learn2Reg-format eval summaries for runs trained with --oasis_group_{a,b}_spacing
and picks one eval per (model, spacing config):
  --select capped  evals of an epoch<N>_trained_model checkpoint (matched-epoch budget)
  --select best    the newest eval of a run's best_val_model checkpoint
Each pair is labelled same-resolution or cross-resolution from its subjects' groups.

Example:
    python scripts/export_oasis_resolution.py --select capped --out oasis_resolution_results_850.csv
    python scripts/export_oasis_resolution.py --select best --pairs all --out oasis_resolution_results_allpairs.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Learn2Reg 2021 case N is OASIS_{N-43} (verified against
# dataset/oasis_l2r2021/metadata/learn2reg2021_validation_mapping.json on the cluster).
CASE_TO_SUBJECT_OFFSET = 43


def assign_group(image_name, seed):
    # Same rule as dataset.oasis_dataset.assign_group (kept torch-free here).
    digest = hashlib.sha256(f"{seed}:{image_name}".encode()).digest()
    return "A" if digest[0] % 2 == 0 else "B"


def case_group(case, seed):
    return assign_group(f"OASIS_{case - CASE_TO_SUBJECT_OFFSET:04d}_0000.nii.gz", seed)


def mean_std(values):
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def paired(base, other):
    diff = [b - a for a, b in zip(base, other)]
    mean = statistics.mean(diff)
    return mean, mean / (statistics.stdev(diff) / math.sqrt(len(diff)))


def load_evals(root, select, pairs):
    chosen = {}
    wanted = "all_validation_subjects" if pairs == "all" else "official"
    pattern = f"{root}/evaluate_*_OASIS_*keypoints/__eval__*_A*_B*/eval/summary_unimodal.json"
    for path in glob.glob(pattern):
        summary = json.loads(Path(path).read_text())
        config = summary["configuration"]
        if not summary.get("complete") or not config.get("group_a_spacing"):
            continue
        if config.get("pairs", "official") != wanted:
            continue
        checkpoint = Path(config["checkpoint"]).name
        if (select == "capped") != checkpoint.startswith("epoch"):
            continue
        key = (config["model"], tuple(config["group_a_spacing"]), tuple(config["group_b_spacing"]))
        eval_job = int(Path(path).parents[1].name.rsplit("_", 1)[1])
        if key not in chosen or eval_job > chosen[key][0]:
            chosen[key] = (eval_job, summary)
    return {key: summary for key, (_, summary) in chosen.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=REPO_ROOT / "experiments_JSON" / "experiments_JSON")
    parser.add_argument("--select", choices=["capped", "best"], required=True)
    parser.add_argument("--pairs", choices=["official", "all"], default="official",
                        help="official: the 19 Learn2Reg pairs; all: every ordered pair of the validation subjects")
    parser.add_argument("--out", type=Path, default=Path.cwd() / "oasis_resolution_results.csv")
    args = parser.parse_args(argv)

    evals = load_evals(args.experiments_root, args.select, args.pairs)
    if not evals:
        raise SystemExit(f"No complete evals found for --select {args.select} --pairs {args.pairs}")
    configs = sorted({key[1:] for key in evals}, key=lambda c: max(c[0] + c[1]))
    rows = []
    for model in ("KM", "RKM"):
        for spacing_a, spacing_b in configs:
            summary = evals.get((model, spacing_a, spacing_b))
            if summary is None:
                print(f"MISSING: {model} {spacing_a}/{spacing_b}")
                continue
            seed = summary["configuration"].get("group_seed") or 23
            cases = summary["cases"]
            same = [c["DiceCoefficient"] for c in cases if case_group(c["fixed"], seed) == case_group(c["moving"], seed)]
            cross = [c["DiceCoefficient"] for c in cases if case_group(c["fixed"], seed) != case_group(c["moving"], seed)]
            run = Path(summary["configuration"]["checkpoint"]).parents[1].name.rsplit("_", 1)[1]
            rows.append({
                "Model": model,
                "Group A spacing": "x".join(f"{v:g}" for v in spacing_a),
                "Group B spacing": "x".join(f"{v:g}" for v in spacing_b),
                "Checkpoint": Path(summary["configuration"]["checkpoint"]).name,
                "Train run": run,
                "Pairs": len(cases),
                "Dice (all)": mean_std([c["DiceCoefficient"] for c in cases]),
                f"Dice same-res ({len(same)})": mean_std(same),
                f"Dice cross-res ({len(cross)})": mean_std(cross),
                "Hausdorff95": mean_std([c["HausdorffDistance95"] for c in cases]),
                "SDlogJ": mean_std([c["LogJacDetStd"] for c in cases]),
            })

    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("  ".join(f"{row[k]}" for k in row))
    print(f"\nWrote {len(rows)} rows to {args.out}")

    dice = {key: [c["DiceCoefficient"] for c in s["cases"]] for key, s in evals.items()}
    base_cfg = configs[0]
    print("\nRKM - KM, paired over the same pairs:")
    for cfg in configs:
        if ("KM", *cfg) in dice and ("RKM", *cfg) in dice:
            mean, t = paired(dice[("KM", *cfg)], dice[("RKM", *cfg)])
            print(f"  {cfg}: {mean:+.4f}  t={t:+.1f}")
    print(f"\nChange vs {base_cfg}, paired:")
    for model in ("KM", "RKM"):
        for cfg in configs[1:]:
            if (model, *base_cfg) in dice and (model, *cfg) in dice:
                mean, t = paired(dice[(model, *base_cfg)], dice[(model, *cfg)])
                print(f"  {model} {cfg}: {mean:+.4f}  t={t:+.1f}")
    print("\nRKM drop minus KM drop (positive = RKM degrades less):")
    for cfg in configs[1:]:
        keys = [("KM", *base_cfg), ("KM", *cfg), ("RKM", *base_cfg), ("RKM", *cfg)]
        if all(k in dice for k in keys):
            km0, km1, r0, r1 = (dice[k] for k in keys)
            diff = [(c - b) - (y - x) for x, y, b, c in zip(km0, km1, r0, r1)]
            mean = statistics.mean(diff)
            print(f"  {cfg}: {mean:+.4f}  t={mean / (statistics.stdev(diff) / math.sqrt(len(diff))):+.1f}")


if __name__ == "__main__":
    main()
