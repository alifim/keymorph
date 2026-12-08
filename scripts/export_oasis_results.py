r"""Export the OASIS KM-vs-RKM comparison to CSV.

OASIS evals use the official Learn2Reg2021 Task 3 benchmark protocol, whose
eval/summary_unimodal.json has a different shape than ADNI/AbdominalMRI's
(see compile_dispersion_results.py): pre-aggregated {"mean", "std", "30"}
per metric (DiceCoefficient, HausdorffDistance95, LogJacDetStd) plus a
"configuration" dict and a "complete" flag, rather than per-pair metric
lists. There's also no keypoints/dispersion sweep for OASIS -- just a
single KM (baseline) vs RKM (this project's method) comparison at
keypoints=64, so this is a small dedicated script rather than a case in
the general dispersion-table tooling.

Example:
    python scripts/export_oasis_results.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METRIC_COLUMNS = [
    ("DiceCoefficient", "Dice"),
    ("HausdorffDistance95", "Hausdorff95"),
    ("LogJacDetStd", "SDlogJ"),
]


def load_json(path: Path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def discover_oasis_summaries(experiments_root: Path):
    """Yield (model, summary_path, summary_dict) for completed OASIS evals."""
    for current, _dirs, files in os.walk(experiments_root):
        if "summary_unimodal.json" not in files:
            continue
        current_path = Path(current)
        if current_path.name != "eval":
            continue
        if "oasis" not in str(current_path).lower():
            continue
        summary = load_json(current_path / "summary_unimodal.json")
        if summary is None or not summary.get("complete"):
            continue
        model = summary.get("configuration", {}).get("model")
        if model not in ("KM", "RKM"):
            continue
        yield model, current_path, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=REPO_ROOT / "experiments_JSON" / "experiments_JSON")
    parser.add_argument("--out", type=Path, default=Path.cwd() / "oasis_results.csv")
    args = parser.parse_args(argv)
    experiments_root = args.experiments_root.expanduser().resolve(strict=False)

    if not experiments_root.is_dir():
        raise SystemExit(f"Experiments directory not found: {experiments_root}")

    rows_by_model = {}
    for model, summary_dir, summary in discover_oasis_summaries(experiments_root):
        print(f"found completed {model} eval: {summary_dir.relative_to(experiments_root)}")
        config = summary["configuration"]
        row = {
            "Model": model,
            "Key Points": config.get("num_keypoints"),
            "Loss": config.get("loss_fn"),
            "Transform": config.get("transform_type"),
            "Pairs": summary.get("evaluated_pairs"),
        }
        for metric_key, label in METRIC_COLUMNS:
            agg = summary.get("aggregates", {}).get(metric_key, {})
            row[label] = f"{agg['mean']:.4f} ± {agg['std']:.4f}" if "mean" in agg else "MISSING"
        rows_by_model[model] = row

    header = ["Model", "Key Points", "Loss", "Transform", "Pairs"] + [label for _, label in METRIC_COLUMNS]
    rows = [rows_by_model[m] for m in ("KM", "RKM") if m in rows_by_model]
    for m in ("KM", "RKM"):
        if m not in rows_by_model:
            print(f"\nMISSING: no completed {m} OASIS eval found")

    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} row(s) to {args.out}")
    widths = [max(len(str(r.get(h, ""))) for r in [dict(zip(header, header))] + rows) for h in header]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(str(row.get(h, "")).ljust(w) for h, w in zip(header, widths)))


if __name__ == "__main__":
    main()
