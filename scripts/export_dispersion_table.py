r"""Export a keypoints x dispersion results table to CSV, for ADNI or AbdominalMRI.

Reuses scripts/compile_dispersion_results.py's scanning/resolution logic
and extracts the (dataset, loss_fn in {baseline, baseline+dispersion},
aug_strategy=baseline, transform_type=affine) slice -- the one matching the
reference table (Key Points x Lambda Dispersion -> Hard Dice / Soft Dice /
SSIM / MSE / Hausdorff, :affine variant) -- writing one row per keypoints x
dispersion combination, including rows for combinations with no data yet
(e.g. keypoints 256/512) so gaps are visible directly in the file.

Example:
    python scripts/export_dispersion_table.py --dataset ADNI
    python scripts/export_dispersion_table.py --dataset AbdominalMRI --out abdominal_dispersion_results.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from compile_dispersion_results import KEYPOINT_ORDER, REPO_ROOT, collect_runs, group_runs

DISPERSION_ORDER = [None, 0.1, 0.5, 1.0]
METRIC_COLUMNS = [
    ("harddice", "Hard Dice"),
    ("softdice", "Soft Dice"),
    ("ssim", "SSIM"),
    ("mse", "MSE"),
    ("hausd", "Hausdorff"),
]
VARIANT = "affine"

# Per-dataset baseline loss (no dispersion term) and its dispersion-ablation counterpart.
BASELINE_LOSS = {"ADNI": "dice", "AbdominalMRI": "dice+ssim"}
DISPERSION_LOSS = {"ADNI": "dice+dispersion", "AbdominalMRI": "dice+ssim+dispersion"}
DEFAULT_OUT = {"ADNI": "adni_dispersion_results.csv", "AbdominalMRI": "abdominal_dispersion_results.csv"}


def dispersion_label(value) -> str:
    return "—" if value is None else (str(int(value)) if value == int(value) else str(value))


def mean_std(values: list[float]) -> str:
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["ADNI", "AbdominalMRI"], required=True)
    parser.add_argument("--experiments-root", type=Path, default=REPO_ROOT / "experiments_JSON" / "experiments_JSON")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    experiments_root = args.experiments_root.expanduser().resolve(strict=False)
    out_path = args.out or (Path.cwd() / DEFAULT_OUT[args.dataset])

    if not experiments_root.is_dir():
        raise SystemExit(f"Experiments directory not found: {experiments_root}")

    runs, _mismatches, stale_runs, _scanned, _skipped = collect_runs(experiments_root, log=print)
    if stale_runs:
        print(f"\nNote: {len(stale_runs)} eval(s) excluded as stale (checkpoint superseded by a "
              f"resumed training run) -- see scripts/compile_dispersion_results.py for details.")
    groups = group_runs(runs)

    baseline_loss = BASELINE_LOSS[args.dataset]
    dispersion_loss = DISPERSION_LOSS[args.dataset]
    cells = {}
    for (dataset, loss_fn, aug_strategy, transform_type), group_cells in groups.items():
        if dataset != args.dataset or aug_strategy != "baseline" or transform_type != "affine":
            continue
        if loss_fn not in (baseline_loss, dispersion_loss):
            continue
        cells.update(group_cells)

    header = ["Key Points", "Lambda Dispersion"] + [name for _, name in METRIC_COLUMNS]
    rows = []
    for keypoints in KEYPOINT_ORDER:
        for dispersion in DISPERSION_ORDER:
            entry = cells.get((keypoints, dispersion))
            row = [keypoints, dispersion_label(dispersion)]
            for metric_key, _ in METRIC_COLUMNS:
                values = entry["metrics"].get((metric_key, VARIANT)) if entry else None
                row.append(mean_std(values) if values else "MISSING")
            rows.append(row)

    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} row(s) to {out_path}")
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))


if __name__ == "__main__":
    main()
