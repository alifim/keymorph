r"""Compile ADNI/AbdominalMRI eval results into keypoints x dispersion tables.

Walks a locally-extracted experiments bundle (see collect_evaluate_json.py)
for ADNI/AbdominalMRI evaluation runs, resolves each eval's true training
hyperparameters by following its load_path to the train run it actually
loaded (the eval's own recorded args can be wrong -- see README/plan notes),
aggregates eval/summary_unimodal.json metrics per run, and reports:

  - a keypoints x dispersion table per (dataset, loss_fn, aug_strategy,
    transform_type) group
  - which (dataset, keypoints, dispersion, ...) combinations are missing
  - any eval whose own args disagree with its resolved train run's args

Example:
    python scripts/compile_dispersion_results.py
    python scripts/compile_dispersion_results.py --experiments-root experiments_JSON/experiments_JSON
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
KEYPOINT_ORDER = [64, 128, 256, 512]
MATCH_FIELDS = ("num_keypoints", "loss_fn", "transform_type", "aug_strategy", "lambda_dispersion")


def classify_dataset(top_level_folder_name: str) -> str | None:
    lower = top_level_folder_name.lower()
    if "adni" in lower:
        return "ADNI"
    if "abdominal" in lower:
        return "AbdominalMRI"
    return None


def load_args(path: Path) -> dict | None:
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def resolve_train_dir(load_path: str, local_experiments_root: Path) -> Path | None:
    marker = "experiments/"
    normalized = load_path.replace("\\", "/")
    idx = normalized.find(marker)
    if idx == -1 or (idx != 0 and normalized[idx - 1] != "/"):
        return None
    rest = normalized[idx + len(marker):]
    checkpoint = local_experiments_root / rest
    return checkpoint.parent.parent


def summary_metrics(summary_path: Path) -> dict[tuple[str, str], list[float]] | None:
    data = load_args(summary_path)
    if not isinstance(data, dict):
        return None
    if not any(isinstance(v, list) and v for v in data.values()):
        return None
    metrics = {}
    for key, values in data.items():
        if not isinstance(values, list) or not values:
            continue
        parts = key.split(":")
        if len(parts) < 2:
            continue
        metric_name, variant = parts[0], parts[-1]
        metrics[(metric_name, variant)] = list(values)
    return metrics


def discover_eval_dirs(experiments_root: Path):
    for current, _dirs, files in os.walk(experiments_root):
        if "args.json" not in files:
            continue
        current_path = Path(current)
        args = load_args(current_path / "args.json")
        if args is None or args.get("run_mode") != "eval":
            continue
        top_level_folder_name = current_path.relative_to(experiments_root).parts[0]
        dataset = classify_dataset(top_level_folder_name)
        if dataset is None:
            continue
        yield dataset, current_path, args


def fmt(value) -> str:
    return "—" if value is None else str(value)


def mean_std(values: list[float]) -> str:
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def build_resume_map(experiments_root: Path) -> dict[Path, list[Path]]:
    """Map a train run directory -> the run(s) that resumed training from its checkpoint.

    A train run whose checkpoint was later resumed is superseded: its checkpoint
    reflects an interrupted/earlier training state, not the final model.
    """
    resume_map = {}
    for current, _dirs, files in os.walk(experiments_root):
        if "args.json" not in files:
            continue
        current_path = Path(current)
        args = load_args(current_path / "args.json")
        if args is None or not args.get("resume"):
            continue
        resumed_from = resolve_train_dir(str(args.get("load_path", "")), experiments_root)
        if resumed_from is None:
            continue
        resume_map.setdefault(resumed_from, []).append(current_path)
    return resume_map


def collect_runs(experiments_root: Path, log=lambda msg: None):
    """Scan experiments_root and return (runs, mismatches, stale_runs, scanned, skipped_incomplete).

    `runs` maps (dataset, loss_fn, aug_strategy, transform_type, num_keypoints,
    dispersion) -> {"metrics", "mtime", "eval_dir", "train_dir", "source"}, using
    each eval's resolved train run as the source of truth for hyperparameters
    (see module docstring).

    `stale_runs` lists evals whose checkpoint was superseded by a later resumed
    training run (see `build_resume_map`) -- these are excluded from `runs`
    since they reflect an undertrained snapshot, not the final model.
    """
    resume_map = build_resume_map(experiments_root)

    runs = {}
    mismatches = []
    stale_runs = []
    scanned = 0
    skipped_incomplete = 0

    for dataset, eval_dir, eval_args in discover_eval_dirs(experiments_root):
        scanned += 1
        log(f"[{scanned}] scanning {dataset}: {eval_dir.relative_to(experiments_root)}")

        summary_path = eval_dir / "eval" / "summary_unimodal.json"
        metrics = summary_metrics(summary_path)
        if metrics is None:
            skipped_incomplete += 1
            continue

        load_path = str(eval_args.get("load_path", ""))
        train_dir = resolve_train_dir(load_path, experiments_root)
        train_args = load_args(train_dir / "args.json") if train_dir else None

        if train_dir is not None and train_dir in resume_map:
            stale_runs.append({
                "eval_dir": eval_dir,
                "stale_train_dir": train_dir,
                "resumed_by": resume_map[train_dir],
            })
            continue

        effective = train_args if train_args is not None else eval_args
        source = "train" if train_args is not None else "eval (train unresolved)"

        if train_args is not None:
            for field in MATCH_FIELDS:
                if eval_args.get(field) != train_args.get(field):
                    mismatches.append({
                        "eval_dir": eval_dir,
                        "field": field,
                        "eval_value": eval_args.get(field),
                        "train_value": train_args.get(field),
                    })

        loss_fn = effective.get("loss_fn")
        # --aug_strategy defaults to "baseline" (scripts/run.py); older runs predating
        # the flag simply have it absent, not meaningfully different from "baseline".
        aug_strategy = effective.get("aug_strategy") or "baseline"
        # --lambda_dispersion defaults to 0.5 regardless of whether the loss even uses
        # a dispersion term, so it's only a meaningful axis when loss_fn opts into it.
        dispersion = effective.get("lambda_dispersion") if "dispersion" in str(loss_fn) else None

        key = (
            dataset,
            loss_fn,
            aug_strategy,
            effective.get("transform_type"),
            effective.get("num_keypoints"),
            dispersion,
        )
        mtime = summary_path.stat().st_mtime
        existing = runs.get(key)
        if existing is not None and existing["mtime"] >= mtime:
            continue
        runs[key] = {
            "metrics": metrics,
            "mtime": mtime,
            "eval_dir": eval_dir,
            "train_dir": train_dir,
            "source": source,
        }

    return runs, mismatches, stale_runs, scanned, skipped_incomplete


def group_runs(runs: dict):
    """(dataset, loss_fn, aug_strategy, transform_type) -> {(keypoints, dispersion): entry}"""
    groups = {}
    for (dataset, loss_fn, aug_strategy, transform_type, keypoints, dispersion), entry in runs.items():
        group_key = (dataset, loss_fn, aug_strategy, transform_type)
        groups.setdefault(group_key, {})[(keypoints, dispersion)] = entry
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=REPO_ROOT / "experiments_JSON" / "experiments_JSON")
    args = parser.parse_args(argv)
    experiments_root = args.experiments_root.expanduser().resolve(strict=False)

    if not experiments_root.is_dir():
        raise SystemExit(f"Experiments directory not found: {experiments_root}")

    runs, mismatches, stale_runs, scanned, skipped_incomplete = collect_runs(experiments_root, log=print)

    print(f"\nScanned {scanned} eval run(s); {skipped_incomplete} incomplete (no summary), "
          f"{len(stale_runs)} stale (superseded checkpoint), "
          f"{len(runs)} completed+deduped kept.\n")

    groups = group_runs(runs)

    print("=" * 100)
    print("COMPILED TABLES")
    print("=" * 100)
    for group_key in sorted(groups, key=lambda k: (k[0] or "", k[1] or "", k[2] or "", k[3] or "")):
        dataset, loss_fn, aug_strategy, transform_type = group_key
        cells = groups[group_key]
        dispersions = sorted({d for _, d in cells if d is not None}, key=lambda v: float(v))
        has_no_dispersion = any(d is None for _, d in cells)
        columns = ([None] if has_no_dispersion else []) + dispersions

        print(f"\n--- {dataset} | loss_fn={fmt(loss_fn)} | aug_strategy={fmt(aug_strategy)} "
              f"| transform_type={fmt(transform_type)} ---")
        for keypoints in KEYPOINT_ORDER:
            any_present = any((keypoints, col) in cells for col in columns)
            if not any_present and not any(k == keypoints for k, _ in cells):
                continue
            for col in columns:
                entry = cells.get((keypoints, col))
                label = f"keypoints={keypoints} dispersion={fmt(col)}"
                if entry is None:
                    print(f"  {label}: MISSING")
                    continue
                metric_strs = []
                for (metric_name, variant), values in sorted(entry["metrics"].items()):
                    metric_strs.append(f"{metric_name}:{variant}={mean_std(values)}")
                print(f"  {label} [{entry['source']}, n={len(next(iter(entry['metrics'].values())))}]:")
                for s in metric_strs:
                    print(f"      {s}")

    print("\n" + "=" * 100)
    print("MISSING KEYPOINTS (within groups that have at least one keypoints value)")
    print("=" * 100)
    any_missing = False
    for group_key in sorted(groups, key=lambda k: (k[0] or "", k[1] or "", k[2] or "", k[3] or "")):
        dataset, loss_fn, aug_strategy, transform_type = group_key
        cells = groups[group_key]
        dispersions = sorted({d for _, d in cells}, key=lambda v: (v is None, float(v) if v is not None else 0))
        for dispersion in dispersions:
            present = {k for k, d in cells if d == dispersion}
            missing = [kp for kp in KEYPOINT_ORDER if kp not in present]
            if missing:
                any_missing = True
                print(f"  {dataset} | loss_fn={fmt(loss_fn)} | aug_strategy={fmt(aug_strategy)} "
                      f"| transform_type={fmt(transform_type)} | dispersion={fmt(dispersion)} "
                      f"-> missing keypoints: {missing}")
    if not any_missing:
        print("  none")

    print("\n" + "=" * 100)
    print("NEEDS RE-EVAL (checkpoint superseded by a resumed training run -- excluded from tables above)")
    print("=" * 100)
    if not stale_runs:
        print("  none")
    for s in stale_runs:
        print(f"  {s['eval_dir'].relative_to(experiments_root)}")
        print(f"      stale checkpoint from: {s['stale_train_dir'].relative_to(experiments_root)}")
        for resumer in s["resumed_by"]:
            print(f"      re-evaluate against: {resumer.relative_to(experiments_root)}")

    print("\n" + "=" * 100)
    print("FLAGGED MISMATCHES (eval's own args vs resolved train run's args)")
    print("=" * 100)
    if not mismatches:
        print("  none")
    for m in mismatches:
        print(f"  {m['eval_dir'].relative_to(experiments_root)}")
        print(f"      {m['field']}: eval={fmt(m['eval_value'])}  train={fmt(m['train_value'])}")


if __name__ == "__main__":
    main()
