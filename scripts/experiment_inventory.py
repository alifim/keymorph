r"""Show pretraining, training, and evaluation lineage from saved args.json files.

Example:
    python scripts/experiment_inventory.py \
        --data-path dataset/adni_lowest_10_percent_pairs.csv \
        --keypoints 64 128 256 \
        --loss-fn dice dice+dispersion \
        --transform-type tps_uniform \
        --aug-strategy baseline
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "data_path",
    "loss_fn",
    "num_keypoints",
    "transform_type",
    "lambda_dispersion",
    "aug_strategy",
)
SKIP_DIRECTORIES = {"checkpoints", "train_img", "eval", "__pycache__"}


@dataclass(frozen=True)
class Run:
    directory: Path
    args: dict


@dataclass(frozen=True)
class Entry:
    pretrain: Run | None
    pretrain_checkpoint: Path | None
    train: Run | None
    train_checkpoint: Path | None
    evaluation: Run | None
    summary: Path | None
    status: str
    differences: tuple[str, ...]
    metadata_gaps: tuple[str, ...]


def absolute_path(value, base=REPO_ROOT):
    """Resolve recorded relative paths against this repository's root."""
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve(strict=False)


def read_manifest(directory, cache, warnings):
    directory = directory.resolve(strict=False)
    if directory in cache:
        return cache[directory]

    args_path = directory / "args.json"
    try:
        with args_path.open(encoding="utf-8") as handle:
            args = json.load(handle)
        if not isinstance(args, dict):
            raise ValueError("expected a JSON object")
    except (OSError, ValueError) as exc:
        warnings.add(f"Cannot read {args_path}: {exc}")
        cache[directory] = None
        return None

    run = Run(directory, args)
    cache[directory] = run
    return run


def scan_runs(root, cache, warnings):
    runs = {"pretrain": [], "train": [], "eval": []}
    for current, directories, files in os.walk(root):
        directories[:] = [name for name in directories if name not in SKIP_DIRECTORIES]
        if "args.json" not in files:
            continue
        run = read_manifest(Path(current), cache, warnings)
        if run is None:
            continue
        mode = run.args.get("run_mode")
        if mode in runs:
            runs[mode].append(run)
        else:
            warnings.add(f"Unknown run_mode in {run.directory / 'args.json'}: {mode!r}")
    for group in runs.values():
        group.sort(key=lambda run: str(run.directory))
    return runs


def checkpoint_source(checkpoint, cache, warnings):
    if checkpoint is None:
        return None
    return read_manifest(checkpoint.parent.parent, cache, warnings)


def find_pretrain(train, cache, warnings):
    """Follow load_path through resumed training runs to a pretraining run."""
    if train is None:
        return None, None
    checkpoint = absolute_path(train.args.get("load_path"))
    seen = {train.directory}
    while checkpoint is not None:
        source = checkpoint_source(checkpoint, cache, warnings)
        if source is None:
            return None, checkpoint
        if source.directory in seen:
            warnings.add(f"Cycle in load_path chain starting at {train.directory}")
            return None, checkpoint
        seen.add(source.directory)
        mode = source.args.get("run_mode")
        if mode == "pretrain":
            return source, checkpoint
        if mode != "train":
            warnings.add(f"Expected pretrain/train source at {source.directory}; found {mode!r}")
            return None, checkpoint
        checkpoint = absolute_path(source.args.get("load_path"))
    return None, None


def comparable_value(field, value):
    if value is None:
        return None
    if field == "data_path":
        return absolute_path(value)
    if field == "num_keypoints":
        return int(value)
    if field == "lambda_dispersion":
        return float(value)
    return value


def setting_differences(train, evaluation):
    if train is None or evaluation is None:
        return (), ()
    differences = []
    gaps = []
    for field in FIELDS:
        train_value = train.args.get(field)
        eval_value = evaluation.args.get(field)
        if train_value is None or eval_value is None:
            if train_value != eval_value:
                gaps.append(field)
        elif comparable_value(field, train_value) != comparable_value(field, eval_value):
            differences.append(field)
    return tuple(differences), tuple(gaps)


def summary_status(evaluation):
    if evaluation is None:
        return "no evaluation", None
    summary = evaluation.directory / "eval" / "summary_unimodal.json"
    if not summary.is_file():
        return "incomplete evaluation", summary
    try:
        with summary.open(encoding="utf-8") as handle:
            metrics = json.load(handle)
        if isinstance(metrics, dict) and metrics.get("complete") is False:
            return "incomplete evaluation", summary
        if not isinstance(metrics, dict) or not any(
            isinstance(values, list) and values for values in metrics.values()
        ):
            return "empty evaluation", summary
    except (OSError, ValueError):
        return "invalid evaluation", summary
    return "completed evaluation", summary


def matches(run, args):
    if run is None:
        return False
    saved = run.args
    if args.data_path is not None and comparable_value("data_path", saved.get("data_path")) != args.data_path:
        return False
    if args.keypoints and saved.get("num_keypoints") not in args.keypoints:
        return False
    if args.loss_fn is not None and saved.get("loss_fn") not in args.loss_fn:
        return False
    if args.transform_type is not None and saved.get("transform_type") != args.transform_type:
        return False
    if args.aug_strategy is not None and saved.get("aug_strategy") not in args.aug_strategy:
        return False
    if args.lambda_dispersion is not None and "dispersion" in str(saved.get("loss_fn", "")):
        if comparable_value("lambda_dispersion", saved.get("lambda_dispersion")) != args.lambda_dispersion:
            return False
    return True


def make_entry(train, evaluation, cache, warnings):
    pretrain, pretrain_checkpoint = find_pretrain(train, cache, warnings)
    train_checkpoint = absolute_path(evaluation.args.get("load_path")) if evaluation else None
    status, summary = summary_status(evaluation)
    differences, gaps = setting_differences(train, evaluation)
    return Entry(
        pretrain, pretrain_checkpoint, train, train_checkpoint,
        evaluation, summary, status, differences, gaps,
    )


def build_entries(runs, filters, cache, warnings):
    evaluations_by_train = {}
    trains_by_directory = {run.directory: run for run in runs["train"]}
    orphans = []
    for evaluation in runs["eval"]:
        checkpoint = absolute_path(evaluation.args.get("load_path"))
        train = checkpoint_source(checkpoint, cache, warnings)
        if train is not None and train.args.get("run_mode") == "train":
            trains_by_directory.setdefault(train.directory, train)
            evaluations_by_train.setdefault(train.directory, []).append(evaluation)
        else:
            orphans.append(evaluation)

    entries = []
    for train in sorted(trains_by_directory.values(), key=lambda run: str(run.directory)):
        if not matches(train, filters):
            continue
        evaluations = [
            evaluation for evaluation in evaluations_by_train.get(train.directory, [])
            if filters.data_path is None or comparable_value(
                "data_path", evaluation.args.get("data_path")
            ) == filters.data_path
        ]
        if evaluations:
            entries.extend(make_entry(train, evaluation, cache, warnings) for evaluation in evaluations)
        else:
            entries.append(make_entry(train, None, cache, warnings))

    # Preserve evaluative evidence even when its training args.json is unavailable.
    for evaluation in orphans:
        if matches(evaluation, filters):
            entry = make_entry(None, evaluation, cache, warnings)
            entries.append(Entry(
                entry.pretrain, entry.pretrain_checkpoint, entry.train,
                entry.train_checkpoint, entry.evaluation, entry.summary,
                f"unverified training; {entry.status}", entry.differences,
                entry.metadata_gaps,
            ))

    entries.sort(key=lambda entry: (
        keypoint_count(entry) or -1,
        str(entry.train.directory if entry.train else ""),
        str(entry.evaluation.directory if entry.evaluation else ""),
    ))
    return entries


def keypoint_count(entry):
    run = entry.train or entry.evaluation
    return run.args.get("num_keypoints") if run else None


def display(value):
    if value is None:
        return "unknown"
    return str(value)


def print_run(label, run, checkpoint):
    print(f"  {label}: {run.directory if run else 'unknown'}")
    print(f"    checkpoint: {checkpoint if checkpoint else 'unknown'}")
    if checkpoint is not None:
        print(f"    checkpoint exists: {checkpoint.is_file()}")
    for field in FIELDS:
        print(f"    {field}: {display(run.args.get(field)) if run else 'unknown'}")


def print_report(entries, filters):
    keypoints_values = sorted(set(filters.keypoints or ()) | {
        keypoint_count(entry) for entry in entries if keypoint_count(entry) is not None
    })
    for keypoints in keypoints_values:
        keypoint_entries = [entry for entry in entries if keypoint_count(entry) == keypoints]
        losses = filters.loss_fn or sorted({
            (entry.train or entry.evaluation).args.get("loss_fn") for entry in keypoint_entries
        })
        if not losses:
            print(f"\n{keypoints} keypoints: 0 matching lineages")
            continue
        for loss_fn in losses:
            group = [entry for entry in keypoint_entries if
                     (entry.train or entry.evaluation).args.get("loss_fn") == loss_fn]
            completed = sum(entry.status.endswith("completed evaluation") for entry in group)
            print(f"\n{keypoints} keypoints / {loss_fn}: "
                  f"{len(group)} matching lineage(s), {completed} completed evaluation(s)")
            for number, entry in enumerate(group, 1):
                print(f"\n{number}. {entry.status}")
                print_run("Pretrain", entry.pretrain, entry.pretrain_checkpoint)
                print_run("Train", entry.train, entry.train_checkpoint)
                print_run("Eval", entry.evaluation, entry.train_checkpoint)
                print(f"  Eval summary: {entry.summary if entry.summary else 'unknown'}")
                if entry.differences:
                    print(f"  Train/eval differences: {', '.join(entry.differences)}")
                if entry.metadata_gaps:
                    print(f"  Train/eval metadata gaps: {', '.join(entry.metadata_gaps)}")
    if not keypoints_values:
        print("No matching runs.")


def csv_row(entry):
    row = {
        "status": entry.status,
        "train_eval_differences": ",".join(entry.differences),
        "train_eval_metadata_gaps": ",".join(entry.metadata_gaps),
        "eval_summary": str(entry.summary) if entry.summary else "",
    }
    for label, run, checkpoint in (
        ("pretrain", entry.pretrain, entry.pretrain_checkpoint),
        ("train", entry.train, entry.train_checkpoint),
        ("eval", entry.evaluation, entry.train_checkpoint),
    ):
        row[f"{label}_path"] = str(run.directory) if run else ""
        row[f"{label}_checkpoint"] = str(checkpoint) if checkpoint else ""
        row[f"{label}_checkpoint_exists"] = checkpoint.is_file() if checkpoint else ""
        for field in FIELDS:
            value = run.args.get(field) if run else None
            row[f"{label}_{field}"] = value if value is not None else "unknown"
    return row


def write_csv(entries, path):
    columns = ["status", "train_eval_differences", "train_eval_metadata_gaps", "eval_summary"]
    for stage in ("pretrain", "train", "eval"):
        columns.extend((f"{stage}_path", f"{stage}_checkpoint", f"{stage}_checkpoint_exists"))
        columns.extend(f"{stage}_{field}" for field in FIELDS)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_row(entry) for entry in entries)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments-root", type=Path, default=REPO_ROOT / "experiments")
    parser.add_argument("--data-path", type=Path, help="Exact dataset CSV path (relative to repository root)")
    parser.add_argument("--keypoints", type=int, nargs="+", help="Training keypoint counts to include")
    parser.add_argument("--loss-fn", nargs="+", help="One or more exact training loss functions")
    parser.add_argument("--transform-type", help="Exact training transform type")
    parser.add_argument("--aug-strategy", nargs="+", help="One or more exact training augmentation strategies")
    parser.add_argument("--lambda-dispersion", type=float, help="Filter dispersion losses by weight; retain baselines")
    parser.add_argument("--csv", type=Path, help="Optional output CSV path")
    args = parser.parse_args()
    args.experiments_root = args.experiments_root.expanduser().resolve(strict=False)
    if args.data_path is not None:
        args.data_path = absolute_path(args.data_path)
    return args


def main():
    filters = parse_args()
    if not filters.experiments_root.is_dir():
        raise SystemExit(f"Experiments directory not found: {filters.experiments_root}")
    cache = {}
    warnings = set()
    runs = scan_runs(filters.experiments_root, cache, warnings)
    entries = build_entries(runs, filters, cache, warnings)
    print_report(entries, filters)
    if filters.csv is not None:
        write_csv(entries, filters.csv)
        print(f"\nWrote CSV: {filters.csv}")
    for warning in sorted(warnings):
        print(f"Warning: {warning}", file=sys.stderr)


if __name__ == "__main__":
    main()
