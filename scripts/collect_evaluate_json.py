r"""Collect JSON files from every evaluate_* run folder under experiments/.

Finds all directories under the experiments root whose name starts with
"evaluate_", copies every JSON file found inside them (at any depth, except
files named "metrics-*.json") into a single output folder (preserving paths
relative to the experiments root to avoid filename collisions), and zips
that output folder. Files already present in the output folder are left
alone, so re-running is safe/incremental.

Example:
    python scripts/collect_evaluate_json.py
    python scripts/collect_evaluate_json.py --experiments-root /path/to/experiments \
        --output-dir /path/to/experiments_JSON
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def find_evaluate_dirs(experiments_root: Path) -> list[Path]:
    matches = []
    for current, directories, _files in os.walk(experiments_root):
        for name in directories:
            if name.startswith("evaluate_"):
                matches.append(Path(current) / name)
    matches.sort()
    return matches


def find_json_files(directory: Path) -> list[Path]:
    json_files = []
    for current, _directories, files in os.walk(directory):
        for name in files:
            if name.endswith(".json") and not name.startswith("metrics-"):
                json_files.append(Path(current) / name)
    json_files.sort()
    return json_files


def collect(experiments_root: Path, output_dir: Path) -> tuple[int, int, int]:
    evaluate_dirs = find_evaluate_dirs(experiments_root)

    json_files = []
    for evaluate_dir in evaluate_dirs:
        json_files.extend(find_json_files(evaluate_dir))

    total = len(json_files)
    print(f"Found {len(evaluate_dirs)} evaluate_* folder(s), {total} JSON file(s) to process")

    copied_count = 0
    skipped_count = 0
    for i, json_file in enumerate(json_files, start=1):
        relative = json_file.relative_to(experiments_root)
        destination = output_dir / relative
        if destination.exists():
            print(f"[{i}/{total}] skip (exists): {relative}")
            skipped_count += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(json_file, destination)
        print(f"[{i}/{total}] copied: {relative}")
        copied_count += 1

    return len(evaluate_dirs), copied_count, skipped_count


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=REPO_ROOT / "experiments")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd() / "experiments_JSON")
    args = parser.parse_args(argv)
    args.experiments_root = args.experiments_root.expanduser().resolve(strict=False)
    args.output_dir = args.output_dir.expanduser().resolve(strict=False)
    return args


def main(argv=None):
    args = parse_args(argv)

    if not args.experiments_root.is_dir():
        raise SystemExit(f"Experiments directory not found: {args.experiments_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    num_dirs, num_copied, num_skipped = collect(args.experiments_root, args.output_dir)
    print(
        f"Done: {num_dirs} evaluate_* folder(s); "
        f"{num_copied} file(s) copied, {num_skipped} skipped (already existed) "
        f"-> {args.output_dir}"
    )

    archive_base = str(args.output_dir)
    archive_path = shutil.make_archive(archive_base, "zip", root_dir=args.output_dir.parent, base_dir=args.output_dir.name)
    print(f"Created archive: {archive_path}")


if __name__ == "__main__":
    main()
