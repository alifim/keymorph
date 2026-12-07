import argparse
import json
import os
from collections import defaultdict

import numpy as np


def parse_affine_metrics(data):
    affine_results = defaultdict(list)

    for key, values in data.items():
        parts = key.split(":")
        if len(parts) < 2:
            continue

        transform = parts[-1]
        if transform != "affine":
            continue

        metric = parts[0]
        affine_results[metric].extend(values)

    return affine_results


def detect_outliers(values):
    arr = np.array(values, dtype=float)
    if arr.size < 2:
        return []

    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return []

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_indices = [int(idx) for idx, x in enumerate(arr) if x < lower or x > upper]
    return outlier_indices


def compute_statistics(values):
    arr = np.array(values, dtype=float)
    count = int(arr.size)
    mean = float(np.mean(arr)) if count > 0 else 0.0
    std = float(np.std(arr, ddof=1)) if count > 1 else 0.0
    median = float(np.median(arr)) if count > 0 else 0.0
    q1, q3 = np.percentile(arr, [25, 75]) if count > 0 else (0.0, 0.0)
    return {
        "count": count,
        "mean": mean,
        "std": std,
        "median": median,
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
    }


def filter_values(values, exclude_indices):
    return [v for idx, v in enumerate(values) if idx not in set(exclude_indices)]


def save_report(report, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def save_outlier_csv(report, outlier_indices, outlier_values, output_path):
    import csv

    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "metric",
            "count",
            "mean",
            "std",
            "median",
            "q1",
            "q3",
            "iqr",
            "clean_count",
            "clean_mean",
            "clean_std",
            "clean_median",
            "clean_q1",
            "clean_q3",
            "clean_iqr",
            "outlier_indices",
            "outlier_values",
        ])

        indices_str = ",".join(str(i) for i in outlier_indices)
        values_str = ",".join(f"{v:.6f}" for v in outlier_values)

        for metric, metric_report in report.items():
            writer.writerow([
                metric,
                metric_report["original"]["count"],
                f"{metric_report['original']['mean']:.6f}",
                f"{metric_report['original']['std']:.6f}",
                f"{metric_report['original']['median']:.6f}",
                f"{metric_report['original']['q1']:.6f}",
                f"{metric_report['original']['q3']:.6f}",
                f"{metric_report['original']['iqr']:.6f}",
                metric_report["cleaned"]["count"],
                f"{metric_report['cleaned']['mean']:.6f}",
                f"{metric_report['cleaned']['std']:.6f}",
                f"{metric_report['cleaned']['median']:.6f}",
                f"{metric_report['cleaned']['q1']:.6f}",
                f"{metric_report['cleaned']['q3']:.6f}",
                f"{metric_report['cleaned']['iqr']:.6f}",
                indices_str,
                values_str,
            ])


def print_summary(report, outlier_indices):
    print("Affine outlier analysis")
    print("========================")
    print(f"Harddice outlier indices: {outlier_indices}")
    print(f"Harddice outlier count: {len(outlier_indices)}")

    for metric, metric_report in report.items():
        original = metric_report["original"]
        cleaned = metric_report["cleaned"]
        print(f"\nMetric: {metric}")
        print("  Original:")
        print(f"    count: {original['count']}")
        print(f"    mean: {original['mean']:.6f}")
        print(f"    std: {original['std']:.6f}")
        print(f"    median: {original['median']:.6f}")
        print(f"    q1: {original['q1']:.6f}")
        print(f"    q3: {original['q3']:.6f}")
        print(f"    iqr: {original['iqr']:.6f}")
        print("  Cleaned (outliers removed):")
        print(f"    count: {cleaned['count']}")
        print(f"    mean: {cleaned['mean']:.6f}")
        print(f"    std: {cleaned['std']:.6f}")
        print(f"    median: {cleaned['median']:.6f}")
        print(f"    q1: {cleaned['q1']:.6f}")
        print(f"    q3: {cleaned['q3']:.6f}")
        print(f"    iqr: {cleaned['iqr']:.6f}")

    if len(outlier_indices) == 0:
        print("\nResult: no harddice outliers were detected.")
    else:
        print(f"\nResult: detected {len(outlier_indices)} harddice-based affine outlier(s).")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze affine-only results for outliers in summary_unimodal.json."
    )
    parser.add_argument("json_filepath", help="Path to the summary_unimodal.json file")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save affine outlier report files",
    )
    args = parser.parse_args()

    json_filepath = args.json_filepath
    if not os.path.exists(json_filepath):
        raise FileNotFoundError(f"JSON file not found: {json_filepath}")

    output_dir = args.output_dir or os.path.dirname(json_filepath)
    os.makedirs(output_dir, exist_ok=True)

    with open(json_filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    affine_results = parse_affine_metrics(data)
    if not affine_results:
        raise ValueError("No affine transform results were found in the JSON file.")

    harddice_values = affine_results.get("harddice")
    if harddice_values is None:
        raise ValueError("Harddice values are required for outlier detection.")

    harddice_outlier_indices = detect_outliers(harddice_values)
    harddice_outlier_values = [float(harddice_values[i]) for i in harddice_outlier_indices]

    report = {}
    for metric, values in affine_results.items():
        original = compute_statistics(values)
        cleaned_values = filter_values(values, harddice_outlier_indices)
        cleaned = compute_statistics(cleaned_values)
        report[metric] = {
            "original": original,
            "cleaned": cleaned,
        }

    report_path = os.path.join(output_dir, "affine_outlier_report.json")
    save_report({"outlier_indices": harddice_outlier_indices, "outlier_values": harddice_outlier_values, "metrics": report}, report_path)

    csv_path = os.path.join(output_dir, "affine_outlier_report.csv")
    save_outlier_csv(report, harddice_outlier_indices, harddice_outlier_values, csv_path)

    print_summary(report, harddice_outlier_indices)
    print(f"\nSaved JSON report: {report_path}")
    print(f"Saved CSV report: {csv_path}")


if __name__ == "__main__":
    main()
