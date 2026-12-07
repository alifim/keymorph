import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def parse_summary_keys(data):
    results = defaultdict(lambda: defaultdict(list))

    for key, values in data.items():
        parts = key.split(":")
        if len(parts) < 2:
            continue

        metric = parts[0]
        transform = parts[-1]
        results[metric][transform].extend(values)

    return results


def sorted_transforms(transforms):
    def sort_key(name):
        if name == "affine":
            return -1
        if name.startswith("tps_"):
            try:
                return float(name.split("_")[1])
            except ValueError:
                return 1e9
        return 1e9

    return sorted(transforms, key=sort_key)


def transform_label(name):
    labels = {
        "affine": "Affine",
        "tps_0": "TPS (λ=0)",
        "tps_0.01": "TPS (λ=0.01)",
        "tps_0.1": "TPS (λ=0.1)",
        "tps_1": "TPS (λ=1)",
        "tps_10": "TPS (λ=10)",
        "tps_100": "TPS (λ=100)",
    }
    return labels.get(name, name)


def compute_statistics(results):
    stats = {}

    for metric, transforms in results.items():
        stats[metric] = {}

        for transform, values in transforms.items():
            arr = np.array(values, dtype=float)
            if arr.size == 0:
                continue

            q25, q50, q75 = np.percentile(arr, [25, 50, 75])
            stats[metric][transform] = {
                "count": int(arr.size),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                "median": float(q50),
                "q25": float(q25),
                "q75": float(q75),
                "iqr": float(q75 - q25),
            }

    return stats


def save_stats_csv(stats, output_path):
    import csv

    headers = [
        "metric",
        "transform",
        "count",
        "mean",
        "std",
        "median",
        "q25",
        "q75",
        "iqr",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(headers)

        for metric in sorted(stats.keys()):
            for transform in sorted_transforms(stats[metric].keys()):
                row = stats[metric][transform]
                writer.writerow(
                    [
                        metric,
                        transform,
                        row["count"],
                        f"{row['mean']:.6f}",
                        f"{row['std']:.6f}",
                        f"{row['median']:.6f}",
                        f"{row['q25']:.6f}",
                        f"{row['q75']:.6f}",
                        f"{row['iqr']:.6f}",
                    ]
                )


def plot_distributions(results, stats, output_path, title=None):
    metrics = sorted(results.keys())
    transforms = sorted_transforms({t for metric in metrics for t in results[metric].keys()})
    labels = [transform_label(t) for t in transforms]

    num_metrics = len(metrics)
    cols = min(3, num_metrics)
    rows = int(np.ceil(num_metrics / cols))
    figsize = (5 * cols, 4 * rows)

    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    fig.suptitle(title or "Distribution per Transformation Category", fontsize=16, fontweight="bold")

    for idx, metric in enumerate(metrics):
        row = idx // cols
        col = idx % cols
        ax = axes[row][col]

        metric_values = [results[metric].get(transform, []) for transform in transforms]
        ax.boxplot(metric_values, tick_labels=labels, showfliers=False, patch_artist=True)
        ax.set_title(metric)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for transform_idx, transform in enumerate(transforms):
            if transform in stats[metric]:
                stat = stats[metric][transform]
                x = transform_idx + 1
                ax.scatter([x], [stat["mean"]], color="red", marker="D", s=40, label="mean" if transform_idx == 0 else "")
                ax.scatter([x], [stat["median"]], color="blue", marker="o", s=40, label="median" if transform_idx == 0 else "")

        if idx == 0:
            ax.legend(loc="upper right", frameon=False)

    # Hide any empty subplots
    for idx in range(num_metrics, rows * cols):
        fig.delaxes(axes[idx // cols][idx % cols])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize distributions of summary results per transformation category."
    )
    parser.add_argument("json_filepath", help="Path to the summary_unimodal.json file")
    parser.add_argument(
        "--output-dir", default=None, help="Directory to save plots and statistics files"
    )
    args = parser.parse_args()

    json_filepath = args.json_filepath
    if not os.path.exists(json_filepath):
        raise FileNotFoundError(f"JSON file not found: {json_filepath}")

    output_dir = args.output_dir or os.path.dirname(json_filepath)
    os.makedirs(output_dir, exist_ok=True)

    with open(json_filepath, "r") as f:
        data = json.load(f)

    results = parse_summary_keys(data)
    if not results:
        raise ValueError("No valid summary values were found in the JSON data.")

    stats = compute_statistics(results)

    stats_csv = os.path.join(output_dir, "distribution_stats.csv")
    save_stats_csv(stats, stats_csv)

    summary_json = os.path.join(output_dir, "distribution_stats.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    plot_path = os.path.join(output_dir, "distribution_per_category.png")
    plot_distributions(results, stats, plot_path)

    print(f"Saved CSV stats: {stats_csv}")
    print(f"Saved JSON stats: {summary_json}")
    print(f"Saved distribution plot: {plot_path}")


if __name__ == "__main__":
    main()
