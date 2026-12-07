"""Export and score fields using the original Learn2Reg 2021 Task 3 protocol.

Offline scoring: python scripts/oasis_benchmark.py --predictions RUN/eval/task_03
The original evaluator is linked from https://learn2reg.grand-challenge.org/Learn2Reg2021/.
"""

import argparse
import csv
import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

try:
    from surface_distance import compute_dice_coefficient, compute_robust_hausdorff, compute_surface_distances
except ImportError as error:
    raise ImportError("Install OASIS metrics with: .venv/bin/python -m pip install -r requirements-oasis.txt") from error


DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "dataset/oasis_l2r2021"
ORIGINAL_SHAPE = (160, 192, 224)
FIELD_SHAPE = (3, 80, 96, 112)
METRICS = ("DiceCoefficient", "HausdorffDistance95", "LogJacDetStd")
EVALUATOR_SHA256 = "c96b4956e4cba1d6fc7d5add45d2ef33218cb05966223932e5fde07f51f9d59f"


def frame_transforms(fixed_record, moving_record, fixed_affine, moving_affine):
    """Account for reorientation, original origins, and model-grid resampling."""
    def bridge(record):
        return np.asarray(record["repackaged_affine"]) @ np.linalg.inv(record["original_canonical_affine"])

    original_to_fixed = np.linalg.inv(fixed_affine) @ bridge(fixed_record) @ fixed_record["original_affine"]
    moving_to_original = np.linalg.inv(moving_record["original_affine"]) @ np.linalg.inv(bridge(moving_record)) @ moving_affine
    return original_to_fixed, moving_to_original


def grid_to_displacement(grid, moving_shape, *, original_shape=None,
                         original_to_fixed=None, moving_to_original=None):
    """Convert grid_sample's absolute xyz grid to original-voxel ijk offsets.

    grid has shape (D,H,W,3), with align_corners=False. The two matrices map
    original fixed voxels to model fixed voxels, and model moving voxels to
    original moving voxels. Interpolate offsets rather than absolute coordinates
    so a world-space identity remains an identity across different sampling grids.
    """
    grid = np.asarray(grid, dtype=np.float32)
    moving_shape = np.asarray(moving_shape)
    if grid.ndim != 4 or grid.shape[-1] != 3 or moving_shape.shape != (3,):
        raise ValueError("Expected a (D,H,W,3) grid and a three-dimensional moving shape")
    if not np.isfinite(grid).all() or (moving_shape <= 0).any():
        raise ValueError("Grid values must be finite and moving dimensions positive")
    original_shape = tuple(grid.shape[:3] if original_shape is None else original_shape)
    if len(original_shape) != 3 or any(size <= 0 for size in original_shape):
        raise ValueError("Original shape must contain three positive dimensions")
    original_to_fixed = np.asarray(original_to_fixed if original_to_fixed is not None else np.eye(4))
    moving_to_original = np.asarray(moving_to_original if moving_to_original is not None else np.eye(4))
    fixed_to_original = np.linalg.inv(original_to_fixed)

    # PyTorch's last component indexes the first volume axis. The -0.5 is
    # required by align_corners=False; using (size-1)/2 would change the warp.
    moving_voxels = (grid[..., ::-1] + 1) * moving_shape.astype(np.float32) / 2 - 0.5
    native_axes = np.ogrid[tuple(slice(0, size) for size in grid.shape[:3])]
    native_offsets = np.empty((3, *grid.shape[:3]), dtype=np.float32)
    for axis in range(3):
        mapped = moving_to_original[axis, 3] + sum(moving_to_original[axis, j] * moving_voxels[..., j] for j in range(3))
        identity = fixed_to_original[axis, 3] + sum(fixed_to_original[axis, j] * native_axes[j] for j in range(3))
        native_offsets[axis] = mapped - identity

    original_axes = np.ogrid[tuple(slice(0, size) for size in original_shape)]
    coordinates = np.empty((3, *original_shape), dtype=np.float32)
    for axis in range(3):
        coordinates[axis] = original_to_fixed[axis, 3] + sum(original_to_fixed[axis, j] * original_axes[j] for j in range(3))
    return np.asarray([ndimage.map_coordinates(component, coordinates, order=1, mode="nearest")
                       for component in native_offsets], dtype=np.float32)


def pack_field(displacement):
    """Half resolution, float16, while retaining FULL-resolution voxel units."""
    displacement = np.asarray(displacement, dtype=np.float32)
    if (displacement.ndim != 4 or displacement.shape[0] != 3
            or any(size < 6 or size % 2 for size in displacement.shape[1:])):
        raise ValueError("Expected three displacement components and even spatial dimensions >= 6")
    if not np.isfinite(displacement).all():
        raise ValueError("Displacement contains nonfinite values")
    field = np.asarray([ndimage.zoom(component, 0.5, order=2) for component in displacement], dtype=np.float16)
    if not np.isfinite(field).all():
        raise ValueError("Displacement cannot be represented as finite float16 values")
    return field


def unpack_field(field):
    """Exactly the 2021 scorer's component-wise quadratic upsampling."""
    field = np.asarray(field)
    if field.ndim != 4 or field.shape[0] != 3 or field.dtype != np.float16:
        raise ValueError("Expected a float16 array with three leading displacement components")
    if not np.isfinite(field).all():
        raise ValueError("Field contains nonfinite values")
    return np.asarray([ndimage.zoom(component.astype(np.float32), 2, order=2) for component in field])


def save_field(path, field):
    if field.shape != FIELD_SHAPE or field.dtype != np.float16 or not np.isfinite(field).all():
        raise ValueError(f"2021 OASIS fields must be finite float16 arrays of shape {FIELD_SHAPE}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.partial.npz")
    np.savez_compressed(temporary, field)  # The original NumpyLoader requires arr_0.
    temporary.replace(path)


def load_field(path):
    with np.load(path, allow_pickle=False) as archive:
        if archive.files != ["arr_0"]:
            raise ValueError("2021 submission files must contain exactly the arr_0 array")
        field = archive["arr_0"]
    if field.shape != FIELD_SHAPE or field.dtype != np.float16 or not np.isfinite(field).all():
        raise ValueError(f"Expected finite float16 field of shape {FIELD_SHAPE}: {path}")
    return field


def jacobian_determinant(displacement):
    """Central differences, identity addition, and the official two-voxel crop."""
    shape = displacement.shape[1:]
    if displacement.shape[0] != 3 or any(size <= 4 for size in shape):
        raise ValueError("Jacobian calculation requires three components and dimensions > 4")
    jacobian = np.empty((3, 3, *(size - 4 for size in shape)), dtype=np.float64)
    for axis in range(3):
        kernel_shape = [1, 1, 1]
        kernel_shape[axis] = 3
        kernel = np.array([-0.5, 0, 0.5]).reshape(kernel_shape)
        for component in range(3):
            derivative = ndimage.correlate(displacement[component], kernel, mode="constant", cval=0)
            jacobian[axis, component] = derivative[2:-2, 2:-2, 2:-2]
        jacobian[axis, axis] += 1
    a = jacobian
    return (a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
            - a[1, 0] * (a[0, 1] * a[2, 2] - a[0, 2] * a[2, 1])
            + a[2, 0] * (a[0, 1] * a[1, 2] - a[0, 2] * a[1, 1]))


def score_field(field, fixed, moving):
    """Score the exported field, following EvalVal.score_case_task_03 exactly."""
    fixed, moving = np.asarray(fixed), np.asarray(moving)
    displacement = unpack_field(field)
    if fixed.shape != moving.shape or fixed.shape != displacement.shape[1:]:
        raise ValueError("Labels and upsampled field must share the original reference shape")
    for labels in (fixed, moving):
        if not np.isfinite(labels).all() or not np.array_equal(labels, labels.astype(np.uint8)) or labels.max() > 35:
            raise ValueError("Original labels must be integers from 0 to 35")
    # Keep the historical +3 shift: changing it changes benchmark SDlogJ.
    jacobian = jacobian_determinant(displacement)
    sdlogj = float(np.log((jacobian + 3).clip(1e-9, 1e9)).std())
    del jacobian
    coordinates = np.indices(fixed.shape, dtype=np.float32) + displacement
    warped = ndimage.map_coordinates(moving, coordinates, order=0, mode="constant", cval=0)
    per_label = {}
    for label in range(1, 36):
        fixed_region, moving_region = fixed == label, moving == label
        if not fixed_region.any() or not moving_region.any():
            per_label[str(label)] = {"included": False, "DiceCoefficient": None, "HausdorffDistance95": None}
            continue
        warped_region = warped == label
        dice = float(compute_dice_coefficient(fixed_region, warped_region))
        hd95 = float(compute_robust_hausdorff(compute_surface_distances(fixed_region, warped_region, np.ones(3)), 95))
        per_label[str(label)] = {"included": True, "DiceCoefficient": dice, "HausdorffDistance95": hd95}
    included = [row for row in per_label.values() if row["included"]]
    if not included:
        raise ValueError("No anatomical label is present in both original scans")
    return {"DiceCoefficient": sum(row["DiceCoefficient"] for row in included) / len(included),
            "HausdorffDistance95": sum(row["HausdorffDistance95"] for row in included) / len(included),
            "LogJacDetStd": sdlogj, "per_label": per_label}


def load_original_labels(data_root, case_id):
    archive_path = Path(data_root) / "raw/learn2reg2021/L2R_2021_Task3_validation_skull_stripped.zip"
    with zipfile.ZipFile(archive_path) as archive:
        image = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(f"seg{int(case_id):04d}.nii.gz")))
    if image.shape != ORIGINAL_SHAPE or not np.allclose(image.header.get_zooms(), (1, 1, 1)):
        raise ValueError("Expected original OASIS reference labels with 1 mm spacing")
    return np.asanyarray(image.dataobj)


def validation_pairs(data_root):
    with (Path(data_root) / "metadata/learn2reg2021_pairs_val.csv").open(newline="") as file:
        return [(int(row["fixed"]), int(row["moving"])) for row in csv.DictReader(file, skipinitialspace=True)]


def evaluator_provenance(data_root):
    root = Path(data_root)
    report = json.loads((root / "metadata/learn2reg2021_evaluator.json").read_text())
    source = root / "reference/learn2reg2021/evaluation.py"
    if report["sha256"] != EVALUATOR_SHA256 or hashlib.sha256(source.read_bytes()).hexdigest() != EVALUATOR_SHA256:
        raise ValueError("The downloaded 2021 evaluation source does not match its recorded hash")
    return report


def make_submission(prediction_dir, pairs, output_path):
    """Build a local validation ZIP with the 2021 task_03 layout and dummy file."""
    paths = [Path(prediction_dir) / f"disp_{fixed:04d}_{moving:04d}.npz" for fixed, moving in pairs]
    if not pairs or len(set(pairs)) != len(pairs) or any(not path.is_file() for path in paths):
        raise ValueError("A submission requires every distinct official pair's exported field")
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("dummy.txt", "Learn2Reg 2021 Task 3 validation displacement fields.\n")
        for path in paths:
            archive.write(path, f"task_03/{path.name}")


def write_report(cases, output_dir, expected_pairs, provenance, configuration=None):
    if expected_pairs <= 0 or len(cases) > expected_pairs:
        raise ValueError("Expected a positive official pair count and at most that many scored cases")
    configuration = configuration or {}
    aggregates = {}
    for metric in METRICS:
        values = np.asarray([case[metric] for case in cases])
        aggregates[metric] = {"mean": float(values.mean()) if len(values) else None,
                              "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                              "30": float(np.quantile(values, 0.3)) if len(values) else None}
    report = {"protocol": "Learn2Reg2021_Task3", "split": "validation", "complete": len(cases) == expected_pairs,
              "expected_pairs": expected_pairs, "evaluated_pairs": len(cases), "configuration": configuration,
              "evaluation_source": provenance, "cases": cases, "aggregates": aggregates}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not report["complete"] and (output_dir / "submission.zip").is_file():
        (output_dir / "submission.zip").unlink()
    # Like the original script, preserve infinite HD95 if a region is warped out.
    temporary = output_dir / ".summary_unimodal.json.partial"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output_dir / "summary_unimodal.json")
    with (output_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["fixed", "moving", "prediction", *METRICS])
        writer.writeheader()
        for case in cases:
            writer.writerow({key: case[key] for key in writer.fieldnames})
    with (output_dir / "per_label_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["fixed", "moving", "label", "included", *METRICS[:2]])
        writer.writeheader()
        for case in cases:
            for label, scores in case["per_label"].items():
                writer.writerow({"fixed": case["fixed"], "moving": case["moving"], "label": label, **scores})
    slide = {"dataset": "OASIS", **configuration, "pairs": len(cases), "complete": report["complete"]}
    for metric, values in aggregates.items():
        slide[f"{metric}_mean"], slide[f"{metric}_std"] = values["mean"], values["std"]
    slide["DiceCoefficient_30th_percentile"] = aggregates["DiceCoefficient"]["30"]
    with (output_dir / "slides_table.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(slide))
        writer.writeheader()
        writer.writerow(slide)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--predictions", type=Path, required=True, help="Folder containing disp_0438_0439.npz etc.")
    parser.add_argument("--output", type=Path, help="Metric report directory; defaults to the predictions parent")
    parser.add_argument("--allow-partial", action="store_true", help="Score available pairs and mark an incomplete report")
    args = parser.parse_args()
    provenance = evaluator_provenance(args.data_root)
    pairs = validation_pairs(args.data_root)
    paths = [(f, m, args.predictions / f"disp_{f:04d}_{m:04d}.npz") for f, m in pairs]
    missing = [str(path) for _, _, path in paths if not path.is_file()]
    if missing and not args.allow_partial:
        parser.error(f"Missing {len(missing)} required validation fields; first: {missing[0]}")
    cases = []
    for fixed, moving, path in paths:
        if path.is_file():
            scores = score_field(load_field(path), load_original_labels(args.data_root, fixed), load_original_labels(args.data_root, moving))
            cases.append({"fixed": fixed, "moving": moving, "prediction": str(path), **scores})
            print(f"{fixed:04d}->{moving:04d}: Dice={scores['DiceCoefficient']:.5f}, HD95={scores['HausdorffDistance95']:.5f}, SDlogJ={scores['LogJacDetStd']:.5f}")
    if not cases:
        parser.error("No matching OASIS validation fields were found")
    output_dir = args.output or args.predictions.parent
    previous_summary = output_dir / "summary_unimodal.json"
    configuration = {}
    if previous_summary.is_file():
        previous = json.loads(previous_summary.read_text())
        if previous.get("protocol") == "Learn2Reg2021_Task3":
            configuration = previous.get("configuration", {})
    report = write_report(cases, output_dir, len(pairs), provenance, configuration)
    if report["complete"]:
        make_submission(args.predictions, pairs, (args.output or args.predictions.parent) / "submission.zip")
    print(f"Evaluated {report['evaluated_pairs']}/{report['expected_pairs']} pairs; complete={report['complete']}")


if __name__ == "__main__":
    main()
