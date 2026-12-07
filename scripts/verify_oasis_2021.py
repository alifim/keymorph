"""Verify repackaged validation subjects against the original 2021 release."""

import argparse
import csv
import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np


def verify_oasis_2021(data_root):
    root = Path(data_root).resolve()
    metadata = root / "metadata"
    pair_path = metadata / "learn2reg2021_pairs_val.csv"
    archive_path = root / "raw/learn2reg2021/L2R_2021_Task3_validation_skull_stripped.zip"
    with pair_path.open(newline="") as file:
        original_pairs = [{side: int(row[side]) for side in ("fixed", "moving")}
                          for row in csv.DictReader(file, skipinitialspace=True)]
    config = json.loads((metadata / "OASIS_VAL_evaluation_config.json").read_text())
    current_pairs = config["eval_pairs"]
    if not original_pairs or len(original_pairs) != len(current_pairs):
        raise ValueError("Original and repackaged validation pair counts differ")

    # Pair order supplies candidate mappings; image and label comparisons below
    # prove their identity. Never accept a numeric offset as evidence of identity.
    candidates = {}
    for original, current in zip(original_pairs, current_pairs):
        for side in ("fixed", "moving"):
            case = original[side]
            if case in candidates and candidates[case] != current[side]:
                raise ValueError(f"Inconsistent candidate mapping for original case {case}")
            candidates[case] = current[side]
    if len(set(candidates.values())) != len(candidates):
        raise ValueError("Original cases must map to distinct repackaged subjects")

    subjects = {}
    with zipfile.ZipFile(archive_path) as archive:
        for case, image_path in sorted(candidates.items()):
            record = {"image": image_path}
            for kind, prefix, folder in (("image", "img", "imagesTr"), ("label", "seg", "labelsTr")):
                original_bytes = gzip.decompress(archive.read(f"{prefix}{case:04d}.nii.gz"))
                original = nib.Nifti1Image.from_bytes(original_bytes)
                canonical = nib.as_closest_canonical(original)
                current = nib.load(root / "raw/OASIS" / image_path.replace("imagesTr", folder))
                old_data = np.asanyarray(canonical.dataobj)
                new_data = np.asanyarray(current.dataobj)
                if not np.array_equal(old_data, new_data):
                    raise ValueError(f"Original case {case} and {image_path} have different {kind} voxels")
                record[f"{kind}_sha256"] = hashlib.sha256(np.ascontiguousarray(new_data).tobytes()).hexdigest()
                if kind == "image":
                    record["original_shape"] = list(original.shape)
                    record["original_affine"] = original.affine.tolist()
                    record["original_canonical_affine"] = canonical.affine.tolist()
                    record["repackaged_affine"] = current.affine.tolist()
            subjects[str(case)] = record

    report = {
        "original_pairs_url": "https://cloud.imi.uni-luebeck.de/s/3QCzQ3PsrFxj8eA/download",
        "original_skull_stripped_url": "https://cloud.imi.uni-luebeck.de/s/JB5z4ipT9CQXMDJ/download/L2R_2021_Task3_validation_skull_stripped.zip",
        "pairs_csv_sha256": hashlib.sha256(pair_path.read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "validation_pairs": len(original_pairs),
        "validation_subjects": len(subjects),
        "comparison": "Exact image and label voxel equality after canonical reorientation; original and repackaged affines recorded separately",
        "subjects": subjects,
    }
    output_path = metadata / "learn2reg2021_validation_mapping.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "dataset/oasis_l2r2021")
    report = verify_oasis_2021(parser.parse_args().data_root)
    print(f"Verified original 2021 release: {report['validation_subjects']} subjects, {report['validation_pairs']} pairs")
    print("All skull-stripped MRI and label arrays match exactly after reorientation.")


if __name__ == "__main__":
    main()
