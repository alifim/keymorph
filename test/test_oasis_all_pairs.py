"""Scoring every ordered pair of the validation subjects (supplementary OASIS analysis)."""

import csv
import gzip
import json
import shutil
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
import torchio as tio

from keymorph.model import KeyMorph
from scripts import oasis_benchmark as benchmark
from scripts import oasis_register_eval as evaluation
from test.test_oasis_model_call import FourPointHeatmaps


class TestOASISAllPairs(unittest.TestCase):
    def test_every_ordered_pair_is_scored_without_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "metadata"
            metadata.mkdir()
            reference = root / "reference/learn2reg2021"
            reference.mkdir(parents=True)
            shutil.copy(benchmark.DEFAULT_DATA_ROOT / "reference/learn2reg2021/evaluation.py", reference)
            shutil.copy(benchmark.DEFAULT_DATA_ROOT / "metadata/learn2reg2021_evaluator.json", metadata)
            shape = (8, 8, 8)
            identity = np.eye(4).tolist()
            subjects, batches = {}, {}
            for case, image_id in ((438, 395), (439, 396)):
                image = f"./imagesTr/OASIS_{image_id:04d}_0000.nii.gz"
                subjects[str(case)] = {"image": image, "original_shape": shape, "original_affine": identity,
                                       "original_canonical_affine": identity, "repackaged_affine": identity}
                batches[case] = {"img": {"path": [str(root / "raw/OASIS" / image)],
                                         tio.DATA: torch.ones(1, 1, *shape), tio.AFFINE: torch.eye(4)[None]}}
            (metadata / "learn2reg2021_validation_mapping.json").write_text(json.dumps({"subjects": subjects}))
            with (metadata / "learn2reg2021_pairs_val.csv").open("w", newline="") as file:
                csv.writer(file).writerows([["fixed", "moving"], [438, 439]])
            raw = root / "raw/learn2reg2021"
            raw.mkdir(parents=True)
            labels = np.zeros(shape, dtype=np.uint8)
            labels[2:6, 2:6, 2:6] = 2
            contents = gzip.compress(nib.Nifti1Image(labels, np.eye(4)).to_bytes())
            with zipfile.ZipFile(raw / "L2R_2021_Task3_validation_skull_stripped.zip", "w") as archive:
                for case in (438, 439):
                    archive.writestr(f"seg{case:04d}.nii.gz", contents)

            # Both directions, i.e. more pairs than the single official one.
            loader = [(batches[438], batches[439]), (batches[439], batches[438])]
            model = KeyMorph(FourPointHeatmaps(), 4, 3, weight_keypoints="power",
                             align_keypoints_in_real_world_coords=True, voxel_center_coords=True)
            args = types.SimpleNamespace(batch_size=1, data_path=str(root), model_eval_dir=root / "allpairs",
                                         early_stop_eval_subjects=None, skip_if_completed=False,
                                         device=torch.device("cpu"), transform_type="affine",
                                         align_keypoints_in_real_world_coords=True, num_keypoints=4,
                                         loss_fn="dice", aug_strategy="baseline", lambda_dispersion=0.5,
                                         load_path="synthetic_test_backbone", train_dataset="oasis",
                                         seed=23, val_sampling_seed=23, oasis_all_val_pairs=True)
            with patch.object(evaluation, "ORIGINAL_SHAPE", shape), patch.object(benchmark, "ORIGINAL_SHAPE", shape), \
                    patch.object(benchmark, "FIELD_SHAPE", (3, 4, 4, 4)):
                report = evaluation.run_oasis_eval(loader, model, args)

            self.assertEqual(report["expected_pairs"], 2)
            self.assertEqual(report["evaluated_pairs"], 2)
            self.assertTrue(report["complete"])
            self.assertEqual(report["configuration"]["pairs"], "all_validation_subjects")
            self.assertEqual([(c["fixed"], c["moving"]) for c in report["cases"]], [(438, 439), (439, 438)])
            self.assertTrue(all(np.isfinite(c["DiceCoefficient"]) and c["prediction"] is None for c in report["cases"]))
            self.assertFalse((args.model_eval_dir / "task_03").exists())
            self.assertFalse((args.model_eval_dir / "submission.zip").exists())


if __name__ == "__main__":
    unittest.main()
