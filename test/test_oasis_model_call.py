"""Exercise the evaluator through the actual KeyMorph forward interface on CPU."""

import csv
import gzip
import itertools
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
from keymorph.layers import CenterOfMass3d
from keymorph.utils import uniform_norm_grid
from scripts import oasis_benchmark as benchmark
from scripts import oasis_register_eval as evaluation


class FourPointHeatmaps(torch.nn.Module):
    """Four noncoplanar keypoints keep the real affine fit well defined."""

    def forward(self, image):
        features = image.new_zeros((len(image), 4, *image.shape[2:]))
        for channel, position in enumerate(((1, 1, 1), (6, 1, 1), (1, 6, 1), (1, 1, 6))):
            features[:, channel, position[0], position[1], position[2]] = 1
        return features


class TestOASISModelCall(unittest.TestCase):
    def test_voxel_centers_match_pytorch_and_preserve_legacy_defaults(self):
        image_shape = (1, 1, 6, 8, 10)
        expected_grid = torch.nn.functional.affine_grid(torch.eye(3, 4)[None], image_shape, align_corners=False)
        actual_grid = uniform_norm_grid(image_shape, align_corners=False).flip(-1)[None]
        torch.testing.assert_close(actual_grid, expected_grid)
        legacy = uniform_norm_grid(image_shape)
        torch.testing.assert_close(legacy[0, 0, 0], torch.tensor([-1., -1., -1.]))
        torch.testing.assert_close(legacy[-1, -1, -1], torch.tensor([1., 1., 1.]))
        feature = torch.zeros(image_shape)
        feature[0, 0, 1, 2, 3] = 1
        expected_point = (2 * (torch.tensor([1., 2., 3.]) + 0.5) / torch.tensor(image_shape[2:]) - 1)[None, None]
        torch.testing.assert_close(CenterOfMass3d(indexing="ij", align_corners=False)(feature), expected_point)
        expected_legacy = (2 * torch.tensor([1., 2., 3.]) / (torch.tensor(image_shape[2:]) - 1) - 1)[None, None]
        torch.testing.assert_close(CenterOfMass3d(indexing="ij")(feature), expected_legacy)

    def test_actual_keymorph_interface_exports_and_scores_both_modes(self):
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
            subjects = {}
            batches = []
            for case, image_id in ((438, 395), (439, 396)):
                image = f"./imagesTr/OASIS_{image_id:04d}_0000.nii.gz"
                subjects[str(case)] = {"image": image, "original_shape": shape,
                                       "original_affine": identity, "original_canonical_affine": identity,
                                       "repackaged_affine": identity}
                batches.append({"img": {"path": [str(root / "raw/OASIS" / image)],
                                        tio.DATA: torch.ones(1, 1, *shape), tio.AFFINE: torch.eye(4)[None]}})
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

            with patch.object(evaluation, "ORIGINAL_SHAPE", shape), patch.object(benchmark, "ORIGINAL_SHAPE", shape), \
                    patch.object(benchmark, "FIELD_SHAPE", (3, 4, 4, 4)):
                uniform_lambdas = []
                for real_world, transform in itertools.product((False, True), ("affine", "tps_0.1", "tps_uniform")):
                    with self.subTest(real_world=real_world, transform=transform):
                        model = KeyMorph(FourPointHeatmaps(), 4, 3, weight_keypoints="power",
                                         align_keypoints_in_real_world_coords=real_world, voxel_center_coords=True)
                        args = types.SimpleNamespace(batch_size=1, data_path=str(root),
                                                     model_eval_dir=root / f"{'rkm' if real_world else 'km'}_{transform}",
                                                     early_stop_eval_subjects=1, skip_if_completed=False,
                                                     device=torch.device("cpu"), transform_type=transform,
                                                     align_keypoints_in_real_world_coords=real_world, num_keypoints=4,
                                                     loss_fn="mse", aug_strategy="baseline", lambda_dispersion=0.5,
                                                     load_path="synthetic_test_backbone", train_dataset="oasis",
                                                     seed=23, val_sampling_seed=23)
                        torch.rand(7)  # Prior model/training draws must not affect this evaluation.
                        report = evaluation.run_oasis_eval([tuple(batches)], model, args)
                        self.assertEqual(report["evaluated_pairs"], 1)
                        self.assertEqual(report["configuration"]["model"], "RKM" if real_world else "KM")
                        self.assertTrue(np.isfinite(report["cases"][0]["DiceCoefficient"]))
                        self.assertTrue((args.model_eval_dir / "task_03/disp_0438_0439.npz").is_file())
                        self.assertTrue((args.model_eval_dir / "slides_table.csv").is_file())
                        field = benchmark.load_field(args.model_eval_dir / "task_03/disp_0438_0439.npz")
                        np.testing.assert_allclose(benchmark.unpack_field(field), 0, atol=1e-5)
                        self.assertLess(report["cases"][0]["LogJacDetStd"], 1e-6)
                        self.assertEqual(report["configuration"]["sampling_seed"], 23)
                        if transform == "tps_uniform":
                            uniform_lambdas.append(report["cases"][0]["tps_lambda"])
                self.assertEqual(len(uniform_lambdas), 2)
                self.assertGreater(uniform_lambdas[0], 0)
                self.assertLess(uniform_lambdas[0], 10)
                self.assertEqual(uniform_lambdas[0], uniform_lambdas[1])


if __name__ == "__main__":
    unittest.main()
