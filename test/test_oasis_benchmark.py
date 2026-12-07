import ast
import importlib.util
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from scripts import oasis_benchmark as benchmark
from scripts.experiment_inventory import summary_status


def normalized_grid(voxels, moving_shape):
    return (2 * (np.moveaxis(voxels, 0, -1) + 0.5) / np.asarray(moving_shape) - 1)[..., ::-1]


class TestOASISBenchmark(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shape = (12, 14, 16)
        self.labels = np.zeros(self.shape, dtype=np.uint8)
        self.labels[2:5, 3:8, 4:10] = 2
        self.labels[6:9, 5:10, 7:12] = 35

    def test_identity_and_translation_match_grid_sample_coordinates(self):
        identity = np.indices(self.shape, dtype=np.float32)
        grid = normalized_grid(identity, self.shape)
        np.testing.assert_allclose(benchmark.grid_to_displacement(grid, self.shape), 0, atol=1e-5)
        translation = np.array([1.25, -0.5, 2.0])[:, None, None, None]
        grid = normalized_grid(identity + translation, self.shape)
        displacement = benchmark.grid_to_displacement(grid, self.shape)
        np.testing.assert_allclose(displacement, np.broadcast_to(translation, displacement.shape), atol=1e-5)

    def test_identity_across_different_native_sampling(self):
        fixed_shape, moving_shape, original_shape = (6, 16, 20), (12, 8, 20), (12, 16, 20)
        fixed_voxels = np.indices(fixed_shape, dtype=np.float32)
        world = fixed_voxels.copy()
        world[0] = 2 * world[0] + 0.5
        moving_voxels = world.copy()
        moving_voxels[1] = (moving_voxels[1] - 0.5) / 2
        grid = normalized_grid(moving_voxels, moving_shape)
        original_to_fixed = np.diag([0.5, 1, 1, 1])
        original_to_fixed[0, 3] = -0.25
        moving_to_original = np.diag([1.0, 2.0, 1.0, 1.0])
        moving_to_original[1, 3] = 0.5
        displacement = benchmark.grid_to_displacement(grid, moving_shape, original_shape=original_shape,
                                                       original_to_fixed=original_to_fixed, moving_to_original=moving_to_original)
        np.testing.assert_allclose(displacement, 0, atol=1e-5)

    def test_original_reorientation_origin_and_vector_components(self):
        original_affine = np.array([[-1., 0, 0, 8], [0, 0, 1, -10], [0, -1, 0, 6], [0, 0, 0, 1]])
        original = nib.Nifti1Image(np.zeros(self.shape), original_affine)
        canonical = nib.as_closest_canonical(original)
        record = {"original_affine": original_affine.tolist(), "original_canonical_affine": canonical.affine.tolist(),
                  "repackaged_affine": np.eye(4).tolist()}
        to_fixed, from_moving = benchmark.frame_transforms(record, record, np.eye(4), np.eye(4))
        # An independent orientation transform supplies the expected voxel mapping.
        orientation = nib.orientations.ornt_transform(nib.orientations.io_orientation(original_affine),
                                                       nib.orientations.axcodes2ornt(("R", "A", "S")))
        np.testing.assert_allclose(to_fixed, np.linalg.inv(nib.orientations.inv_ornt_aff(orientation, self.shape)))
        original_translation = np.array([1, -2, 3])
        canonical_translation = to_fixed[:3, :3] @ original_translation
        grid = normalized_grid(np.indices(canonical.shape) + canonical_translation[:, None, None, None], canonical.shape)
        displacement = benchmark.grid_to_displacement(grid, canonical.shape, original_shape=self.shape,
                                                       original_to_fixed=to_fixed, moving_to_original=from_moving)
        np.testing.assert_allclose(displacement, np.broadcast_to(original_translation[:, None, None, None], displacement.shape), atol=1e-5)

    def test_identity_score_and_absent_labels(self):
        field = benchmark.pack_field(np.zeros((3, *self.shape)))
        scores = benchmark.score_field(field, self.labels, self.labels)
        self.assertEqual(scores["DiceCoefficient"], 1)
        self.assertEqual(scores["HausdorffDistance95"], 0)
        self.assertEqual(scores["LogJacDetStd"], 0)
        self.assertFalse(scores["per_label"]["1"]["included"])
        self.assertTrue(scores["per_label"]["35"]["included"])

    def test_full_resolution_units_and_warp_direction(self):
        displacement = np.zeros((3, *self.shape), dtype=np.float32)
        displacement[0] = 1
        field = benchmark.pack_field(displacement)
        np.testing.assert_allclose(field[0], 1)  # Do not divide displacement units by 2.
        moving = np.roll(self.labels, 1, axis=0)
        scores = benchmark.score_field(field, self.labels, moving)
        self.assertEqual(scores["DiceCoefficient"], 1)
        self.assertEqual(scores["HausdorffDistance95"], 0)

    def test_npz_submission_shape_dtype_key_and_zip_layout(self):
        path = self.root / "disp_0438_0439.npz"
        field = np.zeros(benchmark.FIELD_SHAPE, dtype=np.float16)
        benchmark.save_field(path, field)
        np.testing.assert_array_equal(benchmark.load_field(path), field)
        with np.load(path) as archive:
            self.assertEqual(archive.files, ["arr_0"])
        with self.assertRaises(ValueError):
            benchmark.save_field(path, field.astype(np.float32))
        bad = self.root / "bad.npz"
        np.savez_compressed(bad, wrong_key=field)
        with self.assertRaises(ValueError):
            benchmark.load_field(bad)
        benchmark.make_submission(self.root, [(438, 439)], self.root / "submission.zip")
        with zipfile.ZipFile(self.root / "submission.zip") as archive:
            self.assertEqual(archive.namelist(), ["dummy.txt", "task_03/disp_0438_0439.npz"])
        with self.assertRaises(ValueError):
            benchmark.make_submission(self.root, [(438, 439), (439, 440)], self.root / "incomplete.zip")

    def test_matches_original_2021_scorer(self):
        source_path = benchmark.DEFAULT_DATA_ROOT / "reference/learn2reg2021/evaluation.py"
        benchmark.evaluator_provenance(benchmark.DEFAULT_DATA_ROOT)
        source = ast.parse(source_path.read_text())
        jacobian = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "jacobian_determinant")
        evaluator = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "EvalVal")
        score_method = next(node for node in evaluator.body if isinstance(node, ast.FunctionDef) and node.name == "score_case_task_03")
        # Execute only the inspected scoring method and Jacobian kernel, without
        # importing historical evalutils/pandas loaders or their deprecated APIs.
        selected_class = ast.ClassDef(name="OriginalScorer", bases=[], keywords=[], body=[score_method], decorator_list=[])
        selected = ast.fix_missing_locations(ast.Module(body=[jacobian, selected_class], type_ignores=[]))
        package_path = benchmark.DEFAULT_DATA_ROOT / "reference/L2R/evaluation/surface-distance/surface_distance"
        spec = importlib.util.spec_from_file_location("original_surface_distance", package_path / "__init__.py",
                                                     submodule_search_locations=[str(package_path)])
        import sys
        surfaces = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = surfaces
        spec.loader.exec_module(surfaces)
        namespace = {"np": np, "scipy": types.SimpleNamespace(ndimage=ndimage), "zoom": ndimage.zoom,
                     "map_coordinates": ndimage.map_coordinates,
                     "compute_dice_coefficient": surfaces.compute_dice_coefficient,
                     "compute_surface_distances": surfaces.compute_surface_distances,
                     "compute_robust_hausdorff": surfaces.compute_robust_hausdorff}
        exec(compile(selected, str(source_path), "exec"), namespace)
        original_scorer = namespace["OriginalScorer"]()
        original_scorer.nifti_loader = types.SimpleNamespace(load_image=nib.load)
        original_scorer.numpy_loader = types.SimpleNamespace(load_image=lambda path: np.load(path, allow_pickle=False)["arr_0"])
        fixed_path, moving_path, field_path = self.root / "fixed.nii.gz", self.root / "moving.nii.gz", self.root / "field.npz"
        nib.save(nib.Nifti1Image(self.labels, np.eye(4)), fixed_path)
        nib.save(nib.Nifti1Image(np.roll(self.labels, 1, axis=0), np.eye(4)), moving_path)
        axes = np.indices(self.shape, dtype=np.float32)
        displacement = np.asarray([0.07 * axes[0] + 0.02 * axes[1], -0.04 * axes[1], 0.03 * axes[2]])
        field = benchmark.pack_field(displacement)
        np.savez_compressed(field_path, field)
        expected = original_scorer.score_case_task_03(idx=0, case={"seg_fixed": {"path": fixed_path},
                                                                "seg_moving": {"path": moving_path}, "disp_field": {"path": field_path}})
        actual = benchmark.score_field(field, self.labels, np.roll(self.labels, 1, axis=0))
        for key in benchmark.METRICS:
            self.assertAlmostEqual(actual[key], expected[key], places=12)

    def test_aggregate_percentile_sample_std_and_partial_status(self):
        cases = [{"fixed": i, "moving": i + 1, "prediction": "test.npz", "per_label": {},
                  **{metric: value for metric in benchmark.METRICS}} for i, value in enumerate([0.2, 0.5, 0.9])]
        report = benchmark.write_report(cases, self.root, 19, {})
        expected = pd.Series([0.2, 0.5, 0.9])
        self.assertFalse(report["complete"])
        aggregate = report["aggregates"]["DiceCoefficient"]
        self.assertAlmostEqual(aggregate["mean"], expected.mean())
        self.assertAlmostEqual(aggregate["std"], expected.std())
        self.assertAlmostEqual(aggregate["30"], expected.quantile(0.3))
        self.assertTrue((self.root / "slides_table.csv").is_file())

    def test_inventory_does_not_count_partial_oasis_results_as_complete(self):
        case = {"fixed": 438, "moving": 439, "prediction": "test.npz", "per_label": {},
                **{metric: 1.0 for metric in benchmark.METRICS}}
        benchmark.write_report([case], self.root / "eval", 19, {})
        self.assertEqual(summary_status(types.SimpleNamespace(directory=self.root))[0], "incomplete evaluation")
        benchmark.write_report([case], self.root / "eval", 1, {})
        self.assertEqual(summary_status(types.SimpleNamespace(directory=self.root))[0], "completed evaluation")

    def test_starting_new_run_clears_stale_completion_and_submission(self):
        output = self.root / "eval"
        output.mkdir()
        (output / "submission.zip").write_bytes(b"previous generated submission")
        report = benchmark.write_report([], output, 19, {})
        self.assertFalse(report["complete"])
        self.assertIsNone(report["aggregates"]["DiceCoefficient"]["mean"])
        self.assertFalse((output / "submission.zip").exists())
        self.assertEqual(summary_status(types.SimpleNamespace(directory=self.root))[0], "incomplete evaluation")


if __name__ == "__main__":
    unittest.main()
