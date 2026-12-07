"""Check real optimizer updates, failure detection, and bounded OASIS loops."""

import types
import unittest
import random
from unittest.mock import patch

import numpy as np
import torch
import torchio as tio

from scripts.train import check_gradients, check_parameter_update, run_train
from scripts.val import run_val, validation_random_state


class TranslationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.tensor(0.05))

    def forward(self, fixed, moving, transform_type, **kwargs):
        linear = torch.eye(3, device=fixed.device)
        offset = torch.stack((self.shift, self.shift * 0, self.shift * 0))[:, None]
        theta = torch.cat((linear, offset), dim=1)[None]
        return {transform_type: {
            "grid": torch.nn.functional.affine_grid(theta, fixed.shape, align_corners=False),
            "points_f": fixed.new_zeros(1, 4, 3), "points_m": fixed.new_zeros(1, 4, 3),
            "points_weights": None, "tps_lmbda": None,
        }}


class TestOASISTraining(unittest.TestCase):
    def test_finite_gradients_and_real_parameter_update(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model(torch.ones(1, 2)).sum().backward()
        stats, watched = check_gradients(model)
        self.assertGreater(stats["gradient_l2"], 0)
        optimizer.step()
        self.assertGreater(check_parameter_update(watched)["parameter_update_max"], 0)

    def test_missing_and_zero_gradients_fail(self):
        model = torch.nn.Linear(2, 1)
        with self.assertRaisesRegex(RuntimeError, "nonzero"):
            check_gradients(model)
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
        with self.assertRaisesRegex(RuntimeError, "nonzero"):
            check_gradients(model)

    def test_nonfinite_gradients_and_missing_update_fail(self):
        model = torch.nn.Linear(2, 1)
        model(torch.ones(1, 2)).sum().backward()
        _, watched = check_gradients(model)
        with self.assertRaisesRegex(RuntimeError, "did not update"):
            check_parameter_update(watched)
        model.weight.grad[0, 0] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "Non-finite gradient"):
            check_gradients(model)

    def test_validation_draws_repeat_and_preserve_training_rng(self):
        args = types.SimpleNamespace(train_dataset="oasis", device=torch.device("cpu"),
                                     val_sampling_seed=23)
        samples = []
        for training_seed in (12, 34):
            random.seed(training_seed)
            np.random.seed(training_seed)
            torch.manual_seed(training_seed)
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            torch_state = torch.random.get_rng_state().clone()
            with validation_random_state(args):
                samples.append((random.random(), np.random.random(), torch.rand(19)))
            self.assertEqual(random.getstate(), python_state)
            actual_numpy = np.random.get_state()
            self.assertEqual(actual_numpy[0], numpy_state[0])
            np.testing.assert_array_equal(actual_numpy[1], numpy_state[1])
            self.assertEqual(actual_numpy[2:], numpy_state[2:])
            self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_state))
        self.assertEqual(samples[0][:2], samples[1][:2])
        torch.testing.assert_close(samples[0][2], samples[1][2])
        self.assertEqual(len(torch.unique(samples[0][2])), 19)

    def test_validation_restores_rng_after_failure(self):
        args = types.SimpleNamespace(train_dataset="oasis", device=torch.device("cpu"),
                                     val_sampling_seed=23)
        before = torch.random.get_rng_state().clone()
        python_state, numpy_state = random.getstate(), np.random.get_state()
        with self.assertRaisesRegex(RuntimeError, "validation failed"):
            with validation_random_state(args):
                random.random(), np.random.random(), torch.rand(3)
                raise RuntimeError("validation failed")
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_state[1])

    def test_oasis_training_and_validation_boundaries(self):
        image = torch.zeros(1, 1, 8, 8, 8)
        image[:, :, 2:5, 2:5, 2:5] = 1

        def subject(data, path):
            return {"img": {tio.DATA: data, tio.AFFINE: torch.eye(4)[None], "path": [path]},
                    "seg": {tio.DATA: data.long(), "path": [path + "_seg"]}}

        pair = subject(image, "fixed"), subject(image.roll(1, -1), "moving")

        def one_batch_only():
            yield pair
            raise AssertionError("The loop fetched an extra pair beyond its limit")

        args = types.SimpleNamespace(
            use_amp=False, transform_type="affine", loss_fn="dice", train_dataset="oasis",
            max_random_affine_augment_params=(0, 0, 0, 0), steps_per_epoch=1,
            seg_available=True, num_seg_classes=36, max_train_seg_channels=None,
            device=torch.device("cpu"), use_profiler=False, visualize=False, debug_mode=False,
            training_check=True, training_check_steps=[], curr_epoch=1, early_stop_val_subjects=1,
        )
        model = TranslationModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        with patch("scripts.train.random_affine_augment", side_effect=AssertionError("Unexpected legacy warp")):
            stats = run_train(one_batch_only(), model, optimizer, args)
        self.assertTrue(torch.isfinite(torch.tensor(stats["loss"])))
        self.assertEqual(len(args.training_check_steps), 1)
        self.assertGreater(args.training_check_steps[0]["parameter_update_max"], 0)
        val_stats = run_val(one_batch_only(), model, args)
        self.assertTrue(torch.isfinite(torch.tensor(val_stats["loss"])))


if __name__ == "__main__":
    unittest.main()
