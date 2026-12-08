"""Group assignment and per-group resampling for the OASIS resolution experiments."""

import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torchio as tio

from dataset.oasis_dataset import OASISPairs, assign_group


def write_volume(path, data, spacing=(1.0, 1.0, 1.0)):
    nib.save(nib.Nifti1Image(data, np.diag([*spacing, 1.0])), path)
    return path


def make_subject(root, name, shape=(16, 16, 16)):
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    image = rng.random(shape, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.uint8)
    labels[4:12, 4:12, 4:12] = 3
    mask = (labels > 0).astype(np.uint8)
    return tio.Subject(img=tio.ScalarImage(write_volume(root / f"{name}_img.nii.gz", image)),
                       seg=tio.LabelMap(write_volume(root / f"{name}_seg.nii.gz", labels)),
                       mask=tio.LabelMap(write_volume(root / f"{name}_mask.nii.gz", mask)),
                       modality="MR")


class TestOASISGroups(unittest.TestCase):
    def test_assignment_is_deterministic_and_location_independent(self):
        names = [f"OASIS_{index:04d}_0000.nii.gz" for index in range(1, 415)]
        first = [assign_group(f"/cluster/raw/{name}", 23) for name in names]
        self.assertEqual(first, [assign_group(f"/home/local/copy/{name}", 23) for name in names])
        self.assertEqual(set(first), {"A", "B"})
        self.assertLess(abs(first.count("A") - first.count("B")), len(names) * 0.2)
        self.assertNotEqual(first, [assign_group(name, 24) for name in names])

    def test_identity_spacing_matches_no_grouping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subjects = [make_subject(root, "s0"), make_subject(root, "s1")]
            transform = tio.Compose([tio.ToCanonical()])
            plain = OASISPairs(subjects, transform)[0]
            grouped = OASISPairs(subjects, transform, spacings=[(1.0, 1.0, 1.0)] * 2)[0]
            for before, after in zip(plain, grouped):
                for key in ("img", "seg", "mask"):
                    torch.testing.assert_close(after[key][tio.DATA], before[key][tio.DATA])
                    np.testing.assert_allclose(after[key].affine, before[key].affine)

    def test_each_subject_gets_its_own_spacing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subjects = [make_subject(root, "s0"), make_subject(root, "s1")]
            fixed, moving = OASISPairs(subjects, spacings=[(1.0, 1.0, 2.0), (1.0, 4.0, 1.0)])[0]
            self.assertEqual(fixed["img"].spatial_shape, (16, 16, 8))
            self.assertEqual(moving["img"].spatial_shape, (16, 4, 16))
            np.testing.assert_allclose(fixed["img"].spacing, (1.0, 1.0, 2.0))
            np.testing.assert_allclose(moving["img"].spacing, (1.0, 4.0, 1.0))
            for subject in (fixed, moving):
                self.assertEqual(subject["seg"].spatial_shape, subject["img"].spatial_shape)
                labels = subject["seg"][tio.DATA]
                self.assertTrue(set(labels.unique().tolist()) <= {0, 3}, "labels must not be interpolated")


if __name__ == "__main__":
    unittest.main()
