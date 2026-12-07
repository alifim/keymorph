import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torchio as tio

from dataset.oasis_dataset import OASISDataset, OASISPairs
from keymorph.utils import one_hot
from scripts.hyperparameters import get_train_transform
from scripts.prepare_oasis import prepare_oasis
from scripts.verify_oasis_2021 import verify_oasis_2021


class TestOASIS(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        raw = self.root / "raw/OASIS"
        (self.root / "metadata").mkdir()
        for folder in ("imagesTr", "labelsTr", "masksTr"):
            (raw / folder).mkdir(parents=True)
        records = []
        image = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
        label = np.array([0, 2, 35, 0, 2, 35, 0, 2], dtype=np.int16).reshape(2, 2, 2)
        for index in range(1, 6):
            filename = f"OASIS_{index:04d}_0000.nii.gz"
            for folder, array in (("imagesTr", image + index), ("labelsTr", label), ("masksTr", (label > 0).astype(np.uint8))):
                nib.save(nib.Nifti1Image(array, np.eye(4)), raw / folder / filename)
            records.append({"image": f"./imagesTr/{filename}", "label": f"./labelsTr/{filename}", "mask": f"./masksTr/{filename}"})
        self.pairs = [{"fixed": records[2]["image"], "moving": records[3]["image"]},
                      {"fixed": records[3]["image"], "moving": records[4]["image"]}]
        (raw / "OASIS_dataset.json").write_text(json.dumps({"training": records, "registration_val": self.pairs}))
        (self.root / "metadata/OASIS_VAL_evaluation_config.json").write_text(json.dumps({"eval_pairs": self.pairs}))

    def test_official_split_and_pair_direction(self):
        summary = prepare_oasis(self.root)
        self.assertEqual((summary["training_subjects"], summary["validation_subjects"], summary["validation_pairs"]), (2, 3, 2))
        dataset = OASISDataset(self.root)
        transform = get_train_transform("baseline", preserve_labels=True)
        loaders = dataset.get_loaders(1, 0, False, transform, [], val_transform=transform)
        self.assertEqual({name: len(loader.dataset) for name, loader in loaders.items()},
                         {"pretrain": 2, "train": 2, "val": 2, "eval": 2})
        for index, (fixed, moving) in enumerate(loaders["eval"]):
            self.assertEqual(Path(fixed["img"]["path"][0]).name, Path(self.pairs[index]["fixed"]).name)
            self.assertEqual(Path(moving["img"]["path"][0]).name, Path(self.pairs[index]["moving"]).name)
            self.assertEqual(torch.unique(fixed["seg"][tio.DATA]).tolist(), [0, 2, 35])
            self.assertEqual(torch.unique(fixed["mask"][tio.DATA]).tolist(), [0, 1])
            self.assertEqual(fixed["img"][tio.DATA].min().item(), 0)
            self.assertEqual(fixed["img"][tio.DATA].max().item(), 1)
            self.assertTrue(torch.equal(fixed["img"]["affine"], moving["img"]["affine"]))

    def test_training_pairs_exclude_self_and_dont_cache_volumes(self):
        prepare_oasis(self.root)
        dataset = OASISDataset(self.root)
        pairs = OASISPairs(dataset.train_subjects)
        ordered_paths = [(str(f["img"].path), str(m["img"].path)) for f, m in pairs]
        self.assertEqual(len(set(ordered_paths)), 2)
        self.assertTrue(all(f != m for f, m in ordered_paths))
        self.assertTrue(all(not subject["img"]._loaded for subject in dataset.train_subjects))

    def test_rejects_subject_leakage(self):
        prepare_oasis(self.root)
        path = self.root / "train_subjects.csv"
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        rows[0]["img_path"] = str(self.root / "raw/OASIS" / self.pairs[0]["fixed"])
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "overlap"):
            OASISDataset(self.root)

    def test_rejects_reversed_validation_pair(self):
        prepare_oasis(self.root)
        path = self.root / "val_pairs.csv"
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        for kind in ("img", "seg", "mask"):
            f, m = f"fixed_{kind}_path", f"moving_{kind}_path"
            rows[0][f], rows[0][m] = rows[0][m], rows[0][f]
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "order and direction"):
            OASISDataset(self.root)

    def test_missing_file_stops_preparation(self):
        (self.root / "raw/OASIS/labelsTr/OASIS_0001_0000.nii.gz").unlink()
        with self.assertRaises(FileNotFoundError):
            prepare_oasis(self.root)
        self.assertFalse((self.root / "train_subjects.csv").exists())

    def test_rejects_segmentation_from_another_subject(self):
        prepare_oasis(self.root)
        path = self.root / "train_subjects.csv"
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        rows[0]["seg_path"] = rows[1]["seg_path"]
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "seg path does not match"):
            OASISDataset(self.root)

    def test_fixed_channels_preserve_missing_label_ids(self):
        seg = torch.tensor([0, 2, 35]).reshape(1, 1, 1, 1, 3)
        encoded = one_hot(seg, num_classes=36)
        self.assertEqual(encoded.shape, (1, 36, 1, 1, 3))
        self.assertTrue(torch.equal(encoded.argmax(1), seg[:, 0]))
        self.assertEqual(encoded[:, 1].sum().item(), 0)
        self.assertTrue(torch.all(encoded.sum(1) == 1))
        for invalid in (-1, 36, 0.5, float("nan")):
            with self.subTest(label=invalid), self.assertRaises(ValueError):
                one_hot(torch.tensor([invalid]).reshape(1, 1, 1, 1, 1), num_classes=36)

    def make_original_2021_release(self, corrupt_image=False):
        metadata = self.root / "metadata"
        with (metadata / "learn2reg2021_pairs_val.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerows([["fixed", " moving"], [438, 439], [439, 440]])
        archive_dir = self.root / "raw/learn2reg2021"
        archive_dir.mkdir()
        with zipfile.ZipFile(archive_dir / "L2R_2021_Task3_validation_skull_stripped.zip", "w") as archive:
            for old_case, new_case in zip(range(438, 441), range(3, 6)):
                for prefix, folder in (("img", "imagesTr"), ("seg", "labelsTr")):
                    path = self.root / "raw/OASIS" / folder / f"OASIS_{new_case:04d}_0000.nii.gz"
                    if corrupt_image and old_case == 438 and prefix == "img":
                        path = self.root / "raw/OASIS/imagesTr/OASIS_0001_0000.nii.gz"
                    archive.write(path, f"{prefix}{old_case:04d}.nii.gz")

    def test_original_2021_pair_ids_are_verified_and_preserved(self):
        self.make_original_2021_release()
        report = verify_oasis_2021(self.root)
        self.assertEqual(report["subjects"]["438"]["image"], self.pairs[0]["fixed"])
        self.assertTrue(prepare_oasis(self.root)["original_2021_pairs_verified"])
        OASISDataset(self.root)
        with (self.root / "val_pairs.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["fixed_case_id_2021"], "0438")
        self.assertEqual(rows[-1]["moving_case_id_2021"], "0440")

    def test_2021_mapping_rejects_different_image_voxels(self):
        self.make_original_2021_release(corrupt_image=True)
        with self.assertRaisesRegex(ValueError, "different image voxels"):
            verify_oasis_2021(self.root)
        self.assertFalse((self.root / "metadata/learn2reg2021_validation_mapping.json").exists())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
