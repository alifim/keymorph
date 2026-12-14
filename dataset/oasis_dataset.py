"""OASIS loaders with the official Learn2Reg validation split."""

import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch
import torchio as tio
from torch.utils.data import DataLoader, Dataset

from dataset.utils import KeyMorphDataset


def assign_group(image_path, seed):
    """Stable A/B group from the image file name, independent of where the dataset lives."""
    digest = hashlib.sha256(f"{seed}:{Path(image_path).name}".encode()).digest()
    return "A" if digest[0] % 2 == 0 else "B"


class OASISPairs(Dataset):
    """Load fresh subjects for each pair, without caching volumes across pairs."""

    def __init__(self, subjects, transform=None, pairs=None, spacings=None):
        self.subjects = subjects
        self.transform = transform
        self.pairs = pairs
        # Per-subject target spacing in canonical (RAS) axis order, or None to keep 1 mm.
        self.spacings = spacings

    def __len__(self):
        return len(self.pairs) if self.pairs is not None else len(self.subjects) * (len(self.subjects) - 1)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.pairs is None:
            fixed_index, moving_index = divmod(index, len(self.subjects) - 1)
            moving_index += moving_index >= fixed_index
        else:
            fixed_index, moving_index = self.pairs[index]
        result = []
        for subject_index, modality in ((fixed_index, "fixed"), (moving_index, "moving")):
            subject = deepcopy(self.subjects[subject_index])
            subject["modality"] = modality
            subject.load()
            spacing = self.spacings[subject_index] if self.spacings is not None else None
            if spacing is not None:
                # Reorient first so (x, y, z) means (R, A, S): z is axial slice thickness,
                # y is coronal. The model maps predictions back to the original grid via the
                # resampled image's affine (scripts/oasis_benchmark.py:frame_transforms).
                subject = tio.Resample(tuple(spacing))(tio.ToCanonical()(subject))
            if self.transform is not None:
                subject = self.transform(subject)
            result.append(subject)
        return tuple(result)


class OASISDataset(KeyMorphDataset):
    num_seg_classes = 36  # Channel i always corresponds to anatomical label i.

    def __init__(self, data_root, group_spacings=None, group_seed=23, all_val_pairs=False):
        """group_spacings: optional {"A": (x, y, z), "B": (x, y, z)} target spacing in mm.

        Each subject (train and validation alike) is assigned to group A or B by
        `assign_group`, and resampled to that group's spacing when loaded.
        all_val_pairs: test loaders yield every ordered pair of the validation
        subjects instead of the official Learn2Reg pairs.
        """
        self.data_root = Path(data_root).resolve()
        self.group_spacings = group_spacings
        self.group_seed = group_seed
        self.all_val_pairs = all_val_pairs
        train_csv = self.data_root / "train_subjects.csv"
        val_csv = self.data_root / "val_pairs.csv"
        if not train_csv.is_file() or not val_csv.is_file():
            raise FileNotFoundError("Prepare OASIS first with: python scripts/prepare_oasis.py")
        with train_csv.open(newline="") as file:
            train_rows = list(csv.DictReader(file))
        with val_csv.open(newline="") as file:
            val_rows = list(csv.DictReader(file))

        def image_path(row, prefix=""):
            return Path(row[f"{prefix}img_path"]).resolve()

        train_images = [image_path(row) for row in train_rows]
        val_pairs = [(image_path(row, "fixed_"), image_path(row, "moving_")) for row in val_rows]
        val_images = {image for pair in val_pairs for image in pair}
        if len(train_images) < 2 or len(set(train_images)) != len(train_images):
            raise ValueError("Training CSV must contain at least two distinct subjects without duplicates")
        if set(train_images) & val_images:
            raise ValueError("OASIS training and validation subjects overlap")
        if any(row["train"].lower() != "true" for row in train_rows):
            raise ValueError("All training subjects must have train=true")
        if any(row["train"].lower() != "false" for row in val_rows):
            raise ValueError("All validation pairs must have train=false")

        dataset_root = self.data_root / "raw/OASIS"
        manifest = json.loads((dataset_root / "OASIS_dataset.json").read_text())
        config = json.loads((self.data_root / "metadata/OASIS_VAL_evaluation_config.json").read_text())
        official_pairs = [tuple((dataset_root / pair[side]).resolve() for side in ("fixed", "moving"))
                          for pair in config["eval_pairs"]]
        if not official_pairs or val_pairs != official_pairs or config["eval_pairs"] != manifest["registration_val"]:
            raise ValueError("Validation CSV must match the official pair order and direction")
        mapping_path = self.data_root / "metadata/learn2reg2021_validation_mapping.json"
        if mapping_path.is_file():
            mapping = json.loads(mapping_path.read_text())
            original_pair_path = self.data_root / "metadata/learn2reg2021_pairs_val.csv"
            if hashlib.sha256(original_pair_path.read_bytes()).hexdigest() != mapping["pairs_csv_sha256"]:
                raise ValueError("The original 2021 pair CSV changed; rerun scripts/verify_oasis_2021.py")
            with original_pair_path.open(newline="") as file:
                original_pairs = list(csv.DictReader(file, skipinitialspace=True))
            recorded_ids = [tuple(int(row[f"{side}_case_id_2021"]) for side in ("fixed", "moving")) for row in val_rows]
            expected_ids = [tuple(int(row[side]) for side in ("fixed", "moving")) for row in original_pairs]
            translated_pairs = [tuple((dataset_root / mapping["subjects"][str(case)]["image"]).resolve() for case in pair)
                                for pair in expected_ids]
            if recorded_ids != expected_ids or translated_pairs != official_pairs:
                raise ValueError("Validation CSV must retain the verified original 2021 case IDs and pair order")
        expected_train = {(dataset_root / row["image"]).resolve() for row in manifest["training"]} - val_images
        if set(train_images) != expected_train:
            raise ValueError("Training CSV must contain exactly the subjects outside official validation")
        records = {(dataset_root / row["image"]).resolve(): row for row in manifest["training"]}

        def subject(row, prefix=""):
            paths = {key: Path(row[f"{prefix}{key}_path"]).resolve() for key in ("img", "seg", "mask")}
            record = records[paths["img"]]
            for key, field in (("img", "image"), ("seg", "label"), ("mask", "mask")):
                if paths[key] != (dataset_root / record[field]).resolve():
                    raise ValueError(f"CSV {key} path does not match the dataset manifest for {paths['img']}")
            for path in paths.values():
                if not path.is_file():
                    raise FileNotFoundError(path)
            return tio.Subject(img=tio.ScalarImage(paths["img"]),
                               seg=tio.LabelMap(paths["seg"]), mask=tio.LabelMap(paths["mask"]), modality="MR")

        self.train_subjects = [subject(row) for row in train_rows]
        self.val_subjects = []
        self.val_pairs = []
        val_indices = {}
        for row in val_rows:
            pair = []
            for side in ("fixed", "moving"):
                path = image_path(row, f"{side}_")
                prepared_subject = subject(row, f"{side}_")
                if path not in val_indices:
                    val_indices[path] = len(self.val_subjects)
                    self.val_subjects.append(prepared_subject)
                pair.append(val_indices[path])
            self.val_pairs.append(tuple(pair))
        self.seg_available = True
        self.train_spacings = self._spacings(self.train_subjects)
        self.val_spacings = self._spacings(self.val_subjects)

    def _spacings(self, subjects):
        if self.group_spacings is None:
            return None
        return [self.group_spacings[assign_group(subject["img"].path, self.group_seed)] for subject in subjects]

    def group_counts(self):
        """{"train": {"A": n, "B": n}, "val": {...}} for logging the split."""
        counts = {}
        for split, subjects in (("train", self.train_subjects), ("val", self.val_subjects)):
            groups = [assign_group(subject["img"].path, self.group_seed) for subject in subjects]
            counts[split] = {group: groups.count(group) for group in ("A", "B")}
        return counts

    def get_subjects(self, train):
        if train:
            return {"MR": self.train_subjects}
        return ([self.val_subjects[f] for f, _ in self.val_pairs],
                [self.val_subjects[m] for _, m in self.val_pairs])

    def get_train_val_loaders(self, batch_size, num_workers, mix_modalities, train_transform,
                              val_transform=None, val_ratio=0.1, seed=23):
        # The official split replaces the generic random split, including val_ratio.
        train_loader = DataLoader(OASISPairs(self.train_subjects, train_transform, spacings=self.train_spacings),
                                  batch_size=batch_size,
                                  num_workers=num_workers, shuffle=True, generator=torch.Generator().manual_seed(seed))
        val_loader = self.get_test_loaders(batch_size, num_workers, val_transform, [])
        return train_loader, val_loader

    def get_test_loaders(self, batch_size, num_workers, transform, list_of_mods):
        # Local evaluation uses the labeled official validation pairs. Hidden test
        # subjects have no public labels and are not included in these loaders.
        pairs = self.val_pairs
        if self.all_val_pairs:
            count = len(self.val_subjects)
            pairs = [(f, m) for f in range(count) for m in range(count) if f != m]
        return DataLoader(OASISPairs(self.val_subjects, transform, pairs, self.val_spacings),
                          batch_size=batch_size, num_workers=num_workers, shuffle=False)
