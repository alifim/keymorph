"""Download and fingerprint the original 2021 Task 3 evaluation script."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


SOURCE_URL = "https://drive.google.com/uc?export=download&id=1NDbrM3M2UNBWQd9S9tcrPv_EzI0piOWP"
DOWNLOAD_URL = "https://drive.usercontent.google.com/download?id=1NDbrM3M2UNBWQd9S9tcrPv_EzI0piOWP&export=download&confirm=t"
EXPECTED_SHA256 = "c96b4956e4cba1d6fc7d5add45d2ef33218cb05966223932e5fde07f51f9d59f"


def download_evaluator(data_root):
    root = Path(data_root).resolve()
    source_path = root / "reference/learn2reg2021/evaluation.py"
    if source_path.is_file() and hashlib.sha256(source_path.read_bytes()).hexdigest() == EXPECTED_SHA256:
        content = source_path.read_bytes()
    else:
        with urlopen(DOWNLOAD_URL, timeout=30) as response:
            content = response.read(100_001)
        if len(content) > 100_000 or hashlib.sha256(content).hexdigest() != EXPECTED_SHA256:
            raise ValueError("The evaluation download differs from the verified 2021 script; inspect it before changing the scorer")
        ast.parse(content)
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(content)
    provenance = {"source_url": SOURCE_URL, "source_page": "https://learn2reg.grand-challenge.org/Learn2Reg2021/",
                  "sha256": EXPECTED_SHA256, "surface_distance_version": "0.1",
                  "submission_shape": [3, 80, 96, 112], "submission_dtype": "float16",
                  "displacement_units": "voxels on the full-resolution original grid",
                  "upsampling": "scipy.ndimage.zoom(component, 2, order=2)",
                  "sdlogj": "std(log(clip(jacobian_determinant(displacement) + 3, 1e-9, 1e9)))",
                  "aggregate_std_ddof": 1, "aggregate_30": "30th percentile"}
    metadata = root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    (metadata / "learn2reg2021_evaluator.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Verified original 2021 evaluator: {source_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "dataset/oasis_l2r2021")
    download_evaluator(parser.parse_args().data_root)
