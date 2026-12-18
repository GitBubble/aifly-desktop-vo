#!/usr/bin/env python3
"""Generate the 64 calibration tensors required by the Hi3516CV610 ATC flow."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/coco/val2017"),
        help="COCO val2017 image directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data"),
        help="Directory for generated calibration tensors",
    )
    parser.add_argument(
        "--count", type=int, default=64, help="Number of calibration images"
    )
    args = parser.parse_args()

    images = sorted(args.dataset.glob("*.jpg"))
    if len(images) != 5000:
        raise RuntimeError(
            f"expected COCO val2017 to contain 5000 images, found {len(images)}"
        )
    if not 1 <= args.count <= len(images):
        raise ValueError(f"count must be between 1 and {len(images)}")

    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.name != "data":
        raise ValueError("the existing single-image generator writes to ./data")
    generator = Path(__file__).with_name("generate_quant_bin.py")
    selected = [images[i] for i in np.linspace(0, len(images) - 1, args.count, dtype=int)]
    for image in selected:
        subprocess.run(
            [
                sys.executable,
                str(generator),
                "--data_path",
                str(image),
                "--data_type",
                "float32",
                "--img_format",
                "NCHW",
            ],
            cwd=args.output.parent,
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
