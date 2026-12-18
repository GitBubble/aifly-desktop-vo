# Copyright (c) ModelZoo. 2026-2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


#!/usr/bin/env python3
"""Generate the three FP32 NCHW calibration BINs used by the CV610 ATC example."""

import argparse
import logging
import math
from pathlib import Path

import cv2
import numpy as np


DEFAULT_IMAGES = (
    "000000000139.jpg",
    "000000000285.jpg",
    "000000000632.jpg",
)
SIZE = 640
BATCH_SIZE = 1
CHANNEL_COUNT = 3
FP32_BYTES = 4
PIXEL_VALUE_MAX = 255.0
EXPECTED_SHAPE = (BATCH_SIZE, CHANNEL_COUNT, SIZE, SIZE)


def round_like_cpp(value: float) -> int:
    """Match std::round for the non-negative letterbox dimensions and padding."""
    return math.floor(value + 0.5)


def preprocess(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]
    # Match the sample C++ LetterBox(..., false): do not upscale small images.
    ratio = min(SIZE / height, SIZE / width, 1.0)
    resized_width = round_like_cpp(width * ratio)
    resized_height = round_like_cpp(height * ratio)
    if (resized_width, resized_height) != (width, height):
        image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    pad_width = (SIZE - resized_width) / 2
    pad_height = (SIZE - resized_height) / 2
    left = round_like_cpp(pad_width - 0.1)
    right = round_like_cpp(pad_width + 0.1)
    top = round_like_cpp(pad_height - 0.1)
    bottom = round_like_cpp(pad_height + 0.1)
    image = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    rgb_chw = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    tensor = np.ascontiguousarray(rgb_chw[None], dtype=np.float32) / np.float32(PIXEL_VALUE_MAX)
    if tensor.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected tensor shape for {image_path}: {tensor.shape}")
    return tensor


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True, help="COCO val2017 image directory")
    parser.add_argument("--output-dir", type=Path, default=Path("data/bins"))
    parser.add_argument(
        "--images",
        nargs=3,
        metavar=("IMAGE1", "IMAGE2", "IMAGE3"),
        default=DEFAULT_IMAGES,
        help="Exactly three image filenames; defaults to the documented CV610 calibration set",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, filename in enumerate(args.images):
        image_path = args.image_root / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Calibration image does not exist: {image_path}")
        output_path = args.output_dir / f"{index:06d}_{Path(filename).stem}.bin"
        tensor = preprocess(image_path)
        tensor.astype("<f4", copy=False).tofile(output_path)
        expected_bytes = math.prod(EXPECTED_SHAPE) * FP32_BYTES
        if output_path.stat().st_size != expected_bytes:
            raise IOError(f"Unexpected BIN size for {output_path}: {output_path.stat().st_size}")
        logging.info("%s -> %s (%d bytes, FP32 NCHW)", image_path, output_path, expected_bytes)


if __name__ == "__main__":
    main()
