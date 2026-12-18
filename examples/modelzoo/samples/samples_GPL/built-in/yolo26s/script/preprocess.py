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

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

INPUT_SIZE = (640, 640)
LETTERBOX_COLOR = (114, 114, 114)
PIXEL_SCALE = 1.0 / 255.0
ROUND_EPSILON = 0.1


TARGET_IMAGE_STEMS = (
    "000000026564",
    "000000060823",
    "000000166391",
    "000000175438",
    "000000191845",
    "000000253742",
    "000000286908",
    "000000304984",
    "000000322211",
    "000000340697",
    "000000370478",
    "000000388846",
    "000000435081",
    "000000454661",
    "000000470773",
    "000000520077",
)


def letterbox(image: np.ndarray, new_shape: tuple[int, int] = INPUT_SIZE) -> tuple[np.ndarray, float, tuple[int, int]]:
    if image is None or image.size == 0:
        raise ValueError("input image is empty")
    shape = image.shape[:2]
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * ratio)), int(round(shape[0] * ratio))
    pad_w = new_shape[1] - new_unpad[0]
    pad_h = new_shape[0] - new_unpad[1]
    pad_w /= 2
    pad_h /= 2

    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top = int(round(pad_h - ROUND_EPSILON))
    bottom = int(round(pad_h + ROUND_EPSILON))
    left = int(round(pad_w - ROUND_EPSILON))
    right = int(round(pad_w + ROUND_EPSILON))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=LETTERBOX_COLOR)
    return image, float(ratio), (left, top)


def preprocess_image(image_path: Path, input_hw: tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read image: {image_path}")
    processed, _, _ = letterbox(image, input_hw)
    processed = processed[:, :, ::-1].transpose(2, 0, 1)
    processed = np.ascontiguousarray(processed, dtype=np.float32) * PIXEL_SCALE
    return processed[None]


def target_images(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise ValueError(f"input path does not exist or is not a directory: {input_dir}")
    image_paths = [input_dir / f"{stem}.jpg" for stem in TARGET_IMAGE_STEMS]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise ValueError(f"missing target images: {', '.join(missing)}")
    return image_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess fixed yolo26s ATC calibration images into .bin files.")
    parser.add_argument(
        "--input", required=True, type=Path,
        help="COCO val2017 image directory containing target .jpg files.",
    )
    parser.add_argument("--output", default=Path("../data/prep_data"), type=Path, help="Output bin directory.")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    image_paths = target_images(args.input)
    tensors = [preprocess_image(image_path) for image_path in image_paths]
    batch = np.ascontiguousarray(np.concatenate(tensors, axis=0))
    out_path = args.output / "calibration.bin"
    batch.tofile(out_path)

    logger.info("processed %d images to %s", len(image_paths), out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
