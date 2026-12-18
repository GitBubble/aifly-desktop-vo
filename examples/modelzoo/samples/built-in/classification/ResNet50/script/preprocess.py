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

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import cv2
from PIL import Image

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

MAX_DECODE_PIXELS = 2 * 1024 * 1024
MIN_DECODE_SHORT_EDGE = 256
DECODE_FLAGS = {
    2: cv2.IMREAD_REDUCED_COLOR_2,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    8: cv2.IMREAD_REDUCED_COLOR_8,
}


def prepare_image(source, output, resize):
    with Image.open(source) as image:
        width, height = image.size
    if width * height <= MAX_DECODE_PIXELS:
        return source, None

    for divisor, flag in DECODE_FLAGS.items():
        decoded_width = (width + divisor - 1) // divisor
        decoded_height = (height + divisor - 1) // divisor
        if (decoded_width * decoded_height <= MAX_DECODE_PIXELS
                and min(decoded_width, decoded_height) >= max(resize, MIN_DECODE_SHORT_EDGE)):
            break
    else:
        raise ValueError(f"JPEG cannot satisfy decode budget and short edge {resize}: {source}")

    stat = source.stat()
    signature = f"{source}:{stat.st_size}:{stat.st_mtime_ns}:{divisor}"
    cache_key = hashlib.sha256(signature.encode()).hexdigest()[:16]
    target = output / cache_key / (source.stem + ".png")
    if not target.is_file():
        image = cv2.imread(str(source), flag | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape[:2] != (decoded_height, decoded_width):
            raise ValueError(f"JPEG decode dimensions do not match plan: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp.png")
        if not cv2.imwrite(str(temporary), image):
            raise OSError(f"cannot write cache image: {target}")
        temporary.replace(target)
    record = {"source": str(source), "cache": str(target), "divisor": divisor,
              "original_size": [width, height], "decoded_size": [decoded_width, decoded_height]}
    return target, record


def prepare_file_list(file_list, output, resize, base=None):
    base = file_list.parent if base is None else base
    data = json.loads(file_list.read_text(encoding="utf-8"))
    entries = data.get("fileList")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"empty or invalid fileList: {file_list}")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    records = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    sources = {record["cache"]: record["source"] for record in records.values()}
    changed = 0
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, list) or len(entry) != 1 or not isinstance(entry[0], str):
            raise ValueError(f"expected single-image entry: {entry}")
        path = Path(os.path.abspath(base / entry[0]))
        source = Path(sources.get(str(path), str(path)))
        if source.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        target, record = prepare_image(source, output, resize)
        if record is not None:
            records[str(target)] = record
            changed += 1
        entry[0] = os.path.relpath(target, base)
        if index % 10000 == 0:
            logging.info("checked %d/%d images", index, len(entries))

    # 图片全部准备成功后才更新清单；先保存来源记录，重复执行仍能检查原图变化。
    manifest_path.with_suffix(".tmp").write_text(
        json.dumps(records, ensure_ascii=False, indent=4), encoding="utf-8")
    manifest_path.with_suffix(".tmp").replace(manifest_path)
    temporary = file_list.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")
    temporary.replace(file_list)
    logging.info("prepared %d images, %d JPEGs use reduced decode cache: %s",
                 len(entries), changed, file_list)


def main():
    parser = argparse.ArgumentParser(description="Prepare large JPEGs before board inference.")
    parser.add_argument("--file-list", required=True, type=Path)
    parser.add_argument("--output", default=Path("data/preprocessed"), type=Path)
    parser.add_argument("--cfg", default=Path("data/cfg.txt"), type=Path)
    args = parser.parse_args()
    cfg = {}
    for line in args.cfg.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            cfg[key.strip()] = value.strip()
    resize_value = cfg.get("resize_size")
    if resize_value is None:
        raise ValueError("resize_size is missing from config")
    resize = int(resize_value)
    if resize <= 0:
        raise ValueError("resize_size must be positive")
    prepare_file_list(args.file_list.resolve(), args.output.resolve(), resize,
                      args.cfg.resolve().parent.parent / "out")


if __name__ == "__main__":
    main()
