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

# need install ultralytics first 
"""Evaluate CV610 C++ postprocessed detections with Ultralytics OBBValidator.

The C++ TSV contains post-NMS xywhr detections in the 1024x1024 model frame.
This script uses the official dataset loader, validator batch preparation,
ProbIoU matching, and AP implementation.
"""
import argparse
import hashlib
import json
import logging
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import ultralytics
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
from ultralytics.models.yolo.obb.val import OBBValidator


SUPPORTED = "8.3.239"
NAMES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool",
]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_sha256(path):
    return sha256(inspect.getfile(path))


def make_validator(data, split, out):
    if ultralytics.__version__ != SUPPORTED:
        raise RuntimeError(f"requires Ultralytics {SUPPORTED}, found {ultralytics.__version__}")
    v = OBBValidator(save_dir=out, args={
        "task": "obb", "mode": "val", "split": split, "imgsz": 1024,
        "batch": 1, "rect": False, "conf": 0.01, "iou": 0.7,
        "max_det": 300, "half": False, "device": "cpu", "workers": 0,
        "cache": False, "plots": False, "save_json": False, "save_txt": False,
        "verbose": True,
    })
    v.device = torch.device("cpu")
    v.training = False
    v.stride = 32
    v.data = data
    v.init_metrics(SimpleNamespace(names=data["names"], end2end=False))
    return v


def load_images(data, split, validator):
    split_path = data.get(split)
    if not isinstance(split_path, str) or not Path(split_path).is_dir():
        raise ValueError(f"{split} must resolve to an image directory")
    images = sorted(
        p.resolve() for p in Path(split_path).rglob("*")
        if p.is_file() and p.suffix[1:].lower() in IMG_FORMATS
    )
    if not images or len({p.stem for p in images}) != len(images):
        raise ValueError("empty dataset or duplicate tile stems")

    scan_messages = []

    def no_cache_write(prefix, path, payload, version):
        payload["version"] = version
        scan_messages.extend(str(message) for message in payload.get("msgs", []))

    with patch("ultralytics.data.dataset.load_dataset_cache_file",
               side_effect=FileNotFoundError), patch(
                   "ultralytics.data.dataset.save_dataset_cache_file",
                   side_effect=no_cache_write):
        loader = validator.get_dataloader(split_path, batch_size=1)
    actual = [Path(p).resolve() for p in loader.dataset.im_files]
    if not actual or len(set(actual)) != len(actual) or not set(actual).issubset(images):
        raise ValueError("official loader returned empty, duplicate or unknown images")
    accepted = set(actual)
    excluded = [image for image in images if image not in accepted]
    if excluded:
        logging.warning("Official loader excluded %d of %d candidate images; "
                        "metrics cover only %d accepted images",
                        len(excluded), len(images), len(actual))
    return loader, actual, {
        "candidate_images": len(images),
        "accepted_images": len(actual),
        "excluded_images": len(excluded),
        "candidate_image_paths": [str(image) for image in images],
        "accepted_image_paths": [str(image) for image in actual],
        "excluded_image_paths": [str(image) for image in excluded],
        "official_loader_messages": scan_messages,
        "exclusion_policy": "unmodified Ultralytics official loader",
    }


def check_result_files(result_dir, images, excluded_images):
    if not result_dir.is_dir():
        raise ValueError(f"TSV result directory does not exist: {result_dir}")
    expected = {f"{image.stem}.tsv" for image in images}
    excluded = {f"{Path(image).stem}.tsv" for image in excluded_images}
    actual = {path.name for path in result_dir.glob("*.tsv") if path.is_file()}
    return {
        "postprocess_tsv_files": len(actual),
        "missing_accepted_tsv": sorted(expected - actual),
        "unknown_tsv": sorted(actual - expected - excluded),
        "ignored_excluded_tsv": sorted(actual & excluded),
    }


def read_tsv(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 7:
            raise ValueError(f"expected 7 TSV columns in {path}: {line!r}")
        cx, cy, w, h, angle, score = map(float, fields[:6])
        cls = int(fields[6])
        if not (0 <= cls < len(NAMES)) or not np.isfinite([cx, cy, w, h, angle, score]).all():
            raise ValueError(f"invalid detection row in {path}: {line!r}")
        rows.append((cx, cy, w, h, angle, score, cls))
    if rows:
        values = torch.tensor(rows, dtype=torch.float32)
        return {
            "bboxes": values[:, :5],
            "conf": values[:, 5],
            "cls": values[:, 6],
        }
    return {
        "bboxes": torch.zeros((0, 5), dtype=torch.float32),
        "conf": torch.zeros((0,), dtype=torch.float32),
        "cls": torch.zeros((0,), dtype=torch.float32),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="DOTAv1.yaml")
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--result_dir", required=True, type=Path,
                        help="C++ per-image TSV directory")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"output directory already exists: {args.out}")
    data = check_det_dataset(str(args.data.resolve()), autodownload=False)
    names = [data["names"][i] for i in range(len(data["names"]))]
    if names != NAMES:
        raise ValueError("DOTA class names/order do not match the model")
    args.out.mkdir(parents=True)
    v = make_validator(data, args.split, args.out)
    loader, images, coverage = load_images(data, args.split, v)
    coverage.update(check_result_files(args.result_dir, images,
                                       coverage["excluded_image_paths"]))
    missing = coverage["missing_accepted_tsv"]
    unknown = coverage["unknown_tsv"]
    coverage["tsv_gate"] = "FAILED" if missing or unknown else "PASS"
    (args.out / "dataset_coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8")
    if missing or unknown:
        raise ValueError(
            f"postprocess TSV set mismatch: missing accepted={len(missing)}, "
            f"unknown={len(unknown)}; see dataset_coverage.json"
        )

    rows = []
    seen_tiles = set()
    for index, batch in enumerate(loader, 1):
        if index > len(images):
            raise ValueError("official loader produced unexpected extra batches")
        image = images[index - 1]
        if Path(batch["im_file"][0]).resolve() != image:
            raise ValueError(f"loader order mismatch at {image}")
        tile = image.stem
        if tile in seen_tiles:
            raise ValueError(f"duplicate image tile: {tile}")
        seen_tiles.add(tile)
        batch = v.preprocess(batch)
        pred = read_tsv(args.result_dir / f"{tile}.tsv")
        v.update_metrics([pred], batch)
        rows.append({"tile": tile, "detections": len(pred["cls"]),
                     "targets": int((batch["batch_idx"] == 0).sum())})
        if index % 250 == 0 or index == len(images):
            logging.info("EVALUATE %d/%d", index, len(images))

    if len(rows) != len(images):
        raise ValueError(f"incomplete loader iteration: {len(rows)}/{len(images)}")
    metrics = v.get_stats()
    v.finalize_metrics()
    classes = []
    for i, cls in enumerate(v.metrics.ap_class_index):
        precision, recall, ap50, ap = v.metrics.class_result(i)
        classes.append({
            "class_id": int(cls), "name": NAMES[int(cls)],
            "precision": float(precision), "recall": float(recall),
            "AP50": float(ap50), "AP50_95": float(ap),
        })
    report = {
        "status": "COMPLETED_WITH_EXCLUSIONS" if coverage["excluded_images"] else "COMPLETE",
        "split": args.split,
        "images": len(images),
        "candidate_images": coverage["candidate_images"],
        "accepted_images": len(images),
        "excluded_images": coverage["excluded_images"],
        "evaluation_scope": "all images accepted by the official loader",
        "coverage_report": "dataset_coverage.json",
        "ultralytics": ultralytics.__version__,
        "validator": "OBBValidator official dataloader + update_metrics",
        "parameters": {"imgsz": 1024, "conf": 0.01, "iou": 0.7, "max_det": 300},
        "metrics": metrics,
        "classes": classes,
        "data_yaml_sha256": sha256(args.data),
        "postprocess_tsv_files": coverage["postprocess_tsv_files"],
        "ignored_excluded_tsv_files": len(coverage["ignored_excluded_tsv"]),
        "postprocess": "CV610 C++ raw decode + multi-label rotated Fast-NMS",
        "obb_validator_source_sha256": source_sha256(OBBValidator),
        "dataset_yaml_sha256": sha256(args.data),
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / "per_image_counts.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    logging.info("%s", json.dumps(report, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    torch.set_num_threads(4)
    main()
