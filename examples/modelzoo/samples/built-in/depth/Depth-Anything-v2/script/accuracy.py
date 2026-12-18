# Copyright (c) ModelZoo. 2025-2026. All rights reserved.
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
import fnmatch
import json
import logging
import os
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm


def find_matching_key_regex(annotations, filename):
    for key in annotations.keys():
        if key.startswith("images/") and f"/{filename}" in key:
            return key
    return None


def evaluate(opt):
    logging.info("Evaluating accuracy...")

    with open('../datasets/DA-2K/annotations.json', 'r') as f:
        annotations = json.load(f)

    with open('../data/file_list.json', 'r') as f:
        file_list_data = json.load(f)
        lines = [item[0] for item in file_list_data.get('fileList', [])]

    points_num = 0
    acc_num = 0
    for i in tqdm(range(len(lines))):
        img_rel_path = lines[i]
        out_path = Path(img_rel_path).stem
        file_path = out_path
        out_filepath = f"{opt.output}/{file_path}_0.bin"

        # Read the original image to get its shape
        original_img = cv2.imread(img_rel_path)
        if original_img is None:
            logging.warning(f"Failed to read image: {img_rel_path}")
            continue
        h, w = original_img.shape[:2]

        # Load the inference result
        try:
            inference_result = np.fromfile(out_filepath, dtype=np.float32)
        except Exception as e:
            logging.warning(f"Failed to read {out_filepath}: {e}")
            continue

        if inference_result.size != h * w:
            logging.warning(f"Shape mismatch for {out_filepath}. Expected {h*w} but got {inference_result.size}")
            continue

        depth = inference_result.reshape((h, w))

        matching_key = find_matching_key_regex(annotations, out_path)
        if not matching_key:
            logging.warning(f"No annotation found for {out_path}")
            continue

        points = annotations[matching_key]
        for point in points:
            points_num += 1
            point_gt1 = point['point1']
            point_gt2 = point['point2']

            # Use original h, w indices for depth array
            point_infer1 = depth[point_gt1[0], point_gt1[1]]
            point_infer2 = depth[point_gt2[0], point_gt2[1]]

            if point_infer1 > point_infer2:
                acc_num += 1

    if points_num > 0:
        accuracy = acc_num / points_num
        logging.info(f"Accuracy: {accuracy:.4f} ({acc_num}/{points_num})")
        return accuracy
    else:
        logging.warning("No valid points found to evaluate.")
        return 0.0

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description='Depth Anything V2 Accuracy Evaluation')
    parser.add_argument('--output',
                        default="../out/result/bin",
                        type=str)

    opt = parser.parse_args()

    evaluate(opt)
