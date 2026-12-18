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
import json
import logging
import math
import os
import re
import string
import sys

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

logger = logging.getLogger(__name__)


def read_file_to_dict_basic(file_path):
    result_dict = {}
    num = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line_stripped = line.strip()
            if not line_stripped:
                continue
            parts = line_stripped.split("  ", 1)
            if len(parts) == 2:
                key = parts[0].strip().split("/")[-1].split(".")[0]
                value = parts[1].strip()
                result_dict[key] = value
                num += 1
            else:
                logger.warning("警告：第%d行格式错误，无法分割为key-value：%s", line_num, line)
    logger.info("gt num: %d", num)
    return result_dict


def get_pre(file_path):
    pres = os.listdir(file_path)
    num = 0
    result_dict = {}
    for pre in pres:
        with open(os.path.join(file_path, pre), 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                num += 1
                line_stripped = line.strip()
                key = pre.split(".")[0]
                result_dict[key] = line_stripped
    logger.info("num: %d", num)
    return result_dict


def process(gt, pred_label):
    preds = pred_label
    labels = gt
    correct_num = 0
    all_num = 0
    norm_edit_dis = 0.0
    total_num = 0
    for key in labels:
        total_num += 1
        pre_key = key + "_0"
        if pre_key in preds:
            pred = preds.get(key + "_0").replace(" ", "")
            target = labels[key].replace(" ", "")
            norm_edit_dis += Levenshtein.normalized_distance(pred, target)
            if pred == target:
                correct_num += 1
            all_num += 1
    logger.info("correct_num: %d", correct_num)
    logger.info("all_num: %d", all_num)
    logger.info("total_num: %d", total_num)
    logger.info("labels: %d", len(labels))
    norm_edit_dis += norm_edit_dis
    if all_num == 0:
        return {
            "acc": 0,
            "norm_edit_dis": 0,
        }
    return {
        "acc": correct_num / all_num,
        "norm_edit_dis": 1 - norm_edit_dis / all_num,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description='model ')
    parser.add_argument('--pre_file', type=str, default="./out/result/txt/")
    parser.add_argument('--label_path', type=str, default="./datasets/paddleocr_rec_input/zh_val_labels.txt")

    opt = parser.parse_args()
    gt = read_file_to_dict_basic(opt.label_path)
    pre = get_pre(opt.pre_file)
    result = process(gt, pre)
    logger.info("精度结果: %s", result["acc"])
