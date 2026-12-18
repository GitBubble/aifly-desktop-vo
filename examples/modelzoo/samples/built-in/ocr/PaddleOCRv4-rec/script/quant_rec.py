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
import sys
from PIL import Image

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

logger = logging.getLogger(__name__)

# Fixed calibration samples preserve the Hi3516CV610 conversion input order.
CV610_CALIBRATION_IMAGES = (
    "zh_val_1_98.png",
    "zh_val_1_57.png",
    "zh_val_1_23.png",
    "zh_val_1_37.png",
    "zh_val_1_109.png",
    "zh_val_1_49.png",
    "zh_val_1_17.png",
    "zh_val_1_102.png",
    "zh_val_1_110.png",
    "zh_val_1_62.png",
    "zh_val_1_47.png",
    "zh_val_1_66.png",
)
CALIBRATION_IMAGE_DIR = "./datasets/paddleocr_rec_input/img/"


def resize_to_rec_input(img: np.ndarray, img_h=48, img_w=320) -> np.ndarray:
    """将裁剪后的图片调整为PaddleOCR-REC输入尺寸（保持长宽比，空白处补白）"""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return None

    scale = img_h / h
    new_w = int(w * scale)
    new_h = img_h

    if new_w > img_w:
        scale = img_w / w
        new_w = img_w
        new_h = int(h * scale)

    resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    rec_img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 255

    y_offset = (img_h - new_h) // 2
    x_offset = (img_w - new_w) // 2
    rec_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w, :] = resized_img

    return rec_img


def pre_process(image_file, img_h=48, img_w=320, use_cv610_flow=False):
    logger.info("preproces_img : %s", image_file)
    img_pre = cv2.imread(image_file)
    if use_cv610_flow:
        if img_pre is None or img_pre.size == 0:
            raise ValueError("Cannot read calibration image: %s" % image_file)
    img = img_pre if use_cv610_flow else resize_to_rec_input(img_pre)
    logger.info("type: 0 %s", type(img))
    if img is not None:
        h = img.shape[0]
        w = img.shape[1]
        logger.info("图像尺寸：%dx%d", w, h)
    else:
        logger.warning("无法读取图像: %s", image_file)
        h, w = 0, 0
        return np.zeros(shape=[3, 48, 320])
    h = img.shape[0]
    w = img.shape[1]
    wh_ratio = w / float(h)
    if math.ceil(img_h * wh_ratio) > img_w:
        w_resized = img_w
    else:
        w_resized = int(math.ceil(img_h * wh_ratio))
    after_resized_img = cv2.resize(img, (w_resized, img_h))
    after_resized_img = after_resized_img.astype("float32")

    after_resized_img = after_resized_img.transpose((2, 0, 1)) / 255
    after_resized_img -= 0.5
    after_resized_img /= 0.5
    zero_pad_img = np.zeros((3, img_h, img_w), dtype=np.float32)
    zero_pad_img[:, :, :w_resized] = after_resized_img
    valid_ratio = min(1.0, float(w_resized / img_w))
    zero_pad_img.tofile(image_file + ".bin")
    return zero_pad_img


def gen_input_bin(file):
    logger.info("file: %s", file)
    inference_result = torch.tensor(np.fromfile(os.path.join("./datasets/quant_rec/", file), dtype=np.float32))
    inference_result = inference_result.reshape(1, 3, 48, 320).numpy()
    return inference_result


def extract_number(filename):
    match = re.search(r'_(\d+)\.png$', filename)
    if match:
        return int(match.group(1))
    return -1


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Generate PaddleOCR-rec calibration data")
    parser.add_argument("--soc_version", default="", help="Target SoC version")
    args = parser.parse_args()
    use_cv610_flow = args.soc_version == "Hi3516CV610"
    batch = len(CV610_CALIBRATION_IMAGES) if use_cv610_flow else 12
    if use_cv610_flow:
        images = CV610_CALIBRATION_IMAGES
        for image_name in images:
            image_path = os.path.join(CALIBRATION_IMAGE_DIR, image_name)
            if not os.path.isfile(image_path):
                raise FileNotFoundError("Missing calibration image: %s" % image_path)
    else:
        images = os.listdir(CALIBRATION_IMAGE_DIR)
    res_image = np.zeros(shape=[batch, 3, 48, 320])
    num = 0
    if not os.path.isdir(os.path.join("./data/", 'quant/')):
        os.makedirs(os.path.realpath(os.path.join("./data/", 'quant/')))

    for image_name in images:
        if use_cv610_flow or image_name.startswith("zh_val_1"):
            image_path = os.path.join(CALIBRATION_IMAGE_DIR, image_name)
            single_quant_data = pre_process(image_path, use_cv610_flow=use_cv610_flow)
            res_image[num, :] = single_quant_data
            num += 1
            if num == batch:
                break
    img = np.array(res_image).astype(np.float32)
    img_2d = img.reshape(-1)
    np.savetxt('./data/quant/data_rec.txt', img_2d, fmt='%.6f', delimiter=' ')
