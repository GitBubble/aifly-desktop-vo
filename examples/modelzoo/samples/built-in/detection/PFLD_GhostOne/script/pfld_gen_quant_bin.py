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
#
# ============================================================================
# PFLD_GhostOne 量化校准数据生成脚本
# ============================================================================
# 功能：
#   为 SVP_NNN 核转换 OM 模型生成所需的量化校准数据（quant.txt）。
#   从 WFLW 测试集 list.txt 中取前若干张图，按与 pfld_preprocess.py 完全一致的
#   方式预处理（缩放 + [-1,1] 归一化 + NCHW），展平后按行写入 txt。
#
# 输出：
#   ../data/quant/quant.txt   —— 每行一张图（展平后的 3*112*112 个 float）
#
# 注意：
#   归一化区间必须为 [-1,1]，与推理时保持一致。
# ============================================================================

import os
import shutil
import argparse
import logging

import numpy as np
import cv2

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

NORM_MEAN = 0.5
NORM_STD = 0.5


def preprocess_image(img_path, target_size):
    """与 pfld_preprocess.py 完全一致的预处理：缩放 + [-1,1] 归一化 + NCHW。"""
    img = cv2.imread(img_path)
    if img is None:
        return None

    target_w, target_h = target_size
    img_resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_norm = (img_norm - NORM_MEAN) / NORM_STD
    img_chw = np.transpose(img_norm, (2, 0, 1))
    img_nchw = np.expand_dims(img_chw, axis=0)
    return np.ascontiguousarray(img_nchw, dtype=np.float32)


def gen_quant_bin(args):
    """从 list.txt 中取前 batch 张图像，生成量化校准数据。"""
    if not os.path.exists(args.list_file):
        logger.error("错误: 标注文件 %s 不存在", args.list_file)
        return

    with open(args.list_file, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) < args.batch:
        logger.warning("警告: 数据量 %d 少于 batch %d，将全部使用", len(lines), args.batch)

    out_dir = os.path.dirname(args.output_file)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    res_image = np.zeros(shape=[args.batch, 3, args.target_size[1], args.target_size[0]], dtype=np.float32)
    count = 0
    for line in lines:
        if count >= args.batch:
            break
        img_path = line.split()[0]
        if args.data_root and not os.path.isabs(img_path):
            img_path = os.path.normpath(os.path.join(args.data_root, img_path))

        array = preprocess_image(img_path, args.target_size)
        if array is None:
            logger.warning("警告: 图像读取失败，跳过 - %s", img_path)
            continue

        res_image[count, :] = array[0]
        count += 1

    if count == 0:
        logger.error("错误: 未生成任何量化数据")
        return

    res_image = res_image[:count]
    img_2d = res_image.reshape(-1)
    np.savetxt(args.output_file, img_2d, fmt="%.6f", delimiter=" ")
    logger.info("已保存 %d 张量化校准数据至: %s", count, args.output_file)


def parse_args():
    parser = argparse.ArgumentParser(description="PFLD_GhostOne 量化校准数据生成脚本")
    parser.add_argument("--list_file", default="../data/wflw_test_cropped/list.txt",
                        help="WFLW 测试集标注文件（list.txt）路径")
    parser.add_argument("--data_root", default="",
                        help="list.txt 中相对图像路径的基准目录（list.txt 为绝对路径时无需指定）")
    parser.add_argument("--output_file", default="../data/quant/quant.txt",
                        help="量化校准数据输出路径")
    parser.add_argument("--target_size", type=int, nargs=2, default=[112, 112],
                        help="模型输入尺寸（宽 高），默认 112 112")
    parser.add_argument("--batch", type=int, default=20,
                        help="量化校准图像数量，默认 20")
    return parser.parse_args()


if __name__ == "__main__":
    gen_quant_bin(parse_args())
