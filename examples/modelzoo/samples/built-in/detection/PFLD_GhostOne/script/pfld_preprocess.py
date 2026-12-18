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
# PFLD_GhostOne 数据预处理脚本（纯 PC 版）
# ============================================================================
# 功能：
#   1. 从 file_list.json 读取待处理图像路径列表
#   2. 使用 OpenCV 读取图像，缩放至模型输入尺寸（默认 112x112）
#   3. 归一化：像素先 /255 到 [0,1]，再按 (x - 0.5) / 0.5 映射到 [-1, 1]
#      —— 与 PFLD_GhostOne 训练/测试时的 Normalize([0.5,0.5,0.5],[0.5,0.5,0.5]) 一致
#   4. HWC -> CHW -> NCHW，保存为 float32 二进制 .bin
#   5. 生成 file_list.txt，记录所有 .bin 的绝对路径，供 pfld_infer.py 使用
#
# 注意：
#   归一化区间必须为 [-1, 1]（而非 [0, 1]），否则模型精度会显著下降。
# ============================================================================

import os
import json
import shutil
import argparse
import logging
from pathlib import Path

import numpy as np
import cv2
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# 均值 / 标准差，对应 Normalize([0.5]*3, [0.5]*3)
NORM_MEAN = 0.5
NORM_STD = 0.5


def preprocess_image(img_path, target_size):
    """读取并预处理单张图像，返回 NCHW float32 数组；失败返回 None。"""
    img = cv2.imread(img_path)  # 默认 BGR，HWC，uint8 [0,255]
    if img is None:
        return None

    target_w, target_h = target_size
    img_resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # 归一化到 [0,1]
    img_norm = img_resized.astype(np.float32) / 255.0
    # 映射到 [-1,1]
    img_norm = (img_norm - NORM_MEAN) / NORM_STD

    # HWC -> CHW -> NCHW
    img_chw = np.transpose(img_norm, (2, 0, 1))
    img_nchw = np.expand_dims(img_chw, axis=0)
    return np.ascontiguousarray(img_nchw, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="PFLD_GhostOne 图像预处理脚本（生成 [-1,1] 归一化 bin）")
    parser.add_argument("--file_list", default="../data/file_list.json",
                        help="包含图像路径的 JSON 文件路径")
    parser.add_argument("--output_dir", default="../data/preprocess/bin",
                        help="预处理后 bin 文件输出目录")
    parser.add_argument("--target_size", type=int, nargs=2, default=[112, 112],
                        help="模型输入尺寸（宽 高），默认 112 112")
    parser.add_argument("--max_count", type=int, default=50000,
                        help="最大处理图像数量，默认 50000 张")
    args = parser.parse_args()

    # 生成的 bin 文件列表（与输出目录同级）
    bin_list_file = os.path.join(os.path.dirname(args.output_dir), "file_list.txt")

    if not os.path.exists(args.file_list):
        logger.error("错误: 文件列表 %s 不存在", args.file_list)
        return

    with open(args.file_list, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            image_files = [item[0] for item in data.get("fileList", [])]
            if not image_files:
                logger.warning("警告: JSON 文件中未找到有效图像路径")
                return
        except json.JSONDecodeError as exc:
            logger.error("错误: 解析 JSON 文件失败: %s", exc)
            return

    process_files = image_files[:args.max_count]
    logger.info("共读取到 %d 张图像，将处理前 %d 张", len(image_files), len(process_files))

    # 准备输出目录（强制清空旧目录）
    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    failed_files = []
    with open(bin_list_file, "w", encoding="utf-8") as f_list:
        for img_path in tqdm(process_files, desc="预处理进度"):
            if not os.path.exists(img_path):
                logger.warning("警告: 图像文件不存在 - %s", img_path)
                failed_files.append(img_path)
                continue

            array = preprocess_image(img_path, args.target_size)
            if array is None:
                logger.warning("警告: 图像读取失败 - %s", img_path)
                failed_files.append(img_path)
                continue

            img_stem = Path(img_path).stem
            output_bin_path = os.path.join(args.output_dir, "{}.bin".format(img_stem))
            array.tofile(output_bin_path)
            f_list.write("{}\n".format(os.path.abspath(output_bin_path)))

    logger.info("\n预处理完成！")
    logger.info("成功处理: %d 张", len(process_files) - len(failed_files))
    logger.info("失败处理: %d 张", len(failed_files))
    if failed_files:
        logger.info("失败文件列表已保存至: failed_files.txt")
        with open("failed_files.txt", "w", encoding="utf-8") as f:
            for path in failed_files:
                f.write("{}\n".format(path))
    logger.info("预处理结果保存至: %s", args.output_dir)
    logger.info("文件列表保存至: %s", bin_list_file)


if __name__ == "__main__":
    main()
