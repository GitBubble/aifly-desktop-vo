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
# PFLD_GhostOne 后处理脚本（纯 PC 版）
# ============================================================================
# 功能：
#   1. 读取 pfld_infer.py 输出的 *_output_0.bin（float32，196 个值）
#   2. 重塑为 (L, 2)，并乘以目标尺寸，还原为像素坐标
#   3. 每张图保存一个 txt（每行一个关键点：x y），供 pfld_evaluate.py 使用
#
# 说明：
#   - 模型输出为归一化坐标（相对 112x112 输入），需乘 target_size 还原。
#   - 评估时 GT 也采用同样的 target_size 缩放，保证量纲一致。
# ============================================================================

import os
import argparse
import logging

import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def postprocess(bin_file, target_size=(112, 112)):
    """解码 bin 文件并转换为 landmarks 坐标。"""
    inference_result = np.fromfile(bin_file, dtype=np.float32)
    # 重塑为 (1, L, 2) 格式并缩放至目标尺寸
    landmarks = np.array(inference_result).reshape(1, -1, 2) * target_size
    return landmarks.squeeze()


def run_postprocess(args):
    """执行后处理并保存结果到 txt 文件。"""
    os.makedirs(args.output_txt_dir, exist_ok=True)

    bin_files = [f for f in os.listdir(args.bin_dir) if f.endswith("_output_0.bin")]
    if not bin_files:
        logger.error("错误: 在 %s 中未找到任何输出 bin 文件", args.bin_dir)
        return

    total = len(bin_files)
    for idx, bin_file in enumerate(tqdm(bin_files, desc="后处理进度")):
        img_name = bin_file.split("_output_0.bin")[0]
        bin_path = os.path.join(args.bin_dir, bin_file)
        try:
            landmarks = postprocess(bin_path, tuple(args.target_size))
        except Exception as exc:
            logger.warning("警告: 处理文件 %s 失败: %s，跳过", bin_file, exc)
            continue

        txt_path = os.path.join(args.output_txt_dir, "{}.txt".format(img_name))
        try:
            with open(txt_path, "w") as f:
                for (x, y) in landmarks:
                    f.write("{:.6f} {:.6f}\n".format(x, y))
        except Exception as exc:
            logger.warning("警告: 保存结果 %s 失败: %s，跳过", txt_path, exc)
            continue

    logger.info("所有后处理结果已保存至: %s", args.output_txt_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="PFLD_GhostOne 后处理脚本（仅解码 bin 文件）")
    parser.add_argument("--bin_dir", default="../out/result_pc/bin",
                        help="存放推理输出 bin 文件的目录")
    parser.add_argument("--output_txt_dir", default="../out/result_pc/txt",
                        help="输出 txt 文件的保存目录")
    parser.add_argument("--target_size", type=int, nargs=2, default=[112, 112],
                        help="坐标缩放尺寸，默认[112, 112]")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_postprocess(args)
