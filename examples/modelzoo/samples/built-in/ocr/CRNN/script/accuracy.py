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
import os

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# 与参考实现 github.com/meijieru/crnn.pytorch 的字典一致：0123456789abcdefghijklmnopqrstuvwxyz
# 板端 CTC 解码输出的索引从 1 开始（0 为 blank，已在板端过滤）
ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'

RESULT_TXT_DIR = '../out/result/txt'
LABEL_FILE = '../data/test_label.txt'
FILE_LIST = '../data/file_list.json'
DATASET_DIR = '../datasets/IIIT5K/test'
DATASET_MAT = '../datasets/IIIT5K/testdata.mat'

PERCENT_100 = 100


def decode_indices(tokens):
    chars = []
    for token in tokens:
        index = int(token)
        if index < 1 or index > len(ALPHABET):
            raise ValueError(f"index {index} out of range 1..{len(ALPHABET)}")
        chars.append(ALPHABET[index - 1])
    return ''.join(chars)


def export_label_from_mat():
    """从IIIT5K的testdata.mat导出标签文件（文件名 标签）。"""
    import scipy.io as sio

    data = sio.loadmat(DATASET_MAT)['testdata']
    lines = []
    for item in data[0]:
        name = str(item['ImgName'][0]).split('/')[-1]
        label = str(item['GroundTruth'][0])
        lines.append(f"{name} {label}")
    with open(LABEL_FILE, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    logger.info("export %d labels to %s", len(lines), LABEL_FILE)


def convert_png_to_jpg():
    """板端 opencv 库无 PNG 解码器，将数据集 PNG 转为 JPG（质量 95，文本图像视觉无损）。"""
    from PIL import Image

    converted = 0
    for name in sorted(os.listdir(DATASET_DIR)):
        if not name.lower().endswith('.png'):
            continue
        jpg_name = name.rsplit('.', 1)[0] + '.jpg'
        jpg_path = os.path.join(DATASET_DIR, jpg_name)
        if os.path.exists(jpg_path):
            continue
        image = Image.open(os.path.join(DATASET_DIR, name)).convert('RGB')
        image.save(jpg_path, quality=95)
        converted += 1
    if converted:
        logger.info("converted %d png to jpg in %s", converted, DATASET_DIR)


def gen_file_list():
    """根据数据集标签文件生成板端推理清单 file_list.json。"""
    if not os.path.exists(LABEL_FILE) and os.path.exists(DATASET_MAT):
        export_label_from_mat()
    convert_png_to_jpg()
    lines = []
    with open(LABEL_FILE, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                name, label = line.split(' ', 1)
                name = name.rsplit('.', 1)[0] + '.jpg'
                lines.append((name, label))
    file_list = {'fileList': [[os.path.join(DATASET_DIR, name)] for name, _ in lines], 'loop': 1}
    with open(FILE_LIST, 'w') as f:
        json.dump(file_list, f, indent=1)
    logger.info("generate file list with %d images to %s", len(lines), FILE_LIST)


def evaluate():
    with open(LABEL_FILE, 'r') as f:
        ground_truth = {}
        for line in f:
            line = line.strip()
            if line:
                name, label = line.split(' ', 1)
                ground_truth[name] = label.lower()

    total = 0
    correct = 0
    with open('../out/result/fail_detail.txt', 'w') as f:
        f.write('')
    for name, truth in ground_truth.items():
        result_file = os.path.join(RESULT_TXT_DIR, name.rsplit('.', 1)[0] + '_result.txt')
        if not os.path.exists(result_file):
            continue
        with open(result_file, 'r') as f:
            # 场景文本识别评测惯例：与参考实现一致，比较时大小写不敏感（模型字典仅含小写）
            prediction = decode_indices(f.read().split()).lower()
        total += 1
        if prediction == truth:
            correct += 1
        else:
            with open('../out/result/fail_detail.txt', 'a') as f:
                f.write(f"{name} prediction: {prediction}, truth: {truth}\n")

    if total == 0:
        raise FileNotFoundError("no result found in " + RESULT_TXT_DIR)
    acc = correct * PERCENT_100 / total
    context = f"acc: {acc:.2f}% ({correct}/{total})\n"
    logger.info(context.strip())
    with open('../out/result/result.txt', 'w') as f:
        f.write(context)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CRNN accuracy evaluation')
    parser.add_argument('--gen-list', action='store_true',
                        help='generate board file_list.json from dataset labels')
    args = parser.parse_args()
    if args.gen_list:
        gen_file_list()
    else:
        evaluate()
