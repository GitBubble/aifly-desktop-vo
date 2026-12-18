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

import logging
import os
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# 与参考实现 github.com/meijieru/crnn.pytorch 的 dataset.resizeNormalize 保持一致：
# 灰度图 resize 到 (100, 32)，再 (x / 255 - 0.5) / 0.5
HEIGHT = 32
WIDTH = 100
NORMAL_VALUE = 255.0

# 样例 data 目录下的两张官方演示图（源自参考实现仓，MIT 许可）
OFFICIAL_IMAGES = ['../data/demo.png', '../data/demo2.jpg']
# 合成校准图数量（共 2 + 12 = 14 张，与原中文版校准图规模一致）
SYNTHETIC_COUNT = 12
SYNTHETIC_SEED = 2026

CALIB_DIR = '../data/calib'
OUTPUT_DIR = '../data/preprocess/bin'

FONT_CANDIDATES = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/dejavu/DejaVuSans.ttf',
]


def preprocess(image):
    """与 meijieru/crnn.pytorch 的 resizeNormalize((100, 32)) 等价。"""
    image = image.resize((WIDTH, HEIGHT), Image.BILINEAR)
    data = np.asarray(image, dtype=np.float32) / NORMAL_VALUE
    data = (data - 0.5) / 0.5
    return data.reshape(1, 1, HEIGHT, WIDTH)


def load_font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_synthetic_image(index):
    """生成随机字母数字文本图，仅用于量化校准，不进入精度评估。"""
    rng = random.Random(SYNTHETIC_SEED + index)
    text = ''.join(rng.choices(string.ascii_lowercase + string.digits, k=rng.randint(3, 10)))
    image = Image.new('L', (WIDTH * 3, HEIGHT * 3), 255)
    draw = ImageDraw.Draw(image)
    font = load_font(rng.choice([16, 20, 24]))
    draw.text((rng.randint(4, 20), rng.randint(2, 8)), text, fill=0, font=font)
    return image


def main():
    os.makedirs(CALIB_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for image_path in OFFICIAL_IMAGES:
        if not os.path.exists(image_path):
            raise FileNotFoundError("official demo image not found: %s, run get_calibration_file.sh first" % image_path)
        image = Image.open(image_path).convert('L')
        name = os.path.splitext(os.path.basename(image_path))[0] + '.bin'
        preprocess(image).tofile(os.path.join(OUTPUT_DIR, name))
        image.save(os.path.join(CALIB_DIR, os.path.basename(image_path)))
    for i in range(SYNTHETIC_COUNT):
        image = make_synthetic_image(i)
        name = 'synthetic_%02d.bin' % i
        preprocess(image).tofile(os.path.join(OUTPUT_DIR, name))
        image.save(os.path.join(CALIB_DIR, 'synthetic_%02d.png' % i))
    logger.info('generate %d calibration bins to %s', len(OFFICIAL_IMAGES) + SYNTHETIC_COUNT, OUTPUT_DIR)


if __name__ == '__main__':
    main()
