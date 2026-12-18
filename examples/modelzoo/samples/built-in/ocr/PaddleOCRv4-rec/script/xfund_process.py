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
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class XFund2PaddleOCRRec:
    def __init__(self,
                 xfund_anno_path: str,
                 xfund_img_dir: str,
                 output_dir: str,
                 rec_height: int = 32,
                 rec_width: int = 100):
        self.anno_path = xfund_anno_path
        self.img_dir = xfund_img_dir
        self.output_dir = output_dir
        self.rec_h = rec_height
        self.rec_w = rec_width

        self.annotations = self._parse_xfund_anno()

    def _parse_xfund_anno(self) -> list:
        """解析XFund JSON标注，提取图片名和检测框（归一化坐标转像素坐标）"""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        json_path = self.anno_path
        image_dir = Path(self.img_dir)
        logger.info("path: %s  %s  %s", json_path, image_dir, self.output_dir)
        if not Path(json_path).exists():
            logger.warning("警告：json_path不存在 %s", json_path)
            return

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        label_file = Path(self.output_dir) / 'zh_val_labels.txt'

        with open(label_file, 'w', encoding='utf-8') as f_label:
            for item in data['documents']:
                img_file = item['img']['fname']
                img_path = image_dir / img_file
                img_name = img_file
                if not img_path.exists():
                    logger.warning("警告：图片不存在 %s", img_path)
                    continue

                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                h, w = img.shape[:2]

                idx = 0
                for ann in item['document']:

                    if 'box' in ann:
                        box = ann['box']
                        points = []
                        if len(box) == 4:
                            x1, y1, x2, y2 = box
                            points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        elif len(box) == 8:
                            points = [[box[i], box[i + 1]] for i in range(0, 8, 2)]
                        else:
                            logger.warning("未知的box格式: %s", box)
                            continue

                        points_str = [f"{p[0]:.1f},{p[1]:.1f}" for p in points]
                        text = ann.get('text', '')

                        cropped_img = self._crop_and_rotate(img, np.array(points))
                        if cropped_img is None or cropped_img.size == 0:
                            logger.warning("警告：裁剪失败 %s - %s，跳过", img_name, text)
                            continue

                        rec_img = cropped_img
                        if rec_img is None:
                            logger.warning("警告：调整尺寸失败 %s - %s，跳过", img_name, text)
                            continue

                        safe_text = text
                        output_subdir = Path(self.output_dir) / "img"
                        output_subdir.mkdir(exist_ok=True)
                        output_path = output_subdir / f"{img_name.split('.')[0]}_{idx}.png"
                        logger.info("output_path: %s", output_path)
                        f_label.write(
                            "img/" +
                            img_name.split('.')[0] +
                            "_" +
                            str(idx) +
                            ".png" +
                            "   " +
                            safe_text +
                            '\n')
                        cv2.imwrite(str(output_path), rec_img)
                        idx = idx + 1
                        if (idx + 1) % 100 == 0:
                            logger.info("已处理 %d个文本框", idx + 1)

    def _split_to_rec_blocks(self, img: np.ndarray) -> list:
        """将图片按320宽度切分为多个32×320的块（不截断、不缩放）"""
        if img is None or img.size == 0:
            return []

        h, w = img.shape[:2]
        scale = self.rec_h / h
        new_w = int(w * scale)
        new_h = self.rec_h
        resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        num_blocks = math.ceil(new_w / self.rec_w)
        blocks = []

        for i in range(num_blocks):
            start_x = i * self.rec_w
            end_x = min((i + 1) * self.rec_w, new_w)

            block = resized_img[:, start_x:end_x]
            block_h, block_w = block.shape[:2]

            rec_block = np.ones((self.rec_h, self.rec_w, 3), dtype=np.uint8) * 255
            rec_block[:, :block_w] = block

            blocks.append(rec_block)

        return blocks

    @staticmethod
    def _crop_and_rotate(img: np.ndarray, box: np.ndarray) -> np.ndarray:
        """根据检测框裁剪图片，并水平化倾斜文本（最小外接矩形）"""
        rect = cv2.minAreaRect(box)
        (center_x, center_y), (w, h), angle = rect

        if angle < -45:
            angle += 90
            w, h = h, w
        elif angle >= 45:
            angle -= 90
            w, h = h, w
        if w < h:
            w, h = h, w
            angle += 90
        rot_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
        rotated_img = cv2.warpAffine(img, rot_matrix, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC)

        box_rotated = cv2.boxPoints(rect).astype(np.int32)
        x_min = max(0, int(np.min(box_rotated[:, 0])))
        x_max = min(img.shape[1], int(np.max(box_rotated[:, 0])))
        y_min = max(0, int(np.min(box_rotated[:, 1])))
        y_max = min(img.shape[0], int(np.max(box_rotated[:, 1])))

        cropped_img = rotated_img[y_min:y_max, x_min:x_max]
        return cropped_img

    def _resize_to_rec_input(self, img: np.ndarray) -> np.ndarray:
        """将裁剪后的图片调整为PaddleOCR-REC输入尺寸（保持长宽比，空白处补白）"""
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return None

        scale = self.rec_h / h
        new_w = int(w * scale)
        new_h = self.rec_h

        if new_w > self.rec_w:
            scale = self.rec_w / w
            new_w = self.rec_w
            new_h = int(h * scale)

        resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        rec_img = np.ones((self.rec_h, self.rec_w, 3), dtype=np.uint8) * 255

        y_offset = (self.rec_h - new_h) // 2
        x_offset = (self.rec_w - new_w) // 2
        rec_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w, :] = resized_img

        return rec_img

    @staticmethod
    def convert_xfund_to_ppocr(label_path, xfund_dir, output_dir):
        """将XFUND格式转换为PaddleOCR格式"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = label_path
        image_dir = Path(xfund_dir)
        logger.info("path: %s  %s", json_path, image_dir)
        if not Path(json_path).exists():
            logger.warning("警告：json_path不存在 %s", json_path)
            return

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        target_base_dir = output_dir / "images"
        os.makedirs(target_base_dir, exist_ok=True)
        label_file = output_dir / 'zh_val_labels.txt'
        json_gt = []
        with open(label_file, 'w', encoding='utf-8') as f_label:
            for item in data['documents']:
                img_file = item['img']['fname']
                img_path = image_dir / img_file

                if not img_path.exists():
                    logger.warning("警告：图片不存在 %s", img_path)
                    continue

                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                h, w = img.shape[:2]
                json_tmp = {}
                json_tmp["img"] = str(img_path)

                f_label.write(f"images/{img_file}\t")
                cv2.imwrite(os.path.join(str(target_base_dir), img_file), img)
                annotations = []
                gt_info_list = []
                for ann in item['document']:
                    if 'box' in ann:
                        box = ann['box']
                        points = []
                        if len(box) == 4:
                            x1, y1, x2, y2 = box
                            points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        elif len(box) == 8:
                            points = [[box[i], box[i + 1]] for i in range(0, 8, 2)]
                        else:
                            logger.warning("未知的box格式: %s", box)
                            continue

                        points_str = [f"{p[0]:.1f},{p[1]:.1f}" for p in points]
                        text = ann.get('text', '')
                        content = {
                            "transcription": text,
                            "points": points
                        }
                        gt_point = {"points": points, "text": text, "ignore": False}
                        gt_info_list.append(gt_point)
                        annotations.append(content)
                json_tmp["gt"] = gt_info_list
                json_gt.append(json_tmp)
                f_label.write(json.dumps(annotations, ensure_ascii=False) + '\n')
        pred_json_file = "./end_gt_xfund.json"
        with open(pred_json_file, 'w') as f:
            json.dump(json_gt, f)
        logger.info("已转换 det 数据")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description='model inference')
    parser.add_argument('--data_path', type=str, default="./datasets/xfund/zh.val/")
    parser.add_argument('--label_path', type=str, default="./datasets/xfund/zh.val.json")
    parser.add_argument('--rec_out_path', type=str, default='./datasets/paddleocr_rec_input')
    parser.add_argument('--det_out_path', default="./datasets/xfund_ppocr", type=str)
    parser.add_argument('--rec_height', type=int, default=48)
    parser.add_argument('--rec_width', type=int, default=320)
    parser.add_argument('--det_height', type=int, default=960)
    parser.add_argument('--det_width', type=int, default=960)

    opt = parser.parse_args()
    converter = XFund2PaddleOCRRec(
        xfund_anno_path=opt.label_path,
        xfund_img_dir=opt.data_path,
        output_dir=opt.rec_out_path,
        rec_height=opt.rec_height,
        rec_width=opt.rec_width
    )
    converter.convert_xfund_to_ppocr(opt.label_path, opt.data_path, opt.det_out_path)
