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
import logging
import multiprocessing
import os

import numpy as np
import torch
from PIL import Image
from torch import Tensor

logger = logging.getLogger(__name__)


def get_union(infer_img, label, i):
    counter = 0
    for infer_height, label_height in zip(infer_img, label):
        for w_infer, w_label in zip(infer_height, label_height):
            if w_infer == i or w_label == i:
                counter += 1
    return counter


def get_intersection(infer_img, label, i):
    counter = 0
    for infer_height, label_height in zip(infer_img, label):
        for w_infer, w_label in zip(infer_height, label_height):
            if w_infer == i and w_label == i:
                counter += 1
    return counter


def get_iou_value(prediction_mask, ground_truth_mask):
    iou = 0.0
    counter = 0
    for i in np.unique(prediction_mask):
        if i == 0 or i > 21:
            continue

        intersection = get_intersection(prediction_mask, ground_truth_mask, i)
        union = get_union(prediction_mask, ground_truth_mask, i)

        if union == 0:
            continue
        sub_iou_result = float(intersection) / union

        if sub_iou_result < 0.5:
            continue
        iou += sub_iou_result
        counter += 1

    if counter == 0:
        return 0
    else:
        return iou / counter


def label_process(label_img):
    logger.info('label_process post: %s', label_img)
    with Image.open(label_img) as img:
        label_img = img.resize((572, 572))
        label_img = np.array(label_img, dtype=np.uint8)
    return label_img


def postprocess(file):
    logger.info('infer post: %s', file)
    infer_result = torch.from_numpy(np.fromfile(os.path.join(output_file, file), np.float32).reshape((572, 572)))
    infer_result = torch.sigmoid(infer_result)
    infer_result = (infer_result.numpy() > 0.5).astype(np.uint8)
    return infer_result


def evaluate_dice_coefficient(prediction_file_path, ground_truth_file_path):
    logger.info('eval_res')
    infer_result = torch.from_numpy(
        np.fromfile(os.path.join(output_file, prediction_file_path),
                    np.float32)
        .reshape((572, 572)))
    infer_result = torch.sigmoid(infer_result)
    infer_result = infer_result > 0.5
    infer_result = infer_result.to(dtype=torch.float32)

    with Image.open(os.path.join(label_file, ground_truth_file_path)) as img:
        binary_prediction = img.resize((572, 572))
        binary_prediction = np.array(binary_prediction)
    binary_prediction = torch.from_numpy(binary_prediction)
    binary_prediction = binary_prediction.to(dtype=torch.float32)
    return dice_coeff(infer_result, binary_prediction).item()


def dice_coeff(pred_input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon: float = 1e-6):
    sum_dim = (-1, -2) if pred_input.dim() == 2 or not reduce_batch_first else (-1, -2, -3)
    inter = 2 * (pred_input * target).sum(dim=sum_dim)
    sets_sum = pred_input.sum(dim=sum_dim) + target.sum(dim=sum_dim)
    sets_sum = torch.where(sets_sum == 0, inter, sets_sum)
    dice = (inter + epsilon) / (sets_sum + epsilon)
    return dice.mean()


def get_iou(batch_list, batch_index, accuray_file):
    logger.info("start batch_index: %s", batch_index)
    sum_evaluate = 0.0
    for file in batch_list[batch_index]:
        evaluate = evaluate_dice_coefficient(file, file.replace('_0.bin', '_mask.gif'))
        sum_evaluate += evaluate

        infer_val = postprocess(file)
        label_val = label_process(os.path.join(label_file, file.replace('_0.bin', '_mask.gif')))
        iou = get_iou_value(infer_val, label_val)
        if iou == 0:
            logger.info("  ====== %s infer_ result %s has iou : %s  ====== ",
                        str(batch_index), file, str(0))
            continue
        logger.info("  ====== %s infer_ result %s has iou : %s  ====== ",
                    str(batch_index), file, str(iou))
        lock.acquire()
        try:
            with open(accuray_file, 'a') as f:
                f.write('{}, '.format(iou))
        except Exception as e:
            logger.info("ERROR writing %s: %s", accuray_file, e)
        finally:
            lock.release()

    logger.info("eval value is %s", sum_evaluate / len(batch_list[batch_index]))


def calculate_final_results(accuracy_file):
    try:
        if not os.path.exists(accuracy_file):
            raise FileNotFoundError(f"文件不存在: {accuracy_file}")

        if os.path.getsize(accuracy_file) == 0:
            raise ValueError(f"文件为空: {accuracy_file}")
        with open(accuracy_file) as f:
            ret = list(map(float, f.read().replace(', ', ' ').strip().split(' ')))
        logger.info('IOU Average : %s', sum(ret) / len(ret))
    except Exception as e:
        logger.info('处理数据失败...')
        logger.info(f"错误类型: {type(e).__name__}")
        logger.info(f"错误信息: {str(e)}")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='./out/result/bin')
    parser.add_argument('--label', default='./carvana/train_masks')
    parser.add_argument('--result', default='./accuracy.txt')
    args = parser.parse_args()

    output_file = args.output
    label_file = args.label
    accuray_file = args.result

    if os.path.exists(accuray_file):
        os.remove(accuray_file)

    result_dir = os.path.dirname(accuray_file)
    if result_dir and not os.path.exists(result_dir):
        os.makedirs(result_dir, exist_ok=True)

    infer_list = os.listdir(output_file)
    batch_list = [infer_list[i:i + 300] for i in range(0, 5000, 300) if infer_list[i:i + 300] != []]

    lock = multiprocessing.Lock()
    multipool = multiprocessing.Pool(len(batch_list))
    for batch in range(len(batch_list)):
        multipool.apply_async(get_iou, args=(batch_list, batch, accuray_file))
        logger.info(f"批次 {batch} 处理完成: ")
    multipool.close()
    multipool.join()
    calculate_final_results(accuray_file)
