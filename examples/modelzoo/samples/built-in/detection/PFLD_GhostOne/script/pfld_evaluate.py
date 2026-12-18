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
# PFLD_GhostOne 精度评估脚本（纯 PC 版）
# ============================================================================
# 功能：
#   1. 加载 pfld_postprocess.py 输出的预测关键点 txt
#   2. 加载 WFLW 测试集 GT（list.txt，坐标为 [0,1] 归一化）
#   3. 计算 NME、AUC@0.1、失败率（failure rate）
#
# 指标说明：
#   - NME：归一化平均误差，以两眼（第 61、73 个关键点，即 index 60/72）间距归一化
#   - AUC@0.1：failureThreshold=0.1 下的 CED 曲线面积
#   - 失败率：NME 超过 failureThreshold 的样本比例
# ============================================================================

import os
import argparse
import logging

import numpy as np
from scipy.integrate import simps

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def compute_nme(preds, target):
    """计算归一化平均误差（NME）。preds/target 形状均为 (N, L, 2)。"""
    num_samples = preds.shape[0]
    num_landmarks = preds.shape[1]
    nmes = np.zeros(num_samples)

    for index in range(num_samples):
        pred, gt = preds[index, ], target[index, ]
        if num_landmarks == 19:
            interocular = 34
        elif num_landmarks == 29:
            interocular = np.linalg.norm(gt[8, ] - gt[9, ])
        elif num_landmarks == 68:
            interocular = np.linalg.norm(gt[36, ] - gt[45, ])
        elif num_landmarks == 98:
            # WFLW 98 点：以两眼中心间距归一化
            interocular = np.linalg.norm(gt[60, ] - gt[72, ])
        else:
            raise ValueError("不支持的关键点数量: {}".format(num_landmarks))

        nmes[index] = np.sum(np.linalg.norm(pred - gt, axis=1)) / (interocular * num_landmarks)

    return nmes


def compute_auc(errors, failure_threshold, step=0.0001):
    """计算 AUC 与失败率。"""
    x_axis = np.arange(0., failure_threshold + step, step)
    n_errors = len(errors)
    ced = [float(np.count_nonzero(errors <= x)) / n_errors for x in x_axis]

    auc = simps(ced, x=x_axis) / failure_threshold
    failure_rate = 1. - ced[-1]
    return auc, failure_rate


def load_pred_landmarks(txt_dir):
    """从 txt 文件加载预测关键点。"""
    pred_landmarks = {}
    txt_files = [f for f in os.listdir(txt_dir) if f.endswith(".txt")]

    for txt_file in txt_files:
        img_name = os.path.splitext(txt_file)[0]
        txt_path = os.path.join(txt_dir, txt_file)
        try:
            with open(txt_path, "r") as f:
                landmarks = []
                for line in f.readlines():
                    x, y = map(float, line.strip().split())
                    landmarks.append([x, y])
                pred_landmarks[img_name] = np.array(landmarks, dtype=np.float32)
        except Exception as exc:
            logger.info("警告: 处理预测文件 %s 失败: %s，跳过", txt_file, exc)

    return pred_landmarks


def load_gt_landmarks(list_file, target_size=(112, 112), data_root=None):
    """从 list.txt 加载真实关键点标注。

    注意：list.txt 中的图片路径可能为相对路径，可通过 data_root 指定基准目录。
    """
    gt_landmarks = {}
    with open(list_file, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        img_path = parts[0]
        if data_root and not os.path.isabs(img_path):
            img_path = os.path.normpath(os.path.join(data_root, img_path))
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        try:
            landmark_gt = np.asarray(parts[1:197], dtype=np.float32)
            landmark_gt = landmark_gt.reshape(-1, 2) * target_size
            gt_landmarks[img_name] = landmark_gt
        except Exception as exc:
            logger.info("警告: 处理标注文件 %s 失败: %s，跳过", img_name, exc)

    return gt_landmarks


def calculate_metrics(gt_landmarks, pred_landmarks):
    """计算 NME、AUC 等评估指标。"""
    nme_list = []
    missing_gts = []
    missing_preds = []

    for img_name, pred in pred_landmarks.items():
        if img_name not in gt_landmarks:
            missing_gts.append(img_name)
            continue
        gt = gt_landmarks[img_name]

        if pred.shape != gt.shape:
            logger.info("警告: %s 预测与真实关键点数量不匹配，跳过", img_name)
            continue

        nme = compute_nme(pred[np.newaxis, ...], gt[np.newaxis, ...])[0]
        nme_list.append(nme)

    for img_name in gt_landmarks:
        if img_name not in pred_landmarks:
            missing_preds.append(img_name)

    if missing_gts:
        logger.info("警告: 以下图像无真实标注: %s%s", ", ".join(missing_gts[:5]),
                    "..." if len(missing_gts) > 5 else "")
    if missing_preds:
        logger.info("提示: 以下真实标注无对应预测结果（通常表示本次推理未覆盖这些图像）: %s%s",
                    ", ".join(missing_preds[:5]), "..." if len(missing_preds) > 5 else "")

    if not nme_list:
        return None, None, None, 0

    mean_nme = np.mean(nme_list)
    auc, failure_rate = compute_auc(nme_list, 0.1)
    return mean_nme, auc, failure_rate, len(nme_list)


def main():
    parser = argparse.ArgumentParser(description="PFLD_GhostOne 评估脚本（计算 NME 和 AUC）")
    parser.add_argument("--pred_txt_dir", default="../out/result_pc/txt",
                        help="预测关键点 txt 文件目录")
    parser.add_argument("--gt_list_file",
                        default="../data/wflw_test_cropped/list.txt",
                        help="真实标注 list 文件路径")
    parser.add_argument("--output_file", default="../out/result_pc/metrics_results.txt",
                        help="评估结果保存文件")
    parser.add_argument("--target_size", type=int, nargs=2, default=[112, 112],
                        help="坐标缩放尺寸，需与后处理保持一致")
    parser.add_argument("--data_root",
                        default="",
                        help="list.txt 中相对路径的基准目录（list.txt 为绝对路径时无需指定）")
    args = parser.parse_args()

    if not os.path.isdir(args.pred_txt_dir):
        logger.info("错误: 预测结果目录 %s 不存在", args.pred_txt_dir)
        return
    if not os.path.exists(args.gt_list_file):
        logger.info("错误: 真实标注文件 %s 不存在", args.gt_list_file)
        return

    logger.info("加载预测结果...")
    pred_landmarks = load_pred_landmarks(args.pred_txt_dir)
    logger.info("加载真实标注...")
    gt_landmarks = load_gt_landmarks(args.gt_list_file, tuple(args.target_size), args.data_root)

    if not pred_landmarks:
        logger.info("错误: 未加载到有效的预测结果")
        return
    if not gt_landmarks:
        logger.info("错误: 未加载到有效的真实标注")
        return

    logger.info("计算评估指标...")
    mean_nme, auc, failure_rate, valid_num = calculate_metrics(gt_landmarks, pred_landmarks)

    if mean_nme is None:
        logger.info("错误: 没有有效的数据对用于计算指标")
        return

    result_str = ("评估结果（有效样本数: {}）\n"
                  "平均NME: {:.4f}\n"
                  "AUC@0.1: {:.4f}\n"
                  "失败率: {:.4f}").format(valid_num, mean_nme, auc, failure_rate)
    logger.info(result_str)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w") as f:
        f.write(result_str)
    logger.info("评估结果已保存至: %s", args.output_file)


if __name__ == "__main__":
    main()
