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
import glob
import logging
import math
import os
import sys
from functools import partial
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np
import torch
from tqdm import tqdm

from ultralytics.utils.metrics import ap_per_class

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

# 类别名称
CLASS_NAMES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge", "large-vehicle",
    "small-vehicle", "helicopter", "roundabout", "soccer-ball-field", "swimming-pool"
]

# 进程数 (建议设置为 CPU 核心数)
NUM_WORKERS = 6


# --- OBB 评估算法 ---
def _ellipse_terms(boxes: torch.Tensor):
    """Return the three terms of each rotated-box covariance matrix."""
    half_width_var, half_height_var = (boxes[:, 2:4].square() / 12).unbind(dim=1)
    angle = boxes[:, 4]
    cos_angle, sin_angle = angle.cos(), angle.sin()
    cos_sq, sin_sq = cos_angle.square(), sin_angle.square()
    cross = (half_width_var - half_height_var) * cos_angle * sin_angle
    axis_x = half_width_var * cos_sq + half_height_var * sin_sq
    axis_y = half_width_var * sin_sq + half_height_var * cos_sq
    return axis_x[:, None], axis_y[:, None], cross[:, None]


def batch_probiou(obb1: torch.Tensor, obb2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute pairwise probabilistic IoU for ``xywhr`` boxes on CPU."""
    first = obb1.detach().cpu()
    second = obb2.detach().cpu()

    center_x1, center_y1 = first[:, 0:1], first[:, 1:2]
    center_x2, center_y2 = second[:, 0][None, :], second[:, 1][None, :]
    a1, b1, c1 = _ellipse_terms(first)
    a2, b2, c2 = (term.squeeze(1)[None, :] for term in _ellipse_terms(second))

    sum_a, sum_b, sum_c = a1 + a2, b1 + b2, c1 + c2
    determinant = sum_a * sum_b - sum_c.square()
    dx, dy = center_x1 - center_x2, center_y1 - center_y2
    t1 = (sum_a * dy.square() + sum_b * dx.square()) / (determinant + eps) * 0.25
    t2 = sum_c * (-dx) * dy / (determinant + eps) * 0.5

    det_first = (a1 * b1 - c1.square()).clamp_min(0)
    det_second = (a2 * b2 - c2.square()).clamp_min(0)
    log_term = determinant / (4 * (det_first * det_second).sqrt() + eps) + eps
    t3 = log_term.log() * 0.5

    bhattacharyya = (t1 + t2 + t3).clamp(eps, 100.0)
    hellinger = (1.0 - (-bhattacharyya).exp() + eps).sqrt()
    return 1.0 - hellinger


def match_predictions(pred_classes, true_classes, iou, iouv):
    """
    匹配预测框和GT
    注意：这里现在返回 Numpy 数组，而不是 Tensor
    """
    correct = np.zeros((pred_classes.shape[0], iouv.shape[0]), dtype=bool)
    class_compatible = true_classes[:, None] == pred_classes
    pair_scores = (iou * class_compatible).numpy()

    for threshold_index, threshold in enumerate(iouv.tolist()):
        candidate_pairs = np.argwhere(pair_scores >= threshold)
        if candidate_pairs.size == 0:
            continue
        if len(candidate_pairs) > 1:
            scores = pair_scores[candidate_pairs[:, 0], candidate_pairs[:, 1]]
            candidate_pairs = candidate_pairs[np.argsort(scores)[::-1]]
            candidate_pairs = candidate_pairs[
                np.unique(candidate_pairs[:, 1], return_index=True)[1]
            ]
            candidate_pairs = candidate_pairs[
                np.unique(candidate_pairs[:, 0], return_index=True)[1]
            ]
        correct[candidate_pairs[:, 1], threshold_index] = True
    return correct


def poly2obb_np(poly_pts):
    rotated_boxes = []
    for points in poly_pts:
        points = points.reshape(4, 2).astype(np.float32)
        (center, size, angle) = cv2.minAreaRect(points)
        radians = angle * math.pi / 180.0
        rotated_boxes.append([center[0], center[1], size[0], size[1], radians])
    return np.asarray(rotated_boxes, dtype=np.float32)


# --- 单个图像处理函数 (Worker) ---
def process_one_image(img_path, iouv_list, class_names, gt_label_dir, pred_txt_dir):
    # iouv_list 传入 list 避免 tensor 共享
    iouv_tensor = torch.tensor(iouv_list) 
    name2id = {name: i for i, name in enumerate(class_names)}
    
    basename = os.path.splitext(os.path.basename(img_path))[0]
    
    # 1. 读取图片尺寸
    img = cv2.imread(img_path)
    if img is None: 
        return None
    h, w = img.shape[:2]

    # 2. 加载 GT
    gt_path = os.path.join(gt_label_dir, basename + ".txt")
    tcls, tobb = [], []
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 9:
                    continue
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:9]]
                poly = [
                    coords[0] * w, coords[1] * h,
                    coords[2] * w, coords[3] * h,
                    coords[4] * w, coords[5] * h,
                    coords[6] * w, coords[7] * h
                ]
                tcls.append(cls_id)
                tobb.append(poly)
    
    # 3. 加载 Pred
    pred_path = os.path.join(pred_txt_dir, basename + ".txt")
    pcls, pobb, pconf = [], [], []
    if os.path.exists(pred_path):
        with open(pred_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 10:
                    continue
                coords = [float(x) for x in parts[:8]]
                class_name = parts[-2]
                score = float(parts[-1])
                if class_name in name2id:
                    pobb.append(coords)
                    pcls.append(name2id[class_name])
                    pconf.append(score)

    if len(tcls) == 0 and len(pcls) == 0:
        return None

    # 转 Tensor 进行计算 (计算仍用 PyTorch，但返回用 Numpy)
    if len(tcls) > 0:
        tobb_xywhr = poly2obb_np(np.array(tobb))
        tbox = torch.tensor(tobb_xywhr, dtype=torch.float32)
        tcls_tensor = torch.tensor(tcls, dtype=torch.float32)
    else:
        tbox = torch.zeros(0, 5)
        tcls_tensor = torch.zeros(0)

    if len(pcls) > 0:
        pobb_xywhr = poly2obb_np(np.array(pobb))
        pbox = torch.tensor(pobb_xywhr, dtype=torch.float32)
        pcls_tensor = torch.tensor(pcls, dtype=torch.float32)
        pconf_tensor = torch.tensor(pconf, dtype=torch.float32)
    else:
        pbox = torch.zeros(0, 5)
        pcls_tensor = torch.zeros(0)
        pconf_tensor = torch.zeros(0)

    # 4. 评估逻辑
    # 【关键修改】所有返回值必须转为 Numpy 数组
    
    # 情况 A: 只有预测，全是 FP
    if len(tcls) == 0:
        if len(pcls) > 0:
            fp = np.zeros((len(pcls), len(iouv_list)), dtype=bool)
            return (fp, np.array(pconf), np.array(pcls), np.array(tcls))
        return None
    
    # 情况 B: 只有 GT，全是 FN
    if len(pcls) == 0:
        if len(tcls) > 0:
            return (np.zeros((0, len(iouv_list)), dtype=bool), 
                    np.array([]), np.array([]), np.array(tcls))
        return None

    # 情况 C: 正常计算
    iou = batch_probiou(tbox, pbox)
    matches_np = match_predictions(pcls_tensor, tcls_tensor, iou, iouv_tensor)
    
    return (matches_np, np.array(pconf), np.array(pcls), np.array(tcls))


def main():
    parser = argparse.ArgumentParser(description='YOLOv8-OBB mAP Evaluate')
    parser.add_argument('--result_dir', required=True, help='Prediction TXT directory')
    parser.add_argument('--gt_annotations', required=True, help='Ground Truth Labels directory')
    parser.add_argument('--img_dir', required=True, help='Images directory (for image list and size)')
    
    args = parser.parse_args()
    
    pred_txt_dir = args.result_dir
    gt_label_dir = args.gt_annotations
    img_dir = args.img_dir

    logging.info(f"====== mAP 评估 (多进程稳定版: {NUM_WORKERS} Workers) ======")
    
    iouv = torch.linspace(0.5, 0.95, 10)
    # 将 Tensor 转为 list 传入子进程，避免共享内存问题
    iouv_list = iouv.tolist()
    
    img_files = sorted(glob.glob(os.path.join(img_dir, "*")))
    
    if not img_files:
        logging.info("未找到图片文件。")
        return

    logging.info(f"发现 {len(img_files)} 张图片")
    
    # 过滤：只保留在 result_dir 中有对应 txt 的图片
    pred_basenames = set(os.path.splitext(f)[0] for f in os.listdir(pred_txt_dir) if f.endswith('.txt'))
    img_files = [f for f in img_files if os.path.splitext(os.path.basename(f))[0] in pred_basenames]
    
    if not img_files:
        logging.info("未找到与预测结果匹配的图片文件。")
        return

    logging.info(f"过滤后剩余 {len(img_files)} 张待评估图片 (基于预测结果), 开始并行处理...")

    # 使用 partial 固定参数
    worker_func = partial(process_one_image, iouv_list=iouv_list, class_names=CLASS_NAMES, 
                          gt_label_dir=gt_label_dir, pred_txt_dir=pred_txt_dir)

    stats = []
    
    # 启动进程池
    # 使用 'spawn' 可能会更慢，默认 'fork' 配合 Numpy 传递是最快的
    with Pool(NUM_WORKERS) as p:
        results_iter = p.imap(worker_func, img_files, chunksize=10)
        
        for res in tqdm(results_iter, total=len(img_files)):
            if res is not None:
                stats.append(res)

    # 汇总结果
    if not stats:
        logging.info("未收集到有效统计数据。")
        return

    logging.info("\n正在汇总数据并计算 mAP...")
    
    # 将 Numpy 列表转回 Tensor (这一步在主进程做，很安全)
    # zip(*stats) 将 [(tp, conf, pcls, tcls), ...] 转为 ([tp...], [conf...], ...)
    unzipped = list(zip(*stats))
    
    tp = torch.from_numpy(np.concatenate(unzipped[0], axis=0)).float() # 转 float 防止减法报错
    conf = torch.from_numpy(np.concatenate(unzipped[1], axis=0))
    pred_cls = torch.from_numpy(np.concatenate(unzipped[2], axis=0))
    target_cls = torch.from_numpy(np.concatenate(unzipped[3], axis=0))

    # 计算 AP
    results = ap_per_class(tp, conf, pred_cls, target_cls, plot=False, names=dict(enumerate(CLASS_NAMES)))
    ap, unique_classes = results[5], results[6]
    
    map50 = ap[:, 0].mean()
    map50_95 = ap.mean()
    
    logging.info("\n" + "=" * 60)
    logging.info(f"{'Class':<20} | {'mAP@0.5':<10} | {'mAP@0.5:0.95':<15}")
    logging.info("-" * 60)
    for i, c in enumerate(unique_classes):
        logging.info(f"{CLASS_NAMES[int(c)]:<20} | {ap[i, 0]:.4f}     | {ap[i, :].mean():.4f}")
    logging.info("-" * 60)
    logging.info(f"{'ALL':<20} | {map50:.4f}     | {map50_95:.4f}")
    logging.info("=" * 60)

if __name__ == "__main__":
    main()
