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
import copy
import gc
import json
import logging
import os
from contextlib import redirect_stdout
from io import StringIO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# 仅作为内部实现参数，不改变脚本原有命令行接口。
# 500 张/块在 COCO val2017 这类规模上通常能显著降低峰值内存。
EVAL_CHUNK_SIZE = 500


def _build_image_name_map(coco_gt, all_img_ids):
    """一次性建立文件名 stem -> image_id 映射，避免逐文件全量扫描 COCO images。"""
    stem_to_img_id = {}
    for info in coco_gt.loadImgs(all_img_ids):
        stem = os.path.splitext(info["file_name"])[0]
        # 保持原脚本 matched[0] 的语义：若 stem 重复，保留首次出现的 image_id。
        stem_to_img_id.setdefault(stem, info["id"])
    return stem_to_img_id


def _resolve_image_id(img_name, all_img_id_set, stem_to_img_id):
    """保持原脚本的 image_id 查找语义，同时将非数字文件名查找从 O(N) 降为 O(1)。"""
    if img_name.isdigit():
        numeric_id = int(img_name)
        if numeric_id in all_img_id_set:
            return numeric_id
    return stem_to_img_id.get(img_name)


def _stream_merge_results(coco_gt, json_files, args):
    """
    流式生成 merged_coco_results.json。

    不再构造全量 detection_results，仅在内存中保留单个 JSON 文件的结果。
    同时返回后续分块评估所需的小型 manifest：
        [(image_id, [json_path1, json_path2, ...]), ...]
    仅包含“解析成功且至少有 1 条检测结果”的图片，与原脚本
    set(res["image_id"] for res in detection_results) 的语义一致。

    同一个 image_id 若意外对应多个结果 JSON，会被归到同一个逻辑图片中，
    确保分块时不会把同一图片的 detections 拆到不同 chunk。
    """
    all_img_ids = coco_gt.getImgIds()
    all_img_id_set = set(all_img_ids)
    stem_to_img_id = _build_image_name_map(coco_gt, all_img_ids)

    temp_json = os.path.join(args.result_dir, "../merged_coco_results.json")
    eval_sources = {}
    has_detection = False
    first_result = True

    with open(temp_json, "w") as merged_file:
        merged_file.write("[")

        for json_file in tqdm(json_files, desc="加载结果文件"):
            img_name = os.path.splitext(json_file)[0]
            img_id = _resolve_image_id(
                img_name,
                all_img_id_set,
                stem_to_img_id,
            )

            if img_id is None:
                logging.warning(f"警告: 未找到图片 {img_name} 对应的ID，跳过")
                continue

            json_path = os.path.join(args.result_dir, json_file)
            file_has_detection = False
            try:
                with open(json_path, "r") as f:
                    results = json.load(f)

                # 保持单图 JSON 中结果顺序不变，并逐条写入 merged 文件，
                # 避免全量 detection_results 常驻内存。
                for res in results:
                    res["image_id"] = img_id
                    if not first_result:
                        merged_file.write(", ")
                    json.dump(res, merged_file)
                    first_result = False
                    file_has_detection = True

            except Exception as e:
                logging.warning(f"警告: 处理文件 {json_file} 失败: {e}，跳过")

            # 原脚本即使单个文件处理中途异常，异常前已 append 的结果仍会保留。
            # 这里同样只要成功处理过至少一条结果，就纳入评估 manifest。
            if file_has_detection:
                eval_sources.setdefault(img_id, []).append(json_path)
                has_detection = True

        merged_file.write("]")

    logging.info(f"合并的评估文件已保存至: {temp_json}")
    eval_manifest = list(eval_sources.items())
    return temp_json, eval_manifest, has_detection


def _prepare_global_evaluator(coco_gt, img_ids, iou_type):
    """
    创建用于最终 accumulate/summarize 的 COCOeval 容器。

    evaluate() 的 evalImgs 展平顺序为：
        category -> area range -> image
    因此预分配全局 evalImgs，分块 evaluate 后按全局索引回填。
    """
    coco_eval = COCOeval(coco_gt, None, iouType=iou_type)

    # 模拟 COCOeval.evaluate() 开头对参数做的规范化。
    coco_eval.params.imgIds = sorted(set(img_ids))
    if coco_eval.params.useCats:
        coco_eval.params.catIds = sorted(set(coco_eval.params.catIds))
    coco_eval.params.maxDets = sorted(coco_eval.params.maxDets)

    # pycocotools 未提供评估参数的公开访问接口，需沿用其内部规范化后的参数副本
    # pylint: disable=protected-access
    coco_eval._paramsEval = copy.deepcopy(coco_eval.params)

    cat_ids = (
        coco_eval.params.catIds
        if coco_eval.params.useCats
        else [-1]
    )
    num_categories = len(cat_ids)
    num_areas = len(coco_eval.params.areaRng)
    num_images = len(coco_eval.params.imgIds)

    coco_eval.evalImgs = [None] * (
        num_categories * num_areas * num_images
    )

    index_info = {
        "img_pos": {
            img_id: idx
            for idx, img_id in enumerate(coco_eval.params.imgIds)
        },
        "cat_pos": {
            cat_id: idx
            for idx, cat_id in enumerate(cat_ids)
        },
        "area_pos": {
            tuple(area_rng): idx
            for idx, area_rng in enumerate(coco_eval.params.areaRng)
        },
        "num_images": num_images,
        "num_areas": num_areas,
    }
    return coco_eval, index_info


def _merge_chunk_eval_imgs(global_eval, global_index, chunk_eval):
    """
    将单个 chunk 的 evalImgs 回填到完整 COCOeval 的全局 K×A×I 顺序。

    不能简单 global_eval.evalImgs.extend(chunk_eval.evalImgs)，否则多个
    chunk 拼接后会破坏 COCOeval.accumulate() 期待的展平顺序。
    """
    # pycocotools 未提供评估参数的公开访问接口，需沿用其内部规范化后的参数副本
    # pylint: disable=protected-access
    params = chunk_eval._paramsEval
    chunk_img_ids = params.imgIds
    chunk_cat_ids = params.catIds if params.useCats else [-1]

    local_num_images = len(chunk_img_ids)
    local_num_areas = len(params.areaRng)

    global_num_images = global_index["num_images"]
    global_num_areas = global_index["num_areas"]

    for local_cat_idx, cat_id in enumerate(chunk_cat_ids):
        global_cat_idx = global_index["cat_pos"][cat_id]

        for local_area_idx, area_rng in enumerate(params.areaRng):
            global_area_idx = global_index["area_pos"][tuple(area_rng)]

            local_base = (
                local_cat_idx * local_num_areas + local_area_idx
            ) * local_num_images
            global_base = (
                global_cat_idx * global_num_areas + global_area_idx
            ) * global_num_images

            for local_img_idx, img_id in enumerate(chunk_img_ids):
                global_img_idx = global_index["img_pos"][img_id]
                global_eval.evalImgs[
                    global_base + global_img_idx
                ] = chunk_eval.evalImgs[
                    local_base + local_img_idx
                ]


def _load_chunk_results(manifest_chunk):
    """重新读取一个 chunk 的单图结果，并补齐正确 image_id。"""
    chunk_results = []
    chunk_img_ids = []

    for img_id, json_paths in manifest_chunk:
        image_has_results = False

        # 同一 image_id 的多个 JSON 必须在同一个 chunk 内合并，
        # 且保持它们在第一遍 os.listdir 遍历中的相对顺序。
        for json_path in json_paths:
            try:
                with open(json_path, "r") as f:
                    results = json.load(f)

                if not results:
                    continue

                for res in results:
                    res["image_id"] = img_id
                    chunk_results.append(res)
                    image_has_results = True

            except Exception as e:
                logging.warning(
                    f"警告: 评估时重新读取文件 "
                    f"{os.path.basename(json_path)} 失败: {e}，跳过"
                )

        if image_has_results:
            chunk_img_ids.append(img_id)

    return chunk_results, chunk_img_ids


def _evaluate_in_chunks(coco_gt, eval_manifest):
    """
    分块执行 bbox + segm 的 evaluate()，最后分别只 accumulate() 一次。

    每块只保留：
      - 当前 chunk 的 detection Python 对象
      - 当前 chunk 的 coco_dt / IoU
      - 全局 evalImgs

    从而避免 loadRes(完整 merged JSON) 带来的数 GB Python 对象常驻内存。
    """
    evaluated_img_ids = sorted({
        img_id
        for img_id, _ in eval_manifest
    })

    bbox_eval, bbox_index = _prepare_global_evaluator(
        coco_gt,
        evaluated_img_ids,
        "bbox",
    )
    segm_eval, segm_index = _prepare_global_evaluator(
        coco_gt,
        evaluated_img_ids,
        "segm",
    )

    total_chunks = (
        len(eval_manifest) + EVAL_CHUNK_SIZE - 1
    ) // EVAL_CHUNK_SIZE

    for start in tqdm(
        range(0, len(eval_manifest), EVAL_CHUNK_SIZE),
        total=total_chunks,
        desc="分块COCO评估",
    ):
        manifest_chunk = eval_manifest[
            start:start + EVAL_CHUNK_SIZE
        ]
        chunk_results, chunk_img_ids = _load_chunk_results(
            manifest_chunk
        )

        if not chunk_results:
            continue

        # loadRes 支持直接传 Python list，不需要为每个 chunk 再落临时 JSON。
        coco_dt = coco_gt.loadRes(chunk_results)

        # bbox evaluate
        chunk_bbox = COCOeval(
            coco_gt,
            coco_dt,
            iouType="bbox",
        )
        chunk_bbox.params.imgIds = chunk_img_ids

        # COCOeval.evaluate() 会打印固定日志；分块执行会重复很多次。
        # 这里静默 chunk 内部日志，最终 accumulate/summarize 输出保持清晰。
        with redirect_stdout(StringIO()):
            chunk_bbox.evaluate()

        _merge_chunk_eval_imgs(
            bbox_eval,
            bbox_index,
            chunk_bbox,
        )

        # 尽早释放 bbox chunk 的 IoU 和 evaluator。
        chunk_bbox.ious = {}
        chunk_bbox.evalImgs = []
        del chunk_bbox
        gc.collect()

        # segm evaluate
        chunk_segm = COCOeval(
            coco_gt,
            coco_dt,
            iouType="segm",
        )
        chunk_segm.params.imgIds = chunk_img_ids

        with redirect_stdout(StringIO()):
            chunk_segm.evaluate()

        _merge_chunk_eval_imgs(
            segm_eval,
            segm_index,
            chunk_segm,
        )

        chunk_segm.ious = {}
        chunk_segm.evalImgs = []
        del chunk_segm

        # chunk_results 与 coco_dt 引用同一批 annotation dict，
        # 当前块完成后一起释放。
        del coco_dt
        del chunk_results
        gc.collect()

    return bbox_eval, segm_eval


def run_evaluation(args):
    """读取单张图片的JSON结果并执行COCO评估"""
    # 加载COCO标注
    coco_gt = COCO(args.gt_annotations)

    # 获取所有JSON结果文件
    json_files = [
        f
        for f in os.listdir(args.result_dir)
        if f.endswith(".json")
    ]
    if not json_files:
        logging.error(f"错误: 在 {args.result_dir} 中未找到任何JSON文件")
        return

    # 第一遍：
    # 1. 流式生成 merged_coco_results.json；
    # 2. 记录真正存在检测结果的图片，用于后续分块评估。
    _, eval_manifest, has_detection = _stream_merge_results(
        coco_gt,
        json_files,
        args,
    )

    if not has_detection:
        logging.warning("警告: 没有有效的检测结果，无法进行评估")
        return

    # 第二遍：
    # 按图片分块读取结果，每块分别执行 bbox / segm evaluate，
    # 避免完整 merged JSON 经 loadRes/json.load 后常驻数 GB 内存。
    coco_eval_bbox, coco_eval_segm = _evaluate_in_chunks(
        coco_gt,
        eval_manifest,
    )

    # -------------------------- 1. 评估框检测（bbox）--------------------------
    logging.info("=" * 50)
    logging.info("框检测（bbox）评估结果：")
    coco_eval_bbox.accumulate()
    coco_eval_bbox.summarize()

    # -------------------------- 2. 评估分割（segm）--------------------------
    logging.info("\n" + "=" * 50)
    logging.info("分割（segm）评估结果：")
    coco_eval_segm.accumulate()
    coco_eval_segm.summarize()


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="根据单张图片的JSON结果进行COCO评估")
    parser.add_argument(
        "--result_dir",
        default="../out/result/json",
        help="存放单张图片JSON结果的目录",
    )
    parser.add_argument(
        "--gt_annotations",
        default="../../../../../datasets/coco2017/annotations/instances_val2017.json",
        help="COCO的ground truth标注文件路径",
    )

    args = parser.parse_args()

    # 验证输入
    if not os.path.isdir(args.result_dir):
        logging.error(f"错误: 结果目录 {args.result_dir} 不存在")
        return
    if not os.path.exists(args.gt_annotations):
        logging.error(f"错误: 标注文件 {args.gt_annotations} 不存在")
        return

    # 执行评估
    run_evaluation(args)


if __name__ == "__main__":
    main()
