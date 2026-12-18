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
# PFLD_GhostOne 模型推理脚本（纯 PC 版，支持 ONNX / PyTorch）
# ============================================================================
# 功能：
#   1. 读取 pfld_preprocess.py 生成的 bin 文件列表
#   2. 加载 ONNX（或 PyTorch）模型，对每个 bin 执行推理
#   3. 将推理结果（landmarks，shape 1x196）保存为 <name>_output_0.bin，
#      供 pfld_postprocess.py 解码
#
# 关键差异（务必注意）：
#   - PFLD_GhostOne 为【单输出】模型，结果直接取 preds[0]；
#     PFLD 原始工程为多输出，需取 preds[1]。切勿混用。
#   - 若使用 ONNX 引擎，默认加载 pfld_pytorch2onnx.py 导出的模型
#     （输入名 input / 输出名 output）。
# ============================================================================

import os
import sys
import argparse
import logging

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)
_GHOSTONE_DIR = os.path.join(_PROJECT_DIR, "PFLD_GhostOne")
if _GHOSTONE_DIR not in sys.path:
    sys.path.append(_GHOSTONE_DIR)


def dynamic_import_dependencies(infer_engine):
    """根据选择的推理引擎动态导入对应依赖。"""
    if infer_engine == "onnx":
        try:
            import onnxruntime as ort
            return {"ort": ort}
        except ImportError as err:
            logger.error("错误: 选择 ONNX 推理引擎，但未安装 onnxruntime！")
            logger.error("请执行: pip install onnxruntime（GPU 可用 onnxruntime-gpu）")
            raise RuntimeError("onnxruntime 未安装") from err
    if infer_engine == "pytorch":
        try:
            import torch
            return {"torch": torch}
        except ImportError as err:
            logger.error("错误: 选择 PyTorch 推理引擎，但未安装 PyTorch！")
            logger.error("请执行: pip install torch torchvision")
            raise RuntimeError("PyTorch 未安装") from err
    logger.error("错误: 不支持的推理引擎 %s，仅支持 'onnx' 或 'pytorch'", infer_engine)
    raise ValueError("不支持的推理引擎: {}".format(infer_engine))


def load_onnx_model(model_path, deps):
    """加载 ONNX 模型并打印输入输出信息。"""
    ort = deps["ort"]
    so = ort.SessionOptions()
    # 兼容不同版本的 onnxruntime：旧版本没有 log_severity_level 属性
    if hasattr(so, "log_severity_level"):
        so.log_severity_level = 3
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ort.get_available_providers() else [
        "CPUExecutionProvider"]
    session = ort.InferenceSession(model_path, so, providers=providers)

    input_info = session.get_inputs()
    output_info = session.get_outputs()
    logger.info("ONNX模型输入名称: %s", [x.name for x in input_info])
    logger.info("ONNX模型输入形状: %s", [x.shape for x in input_info])
    logger.info("ONNX模型输出名称: %s", [x.name for x in output_info])
    logger.info("ONNX模型输出形状: %s", [x.shape for x in output_info])

    return session, [x.name for x in input_info], [x.name for x in output_info]


def load_pytorch_model(model_path, args, deps):
    """加载 PFLD_GhostOne PyTorch 模型（纯 state_dict）。"""
    torch = deps["torch"]
    from models.PFLD import PFLD
    from models.PFLD_GhostNet import PFLD_GhostNet
    from models.PFLD_GhostNet_Slim import PFLD_GhostNet_Slim
    from models.PFLD_GhostOne import PFLD_GhostOne

    model_dict = {
        "PFLD": PFLD,
        "PFLD_GhostNet": PFLD_GhostNet,
        "PFLD_GhostNet_Slim": PFLD_GhostNet_Slim,
        "PFLD_GhostOne": PFLD_GhostOne,
    }
    if args.model_type not in model_dict:
        raise ValueError("不支持的模型类型: {}".format(args.model_type))

    state_dict = torch.load(model_path, map_location=torch.device("cpu"))
    model = model_dict[args.model_type](args.width_factor, args.input_size, args.landmark_number)
    model.load_state_dict(state_dict)
    model.eval()
    logger.info("%s 模型加载完成", args.model_type)
    return model


def run_inference(args):
    """执行批量推理。"""
    deps = dynamic_import_dependencies(args.infer_engine)
    os.makedirs(args.infer_bin_dir, exist_ok=True)

    if not os.path.exists(args.file_list_path):
        logger.error("错误: 文件列表 %s 不存在", args.file_list_path)
        raise FileNotFoundError("文件列表不存在: {}".format(args.file_list_path))

    with open(args.file_list_path, "r") as f:
        bin_file_paths = []
        for line in f:
            rel_path = line.strip()
            if not rel_path:
                continue
            abs_path = os.path.abspath(rel_path)
            if os.path.exists(abs_path):
                bin_file_paths.append(abs_path)
            else:
                logger.info("警告: 文件不存在，跳过: %s", rel_path)

    if not bin_file_paths:
        logger.error("错误: 未找到有效的预处理 bin 文件")
        raise FileNotFoundError("未找到有效的预处理 bin 文件")

    input_h, input_w = args.input_size
    if args.infer_engine == "onnx":
        if not os.path.exists(args.onnx_model_path):
            logger.error("错误: ONNX 模型文件 %s 不存在", args.onnx_model_path)
            raise FileNotFoundError("ONNX 模型文件不存在: {}".format(args.onnx_model_path))
        model, input_names, output_names = load_onnx_model(args.onnx_model_path, deps)
    else:
        if not os.path.exists(args.pytorch_model_path):
            logger.error("错误: PyTorch 模型文件 %s 不存在", args.pytorch_model_path)
            raise FileNotFoundError("PyTorch 模型文件不存在: {}".format(args.pytorch_model_path))
        model = load_pytorch_model(args.pytorch_model_path, args, deps)

    total = len(bin_file_paths)
    for idx, bin_path in enumerate(bin_file_paths):
        file_name = os.path.basename(bin_path)
        base_name = os.path.splitext(file_name)[0]

        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            progress = (idx + 1) / total * 100
            logger.info("推理进度: %d/%d (%.1f%%) - 文件: %s", idx + 1, total, progress, file_name)

        try:
            input_tensor = np.fromfile(bin_path, dtype=np.float32)
            input_tensor = input_tensor.reshape(1, 3, input_h, input_w)
        except Exception as exc:
            logger.info("警告: 处理文件 %s 失败: %s，跳过", bin_path, exc)
            continue

        try:
            if args.infer_engine == "onnx":
                preds = model.run(output_names, {input_names[0]: input_tensor})
                # PFLD_GhostOne 为单输出，直接取第 1 个输出
                result = preds[0]
            else:
                torch = deps["torch"]
                input_tensor_pt = torch.from_numpy(input_tensor)
                with torch.no_grad():
                    result = model(input_tensor_pt).numpy()
        except Exception as exc:
            logger.info("警告: 推理文件 %s 失败: %s，跳过", bin_path, exc)
            continue

        infer_bin_name = "{}_output_0.bin".format(base_name)
        infer_bin_path = os.path.join(args.infer_bin_dir, infer_bin_name)
        try:
            np.asarray(result, dtype=np.float32).tofile(infer_bin_path)
        except Exception as exc:
            logger.info("警告: 保存推理结果 %s 失败: %s，跳过", infer_bin_path, exc)
            continue

    logger.info("推理完成，结果保存至: %s", args.infer_bin_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="PFLD_GhostOne 推理脚本（支持 ONNX/PyTorch）")
    parser.add_argument("--infer_engine", default="onnx", choices=["onnx", "pytorch"],
                        help="推理引擎选择：onnx 或 pytorch，默认 onnx")
    parser.add_argument("--preprocess_bin_dir", default="../data/preprocess/bin",
                        help="预处理后二进制文件目录")
    parser.add_argument("--file_list_path", default="../data/preprocess/file_list.txt",
                        help="预处理生成的文件列表路径")
    parser.add_argument("--infer_bin_dir", default="../out/result_pc/bin",
                        help="推理结果二进制文件输出目录")
    parser.add_argument("--input_size", type=int, nargs=2, default=[112, 112],
                        help="模型输入尺寸，格式为 高 宽，默认 112 112")

    # ONNX 专属
    parser.add_argument("--onnx_model_path",
                        default=os.path.join(_PROJECT_DIR, "model", "pfld_ghostone_sim.onnx"),
                        help="ONNX 模型文件路径（仅 infer_engine=onnx 时有效）")

    # PyTorch 专属
    parser.add_argument("--model_type", default="PFLD_GhostOne", type=str,
                        help="模型类型（仅 infer_engine=pytorch 时有效）")
    parser.add_argument("--width_factor", default=1, type=float,
                        help="网络宽度系数（仅 infer_engine=pytorch 时有效）")
    parser.add_argument("--landmark_number", default=98, type=int,
                        help="关键点数量（仅 infer_engine=pytorch 时有效）")
    parser.add_argument("--pytorch_model_path",
                        default=os.path.join(_PROJECT_DIR, "model", "pfld_ghostone_best.pth"),
                        help="PyTorch 模型文件路径（仅 infer_engine=pytorch 时有效）")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.preprocess_bin_dir):
        logger.error("错误: 预处理文件目录 %s 不存在", args.preprocess_bin_dir)
        sys.exit(1)
    run_inference(args)


if __name__ == "__main__":
    main()
