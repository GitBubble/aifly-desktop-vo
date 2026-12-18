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
# PFLD_GhostOne PyTorch -> ONNX 转换脚本（纯 PC 版）
# ============================================================================
# 功能：
#   1. 加载 PFLD_GhostOne（默认）PyTorch 权重（纯 state_dict）
#   2. 对 MobileOne 多分支结构执行分支融合，折叠为单分支（推理态）
#   3. 导出 ONNX（单输入 input / 单输出 output）
#   4. 使用 onnxsim 简化、onnxoptimizer 做算子融合与消除
#   5. 保存最终 ONNX 模型，供后续 pfld_infer.py 推理使用
#
# 说明：
#   - 与 PFLD 原始工程不同，本工程模型为【单输出】（1 x 196），
#     因此推理脚本中直接取 preds[0]，而非 preds[1]。
#   - 训练态为多分支（MobileOne），必须 reparameterize 后才能导出
#     为等价且高效的单分支推理模型，否则导出图会保留多分支结构。
# ============================================================================

import os
import sys
import copy
import argparse
import logging

import torch
from torch.autograd import Variable

# 将 PFLD_GhostOne 工程根目录加入模块搜索路径，便于 import models.*
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)                       # PFLD_GhostOne/
_GHOSTONE_DIR = os.path.join(_PROJECT_DIR, "PFLD_GhostOne")       # PFLD_GhostOne/PFLD_GhostOne
if _GHOSTONE_DIR not in sys.path:
    sys.path.append(_GHOSTONE_DIR)

from models.PFLD import PFLD
from models.PFLD_GhostNet import PFLD_GhostNet
from models.PFLD_GhostNet_Slim import PFLD_GhostNet_Slim
from models.PFLD_GhostOne import PFLD_GhostOne

import onnx
import onnxsim

# onnxoptimizer 为可选依赖：缺失时跳过算子融合优化步骤
try:
    import onnxoptimizer
    _HAS_ONNXOPTIMIZER = True
except ImportError:
    _HAS_ONNXOPTIMIZER = False

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# 可用骨干网络注册表：键为 model_type 取值，值为对应的网络构造类
BACKBONE_REGISTRY = {
    "PFLD_GhostOne": PFLD_GhostOne,
    "PFLD_GhostNet_Slim": PFLD_GhostNet_Slim,
    "PFLD_GhostNet": PFLD_GhostNet,
    "PFLD": PFLD,
}


def fuse_train_branches(network: torch.nn.Module) -> torch.nn.Module:
    """把训练阶段的并联分支等效折叠为推理阶段的单路结构。

    MobileOne 类模块在训练时由多条并行分支组成，推理时需要合并成一条等价
    通路。此处先做一次深层拷贝再折叠，既能得到干净的推理图，又不会污染
    调用方传入的原始网络对象。

    :param network: 处于训练态的待折叠网络
    :return: 折叠完毕、可直接用于推理的新网络对象
    """
    network = copy.deepcopy(network)
    for sub_module in network.modules():
        if hasattr(sub_module, "reparameterize"):
            sub_module.reparameterize()
    return network


def build_model(args):
    """根据参数构建模型并加载权重。"""
    if args.model_type not in BACKBONE_REGISTRY:
        raise ValueError(
            "不支持的模型类型: {}，可选: {}".format(args.model_type, list(BACKBONE_REGISTRY.keys()))
        )

    logger.info("=====> 加载 PyTorch 权重: {}".format(args.model_path))
    if not os.path.exists(args.model_path):
        raise FileNotFoundError("权重文件不存在: {}".format(args.model_path))

    # 本项目权重为纯 state_dict（非嵌套 checkpoint）
    state_dict = torch.load(args.model_path, map_location=torch.device("cpu"))

    model = BACKBONE_REGISTRY[args.model_type](args.width_factor, args.input_size, args.landmark_number)
    model.load_state_dict(state_dict)

    # GhostOne 系列包含可重参数化分支，导出前必须融合
    if "ghostone" in args.model_type.lower():
        logger.info("=====> 执行分支融合（多分支 -> 单分支）")
        model = fuse_train_branches(model)

    model.eval()
    return model


def export_onnx(model, args):
    """导出 ONNX 并简化、优化。"""
    logger.info("=====> 导出 ONNX ...")
    dummy_input = Variable(torch.randn(1, 3, args.input_size, args.input_size))
    input_names = ["input"]
    output_names = ["output"]

    # 中间产物：原始导出图
    raw_onnx_name = "{}_{}_{}_raw.onnx".format(args.model_type, args.input_size, args.width_factor)
    raw_onnx_path = os.path.join(args.output_dir, raw_onnx_name)

    torch.onnx.export(
        model,
        dummy_input,
        raw_onnx_path,
        verbose=False,
        opset_version=args.opset_version,
        input_names=input_names,
        output_names=output_names,
    )

    # onnxsim 简化（内存中完成，不落中间文件）
    logger.info("=====> onnxsim 简化 ...")
    model_onnx = onnx.load(raw_onnx_path)
    model_simp, check = onnxsim.simplify(model_onnx)
    if not check:
        raise RuntimeError("ONNX 简化失败，无法通过校验")

    # onnxoptimizer 算子融合与消除（可选）
    final_path = os.path.join(args.output_dir, os.path.basename(args.onnx_model_path))
    if _HAS_ONNXOPTIMIZER:
        logger.info("=====> onnxoptimizer 优化 ...")
        passes = onnxoptimizer.get_fuse_and_elimination_passes()
        opt_model = onnxoptimizer.optimize(model=model_simp, passes=passes)
        onnx.save(opt_model, final_path)
    else:
        logger.info("=====> 未安装 onnxoptimizer，跳过算子融合优化，直接保存简化后的模型 ...")
        logger.info("        如需该步骤请执行: pip install onnxoptimizer")
        onnx.save(model_simp, final_path)

    # 清理中间产物
    if os.path.exists(raw_onnx_path):
        os.remove(raw_onnx_path)

    logger.info("=====> ONNX 模型已保存: {}".format(final_path))
    return final_path


def parse_args():
    parser = argparse.ArgumentParser(description="PFLD_GhostOne PyTorch2ONNX 转换脚本")
    parser.add_argument("--model_type", default="PFLD_GhostOne", type=str,
                        choices=list(BACKBONE_REGISTRY.keys()),
                        help="模型类型，默认 PFLD_GhostOne")
    parser.add_argument("--input_size", default=112, type=int,
                        help="模型输入尺寸（正方形边长），默认 112")
    parser.add_argument("--width_factor", default=1, type=float,
                        help="网络宽度系数，默认 1")
    parser.add_argument("--landmark_number", default=98, type=int,
                        help="关键点数量，默认 98")
    parser.add_argument("--opset_version", default=11, type=int,
                        help="ONNX opset 版本，默认 11")
    parser.add_argument("--model_path",
                        default=os.path.join(_PROJECT_DIR, "model", "pfld_ghostone_best.pth"),
                        type=str, help="PyTorch 权重文件路径")
    parser.add_argument("--output_dir",
                        default=os.path.join(_PROJECT_DIR, "model"),
                        type=str, help="ONNX 输出目录")
    parser.add_argument("--onnx_model_path",
                        default=os.path.join(_PROJECT_DIR, "model", "pfld_ghostone_sim.onnx"),
                        type=str, help="最终 ONNX 模型保存路径")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model = build_model(args)
    export_onnx(model, args)
    logger.info("转换完成。")


if __name__ == "__main__":
    main()
