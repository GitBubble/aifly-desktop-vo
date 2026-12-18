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

import argparse
import logging
import math
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.onnx
from onnx import checker, helper

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class LayerNorm2d(nn.Module):

    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class GELUTanh(nn.Module):
    def forward(self, x):
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
        return 0.5 * x * (1.0 + inner.tanh())


def patch_amct_modules(gelu_cls):
    fake_nn = types.ModuleType("hotwheels.amct_pytorch.nn.modules")
    fake_nn.LayerNorm = LayerNorm2d
    fake_nn.GELU = gelu_cls
    sys.modules["hotwheels"] = types.ModuleType("hotwheels")
    sys.modules["hotwheels.amct_pytorch"] = types.ModuleType("hotwheels.amct_pytorch")
    sys.modules["hotwheels.amct_pytorch.nn"] = types.ModuleType("hotwheels.amct_pytorch.nn")
    sys.modules["hotwheels.amct_pytorch.nn.modules"] = fake_nn


def load_state_dict(resume):
    state_dict = torch.load(resume, map_location="cpu")
    new_state_dict = {}
    for k, v in state_dict.items():
        if (
            "image_encoder.norm_head" not in k
            and "image_encoder.neck_64to32" not in k
            and "image_encoder.head" not in k
        ):
            new_state_dict[k] = v
    return new_state_dict


def create_predictor(resume, device, image_size):
    from models.tinysam import SAMBoxPredictor

    predictor = SAMBoxPredictor(image_size)
    predictor.load_state_dict(load_state_dict(resume))
    predictor.to(device)

    predictor.set_mask_decoder_image_pe()
    predictor.set_mask_decoder_dense_embedding()
    predictor.eval()
    return predictor


def export_image_encoder(predictor, output_dir, device, opset):
    model = predictor.image_encoder.to(device).eval()
    output_path = os.path.join(output_dir, "image_encoder_deploy_model.onnx")
    dummy = torch.randn(1, 3, 448, 448, device=device)

    with torch.no_grad():
        out = model(dummy)
    logger.info(f"image-encoder out shape: {tuple(out.shape)}")

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["image"],
        output_names=["image_embeddings"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )

    logger.info(f"exports: {output_path}")
    return output_path


def export_prompt_encoder(predictor, output_dir, device, opset):
    model = predictor.prompt_encoder.to(device).eval()
    output_path = os.path.join(output_dir, "prompt_encoder_deploy_model.onnx")
    box_lt = torch.tensor([[15.0, 131.0]], device=device, dtype=torch.float32)
    box_rb = torch.tensor([[184.0, 192.0]], device=device, dtype=torch.float32)
    with torch.no_grad():
        out = model(box_lt, box_rb)
    logger.info(f"export_prompt_encoder out shape: {tuple(out.shape)}")

    torch.onnx.export(
        model,
        (box_lt, box_rb),
        output_path,
        input_names=["box_lt", "box_rb"],
        output_names=["sparse_embedding"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )

    logger.info(f"exports: {output_path}")
    return output_path


def export_mask_decoder(predictor, output_dir, device, opset):
    model = predictor.mask_decoder.to(device).eval()
    output_path = os.path.join(output_dir, "mask_decoder_deploy_model.onnx")
    image_embeddings = torch.randn(1, 256, 28, 28, device=device, dtype=torch.float32)
    sparse_embedding = torch.randn(1, 2, 256, device=device, dtype=torch.float32)
    with torch.no_grad():
        iou, masks = model(image_embeddings, sparse_embedding)
    logger.info(f"export_mask_decoder iou shape: {tuple(iou.shape)}, masks shape: {tuple(masks.shape)}")

    torch.onnx.export(
        model,
        (image_embeddings, sparse_embedding),
        output_path,
        input_names=["image_embeddings", "sparse_embedding"],
        output_names=["iou_predictions", "low_res_maks"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )

    logger.info(f"exports: {output_path}")
    return output_path


def parse_args():
    p = argparse.ArgumentParser("TinySAM onnx export")
    p.add_argument("--resume", type=str, default="./model/tinysam.pth")
    p.add_argument("--output_dir", type=str, default="./model")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--image_size", type=int, nargs="+", default=[448, 448])
    p.add_argument("--opset", type=int, default=13)

    return p.parse_args()


def main():
    args = parse_args()

    patch_amct_modules(GELUTanh)
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

    if not os.path.exists(args.resume):
        raise FileNotFoundError(f"checkpoint not found: {args.resume}")

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    image_size = tuple(args.image_size)

    predictor = create_predictor(args.resume, device, image_size)

    p1 = export_image_encoder(predictor, args.output_dir, device, args.opset)

    p2 = export_prompt_encoder(predictor, args.output_dir, device, args.opset)

    p3 = export_mask_decoder(predictor, args.output_dir, device, args.opset)


if __name__ == "__main__":
    main()
