# Copyright (c) ModelZoo. 2025-2025. All rights reserved.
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
import sys
from pathlib import Path

import onnx
from onnxsim import simplify
import torch
import torch.onnx
import torchvision.models as models


def pth_convert_onnx(pth_path, onnx_file):
    resnet50_model = models.resnet50(pretrained=False)
    resnet50 = torch.load(pth_path, map_location='cpu')
    resnet50_model.load_state_dict(resnet50)
    logging.info(resnet50_model)

    input_names = ["input_0"]
    output_names = ["output_0"]
    dummy_input = torch.randn(1, 3, 224, 224)
    dynamic_axes = None
    onnx_path = Path(onnx_file)
    original_onnx_path = onnx_path.with_name(onnx_path.stem + "_pre_sim" + onnx_path.suffix)
    torch.onnx.export(
        resnet50_model, 
        dummy_input,
        str(original_onnx_path),
        input_names=input_names, 
        output_names=output_names, 
        dynamic_axes=dynamic_axes,
        opset_version=11,
        do_constant_folding=False)

    onnx_model = onnx.load(str(original_onnx_path))
    simplified_model, check = simplify(
        onnx_model,
        check_n=3,
        skip_constant_folding=False)
    if not check:
        raise RuntimeError("onnxsim validation failed")

    onnx.save(simplified_model, str(onnx_path))
    logging.info("Original ONNX saved to %s", original_onnx_path)
    logging.info("Simplified ONNX saved to %s", onnx_path)


if __name__ == "__main__":
    pth_path = sys.argv[1]
    onnx_file = sys.argv[2]
    pth_convert_onnx(pth_path, onnx_file)
