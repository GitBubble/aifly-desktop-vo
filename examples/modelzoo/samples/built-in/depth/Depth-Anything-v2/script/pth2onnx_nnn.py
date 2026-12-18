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

import numpy as np
import torch
import torch.onnx

from depth_anything_v2.dpt import DepthAnythingV2


def main():
    encoder = "vits"
    encoder_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    }
    deploy_shape = 1, 3, 518, 518

    rand_input = torch.randn(deploy_shape)
    encoder_config = encoder_configs.get(encoder, {})
    model = DepthAnythingV2(**encoder_config)
    model.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_vits.pth', map_location='cpu'))

    model = model.eval()

    model(rand_input)

    # Export the PyTorch model to ONNX format
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, '..', 'model')
    onnx_path = os.path.join(model_dir, 'depth_anything_v2_vits.onnx')
    fixed_onnx_path = os.path.join(model_dir, 'depth_anything_v2_vits_nnn.onnx')

    torch.onnx.export(model,
                      torch.randn(deploy_shape).to('cpu'),
                      onnx_path,
                      opset_version=12, input_names=["input"],
                      output_names=["output"],
                      do_constant_folding=True)

    logging.info(f"Model exported to {onnx_path}")

    from onnx_fixed import convert_conv_to_matmul, modify_resize_nodes
    import onnx

    m = onnx.load(onnx_path)
    conv_count = convert_conv_to_matmul(m)
    logging.info(f"Converted {conv_count} Conv to MatMul")
    resize_count = modify_resize_nodes(m)
    logging.info(f"Modified {resize_count} Resize nodes")
    onnx.save(m, fixed_onnx_path)
    logging.info(f"Fixed model saved to {fixed_onnx_path}")

if __name__ == "__main__":
    main()