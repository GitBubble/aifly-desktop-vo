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
import sys

import torch

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
CRNN_PYTORCH_DIR = os.path.join(SAMPLE_DIR, "crnn.pytorch")
if CRNN_PYTORCH_DIR not in sys.path:
    sys.path.append(CRNN_PYTORCH_DIR)

from models.crnn import CRNN

HEIGHT = 32
WIDTH = 100
NUM_HIDDEN = 256
# 0-9a-z + blank, 参考实现 github.com/meijieru/crnn.pytorch
NUM_CLASSES = 37
CHECKPOINT_FILEPATH = "../model/crnn.pth"
ONNX_FILEPATH = "../model/crnn.onnx"


def convert():
    device = torch.device('cpu')
    model = CRNN(HEIGHT, 1, NUM_CLASSES, NUM_HIDDEN).to(device)
    checkpoint = torch.load(CHECKPOINT_FILEPATH, map_location=device)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    dummy_input = torch.randn(1, 1, HEIGHT, WIDTH)
    # opset 9：NNN 引擎 atc(5.30.txx) 的 onnx parser 不支持 opset 11，SVP 与 NNN 引擎均兼容 opset 9
    torch.onnx.export(model, dummy_input, ONNX_FILEPATH,
                      input_names=['input'], output_names=['output'],
                      opset_version=9, do_constant_folding=True)
    logger.info("export onnx to %s done", ONNX_FILEPATH)


def verify():
    import numpy as np
    import onnx
    import onnxruntime as ort

    model = onnx.load(ONNX_FILEPATH)
    onnx.checker.check_model(model)
    logger.info("onnx output shape: %s", [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim])

    session = ort.InferenceSession(ONNX_FILEPATH, providers=['CPUExecutionProvider'])
    dummy = np.random.randn(1, 1, HEIGHT, WIDTH).astype(np.float32)
    onnx_out = session.run(None, {'input': dummy})[0]

    torch_model = CRNN(HEIGHT, 1, NUM_CLASSES, NUM_HIDDEN)
    checkpoint = torch.load(CHECKPOINT_FILEPATH, map_location='cpu')
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        torch_model.load_state_dict(checkpoint['state_dict'])
    else:
        torch_model.load_state_dict(checkpoint)
    torch_model.eval()
    with torch.no_grad():
        torch_out = torch_model(torch.from_numpy(dummy)).numpy()

    max_diff = float(np.abs(onnx_out - torch_out).max())
    logger.info("pytorch vs onnx max diff: %.6f", max_diff)
    if max_diff > 1e-3:
        raise RuntimeError("onnx output mismatch with pytorch")


if __name__ == '__main__':
    convert()
    verify()
