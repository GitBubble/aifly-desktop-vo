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

import torch
from model import SiameseNetwork

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

device = torch.device("cpu")

net = SiameseNetwork().to(device)
net.load_state_dict(torch.load("../model/siamese_model_weights.pt", map_location=device))
net.eval()

BATCH_SIZE = 1
CHANNELS = 1
HEIGHT = 100
WIDTH = 100

dummy_img1 = torch.randn(BATCH_SIZE, CHANNELS, HEIGHT, WIDTH).to(device)
dummy_img2 = torch.randn(BATCH_SIZE, CHANNELS, HEIGHT, WIDTH).to(device)

ONNX_FILE_PATH = "../model/siamese_network.onnx"
torch.onnx.export(
    model=net,
    args=(dummy_img1, dummy_img2),
    f=ONNX_FILE_PATH,
    input_names=["img1", "img2"],
    output_names=["output1", "output2"],
    dynamic_axes={
        "img1": {0: "batch_size"},
        "img2": {0: "batch_size"},
        "output1": {0: "batch_size"},
        "output2": {0: "batch_size"}
    },
    opset_version=13,
    do_constant_folding=False,
    export_params=True
)
logger.info(f"\n ONNX 模型导出成功！路径：{ONNX_FILE_PATH}")