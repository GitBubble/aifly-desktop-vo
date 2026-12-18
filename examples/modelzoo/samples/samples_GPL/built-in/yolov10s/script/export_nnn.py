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
import shutil
from pathlib import Path

import onnx
from onnx import helper
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

TRANSPOSE_NODE = "/model.23/Transpose"
DEFAULT_OPSET = 13
DEFAULT_IMAGE_SIZE = 640


def _dims_from_value_info(value_info):
    dims = []
    for dim in value_info.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.dim_value else dim.dim_param)
    return dims


def _find_value_info(model, tensor_name):
    values = list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)
    for value_info in values:
        if value_info.name == tensor_name:
            return value_info
    return None


def _make_output_value_info(model, tensor_name):
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:
        inferred = model
    value_info = _find_value_info(inferred, tensor_name)
    if value_info is None:
        raise RuntimeError(f"failed to infer output tensor shape: {tensor_name}")
    elem_type = value_info.type.tensor_type.elem_type
    dims = _dims_from_value_info(value_info)
    return helper.make_tensor_value_info(tensor_name, elem_type, dims)


def _cut_after_transpose(onnx_path):
    m = onnx.load(onnx_path)
    g = m.graph

    transpose_index = None
    transpose_output = None
    for index, node in enumerate(g.node):
        if node.name == TRANSPOSE_NODE:
            transpose_index = index
            if len(node.output) != 1:
                raise RuntimeError(f"transpose node must have exactly one output: {TRANSPOSE_NODE}")
            transpose_output = node.output[0]
            break
    if transpose_index is None or transpose_output is None:
        raise RuntimeError(f"transpose node not found: {TRANSPOSE_NODE}")

    del g.node[transpose_index + 1:]
    output_info = _make_output_value_info(m, transpose_output)
    del g.output[:]
    g.output.extend([output_info])

    onnx.save(m, onnx_path)


def _export_raw(pt_path, output_path, image_size, opset):
    exported_path = Path(YOLO(str(pt_path)).export(
        format="onnx",
        dynamic=False,
        imgsz=(image_size, image_size),
        opset=opset,
    ))
    if exported_path.resolve() != output_path.resolve():
        shutil.move(str(exported_path), str(output_path))


def main():
    parser = argparse.ArgumentParser(description="Export yolov10s.pt to ONNX.")
    parser.add_argument("--pt", type=str, default="../model/yolov10s.pt", help="PyTorch weights path")
    parser.add_argument("--output", type=str, default="../model/yolov10s.onnx", help="Output ONNX path")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE, help="Static square export image size")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET, help="ONNX opset version")
    args = parser.parse_args()

    output_path = Path(args.output)
    _export_raw(Path(args.pt), output_path, args.imgsz, args.opset)
    _cut_after_transpose(str(output_path))
    logger.info("ONNX exported to: %s (layout: [1,8400,84])", output_path)


if __name__ == "__main__":
    main()
