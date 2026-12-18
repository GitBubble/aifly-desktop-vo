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


def _expected_output_shape(image_size):
    if image_size % 32 != 0:
        raise ValueError("image size must be divisible by 32")
    positions = sum((image_size // stride) ** 2 for stride in (8, 16, 32))
    return [1, positions, 84]


def _collect_value_shapes(model):
    values = list(model.value_info)
    values.extend(model.input)
    values.extend(model.output)
    return {value.name: _dims_from_value_info(value) for value in values}


def _get_transpose_nodes(graph, value_shapes):
    transpose_nodes = []
    for index, node in enumerate(graph.node):
        if node.op_type != "Transpose":
            continue
        output_shapes = [value_shapes.get(name) for name in node.output]
        transpose_nodes.append((index, node, output_shapes))
    return transpose_nodes


def _find_transpose_candidates(transpose_nodes, expected_shape, graph):
    consumers = {name for node in graph.node for name in node.input}
    shape_candidates = []
    named_candidates = []
    for index, node, output_shapes in transpose_nodes:
        if len(node.output) != 1:
            continue
        output_name = node.output[0]
        if output_shapes[0] == expected_shape and output_name not in consumers:
            shape_candidates.append((index, node, output_name))
        if node.name == TRANSPOSE_NODE and output_name.endswith("/Transpose_output_0"):
            named_candidates.append((index, node, output_name))
    return shape_candidates or named_candidates


def _add_output_transpose(model, expected_shape):
    graph = model.graph
    if len(graph.output) != 1:
        return False

    output = graph.output[0]
    output_shape = _dims_from_value_info(output)
    source_shape = [expected_shape[0], expected_shape[2], expected_shape[1]]
    if output_shape != source_shape:
        return False

    source_name = output.name
    transposed_name = source_name + "_cv610_transposed"
    node = onnx.helper.make_node(
        "Transpose",
        [source_name],
        [transposed_name],
        name=TRANSPOSE_NODE,
        perm=[0, 2, 1],
    )
    graph.node.append(node)
    del graph.output[:]
    graph.output.extend([
        helper.make_tensor_value_info(
            transposed_name,
            output.type.tensor_type.elem_type,
            expected_shape,
        )
    ])
    return True


def _format_transpose_candidates(transpose_nodes):
    return "; ".join(
        f"{node.name or '<unnamed>'}: {shapes}"
        for _, node, shapes in transpose_nodes
    )


def _cut_after_transpose(onnx_path, image_size):
    m = onnx.load(onnx_path)
    g = m.graph
    try:
        inferred = onnx.shape_inference.infer_shapes(m)
    except Exception as exc:
        raise RuntimeError(f"failed to infer ONNX tensor shapes: {exc}") from exc

    expected_shape = _expected_output_shape(image_size)
    value_shapes = _collect_value_shapes(inferred.graph)
    transpose_nodes = _get_transpose_nodes(g, value_shapes)
    candidates = _find_transpose_candidates(transpose_nodes, expected_shape, g)

    if not candidates and _add_output_transpose(m, expected_shape):
        output = g.output[0]
        candidates = [(len(g.node) - 1, g.node[-1], [expected_shape])]

    if len(candidates) != 1:
        details = _format_transpose_candidates(transpose_nodes)
        raise RuntimeError(
            "expected exactly one terminal Transpose with output shape "
            f"{expected_shape}, found {len(candidates)}. "
            f"Legacy expected node name: {TRANSPOSE_NODE}. "
            f"Transpose candidates: {details}"
        )

    transpose_index, transpose_node, transpose_output = candidates[0]

    del g.node[transpose_index + 1:]
    if isinstance(transpose_output, str):
        output_info = _make_output_value_info(inferred, transpose_output)
    else:
        output_info = g.output[0]
    inferred_shape = _dims_from_value_info(output_info)
    if inferred_shape != expected_shape:
        output_info = helper.make_tensor_value_info(
            transpose_output,
            output_info.type.tensor_type.elem_type,
            expected_shape,
        )
    del g.output[:]
    g.output.extend([output_info])

    onnx.save(m, onnx_path)
    return _dims_from_value_info(output_info)


def _export_raw(pt_path, output_path, image_size, opset):
    exported_path = Path(YOLO(str(pt_path)).export(
        format="onnx",
        dynamic=False,
        simplify=False,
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
    output_shape = _cut_after_transpose(str(output_path), args.imgsz)
    logger.info("ONNX exported to: %s (layout: %s)", output_path, output_shape)


if __name__ == "__main__":
    main()
