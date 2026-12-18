# Copyright (c) ModelZoo. 2026-2026. All rights reserved.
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
"""Split two Swin attention transposes into equivalent four-dimensional operations."""

import argparse
import logging
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

SOURCE_PERMUTATION = [2, 0, 3, 1, 4]
TARGET_INPUT_SHAPE = [64, 49, 3, 3, 32]
FOUR_DIMENSIONAL_PERMUTATION = [0, 2, 1, 3]
LOGGER = logging.getLogger(__name__)


def rename_input(model, input_name):
    """Rename the single model input without changing its values or layout."""
    if len(model.graph.input) != 1:
        raise ValueError("Expected a single model input")
    original_name = model.graph.input[0].name
    if original_name == input_name:
        return
    values = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    names = {value.name for value in values}
    names.update(value.name for value in model.graph.initializer)
    names.update(name for node in model.graph.node for name in node.output)
    if input_name in names:
        raise ValueError(f"Input name already exists in the graph: {input_name}")
    for value in values:
        if value.name == original_name:
            value.name = input_name
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name == original_name:
                node.input[index] = input_name
    LOGGER.info("Renamed input %s to %s", original_name, input_name)


def is_target_transpose(node, shapes):
    """Return whether a node is one of the two stage-0 attention transposes."""
    if not node.input:
        return False
    if node.op_type != "Transpose":
        return False
    permutation = next((list(attr.ints) for attr in node.attribute if attr.name == "perm"), [])
    if permutation != SOURCE_PERMUTATION:
        return False
    return shapes.get(node.input[0], []) == TARGET_INPUT_SHAPE


def rewrite_transposes(model):
    """Preserve tensor values, names and weights while replacing the selected nodes."""
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in list(inferred.graph.input) + list(inferred.graph.value_info)
    }
    names = {value.name for value in model.graph.initializer}
    names.update(name for node in model.graph.node for name in node.input)
    names.update(name for node in model.graph.node for name in node.output)
    names.update(node.name for node in model.graph.node)
    target_indices = []
    for index, node in enumerate(model.graph.node):
        if is_target_transpose(node, shapes):
            target_indices.append(index)
    if len(target_indices) != 2:
        raise ValueError(
            "Expected two stage-0 attention transposes with permutation "
            f"{SOURCE_PERMUTATION} and input shape {TARGET_INPUT_SHAPE}, found indices: {target_indices}"
        )
    target_indices = set(target_indices)
    nodes = []
    rewritten = []
    initializers = []
    for node_index, node in enumerate(model.graph.node):
        if node_index not in target_indices:
            nodes.append(node)
            continue
        permutation = next((list(attr.ints) for attr in node.attribute if attr.name == "perm"), [])
        shape = shapes.get(node.input[0], [])
        if node.op_type != "Transpose" or permutation != SOURCE_PERMUTATION:
            raise ValueError(f"Unexpected operation or permutation: {node.name}")
        if len(shape) != len(SOURCE_PERMUTATION) or any(dim <= 0 for dim in shape):
            raise ValueError(f"Expected a static five-dimensional input: {node.name}, {shape}")
        node_label = node.name or f"Transpose_{node_index}"
        dim_a, dim_b, dim_c, dim_d, dim_e = shape
        reshape_shapes = (
            [1, dim_a * dim_b, dim_c, dim_d * dim_e],
            [dim_c * dim_a, dim_b, dim_d, dim_e],
            [dim_c, dim_a, dim_d, dim_b, dim_e],
        )
        previous = node.input[0]
        for stage, target_shape in enumerate(reshape_shapes):
            prefix = f"{node_label}_svp_reshape_{stage}"
            shape_name = prefix + "_shape"
            output = node.output[0] if stage == len(reshape_shapes) - 1 else prefix + "_out"
            generated = {prefix, shape_name}
            if output != node.output[0]:
                generated.add(output)
            if generated.intersection(names):
                raise ValueError(f"Generated name already exists: {prefix}")
            names.update(generated)
            initializers.append(numpy_helper.from_array(np.asarray(target_shape, dtype=np.int64), shape_name))
            nodes.append(helper.make_node("Reshape", [previous, shape_name], [output], name=prefix))
            previous = output
            if stage < len(reshape_shapes) - 1:
                transpose_name = f"{node_label}_svp_transpose_{stage}"
                transpose_output = transpose_name + "_out"
                if {transpose_name, transpose_output}.intersection(names):
                    raise ValueError(f"Generated name already exists: {transpose_name}")
                names.update((transpose_name, transpose_output))
                nodes.append(helper.make_node("Transpose", [previous], [transpose_output],
                                              name=transpose_name, perm=FOUR_DIMENSIONAL_PERMUTATION))
                previous = transpose_output
        rewritten.append(node_label)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(initializers)
    onnx.checker.check_model(model)
    return onnx.shape_inference.infer_shapes(model), rewritten


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--input-name", help="Rename the model input before rewriting")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    model = onnx.load(args.input)
    if args.input_name:
        rename_input(model, args.input_name)
    model, rewritten = rewrite_transposes(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    for name in rewritten:
        LOGGER.info("Rewrote %s", name)
    LOGGER.info("Saved %s", args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
