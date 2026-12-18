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

import os
import argparse
import logging
import onnx
from onnx import helper, TensorProto

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

BOOL_PRODUCERS = {'Less', 'Greater', 'Equal'}

VAR_ADAPTOR_CASTS = [
    '/fast_speech2/variance_adaptor/Cast',
    '/fast_speech2/variance_adaptor/Cast_1',
]
VAR_ADAPTOR_REDUCESUMS = [
    '/fast_speech2/variance_adaptor/ReduceSum',
    '/fast_speech2/variance_adaptor/ReduceSum_1',
]


def set_value_info_elem_type(graph, tensor_name, elem_type):
    for vi in list(graph.value_info):
        if vi.name == tensor_name:
            vi.type.tensor_type.elem_type = elem_type
            return True
    new_vi = helper.make_value_info(
        tensor_name,
        helper.make_tensor_type_proto(elem_type, None),
    )
    graph.value_info.append(new_vi)
    return False


def rename_value_info(graph, old_name, new_name):
    for vi in graph.value_info:
        if vi.name == old_name:
            vi.name = new_name
            return True
    return False


def fix_bool_producers(graph):
    """Less/Greater/Equal: rename output to _bool, insert Cast(BOOL->INT32)."""
    new_nodes = []
    inserted = 0
    for node in graph.node:
        new_nodes.append(node)
        if node.op_type in BOOL_PRODUCERS:
            if '_bool' in node.output[0]:
                continue
            orig_output = node.output[0]
            bool_output = f"{orig_output}_bool"
            node.output[0] = bool_output
            cast_node = helper.make_node(
                'Cast',
                inputs=[bool_output],
                outputs=[orig_output],
                name=f"{node.name}/cast_to_int32",
                to=TensorProto.INT32,
            )
            new_nodes.append(cast_node)
            rename_value_info(graph, orig_output, bool_output)
            set_value_info_elem_type(graph, bool_output, TensorProto.BOOL)
            set_value_info_elem_type(graph, orig_output, TensorProto.INT32)
            inserted += 1
    del graph.node[:]
    graph.node.extend(new_nodes)
    logger.info(f"[BOOL producers] Inserted {inserted} Cast(BOOL->INT32) nodes")


def replace_not_with_sub(graph):
    """Replace Not(BOOL) with Sub(1, x) using INT32 arithmetic.

    After fix_bool_producers, Not's input is INT32 (0/1) from cast_to_int32.
    Sub(1, x) = NOT(x) for 0/1 values. Output stays INT32.
    """
    new_nodes = []
    replaced = 0
    for node in graph.node:
        if node.op_type == 'Not':
            not_input = node.input[0]
            not_output = node.output[0]
            const_one_name = f"{node.name}/const_one"
            const_node = helper.make_node(
                'Constant',
                inputs=[],
                outputs=[const_one_name],
                name=const_one_name,
                value=helper.make_tensor(const_one_name, TensorProto.INT32, [], [1]),
            )
            sub_node = helper.make_node(
                'Sub',
                inputs=[const_one_name, not_input],
                outputs=[not_output],
                name=f"{node.name}/sub_not",
            )
            new_nodes.append(const_node)
            new_nodes.append(sub_node)
            set_value_info_elem_type(graph, not_output, TensorProto.INT32)
            replaced += 1
            logger.info(f"  [Not] {node.name} -> Sub(1-x)")
        else:
            new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    logger.info(f"[Not] Replaced {replaced} Not nodes with Sub(1-x)")


def insert_cast_to_bool_before_where(graph):
    """Insert Cast(INT32->BOOL) before Where nodes whose condition comes from cast_to_int32."""
    cast_int32_outputs = set()
    for node in graph.node:
        if node.op_type == 'Cast' and 'cast_to_int32' in (node.name or ''):
            cast_int32_outputs.add(node.output[0])

    new_nodes = []
    inserted = 0
    for node in graph.node:
        if node.op_type == 'Where' and node.input[0] in cast_int32_outputs:
            orig_input = node.input[0]
            bool_input = f"{orig_input}_bool_where"
            cast_node = helper.make_node(
                'Cast',
                inputs=[orig_input],
                outputs=[bool_input],
                name=f"{node.name}/cast_to_bool",
                to=TensorProto.BOOL,
            )
            new_nodes.append(cast_node)
            node.input[0] = bool_input
            set_value_info_elem_type(graph, bool_input, TensorProto.BOOL)
            inserted += 1
            new_nodes.append(node)
        else:
            new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    logger.info(f"[Where] Inserted {inserted} Cast(INT32->BOOL) nodes before Where")


def fix_cast_reducesum(graph):
    """Change variance_adaptor Cast INT64->FLOAT, insert post_cast(FLOAT->INT64) after ReduceSum."""
    for name in VAR_ADAPTOR_CASTS:
        for node in graph.node:
            if node.name == name:
                to_attr = next((a for a in node.attribute if a.name == 'to'), None)
                if to_attr and to_attr.i == TensorProto.INT64:
                    to_attr.i = TensorProto.FLOAT
                    for out in node.output:
                        set_value_info_elem_type(graph, out, TensorProto.FLOAT)
                    logger.info(f"  [Cast] {name}: INT64 -> FLOAT")
                break

    new_nodes = []
    for node in graph.node:
        new_nodes.append(node)
        if node.name in VAR_ADAPTOR_REDUCESUMS:
            orig_output = node.output[0]
            if '_precast' in orig_output:
                continue
            precast_output = f"{orig_output}_precast"
            node.output[0] = precast_output
            post_cast = helper.make_node(
                'Cast',
                inputs=[precast_output],
                outputs=[orig_output],
                name=f"{node.name}_post_cast",
                to=TensorProto.INT64,
            )
            new_nodes.append(post_cast)
            rename_value_info(graph, orig_output, precast_output)
            set_value_info_elem_type(graph, precast_output, TensorProto.FLOAT)
            set_value_info_elem_type(graph, orig_output, TensorProto.INT64)
            logger.info(f"  [ReduceSum] {node.name}: output -> {precast_output}(FLOAT),"
                        f" post_cast -> {orig_output}(INT64)")
    del graph.node[:]
    graph.node.extend(new_nodes)


def fix_onnx(input_path, output_path=None):
    if output_path is None:
        output_path = input_path
    logger.info(f"Loading: {input_path}")
    model = onnx.load(input_path)
    graph = model.graph
    logger.info(f"  nodes={len(graph.node)}, initializers={len(graph.initializer)}")

    fix_bool_producers(graph)
    replace_not_with_sub(graph)
    insert_cast_to_bool_before_where(graph)
    fix_cast_reducesum(graph)

    try:
        model = onnx.shape_inference.infer_shapes(model)
        logger.info("[Shape inference] Completed")
    except Exception as e:
        logger.warning(f"[Shape inference] Skipped: {e}")

    onnx.checker.check_model(model)
    onnx.save(model, output_path)
    logger.info(f"Saved: {output_path}")
    logger.info(f"  nodes={len(graph.node)}, initializers={len(graph.initializer)}")


def main():
    parser = argparse.ArgumentParser(
        description='Fix FastSpeech2 ONNX (model1) for ATC compatibility'
    )
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    parser.add_argument(
        '--input',
        default=os.path.join(project_dir, 'model1', 'fastspeech_hifigan_en.onnx'),
        help='Input ONNX path',
    )
    parser.add_argument(
        '--output',
        default=os.path.join(project_dir, 'model1', 'fixed.onnx'),
        help='Output ONNX path',
    )
    args = parser.parse_args()
    fix_onnx(args.input, args.output)


if __name__ == '__main__':
    main()
