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

import logging
import sys
import onnx
import numpy as np
from onnx import numpy_helper, helper


def find_attn_layers(model):
    layers = set()
    for n in model.graph.node:
        if '/attn/' in n.name:
            layers.add(f"{n.name.split('/attn/')[0]}/attn")
    return sorted(layers)


def _get_node_by_name(model, name):
    return next((n for n in model.graph.node if n.name == name), None)


def _get_transpose_perm(node):
    attr = next((a for a in node.attribute if a.name == "perm"), None)
    return list(attr.ints) if attr else None


def _set_transpose_perm(node, perm):
    for attr in node.attribute:
        if attr.name == 'perm':
            attr.ints[:] = perm
            return
    node.attribute.append(helper.make_attribute('perm', perm))


def optimize_qkv_paths(model):
    init_map = {init.name: init for init in model.graph.initializer}
    nodes_to_remove = []
    for layer in find_attn_layers(model):
        for reshape_a_name, transpose_name, reshape_b_name, target_perm in [
            ('Reshape_3', 'Transpose_2', 'Reshape_6', [0, 2, 1, 3]),
            ('Reshape_5', 'Transpose_4', 'Reshape_8', [0, 2, 1, 3]),
            ('Reshape_4', 'Transpose_3', 'Reshape_7', [0, 2, 3, 1]),
        ]:
            reshape_a = _get_node_by_name(model, f"{layer}/{reshape_a_name}")
            transpose = _get_node_by_name(model, f"{layer}/{transpose_name}")
            reshape_b = _get_node_by_name(model, f"{layer}/{reshape_b_name}")
            if not (reshape_a and transpose and reshape_b):
                continue
            
            if len(reshape_a.input) < 2 or len(reshape_b.input) < 2:
                continue
            
            shape_a_init = init_map.get(reshape_a.input[1])
            shape_b_init = init_map.get(reshape_b.input[1])
            if not (shape_a_init and shape_b_init):
                continue
            shape_a = numpy_helper.to_array(shape_a_init)
            shape_b = numpy_helper.to_array(shape_b_init)
            
            if len(shape_a) != 3 or len(shape_b) != 4:
                continue
            perm_a = _get_transpose_perm(transpose)
            if perm_a is None:
                continue
            new_4d_shape = [1, int(shape_a[0]), int(shape_a[1]), int(shape_a[2])]
            is_k_path = (reshape_a_name == "Reshape_4")
            if is_k_path:
                transpose_b = _get_node_by_name(model, f"{layer}/Transpose_5")
                if transpose_b is None:
                    continue
                perm_b = _get_transpose_perm(transpose_b)
                if perm_b is None:
                    continue
                
                rng = np.random.RandomState(0)
                probe = rng.rand(*[int(s) for s in shape_a]).astype(np.float32)
                t1 = np.transpose(probe, perm_a)
                orig_out = np.transpose(t1.reshape([1] + list(t1.shape)), perm_b)
                new_out = np.transpose(probe.reshape(new_4d_shape), target_perm)

                if not np.array_equal(orig_out, new_out):
                    continue
            else:
                expected_b = [new_4d_shape[target_perm[i]] for i in range(4)]
                if list(shape_b) != expected_b:
                    continue
            
            new_shape_init = numpy_helper.from_array(
                np.array(new_4d_shape, dtype=np.int64), name=f"{reshape_a.name}_new_shape_v4"
            )
            model.graph.initializer.append(new_shape_init)
            reshape_a.input[1] = new_shape_init.name
            _set_transpose_perm(transpose, target_perm)

            if is_k_path:
                transpose.output[0] = transpose_b.output[0]
                nodes_to_remove.extend([reshape_b, transpose_b])
            else:
                transpose.output[0] = reshape_b.output[0]
                nodes_to_remove.append(reshape_b)
    new_nodes = [n for n in model.graph.node if n not in nodes_to_remove]
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)


def optimize_out_transpose(model):
    for layer in find_attn_layers(model):
        transpose_6 = _get_node_by_name(model, f"{layer}/Transpose_6")
        reshape_9 = _get_node_by_name(model, f"{layer}/Reshape_9")
        if not (transpose_6 and reshape_9):
            continue
        if reshape_9.input[0] != transpose_6.output[0]:
            continue
        if _get_transpose_perm(transpose_6) != [2, 0, 1, 3]:
            continue
        _set_transpose_perm(transpose_6, [0, 2, 1, 3])


def optimize_two_mul_before_matmul(model):
    init_map = {init.name: init for init in model.graph.initializer}
    node_by_output = {out: n for n in model.graph.node for out in n.output}

    def split_scale_input(mul):
        scale, real = None, None
        for inp in mul.input:
            if inp in init_map:
                arr = numpy_helper.to_array(init_map[inp])
                if arr.size == 1:
                    scale = float(arr)
                else:
                    real = inp
                
            else:
                real = inp
        return scale, real

    nodes_to_remove = []
    new_nodes_to_add = []
    for layer in find_attn_layers(model):
        matmul_1 = _get_node_by_name(model, f"{layer}/MatMul_1")
        if not matmul_1 or len(matmul_1.input) != 2:
            continue
        mul_a = node_by_output.get(matmul_1.input[0])
        mul_b = node_by_output.get(matmul_1.input[1])

        if not (mul_a and mul_b and mul_a.op_type == 'Mul' and mul_b.op_type == 'Mul'):
            continue
        scale_a, input_a = split_scale_input(mul_a)
        scale_b, input_b = split_scale_input(mul_b)
        if not (scale_a and scale_b and input_a and input_b):
            continue
        if abs(scale_a - scale_b) > 1e-6:
            continue
        scale_sq = scale_a * scale_b
        matmul_1.input[0] = input_a
        matmul_1.input[1] = input_b
        matmul_orig_out = matmul_1.output[0]
        new_matmul_out = f"{matmul_1.name}_output_v4"
        matmul_1.output[0] = new_matmul_out
        scale_sq_init = numpy_helper.from_array(
            np.array([scale_sq], dtype=np.float32), name=f"{layer}/scale_sq_v4"
        )

        model.graph.initializer.append(scale_sq_init)
        mul_node = helper.make_node(
            'Mul',
            inputs=[new_matmul_out, scale_sq_init.name],
            outputs=[matmul_orig_out],
            name=f"{layer}/Mul_scale_v4"
        )
        new_nodes_to_add.append((matmul_1.name, mul_node))
        nodes_to_remove.extend([mul_a, mul_b])
    new_nodes = []
    for n in model.graph.node:
        new_nodes.append(n)
        for anchor_name, add_node in new_nodes_to_add:
            if n.name == anchor_name:
                new_nodes.append(add_node)
    new_nodes = [n for n in new_nodes if n not in nodes_to_remove]
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)


def optimize_layout(model):
    graph = model.graph
    for i, init in enumerate(list(graph.initializer)):
        if init.name == '1116':
            new_init = numpy_helper.from_array(
                np.array([1, 197, 3, 768], dtype=np.int64), name='1116'
            )
            graph.initializer.remove(init)
            graph.initializer.insert(i, new_init)
            break
    target_init_name = '/visual/transformer/resblocks/resblocks.0/attn/Concat_9_output_0'
    for i, init in enumerate(list(graph.initializer)):
        if init.name == target_init_name:
            new_init = numpy_helper.from_array(
                np.array([1, 197, 768], dtype=np.int64), name=init.name
            )
            graph.initializer.remove(init)
            graph.initializer.insert(i, new_init)
            break
    t1_output, t1_input = '/visual/Transpose_1_output_0', '/visual/ln_pre/Add_1_output_0'
    t2_output, t2_input = '/visual/Transpose_2_output_0', '/visual/transformer/resblocks/resblocks.11/Add_1_output_0'
    nodes_to_keep = []
    for node in graph.node:
        if node.name in ('/visual/Transpose_1', '/visual/Transpose_2'):
            continue
        node.input[:] = [
            t1_input if inp == t1_output else (t2_input if inp == t2_output else inp) for inp in node.input
        ]
        nodes_to_keep.append(node)
    del graph.node[:]
    graph.node.extend(nodes_to_keep)


def optimize(input_path, output_path):
    model = onnx.load(input_path)
    optimize_qkv_paths(model)
    optimize_out_transpose(model)
    optimize_two_mul_before_matmul(model)
    optimize_layout(model)
    try:
        import onnx.shape_inference as _si
        model = _si.infer_shapes(model)
    except Exception as exc:
        logging.warning("shape inference failed, save model without it: %s", exc)
    onnx.save(model, output_path)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(1)
    optimize(sys.argv[1], sys.argv[2])
