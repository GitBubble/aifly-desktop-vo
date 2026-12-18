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
import os

import numpy as np
import onnx
from onnx import helper, numpy_helper

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False


def correlation(a, b):
    a_flat = a.flatten()
    b_flat = b.flatten()
    a_centered = a_flat - np.mean(a_flat)
    b_centered = b_flat - np.mean(b_flat)
    return np.sum(a_centered * b_centered) / (np.sqrt(np.sum(a_centered ** 2) * np.sum(b_centered ** 2)) + 1e-8)


def convert_conv_to_matmul(model):
    init_map = {init.name: init for init in model.graph.initializer}
    node_by_output = {}
    for n in model.graph.node:
        for out in n.output:
            node_by_output[out] = n

    mlp_convs = [n for n in model.graph.node if n.op_type == 'Conv' and '/mlp/fc' in n.name]
    conversions = []

    for conv in mlp_convs:
        weight_name = conv.input[1]
        bias_name = conv.input[2] if len(conv.input) > 2 else None

        if weight_name not in init_map:
            continue

        weight = numpy_helper.to_array(init_map[weight_name])
        if len(weight.shape) != 4 or weight.shape[2:] != (1, 1):
            continue

        if 'fc1' in conv.name:
            unsqueeze = node_by_output.get(conv.input[0])
            if not unsqueeze or unsqueeze.op_type != 'Unsqueeze':
                continue

            transpose = node_by_output.get(unsqueeze.input[0])

            if not transpose or transpose.op_type != 'Transpose':
                continue

            actual_input = transpose.input[0]
            actual_output = conv.output[0]
            out_ch, in_ch = weight.shape[0], weight.shape[1]
            weight_matmul = weight.reshape(out_ch, in_ch).T

            conversions.append({
                'conv': conv,
                'actual_input': actual_input,
                'actual_output': actual_output,
                'weight_matmul': weight_matmul,
                'bias_name': bias_name,
                'remove_nodes': [transpose, unsqueeze, conv],
            })

        elif 'fc2' in conv.name:
            squeeze_nodes = [n for n in model.graph.node if conv.output[0] in n.input and n.op_type == 'Squeeze']

            if not squeeze_nodes:
                continue

            squeeze = squeeze_nodes[0]
            transpose_nodes = [n for n in model.graph.node if squeeze.output[0] in n.input and n.op_type == 'Transpose']

            actual_input = conv.input[0]
            if transpose_nodes:
                transpose = transpose_nodes[0]
                actual_output = transpose.output[0]
                remove_nodes = [conv, squeeze, transpose]
            else:
                actual_output = squeeze.output[0]
                remove_nodes = [conv, squeeze]

            out_ch, in_ch = weight.shape[0], weight.shape[1]
            weight_matmul = weight.reshape(out_ch, in_ch).T

            conversions.append({
                'conv': conv,
                'actual_input': actual_input,
                'actual_output': actual_output,
                'weight_matmul': weight_matmul,
                'bias_name': bias_name,
                'remove_nodes': remove_nodes,
            })

    new_initializers = []
    remove_by_id = set(id(n) for c in conversions for n in c['remove_nodes'])
    conv_to_replacement = {}

    for conv_info in conversions:
        conv = conv_info['conv']
        matmul_name = conv.name.replace('/Conv', '/MatMul')
        matmul_w_name = f"{matmul_name}_weight"

        matmul_w_init = numpy_helper.from_array(
            conv_info['weight_matmul'].astype(np.float32),
            name=matmul_w_name
        )

        new_initializers.append(matmul_w_init)
        matmul_out = f"{matmul_name}_output"

        matmul_node = helper.make_node(
            'MatMul',
            inputs=[conv_info['actual_input'], matmul_w_name],
            outputs=[matmul_out],
            name=matmul_name
        )

        if conv_info['bias_name'] and conv_info['bias_name'] in init_map:
            add_name = conv.name.replace('/Conv', '/Add')
            add_node = helper.make_node(
                'Add',
                inputs=[matmul_out, conv_info['bias_name']],
                outputs=[conv_info['actual_output']],
                name=add_name
            )
            conv_to_replacement[id(conv)] = [matmul_node, add_node]
        else:
            matmul_node.output[0] = conv_info['actual_output']
            conv_to_replacement[id(conv)] = [matmul_node]

    for init in new_initializers:
        model.graph.initializer.append(init)

    new_nodes = []

    for node in model.graph.node:
        if id(node) in remove_by_id:
            if id(node) in conv_to_replacement:
                new_nodes.extend(conv_to_replacement[id(node)])
        else:
            new_nodes.append(node)

    del model.graph.node[:]
    for node in new_nodes:
        model.graph.node.append(node)

    return len(conv_to_replacement)


def modify_resize_nodes(model, target_nodes=None):
    if target_nodes is None:
        target_nodes = {
            "/depth_head/refinenet4/Resize",
            "/depth_head/refinenet3/Resize",
            "/depth_head/refinenet2/Resize",
            "/depth_head/refinenet1/Resize",
            "/depth_head/Resize"
        }

    count = 0
    modified = []
    for node in model.graph.node:
        if node.op_type == 'Resize' and node.name in target_nodes:
            for attr in node.attribute:
                if attr.name == 'mode':
                    old_mode = attr.s.decode() if isinstance(attr.s, bytes) else attr.s
                    attr.s = b'nearest'
                    count += 1
                    modified.append(f"{node.name}: {old_mode} -> nearest")

    if modified:
        logger.info("  " + "\n ".join(modified))

    return count


def list_resize_nodes(model):
    resize_info = []
    for node in model.graph.node:
        if node.op_type == 'Resize':
            mode = 'unknown'
            for attr in node.attribute:
                if attr.name == 'mode':
                    mode = attr.s.decode() if isinstance(attr.s, bytes) else attr.s
            resize_info.append((node.name, mode))

    return resize_info


def validate_models(original_path, modified_path, test_input=None):
    if not HAS_ORT:
        logger.error("error onnxruntime not install")
        return None

    if test_input is None:
        logger.info("generate random normalized")
        test_input = np.random.randn(1, 3, 518, 518).astype(np.float32)

    logger.info("loading")

    sess_orig = ort.InferenceSession(original_path)
    sess_mod = ort.InferenceSession(modified_path)

    input_name = sess_orig.get_inputs()[0].name

    out_orig = sess_orig.run(None, {input_name: test_input})[0]
    out_mod = sess_mod.run(None, {input_name: test_input})[0]

    corr = correlation(out_orig, out_mod)

    return {
        'correlation': corr,
        'max_diff': np.max(np.abs(out_orig - out_mod)),
        'mean_diff': np.mean(np.abs(out_orig - out_mod)),
    }


def main():
    parser = argparse.ArgumentParser(description='model inference.')
    parser.add_argument('--input', default='./model/depth_anything_v2_vits_nnn.onnx', type=str)
    parser.add_argument('--output', default='./model/depth_anything_v2_nnn_fixed.onnx', type=str)
    parser.add_argument('--validate', action='store_true', default=False)
    parser.add_argument('--test-input', default=None, type=str)
    opt = parser.parse_args()

    input_path = opt.input
    output_path = opt.output
    validate = opt.validate
    test_input_path = opt.test_input

    model = onnx.load(input_path)
    original_nodes = len(model.graph.node)

    conv_count = convert_conv_to_matmul(model)

    resize_count = modify_resize_nodes(model)

    onnx.save(model, output_path)


if __name__ == "__main__":
    main()
