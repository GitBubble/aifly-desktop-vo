#!/usr/bin/env python3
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

"""Remove redundant SE Expand nodes while preserving ONNX Mul broadcasting."""

import argparse
from collections import Counter

import onnx
from onnx import shape_inference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="original SEResNet50 ONNX path")
    parser.add_argument("destination", help="optimized ONNX output path")
    args = parser.parse_args()

    model = onnx.load(args.source)
    nodes = list(model.graph.node)
    consumers = Counter(value for node in nodes for value in node.input)
    remove_ids = set()
    rewrites = 0

    for expand in nodes:
        if expand.op_type != "Expand" or len(expand.input) != 2 or len(expand.output) != 1:
            continue
        expanded = expand.output[0]
        users = [node for node in nodes if expanded in node.input]
        if len(users) != 1 or users[0].op_type != "Mul":
            continue

        mul = users[0]
        for index, value in enumerate(mul.input):
            if value == expanded:
                mul.input[index] = expand.input[0]
                rewrites += 1
        remove_ids.add(id(expand))

        shape_value = expand.input[1]
        if consumers[shape_value] == 1:
            producers = [node for node in nodes if shape_value in node.output]
            if len(producers) == 1 and producers[0].op_type == "Shape":
                remove_ids.add(id(producers[0]))

    if rewrites != 16:
        raise RuntimeError(f"expected 16 safe Expand rewrites, got {rewrites}")

    kept = [node for node in nodes if id(node) not in remove_ids]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, args.destination)


if __name__ == "__main__":
    main()
