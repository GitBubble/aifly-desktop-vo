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
from collections import OrderedDict
import logging
import shutil
from pathlib import Path
import sys


def proc_node_module(checkpoint, attr_name):
    new_state_dict = OrderedDict()
    for k, v in checkpoint[attr_name].items():
        if (k[0:7] == "module."):
            name = k[7:]
        else:
            name = k[0:]
        new_state_dict[name] = v
    return new_state_dict


def pth2onnx(args):
    import torch

    sys.path.append(str(Path(__file__).resolve().parents[1] / 'pytorch-superpoint'))
    from models.SuperPointNet_gauss2 import SuperPointNet_gauss2

    checkpoint = torch.load(args.model_path, map_location='cpu')
    checkpoint['model_state_dict'] = proc_node_module(checkpoint, 'model_state_dict')
    # 调整模型为eval mode
    model = SuperPointNet_gauss2()
    model.load_state_dict((checkpoint['model_state_dict']), False)
    model.eval()
    # 输入节点名
    input_names = ["image"]
    # 输出节点名
    output_names = ["class"]
    dynamic_axes = None
    dummy_input = torch.randn(args.batch_size, 1, 240, 320)
    filename = Path(f"model/superpoint_bs{args.batch_size}.onnx")
    filename.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, dummy_input, str(filename), input_names=input_names,
                      dynamic_axes=dynamic_axes, output_names=output_names,
                      opset_version=11, verbose=True)

    return filename


def simplify_onnx(source, raw_output, output):
    import onnx
    from onnxsim import simplify

    source = source.resolve()
    raw_output = raw_output.resolve()
    output = output.resolve()
    if len({source, raw_output, output}) != 3:
        raise ValueError("source, raw-output and output must be different files")
    if not source.is_file():
        raise FileNotFoundError(source)
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, raw_output)
    model = onnx.load(str(raw_output))
    simplified, ok = simplify(model, check_n=1)
    if not ok:
        raise RuntimeError("onnxsim consistency check failed")
    onnx.checker.check_model(simplified)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(simplified, str(output))
    logging.info(
        "Saved %s (nodes: %d -> %d)",
        output,
        len(model.graph.node),
        len(simplified.graph.node)
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Export or simplify SuperPoint ONNX for Hi3516CV610"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--model_path", help="PyTorch checkpoint path")
    inputs.add_argument("--source", type=Path, help="Existing ONNX to simplify")
    parser.add_argument("--raw-output", type=Path, help="Untouched source ONNX copy")
    parser.add_argument("--batch_size", default=1, type=int, help="Export batch size")
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Simplify after exporting the checkpoint"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Simplified ONNX path (defaults to <input>_sim.onnx)"
    )
    args = parser.parse_args()

    if args.output is not None and not (args.source or args.simplify):
        parser.error("--output requires --source or --simplify")
    source = args.source if args.source else pth2onnx(args)
    if args.source or args.simplify:
        output = args.output or source.with_name(f"{source.stem}_sim.onnx")
        raw_output = args.raw_output or source.with_name(f"{source.stem}_raw.onnx")
        simplify_onnx(source, raw_output, output)


if __name__ == "__main__":
    main()