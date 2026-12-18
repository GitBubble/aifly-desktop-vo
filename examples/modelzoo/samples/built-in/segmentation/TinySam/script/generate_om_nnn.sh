#!/bin/bash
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

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/model"

SOC_VERSION="${SOC_VERSION:-OPTG}"


ATC_FLAGS="--enable_small_channel=1 --enable_single_stream=true --output_type=FP32"


ERF_PRECISION_CFG=""

mkdir -p "${MODEL_DIR}"

OP_PRECISION_ARG=""
if [ -n "${ERF_PRECISION_CFG}" ] && [ -f "${ERF_PRECISION_CFG}" ]; then
    OP_PRECISION_ARG="--op_precision_mode=${ERF_PRECISION_CFG}"
fi

convert_one () {
    local name="$1"
    local input_shape="$2"
    local onnx_path="${MODEL_DIR}/${name}.onnx"
    local out_path="${MODEL_DIR}/${name}"

    if [ ! -f "${onnx_path}" ]; then
        echo "onnx文件不存在: ${onnx_path}"
        echo "请先运行转onnx脚本： export_onnx_nnn.py"
        exit 1
    fi

    echo "========ATC convert ${name}============="
    echo "onnx path ${onnx_path}"

    atc --framework=5 \
    --model="${onnx_path}" \
    --input_shape="${input_shape}" \
    --output="${out_path}" \
    ${ATC_FLAGS} \
    ${OP_PRECISION_ARG} \
    --soc_version="${SOC_VERSION}"

    echo " convert ${output}.om"
    echo
}

convert_one "image_encoder_deploy_model" "image:1,3,448,448"
convert_one "prompt_encoder_deploy_model" "box_lt:1,2;box_rb:1,2"
convert_one "mask_decoder_deploy_model" "image_embeddings:1,256,28,28;sparse_embedding:1,2,256"

echo "===== OM 模型生成 ========="
