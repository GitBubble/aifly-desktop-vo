#!/usr/bin/env bash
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

set -euo pipefail
# 参考实现：官方 CRNN 的 PyTorch 移植版（模型定义与预训练权重来源）
# 官方原始实现（Lua Torch）见 https://github.com/bgshih/crnn ，本样例不直接使用其代码
repo_pytorch="crnn.pytorch"
commit_pytorch="3cc7904c5ba20b18fcdc2d02ac2b24a9be9eafaf"

if [ ! -d "${repo_pytorch}/.git" ]; then
    git clone https://github.com/meijieru/crnn.pytorch "${repo_pytorch}"
fi
git -C "${repo_pytorch}" checkout "${commit_pytorch}"

# 预训练权重 crnn.pth 由参考实现作者从官方 Lua 模型转换得到。
# 官方发布地址（Dropbox，若无法访问可使用下方镜像）：
#   https://www.dropbox.com/s/dboqjk20qjkpta3/crnn.pth?dl=1
mkdir -p model
if [ ! -f "model/crnn.pth" ]; then
    curl -sL --connect-timeout 20 -o model/crnn.pth \
        "https://raw.githubusercontent.com/mingfeima/crnn.pytorch/master/data/crnn.pth" || \
    curl -sL --connect-timeout 20 -o model/crnn.pth \
        "https://www.dropbox.com/s/dboqjk20qjkpta3/crnn.pth?dl=1"
fi

# 官方演示图（量化校准与单图测试用），源自官方仓 bgshih/crnn
mkdir -p data
for img in demo.png demo2.jpg; do
    if [ ! -f "data/${img}" ]; then
        curl -sL --connect-timeout 20 -o "data/${img}" \
            "https://raw.githubusercontent.com/bgshih/crnn/master/data/${img}" || \
        curl -sL --connect-timeout 20 -o "data/${img}" \
            "https://ghfast.top/https://raw.githubusercontent.com/bgshih/crnn/master/data/${img}"
    fi
done
