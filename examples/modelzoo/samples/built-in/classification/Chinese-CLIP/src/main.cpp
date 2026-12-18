/*
 * Copyright (c) ModelZoo. 2026-2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "log.h"
#include "chinese_clip_infer.h"

using namespace Infer;

int main(int argc, char* argv[])
{
    std::vector<std::string> args(argv, argv + argc);
    ClipInfer model;
    ChineseClipParam cfgParam;
    if (cfgParam.InitParam("../data/cfg.txt") != 0) {
        LOG(ERROR) << "fail to parse cfg param";
        return -1;
    }
    if (!model.ExecuteParams(args, cfgParam)) {
        LOG(ERROR) << "Fail to parse cmd!";
        return -1;
    }
    EnvInit(model.aclPath_);
    ClipImgProcess imgProcess;
    ClipTxtProcess txtProcess;

    std::any param;

    model.LoadModel(cfgParam, imgProcess, txtProcess);
    param = cfgParam;
    std::vector<std::vector<float>> zeroshotWeights = model.InferTxt(param);
    model.UnLoadTxtModel();
    for (size_t i = 0; i < model.imgFileList_.size(); ++i) {
        std::vector<float> imgResult = model.InferImageSingle(model.imgFileList_[i][0], param);
        if (cfgParam.performance) {
            continue;
        }
        ClipInfer::LogitsParam logitsParam{imgResult, zeroshotWeights, 512,
            static_cast<int>(model.txtFileList_.size()), model.imgFileList_[i][0], cfgParam};
        std::vector<float> tmp = model.ComputeModelLogits(logitsParam);
    }
    model.UnLoadImgModel();
    zeroshotWeights.clear();
    zeroshotWeights.shrink_to_fit();

    EnvDeinit();
    return 0;
}
