/*
 * Copyright (c) ModelZoo. 2025-2026. All rights reserved.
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

#include <memory>
#include "model.h"
#include "log.h"
#include "utils.h"
#include "lrstereo_process.h"

using namespace Infer;

namespace {

bool g_runInference(Model *modelStereo, Model *modelDis, InferParam &inferParam,
    LRStereoParam &cfgParam, std::any &param,
    std::vector<std::vector<Tensor>> &ret, std::vector<Tensor> &result)
{
    if (cfgParam.type) {
        std::vector<std::vector<std::string>> fileLists = ParseFileList(inferParam.imglistPath);
        for (size_t i = 0; i < fileLists.size(); ++i) {
            std::string inputString = BuildInputString(fileLists[i]);
            ret = modelStereo->Infer(inputString, FileType::SingelImageFile, std::ref(param));
            if (ret.size() == 0) {
                LOG(ERROR) << "fail to infer model";
                return false;
            }
            result = modelDis->Infer(ret[0], inputString, std::ref(param));
        }
    } else {
        ret = modelStereo->Infer(inferParam.imglistPath, FileType::JsonFile, std::ref(param));
    }
    return true;
}

void cleanupModels(Model *modelStereo, Model *modelDis, LRStereoParam &cfgParam,
    std::vector<std::vector<Tensor>> &ret, std::vector<Tensor> &result)
{
    ret.clear();
    ret.shrink_to_fit();
    if (modelStereo->Unload() != 0) {
        LOG(ERROR) << "fail to unload model";
        EnvDeinit();
        return;
    }
    if (cfgParam.type) {
        result.clear();
        result.shrink_to_fit();
        if (modelDis->Unload() != 0) {
            LOG(ERROR) << "fail to unload model";
            EnvDeinit();
            return;
        }
    }
    EnvDeinit();
}

} // namespace

int main(int argc, char *argv[])
{
    InferParam inferParam;
    if (!ParseParamFromCmd(argc, argv, inferParam)) {
        LOG(ERROR) << "fail to parse cmd";
        return -1;
    }
    LRStereoParam cfgParam;
    if (cfgParam.InitParam("../data/cfg.txt") != 0) {
        LOG(ERROR) << "fail to parse cfg param";
        return -1;
    }
    EnvInit(inferParam.aclConfigPath);
    std::unique_ptr<Model> modelStereo = std::make_unique<Model>();
    if (modelStereo->Load(inferParam.omModelPath) != 0) {
        LOG(ERROR) << "fail to load model";
        return -1;
    }
    cfgParam.platformType = modelStereo->GetPlatformType();
    std::unique_ptr<Model> modelDis = std::make_unique<Model>();
    if (cfgParam.type && modelDis->Load(cfgParam.disPath) != 0) {
        LOG(ERROR) << "fail to load Dis model";
        modelStereo->Unload();
        return -1;
    }
    std::any param = cfgParam;
    LRStereoProcess stereoProcess;
    LRStereoDisProcess disProcess;
    modelStereo->SetProcessFunc(stereoProcess);
    if (cfgParam.type) {
        modelDis->SetProcessFunc(disProcess);
    }

    std::vector<std::vector<Tensor>> ret;
    std::vector<Tensor> result;
    if (!g_runInference(modelStereo.get(), modelDis.get(), inferParam, cfgParam, param, ret, result)) {
        modelStereo->Unload();
        if (cfgParam.type) {
            modelDis->Unload();
        }
        EnvDeinit();
        return -1;
    }
    cleanupModels(modelStereo.get(), modelDis.get(), cfgParam, ret, result);
    return 0;
}