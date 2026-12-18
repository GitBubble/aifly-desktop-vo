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

#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "model.h"
#include "utils.h"

namespace Infer {

struct Yolov8lParam {
    std::string saveBin;
    std::string saveTxt;
    int srcImgWidth = 0;
    int srcImgHeight = 0;
    PlatformType platformType = NNN;

    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("save_result_bin") == cfg.end()) {
                throw std::runtime_error("未找到save_result_bin配置");
            }
            saveBin = cfg["save_result_bin"];

            if (cfg.find("save_result_txt") == cfg.end()) {
                throw std::runtime_error("未找到save_result_txt配置");
            }
            saveTxt = cfg["save_result_txt"];
        } catch (const std::exception& e) {
            LOG(ERROR) << "解析配置参数时出错: " << e.what();
            return -1;
        }
        return 0;
    }
};

class Yolov8lProcess : public BaseProcess {
public:
    int32_t PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
};

}  // namespace Infer