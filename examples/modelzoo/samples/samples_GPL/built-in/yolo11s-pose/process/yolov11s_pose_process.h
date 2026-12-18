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
#include "model.h"
#include "log.h"
#include "utils.h"

namespace Infer {

struct Yolov11sPoseParam {
    int srcImgWidth = 0;
    int srcImgHeight = 0;
    int targetWidth = 640;
    int targetHeight = 640;
    float confThres = 0.001f;
    float nmsThres = 0.7f;
    std::string saveBin;
    std::string saveTxt;
    PlatformType platformType = SVP_NNN;
    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("conf_threshold") == cfg.end()) {
                throw std::runtime_error("conf_threshold not found");
            }
            confThres = std::stof(cfg["conf_threshold"]);

            if (cfg.find("nms_threshold") == cfg.end()) {
                throw std::runtime_error("nms_threshold not found");
            }
            nmsThres = std::stof(cfg["nms_threshold"]);

            auto binIt = cfg.find("save_result_bin");
            if (binIt != cfg.end()) {
                saveBin = binIt->second;
            } else {
                saveBin = "";
            }

            if (cfg.find("save_result_txt") == cfg.end()) {
                throw std::runtime_error("save_result_txt not found");
            }
            saveTxt = cfg["save_result_txt"];

            if (cfg.find("img_width") == cfg.end()) {
                throw std::runtime_error("img_width not found");
            }
            targetWidth = std::stoi(cfg["img_width"]);

            if (cfg.find("img_height") == cfg.end()) {
                throw std::runtime_error("img_height not found");
            }
            targetHeight = std::stoi(cfg["img_height"]);
        } catch (const std::exception& e) {
            LOG(ERROR) << "parse cfg param error: " << e.what();
            return -1;
        }
        return 0;
    }
};

class Yolov11sPoseProcess : public BaseProcess {
public:
    int32_t PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PreProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& outBufs,
        std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param) override;
};
}
