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

struct Yolov9sParam {
    int srcImgWidth = 0;
    int srcImgHeight = 0;
    int targetWidth = 0;
    int targetHeight = 0;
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
                throw std::runtime_error("conf_threshold not found in cfg, cfg path: " + cfgPath);
            }
            confThres = std::stof(cfg["conf_threshold"]);
            if (confThres <= 0.0f || confThres > 1.0f) {
                throw std::runtime_error("invalid conf_threshold value");
            }

            if (cfg.find("nms_threshold") == cfg.end()) {
                throw std::runtime_error("nms_threshold not found in cfg, cfg path: " + cfgPath);
            }
            nmsThres = std::stof(cfg["nms_threshold"]);
            if (nmsThres <= 0.0f || nmsThres > 1.0f) {
                throw std::runtime_error("invalid nms_threshold value");
            }

            if (cfg.find("save_result_bin") == cfg.end()) {
                throw std::runtime_error("save_result_bin not found in cfg, cfg path: " + cfgPath);
            }
            saveBin = cfg["save_result_bin"];

            if (cfg.find("save_result_txt") == cfg.end()) {
                throw std::runtime_error("save_result_txt not found in cfg, cfg path: " + cfgPath);
            }
            saveTxt = cfg["save_result_txt"];

            if (cfg.find("img_width") == cfg.end()) {
                throw std::runtime_error("img_width not found in cfg, cfg path: " + cfgPath);
            }
            targetWidth = std::stoi(cfg["img_width"]);
            if (targetWidth <= 0) {
                throw std::runtime_error("invalid img_width value");
            }

            if (cfg.find("img_height") == cfg.end()) {
                throw std::runtime_error("img_height not found in cfg, cfg path: " + cfgPath);
            }
            targetHeight = std::stoi(cfg["img_height"]);
            if (targetHeight <= 0) {
                throw std::runtime_error("invalid img_height value");
            }
        } catch (const std::exception& e) {
            LOG(ERROR) << "parse cfg param error: " << e.what();
            return -1;
        }
        return 0;
    }
};

class Yolov9sProcess : public BaseProcess {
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

} // namespace Infer
