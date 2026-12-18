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

#include <any>
#include <functional>
#include <optional>
#include <string>
#include <stdexcept>
#include <exception>
#include <vector>
#include "model.h"
#include "utils.h"

namespace Infer {

struct Yolov8sSegParam {
    int srcImgWidth;
    int srcImgHeight;
    int targetWidth;
    int targetHeight;
    float confThres;
    float nmsThres;
    std::string saveBin;
    std::string saveJson;
    std::string preProcDir;
    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("conf_threshold") == cfg.end()) {
                throw std::runtime_error("未找到conf_threshold配置");
            }
            confThres = stof(cfg["conf_threshold"]);

            if (cfg.find("nms_threshold") == cfg.end()) {
                throw std::runtime_error("未找到nms_threshold配置");
            }
            nmsThres = stof(cfg["nms_threshold"]);

            if (cfg.find("save_result_bin") == cfg.end()) {
                throw std::runtime_error("未找到save_result_bin配置");
            }
            saveBin = cfg["save_result_bin"];

            if (cfg.find("save_result_json") == cfg.end()) {
                throw std::runtime_error("未找到save_result_json配置");
            }
            saveJson = cfg["save_result_json"];

            if (cfg.find("save_preprocess_bin") == cfg.end()) {
                throw std::runtime_error("未找到save_preprocess_bin配置");
            }
            preProcDir = cfg["save_preprocess_bin"];

            if (cfg.find("img_width") == cfg.end()) {
                throw std::runtime_error("未找到img_width配置");
            }
            targetWidth = stoi(cfg["img_width"]);

            if (cfg.find("img_height") == cfg.end()) {
                throw std::runtime_error("未找到img_height配置");
            }
            targetHeight = stoi(cfg["img_height"]);
        } catch (const std::exception& e) {
            LOG(ERROR) << "解析配置参数时出错: " << e.what();
            return -1;
        }
        return 0;
    }
};

class Yolov8sSegProcess : public BaseProcess {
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

}  // namespace Infer

