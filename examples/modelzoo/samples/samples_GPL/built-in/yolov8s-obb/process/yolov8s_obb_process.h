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

#include <cmath>
#include <string>
#include "model.h"
#include "log.h"
#include "utils.h"

namespace Infer {

struct Yolov8sObbParam {
    int srcImgWidth = 0;
    int srcImgHeight = 0;
    int targetWidth = 1024;
    int targetHeight = 1024;
    float confThres = 0.01f;
    float nmsThres = 0.7f;
    PlatformType platformType = SVP_NNN;
    std::string saveBin;
    std::string saveTxt;
    std::string saveTsv = "../out/result/tsv";
    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("conf_threshold") == cfg.end()) {
                throw std::runtime_error("conf_threshold not found in cfg");
            }
            confThres = std::stof(cfg["conf_threshold"]);

            if (cfg.find("nms_threshold") == cfg.end()) {
                throw std::runtime_error("nms_threshold not found in cfg");
            }
            nmsThres = std::stof(cfg["nms_threshold"]);

            if (cfg.find("img_width") == cfg.end()) {
                throw std::runtime_error("img_width not found in cfg");
            }
            targetWidth = std::stoi(cfg["img_width"]);

            if (cfg.find("img_height") == cfg.end()) {
                throw std::runtime_error("img_height not found in cfg");
            }
            targetHeight = std::stoi(cfg["img_height"]);

            if (cfg.find("save_result_bin") == cfg.end()) {
                throw std::runtime_error("save_result_bin not found in cfg");
            }
            saveBin = cfg["save_result_bin"];

            if (cfg.find("save_result_txt") == cfg.end()) {
                throw std::runtime_error("save_result_txt not found in cfg");
            }
            saveTxt = cfg["save_result_txt"];

            if (cfg.find("save_result_tsv") != cfg.end()) {
                saveTsv = cfg["save_result_tsv"];
            }

            if (targetWidth <= 0 || targetHeight <= 0) {
                throw std::runtime_error("invalid img_width or img_height");
            }
            if (!std::isfinite(confThres) || !std::isfinite(nmsThres) ||
                confThres < 0.0f || confThres > 1.0f ||
                nmsThres < 0.0f || nmsThres > 1.0f) {
                throw std::runtime_error("invalid conf_threshold or nms_threshold");
            }
        } catch (const std::exception& e) {
            LOG(ERROR) << "parse cfg param failed: " << e.what() << ", cfg path: " << cfgPath;
            return -1;
        }
        return 0;
    }
};

class Yolov8sObbProcess : public BaseProcess {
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

private:
    static Yolov8sObbParam* GetProcessParam(std::optional<std::reference_wrapper<std::any>> param);
};
} // namespace Infer
