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

#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "model.h"
#include "utils.h"

namespace Infer {

struct EfficientNetParam {
    int targetSize;
    std::string saveBin;
    std::string saveTxt;
    PlatformType platformType;

    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("target_size") == cfg.end()) {
                throw std::runtime_error("未找到target_size配置");
            }
            targetSize = std::stoi(cfg["target_size"]);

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

class EfficientNetProcess : public BaseProcess {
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

private:
    cv::Mat ReadAndCropImage(const std::string &imgPath, const EfficientNetParam &cfgParam);
    Result ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf);
    cv::Mat HwcToChw(const cv::Mat &hwcImg);
    cv::Mat ResizeKeepRatio(const cv::Mat &img, int targetSize);
    cv::Mat CenterCrop(const cv::Mat &img, int cropSize);
    cv::Mat NormalizeCHW(const cv::Mat &chwImage, float scale, const std::vector<float> &mean,
        const std::vector<float> &std);
    cv::Mat NormalizeImage(const cv::Mat &img, float scale = 1.0f / 255.0f,
        const std::vector<float> &mean = {0.485f, 0.456f, 0.406f},
        const std::vector<float> &std = {0.229f, 0.224f, 0.225f},
        const std::string &order = "chw");
    void PrintTop5AndSaveResult(std::vector<TensorBuf>& tensorBufs, const std::string& filePath,
        const EfficientNetParam& cfgParam);
};

}
