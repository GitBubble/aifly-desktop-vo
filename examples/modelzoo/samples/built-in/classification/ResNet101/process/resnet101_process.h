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
#include "PillowResize/PillowResize.hpp"

namespace Infer {

struct ResNet101Param {
    int resizeValue = 256;
    int centerCropValue = 224;
    bool chwFlag = true;
    std::string saveResultBin;
    std::string saveResultTxt;
    PlatformType platformType;

    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("resize_value") == cfg.end()) {
                throw std::runtime_error("未找到resize_value配置");
            }
            resizeValue = std::stoi(cfg["resize_value"]);

            if (cfg.find("center_crop_value") == cfg.end()) {
                throw std::runtime_error("未找到center_crop_value配置");
            }
            centerCropValue = std::stoi(cfg["center_crop_value"]);

            if (cfg.find("chw_flag") != cfg.end()) {
                chwFlag = (cfg["chw_flag"] == "true" || cfg["chw_flag"] == "1");
            }

            if (cfg.find("save_result_bin") != cfg.end()) {
                saveResultBin = cfg["save_result_bin"];
            }

            if (cfg.find("save_result_txt") != cfg.end()) {
                saveResultTxt = cfg["save_result_txt"];
            }
        } catch (const std::exception& e) {
            LOG(ERROR) << "解析配置参数时出错: " << e.what();
            return -1;
        }
        return 0;
    }
};

class ResNet101Process : public BaseProcess {
public:
    int32_t PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;

private:
    cv::Mat PillowResizeKeepRatio(const cv::Mat& img, int targetSize,
        int32_t interpolation = PillowResize::INTERPOLATION_BILINEAR);
    cv::Mat CenterCrop(const cv::Mat& img, int cropSize);
    cv::Mat HwcToChw(const cv::Mat& hwcImg);
    cv::Mat ConvertImageToRgb(const std::string& filename);
    void PrintTopK(const std::vector<std::pair<float, size_t>>& result,
                   const std::string& filePath);
    int32_t SaveTxtResult(const std::vector<std::pair<float, size_t>>& result,
                          const std::string& filePath, const std::string& savePath);
    int32_t SaveBinResult(const TensorBuf& tensorBuf,
                          const std::string& filePath, const std::string& savePath);
};

}
