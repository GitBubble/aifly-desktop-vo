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

struct UnetParam {
    int resize;
    int centerCrop;
    int isChw;
    std::string saveResultBin;
    std::string saveResultJpg;
    PlatformType platformType;

    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("resize_size") == cfg.end()) {
                throw std::runtime_error("未找到resize_size配置");
            }
            resize = std::stoi(cfg["resize_size"]);

            if (cfg.find("center_crop_size") == cfg.end()) {
                throw std::runtime_error("未找到center_crop_size配置");
            }
            centerCrop = std::stoi(cfg["center_crop_size"]);

            if (cfg.find("is_chw") == cfg.end()) {
                throw std::runtime_error("未找到is_chw配置");
            }
            isChw = std::stoi(cfg["is_chw"]);

            saveResultBin = cfg.count("save_result_bin") ? cfg["save_result_bin"] : "";
            saveResultJpg = cfg.count("save_result_jpg") ? cfg["save_result_jpg"] : "";
        } catch (const std::exception& e) {
            LOG(ERROR) << "解析配置参数时出错: " << e.what();
            return -1;
        }
        return 0;
    }
};

class UnetProcess : public BaseProcess {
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
    cv::Mat PillowResizeNoRatio(const cv::Mat& img, int targetSize);
    cv::Mat HwcToChw(const cv::Mat& hwcImg);
    cv::Mat ProcessSingleImage(const std::string& imgPath, int resize);
    bool ReadImgFileToBuf(cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf);
    cv::Mat ProcessMask(const TensorBuf& buf, const TensorDesc& desc);
    std::string GetFileName(const std::string& filePath);
    void SaveResult(const TensorBuf& buf, const cv::Mat& maskBinary,
                    const std::string& filePath,
                    const std::string& binPath, const std::string& jpgPath);
};

}
