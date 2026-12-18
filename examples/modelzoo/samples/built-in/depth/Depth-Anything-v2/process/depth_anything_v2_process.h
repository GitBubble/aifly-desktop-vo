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

struct DepthAnythingV2Param {
    int inputSize;
    int ensureMultipleOf;
    std::string saveResultBin;
    std::string saveResultJpg;
    PlatformType platformType;
    int origImgWidth = 0;
    int origImgHeight = 0;

    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("input_size") == cfg.end()) {
                throw std::runtime_error("未找到input_size配置");
            }
            inputSize = std::stoi(cfg["input_size"]);

            if (cfg.find("ensure_multiple_of") == cfg.end()) {
                throw std::runtime_error("未找到ensure_multiple_of配置");
            }
            ensureMultipleOf = std::stoi(cfg["ensure_multiple_of"]);

            if (cfg.find("save_result_bin") == cfg.end()) {
                throw std::runtime_error("未找到save_result_bin配置");
            }
            saveResultBin = cfg["save_result_bin"];

            if (cfg.find("save_result_jpg") == cfg.end()) {
                throw std::runtime_error("未找到save_result_jpg配置");
            }
            saveResultJpg = cfg["save_result_jpg"];
        } catch (const std::exception& e) {
            LOG(ERROR) << "解析配置参数时出错: " << e.what();
            return -1;
        }
        return 0;
    }
};

class DepthAnythingV2Process : public BaseProcess {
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
    struct ResizeParam {
        const cv::Mat& img;
        int inputSize;
        int ensureMultipleOf;
        int topPad = 0;
        int bottomPad = 0;
        int leftPad = 0;
        int rightPad = 0;
    };
    cv::Mat ResizeInput(ResizeParam &param);
    cv::Mat HwcToChw(const cv::Mat& hwcImg);
    bool ReadImgToBufDpico(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf);
    bool ReadImgToBufDlite(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf);
    bool ExtractTensorData(TensorBuf& outBuf, TensorDesc& outDesc, std::vector<float>& noStrideBuf);
    cv::Mat VisualizeDepthMap(const cv::Mat& depthMap, const std::string& outputPath);
    void UpdateDepthPixel(cv::Mat& depth, int row, int col, double& minVal, double& maxVal);
    int ConstrainToMultipleOf(double x, int multipleOf, int minVal, int maxVal);
    cv::Mat CropAndResizeDepth(const std::vector<float>& temp, const DepthAnythingV2Param& cfgParam);
    void SaveDepthResult(const cv::Mat& resizedDepth, const std::string& fileName,
                         const std::string& binPath, const std::string& jpgPath,
                         std::vector<float>& temp);
};

}
