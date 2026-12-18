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
#include <iostream>
#include <stdexcept>
#include <exception>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include "model.h"
#include "utils.h"

using json = nlohmann::json;

namespace Infer {
struct PaddleOcrRecParam {
    int srcImgWidth;
    int srcImgHeight;
    int targetWidth;
    int targetHeight;
    int resizeW;
    int resizeH;
    std::string saveBin;
    std::string saveTxt;
    Infer::PlatformType platformType;
    int InitParam(const std::string &cfgPath)
    {
        auto cfg = Infer::ReadCfgFile(cfgPath);
        try {
            if (cfg.find("save_result_bin") == cfg.end()) {
                throw std::runtime_error("未找到save_result_bin配置");
            }
            saveBin = cfg["save_result_bin"];

            if (cfg.find("save_result_txt") == cfg.end()) {
                throw std::runtime_error("未找到save_result_txt配置");
            }
            saveTxt = cfg["save_result_txt"];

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

class OcrRecProcess : public BaseProcess {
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
    Result ReadImgFileToBufDpico(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf);
    Result ReadImgFileToBufDlite(const cv::Mat &mat, const TensorDesc &desc, TensorBuf &inBuf);
    cv::Mat HwcToChw(const cv::Mat &hwcImg);
    cv::Mat ResizeNormlImgOptimized(const cv::Mat &img, PaddleOcrRecParam &cfgParam);
    Result GetAndSaveOutputWithBin(TensorDesc &outDesc, TensorBuf &outBuf,
        std::string outputBinFileName, std::vector<float> &noStrideBuf);
    void SaveResult(TensorDesc &desc, TensorBuf &outBuf, const std::string &filePath,
        PaddleOcrRecParam &cfgParam);
    Result SaveTxt(const std::string &filePath, const std::string &prediction,
        PaddleOcrRecParam &cfgParam);
    void LoadKeyFile(const std::string &filePath, std::vector<std::string> &characters);
    std::string DecodeRec(const std::vector<int> &textIndex, const std::vector<float> &textProb,
        std::vector<std::string> &characters, bool ignoreSpace = true);
    void Predictions(TensorDesc &desc, TensorBuf &outBuf, const std::string &inputFile,
        PaddleOcrRecParam &cfgParam);
};
}
