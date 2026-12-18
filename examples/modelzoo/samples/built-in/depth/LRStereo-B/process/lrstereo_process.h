/*
 * Copyright (c) ModelZoo. 2025-2025. All rights reserved.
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

struct LRStereoParam {
    int imgHeight;
    int imgWidth;
    float line;
    float distance;
    bool type;
    std::string disPath;
    std::string saveResultBin;
    std::string saveResultJpg;
    bool saveResultBinFp16 = false;
    PlatformType platformType;

    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("img_height") == cfg.end()) {
                throw std::runtime_error("未找到img_height配置");
            }
            imgHeight = std::stoi(cfg["img_height"]);

            if (cfg.find("img_width") == cfg.end()) {
                throw std::runtime_error("未找到img_width配置");
            }
            imgWidth = std::stoi(cfg["img_width"]);

            if (cfg.find("line") == cfg.end()) {
                throw std::runtime_error("未找到line配置");
            }
            line = std::stof(cfg["line"]);

            if (cfg.find("distance") == cfg.end()) {
                throw std::runtime_error("未找到distance配置");
            }
            distance = std::stof(cfg["distance"]);

            if (cfg.find("type") == cfg.end()) {
                throw std::runtime_error("未找到type配置");
            }
            type = std::stoi(cfg["type"]) == 1;

            if (cfg.find("dis_path") == cfg.end()) {
                throw std::runtime_error("未找到dis_path配置");
            }
            disPath = cfg["dis_path"];

            saveResultBin = cfg.count("save_result_bin") ? cfg["save_result_bin"] : "";
            saveResultBinFp16 = cfg.count("save_result_bin_fp16") && cfg["save_result_bin_fp16"] == "1";
            saveResultJpg = cfg.count("save_result_jpg") ? cfg["save_result_jpg"] : "";
        } catch (const std::exception& e) {
            LOG(ERROR) << "解析配置参数时出错: " << e.what();
            return -1;
        }
        return 0;
    }
};

class LRStereoProcess : public BaseProcess {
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

    static int32_t StereoPostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param);
    static bool SaveResultBin(TensorBuf& outBuf, TensorDesc& outDesc, const std::string& filePath,
                       std::vector<float>& temp);

private:
    static cv::Mat SafeImread(const std::string& imgPath);
    static cv::Mat HwcToChw(const cv::Mat& hwcImg);
    static cv::Mat LoadImage(const std::string& imgPath, int targetW, int targetH);
    static bool ReadImgFileToBuf(cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf);
    static cv::Mat PostprocessDepth(const cv::Mat& depth, const std::string& filePath);
    static void ApplyInvalidMask(cv::Mat& visColor, const cv::Mat& invalidMask, int h, int w);
    struct ResultPath {
        std::string imgPath;
        std::string binPath;
        std::string jpgPath;
    };
    static bool ProcessSingleResult(TensorBuf& buf, TensorDesc& desc,
                                     const ResultPath& paths,
                                     const LRStereoParam& cfgParam);
    static void WriteResultBinFile(const std::string& binPath, const std::string& imgPath,
        std::vector<float>& temp, bool saveFp16);
    static void WriteResultJpg(const std::string& jpgPath, const std::string& imgPath,
        std::vector<float>& temp, const LRStereoParam& cfgParam);
};

class LRStereoDisProcess : public BaseProcess {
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
    static bool ReadTxtToBuf(float val, TensorDesc& desc, TensorBuf& inBuf);
    static bool ReadImgFileToBuf(cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf);
};

}
