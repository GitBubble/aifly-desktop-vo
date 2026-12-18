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
#include "model.h"
#include "utils.h"

namespace Infer {
struct Yolov5Param {
    int srcImgWidth;
    int srcImgHeight;
    int targetWidth;
    int targetHeight;
    std::string saveBin;
    std::string saveTxt;
    PlatformType platformType;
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

class Yolo5Process : public BaseProcess {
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

    static float CalcIou(const std::vector<float> &box1, const std::vector<float> &box2);

private:
    Result ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf);
    int ReadImgFileToBuf(const std::string& fileName, const TensorDesc& desc, TensorBuf& inBuf);
    cv::Mat Letterbox(const cv::Mat &img, const cv::Size &targetSize, bool scaleup);
    cv::Mat HwcToChw(const cv::Mat &hwcImg);
    Result ReadImgToBufDlite(const cv::Mat &mat, const TensorDesc &desc, TensorBuf &inBuf);
    int ProcessPerDectection(size_t detectIdx, const TensorDesc &desc, TensorBuf &outBuf,
        std::vector<std::vector<float>> &vaildBox, PlatformType platformType);
    void MulticlassNms(std::vector<std::vector<float>> &bboxes,
        const std::vector<std::vector<float>> &vaildBox, float nmsThr);
    bool Cmp(const std::vector<float> &veci, const std::vector<float> &vecj);
    void ScaleBoxes(std::vector<std::vector<float>> &bboxes, const std::string &filePath,
        const Yolov5Param &cfgParam);
    void SaveResult(const std::vector<std::vector<float>> &bboxes,
        std::vector<TensorBuf> &tensorBufs, std::vector<TensorDesc> &tensorDescs,
        const std::string &filePath, const Yolov5Param &cfgParam);
};
}
