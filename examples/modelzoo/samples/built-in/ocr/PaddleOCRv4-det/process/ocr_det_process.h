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
struct PaddleOcrDetParam {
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

struct DetectionResult {
    std::vector<std::vector<cv::Point>> boxes;
    std::vector<float> scores;
};

class OcrDetProcess : public BaseProcess {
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
#if defined(PADDLEOCR_DET_HI3516CV610)
    int32_t PostProcessCv610(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param,
        float confidenceThreshold);
    std::vector<std::vector<cv::Point>> GetDetectionsCv610(const TensorDesc &desc, const TensorBuf &buf,
        const std::string &filePath, PaddleOcrDetParam &cfg, float confidenceThreshold);
    bool WriteDetectionJsonCv610(const std::vector<std::vector<cv::Point>> &boxes, const std::string &name,
        const PaddleOcrDetParam &cfg);
#endif
    Result ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf);
    cv::Mat ResizeAndPadding(const cv::Mat &img, const cv::Size &targetSize, bool scaleup, PaddleOcrDetParam &cfgParam);
    cv::Mat HwcToChw(const cv::Mat &hwcImg);
    cv::Mat NormalizeHWC(const cv::Mat& img, float scale, cv::Mat meanMat, cv::Mat stdMat);
    cv::Mat NormalizeCHW(const cv::Mat& img, float scale,
        const std::vector<float>& mean, const std::vector<float>& std);
    cv::Mat NormalizeImage(const cv::Mat& img, float scale = 1.0f / 255.0f,
        const std::vector<float>& mean = {0.485f, 0.456f, 0.406f},
        const std::vector<float>& std = {0.229f, 0.224f, 0.225f},
        const std::string& order = "hwc");
    json PointsToJson(const std::vector<cv::Point> &points);
    json ConvertToJson(const std::vector<std::vector<cv::Point>> &dtBoxes, const std::string &imageFile);
    double PolygonArea(const std::vector<cv::Point> &contour);
    double PolygonLength(const std::vector<cv::Point> &contour);
    double GetUnclipDistance(const std::vector<cv::Point> &box, float unclipRatio);
    std::pair<std::vector<cv::Point>, double> GetMiniBoxes(const std::vector<cv::Point> &contour);
    double PointDistance(const cv::Point &p1, const cv::Point &p2);
    cv::Point2f GetUnitNormal(const cv::Point &a, const cv::Point &b);
    bool IsClockwise(const std::vector<cv::Point> &polygon);
    std::vector<std::vector<cv::Point>> Unclip(const std::vector<cv::Point> &box, float unclip_ratio);
    float BoxScoreFast(const cv::Mat &bitmap, const std::vector<cv::Point> &box);
    DetectionResult BoxesFromBitmap(const cv::Mat &pred, const cv::Mat &bitmap, std::vector<int> &shapeList);
    bool SaveResult(std::vector<std::vector<cv::Point>> bboxs, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, const std::string &filePath, PaddleOcrDetParam &cfgParam);
    void GetShapeInfo(std::vector<int> &shapeList, const std::string &filePath, PaddleOcrDetParam &cfgParam);
    cv::Mat GetPreMat(TensorDesc desc, TensorBuf buf);
    std::vector<cv::Point> OrderPointsClockwise(const std::vector<cv::Point> &pts);
    std::vector<cv::Point> ClipDetRes(const std::vector<cv::Point> &points, int imgHeight, int imgWidth);
    std::vector<std::vector<cv::Point>> FilterTagDetRes(const std::vector<std::vector<cv::Point>> &dtBoxes,
        const float imgWidth, const float imgHeight);
};
}
