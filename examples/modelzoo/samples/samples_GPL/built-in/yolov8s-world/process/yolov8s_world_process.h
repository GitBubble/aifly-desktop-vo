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

#include <opencv2/opencv.hpp>
#include "model.h"

namespace Infer {

struct Yolov8sWorldParam {
    int srcImgWidth;
    int srcImgHeight;
    PlatformType platformType;
};

class Yolov8sWorldProcess : public BaseProcess {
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
    static constexpr int numClasses = 80;
    static constexpr int bboxSize = 84;
    static constexpr int bboxNum = 8400;
    static constexpr float confThres = 0.001f;
    static constexpr float iouThres = 0.7f;
    static constexpr int yoloInputSize = 640;
    static constexpr int byteBitNum = 8;

    struct BBox {
        float x1, y1, x2, y2;
        float score;
        int classId;
    };

    // preprocess
    cv::Mat LetterBox(const cv::Mat& img, const cv::Size& targetSize, bool scaleup);
    cv::Mat HwcToChw(const cv::Mat& hwcImg);
    Result ReadImgToBufDpico(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf);
    Result ReadBinToBufDpico(const std::string& fileName, const TensorDesc& desc, TensorBuf& inBuf);
    Result ReadImgToBufDlite(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf);

    // postprocess
    BBox ScaleBboxToOriginal(const BBox& box, int originWidth, int originHeight);
    Result SaveBboxResult(const std::vector<BBox>& bboxs, const std::string& filePath);
    float CalculateIoU(const BBox& box1, const BBox& box2);
    std::vector<BBox> NMS(std::vector<BBox>& boxes);
    std::vector<BBox> MulticlassNms(std::vector<BBox>& boxes);
    std::vector<BBox> GetBBox(const std::vector<TensorBuf>& outBufs);
    std::vector<BBox> GetNmsBboxs(const std::vector<TensorBuf>& outBufs);

    // text_feature.bin cache
    std::vector<uint8_t> binData_;
    bool binLoaded_ = false;
};
}
