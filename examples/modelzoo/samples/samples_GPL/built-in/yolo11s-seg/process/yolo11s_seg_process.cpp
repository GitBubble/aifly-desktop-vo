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

#include "yolo11s_seg_process.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>
#include "log.h"

using json = nlohmann::json;

namespace Infer {

namespace {

using namespace std;

constexpr int BYTE_BIT_NUM = 8;
constexpr int FP16_BIT_NUM = 16;
constexpr int FP32_BIT_NUM = 32;

// 前处理常量
constexpr float PIXEL_NORMALIZE_FACTOR = 255.0f;
constexpr int CHANNEL_COUNT = 3;

// Letterbox/后处理常量
constexpr int LETTERBOX_PAD_VALUE = 114;
constexpr float LETTERBOX_SHIFT = 0.1f;
constexpr int HALF = 2;
constexpr int PAD_SIDES = 2;
constexpr int JSON_INDENT = 2;
constexpr int OUTPUT_TENSORS = 2;

// 后处理常量
const float MIN_VALUE = 0.0f;
const int YOLO80_CLASS_COUNT = 80;
const int NUM_BOXES = 8400;
const int BOX_DIM = 116;
const int MASK_COEFF_START_IDX = 84;
const int PROTO_CHANNELS = 32;
const int PROTO_HEIGHT = 160;
const int PROTO_WIDTH = 160;
const float HALF_VALUE = 2.0f;
const int MIN_CONTOUR_POINTS = 3;
const int CONTOUR_POINT_STEP = 2;
const float MASK_THRESHOLD = 0.0f;  // 掩码阈值，与Python保持一致

struct BBox {
    // 给所有POD成员设置默认值，vector会自动初始化
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int classId = -1;
    int cocoClassId = -1;
    vector<float> maskCoeffs;
    float inputX1 = 0.0f;
    float inputY1 = 0.0f;
    float inputX2 = 0.0f;
    float inputY2 = 0.0f;
};

const vector<int> Yolo80ToCoco90 = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90
};

struct PostProcParam {
    const float* detectionsData = nullptr;
    const float* protosData = nullptr;
    int detBufIdx = 0;
    int protoBufIdx = 1;
    float scale = 0.0f;
    int padWidth = 0;
    int padHeight = 0;
};

// ---------- 前处理 helper ----------

Result ReadImgFileToBuf(cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf)
{
    const float* srcData = chwImg.ptr<float>();
    // dlite 核：无 stride，整体拷贝
    if (desc.defaultStride == 0) {
        if (desc.typeSize == FP32_BIT_NUM) {
            std::copy_n(srcData, desc.defaultSize / sizeof(float), static_cast<float*>(inBuf.GetRawPtr()));
            return SUCCESS;
        } else if (desc.typeSize == FP16_BIT_NUM) {
            size_t dataCount = chwImg.total();
            std::vector<uint16_t> fp16Data(dataCount);
            for (size_t i = 0; i < dataCount; ++i) {
                fp16Data[i] = FloatToHalf(srcData[i]);
            }
            std::copy_n(fp16Data.data(), fp16Data.size(), static_cast<uint16_t*>(inBuf.GetRawPtr()));
            return SUCCESS;
        } else {
            LOG(ERROR) << "dlite core unsupported desc.typeSize: " << desc.typeSize;
            return FAILED;
        }
    }

    // dpico 核：需要处理字节对齐
    int64_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
        loopTimes *= desc.dims[loop];
    }

    int64_t width = desc.dims[desc.dimCount - 1]; /* dims last dim is width */
    size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
    size_t strideElemNum = inBuf.stride / dataSize;

    for (int64_t loop = 0; loop < loopTimes; loop++) {
        float* destPtr = static_cast<float*>(inBuf.GetRawPtr()) + loop * strideElemNum;
        const float* srcPtr = srcData + loop * width;

        if (destPtr == nullptr || srcPtr == nullptr) {
            LOG(ERROR) << "Null pointer detected";
            return FAILED;
        }

        std::copy_n(srcPtr, static_cast<size_t>(width), destPtr);
    }
    return SUCCESS;
}

// SVP_NNN：CHW U8 连续，整体拷贝（归一化交给 AIPP 硬件完成）
Result ReadImgToBufDpico(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
{
    size_t matTotalBytes = mat.total() * mat.elemSize();
    std::copy_n(mat.data, matTotalBytes, static_cast<uint8_t*>(inBuf.GetRawPtr()));
    return SUCCESS;
}

// Letterbox：保比例缩放 + 灰边填充
cv::Mat Letterbox(const cv::Mat& img, const cv::Size& targetSize, bool scaleup)
{
    cv::Size shape = img.size();
    const float minValue = 0.1f;

    double r = std::min(static_cast<double>(targetSize.width) / shape.width,
        static_cast<double>(targetSize.height) / shape.height);

    cv::Size unpad(static_cast<int>(std::round(shape.width * r)),
        static_cast<int>(std::round(shape.height * r)));

    double w = (targetSize.width - unpad.width) / HALF_VALUE;
    double h = (targetSize.height - unpad.height) / HALF_VALUE;

    cv::Mat resized;
    if (shape != unpad) {
        cv::resize(img, resized, unpad, 0, 0, cv::INTER_LINEAR);
    } else {
        resized = img.clone();
    }

    int top = static_cast<int>(std::round(h - minValue));
    int bottom = static_cast<int>(std::round(h + minValue));
    int left = static_cast<int>(std::round(w - minValue));
    int right = static_cast<int>(std::round(w + minValue));
    const int padValue = 114;

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
        cv::BORDER_CONSTANT, cv::Scalar(padValue, padValue, padValue));

    return padded;
}

cv::Mat HwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == CHANNEL_COUNT);
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);

    cv::Mat chwMat(CHANNEL_COUNT, hwcImg.rows * hwcImg.cols, hwcImg.depth());
    chwMat = cv::Scalar(0);

    for (int channelIdx = 0; channelIdx < CHANNEL_COUNT; ++channelIdx) {
        cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
        flatChannel.copyTo(chwMat.row(channelIdx));
    }

    return chwMat;
}

// ---------- 后处理 helper ----------

string GetFileName(const string& path)
{
    size_t sep = path.find_last_of("/\\");
    size_t start = (sep == string::npos) ? 0 : sep + 1;
    size_t end = path.find_last_of(".");
    return (end == string::npos || end <= start) ? path.substr(start) : path.substr(start, end - start);
}

vector<BBox> BatchedNMS(vector<BBox>& boxes, float iouThres)
{
    map<int, vector<BBox>> classBoxes;
    for (const auto& box : boxes) {
        classBoxes[box.classId].push_back(box);
    }

    vector<BBox> nmsResult;
    for (auto& entry : classBoxes) {
        vector<BBox>& clsBoxes = entry.second;
        sort(clsBoxes.begin(), clsBoxes.end(), [](const BBox& a, const BBox& b) {
            return a.score > b.score;
        });

        vector<bool> keep(clsBoxes.size(), true);
        for (size_t i = 0; i < clsBoxes.size(); ++i) {
            if (!keep[i]) {
                continue;
            }
            nmsResult.push_back(clsBoxes[i]);

            const BBox& boxI = clsBoxes[i];
            for (size_t j = i + 1; j < clsBoxes.size(); ++j) {
                if (!keep[j]) {
                    continue;
                }
                const BBox& boxJ = clsBoxes[j];

                float interLeft = max(boxI.x1, boxJ.x1);
                float interTop = max(boxI.y1, boxJ.y1);
                float interRight = min(boxI.x2, boxJ.x2);
                float interBottom = min(boxI.y2, boxJ.y2);
                float interArea = max(0.0f, interRight - interLeft) * max(0.0f, interBottom - interTop);

                float areaI = (boxI.x2 - boxI.x1) * (boxI.y2 - boxI.y1);
                float areaJ = (boxJ.x2 - boxJ.x1) * (boxJ.y2 - boxJ.y1);
                float unionArea = areaI + areaJ - interArea;
                float iou = unionArea > 0.0f ? interArea / unionArea : 0.0f;

                if (iou > iouThres) {
                    keep[j] = false;
                }
            }
        }
    }
    return nmsResult;
}

void CalculateScaleAndPad(int originalHeight, int originalWidth, int targetWidth, int targetHeight,
    PostProcParam& tmpParam)
{
    if (originalWidth > 0 && originalHeight > 0) {
        tmpParam.scale = min(static_cast<float>(targetWidth) / originalWidth,
            static_cast<float>(targetHeight) / originalHeight);

        float newWidth = originalWidth * tmpParam.scale;
        float newHeight = originalHeight * tmpParam.scale;

        int deltaWidth = targetWidth - static_cast<int>(round(newWidth));
        int deltaHeight = targetHeight - static_cast<int>(round(newHeight));
        tmpParam.padWidth = deltaWidth / HALF;
        tmpParam.padHeight = deltaHeight / HALF;

        tmpParam.padWidth = static_cast<int>(round(tmpParam.padWidth - LETTERBOX_SHIFT));
        tmpParam.padHeight = static_cast<int>(round(tmpParam.padHeight - LETTERBOX_SHIFT));
    }
}

void ScaleBoxes(vector<BBox>& boxes, int originalWidth, int originalHeight, const PostProcParam& tmpParam)
{
    for (auto& box : boxes) {
        box.inputX1 = box.x1;
        box.inputY1 = box.y1;
        box.inputX2 = box.x2;
        box.inputY2 = box.y2;

        box.x1 = (box.x1 - tmpParam.padWidth) / tmpParam.scale;
        box.y1 = (box.y1 - tmpParam.padHeight) / tmpParam.scale;
        box.x2 = (box.x2 - tmpParam.padWidth) / tmpParam.scale;
        box.y2 = (box.y2 - tmpParam.padHeight) / tmpParam.scale;

        box.x1 = max(0.0f, min(box.x1, static_cast<float>(originalWidth)));
        box.y1 = max(0.0f, min(box.y1, static_cast<float>(originalHeight)));
        box.x2 = max(0.0f, min(box.x2, static_cast<float>(originalWidth)));
        box.y2 = max(0.0f, min(box.y2, static_cast<float>(originalHeight)));
    }
}

cv::Mat CropMask(const cv::Mat& mask, const BBox& box, int maskHeight, int maskWidth)
{
    float x1 = box.x1;
    float y1 = box.y1;
    float x2 = box.x2;
    float y2 = box.y2;

    cv::Mat maskRegion = cv::Mat::zeros(mask.size(), CV_32FC1);
    for (int y = 0; y < maskHeight; y++) {
        for (int x = 0; x < maskWidth; x++) {
            if (x >= x1 && x < x2 && y >= y1 && y < y2) {
                maskRegion.at<float>(y, x) = 1.0f;
            }
        }
    }

    cv::Mat croppedMask = mask.mul(maskRegion);
    return croppedMask;
}

cv::Mat ProcessMask(const float* protos, const vector<float>& maskCoeffs, const BBox& box,
    int targetWidth, int targetHeight)
{
    cv::Mat protosMat(PROTO_CHANNELS, PROTO_HEIGHT * PROTO_WIDTH, CV_32FC1, const_cast<float*>(protos));
    cv::Mat coeffsMat(1, PROTO_CHANNELS, CV_32FC1, const_cast<float*>(maskCoeffs.data()));

    cv::Mat maskMat;
    cv::gemm(coeffsMat, protosMat, 1.0, cv::noArray(), 0.0, maskMat);
    maskMat = maskMat.reshape(1, PROTO_HEIGHT);

    if (targetWidth > 0 && targetHeight > 0) {
        float widthRatio = static_cast<float>(PROTO_WIDTH) / targetWidth;
        float heightRatio = static_cast<float>(PROTO_HEIGHT) / targetHeight;

        BBox downsampledBox;
        downsampledBox.x1 = box.inputX1 * widthRatio;
        downsampledBox.y1 = box.inputY1 * heightRatio;
        downsampledBox.x2 = box.inputX2 * widthRatio;
        downsampledBox.y2 = box.inputY2 * heightRatio;

        cv::Mat croppedMask = CropMask(maskMat, downsampledBox, PROTO_HEIGHT, PROTO_WIDTH);
        if (croppedMask.empty()) {
            LOG(WARNING) << "ProcessMask - croppedMask is empty";
            return cv::Mat();
        }

        cv::Mat resizedMask;
        cv::resize(croppedMask, resizedMask, cv::Size(targetWidth, targetHeight), 0, 0, cv::INTER_LINEAR);
        return resizedMask;
    }
    return cv::Mat();
}

#ifdef HI3516CV610_MASK_POSTPROCESS
vector<vector<float>> MaskToCocoSegment(const BBox& box, const cv::Mat& maskBinary, cv::Point offset = cv::Point())
#else
vector<vector<float>> MaskToCocoSegment(const BBox& box, const cv::Mat& maskBinary)
#endif
{
    vector<vector<cv::Point>> contours;
    vector<cv::Vec4i> hierarchy;

#ifdef HI3516CV610_MASK_POSTPROCESS
    cv::findContours(maskBinary, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, offset);
#else
    cv::findContours(maskBinary, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
#endif

    vector<vector<float>> validSegments;
    for (const auto& contour : contours) {
        if (contour.size() < MIN_CONTOUR_POINTS) {
            continue;
        }

        vector<float> seg;
        for (const auto& point : contour) {
            float x = max(box.x1, min(static_cast<float>(point.x), box.x2));
            float y = max(box.y1, min(static_cast<float>(point.y), box.y2));
            seg.push_back(x);
            seg.push_back(y);
        }

        if (seg.size() % CONTOUR_POINT_STEP != 0) {
            seg.pop_back();
        }

        if (seg.size() >= MIN_CONTOUR_POINTS * CONTOUR_POINT_STEP) {
            validSegments.push_back(seg);
        }
    }

    if (validSegments.empty()) {
        validSegments.push_back({});
    }
    return validSegments;
}

#ifdef HI3516CV610_MASK_POSTPROCESS
// Only the Hi3516CV610 build uses the bounded, single-mask implementation.
constexpr float MASK_PIXEL_CENTER = 0.5f;
constexpr int MASK_FILTER_SUPPORT = 2;
constexpr int MASK_ROUNDING_MARGIN = 4;

struct AxisSample {
    int first;
    int second;
    float weight;
};

AxisSample SampleMaskAxis(int destination, int sourceLength, int destinationLength)
{
    float position = static_cast<float>((destination + MASK_PIXEL_CENTER) *
        (static_cast<double>(sourceLength) / destinationLength) - MASK_PIXEL_CENTER);
    int first = static_cast<int>(std::floor(position));
    float weight = position - first;
    if (first < 0) {
        first = 0;
        weight = 0.0f;
    }
    if (first >= sourceLength - 1) {
        first = sourceLength - 1;
        weight = 0.0f;
    }
    return {first, std::min(first + 1, sourceLength - 1), weight};
}

std::vector<AxisSample> MakeMaskAxis(int start, int end, int sourceLength, int destinationLength)
{
    std::vector<AxisSample> samples(end - start);
    for (int index = start; index < end; ++index) {
        samples[index - start] = SampleMaskAxis(index, sourceLength, destinationLength);
    }
    return samples;
}

cv::Rect GetPrototypeCrop(const BBox& box, const Yolo11sSegParam& cfg)
{
    const int left = std::max(0, std::min(PROTO_WIDTH,
        static_cast<int>(std::ceil(box.inputX1 * PROTO_WIDTH / cfg.targetWidth))));
    const int right = std::max(0, std::min(PROTO_WIDTH,
        static_cast<int>(std::ceil(box.inputX2 * PROTO_WIDTH / cfg.targetWidth))));
    const int top = std::max(0, std::min(PROTO_HEIGHT,
        static_cast<int>(std::ceil(box.inputY1 * PROTO_HEIGHT / cfg.targetHeight))));
    const int bottom = std::max(0, std::min(PROTO_HEIGHT,
        static_cast<int>(std::ceil(box.inputY2 * PROTO_HEIGHT / cfg.targetHeight))));
    return {left, top, std::max(0, right - left), std::max(0, bottom - top)};
}

cv::Mat ComputeCroppedMask(const BBox& box, const PostProcParam& parameter, const cv::Rect& valid)
{
    // Reference the NPU output directly; never pack a channels-by-region copy.
    cv::Mat prototype(PROTO_CHANNELS, PROTO_HEIGHT * PROTO_WIDTH, CV_32F,
        const_cast<float*>(parameter.protosData));
    cv::Mat coefficients(1, PROTO_CHANNELS, CV_32F, const_cast<float*>(box.maskCoeffs.data()));
    cv::Mat cropped = cv::Mat::zeros(PROTO_HEIGHT, PROTO_WIDTH, CV_32F);
    for (int row = valid.y; row < valid.y + valid.height; ++row) {
        cv::Mat source = prototype.colRange(row * PROTO_WIDTH + valid.x,
            row * PROTO_WIDTH + valid.x + valid.width);
        cv::Mat destination(1, valid.width, CV_32F, cropped.ptr<float>(row) + valid.x);
        cv::gemm(coefficients, source, 1.0, cv::noArray(), 0.0, destination);
    }
    return cropped;
}

cv::Rect GetSourceMaskRegion(const BBox& box, const Yolo11sSegParam& cfg, const cv::Size& unpadded)
{
    // Retain the support of both bilinear filters, including integer-rounding margins.
    const int marginX = static_cast<int>(std::ceil(static_cast<double>(MASK_FILTER_SUPPORT) *
        cfg.targetWidth / PROTO_WIDTH * cfg.srcImgWidth / unpadded.width)) + MASK_ROUNDING_MARGIN;
    const int marginY = static_cast<int>(std::ceil(static_cast<double>(MASK_FILTER_SUPPORT) *
        cfg.targetHeight / PROTO_HEIGHT * cfg.srcImgHeight / unpadded.height)) + MASK_ROUNDING_MARGIN;
    const int left = std::max(0, static_cast<int>(std::floor(box.x1)) - marginX);
    const int right = std::min(cfg.srcImgWidth, static_cast<int>(std::ceil(box.x2)) + marginX);
    const int top = std::max(0, static_cast<int>(std::floor(box.y1)) - marginY);
    const int bottom = std::min(cfg.srcImgHeight, static_cast<int>(std::ceil(box.y2)) + marginY);
    return {left, top, std::max(0, right - left), std::max(0, bottom - top)};
}

cv::Mat ResizePrototypeRegion(const cv::Mat& cropped, const cv::Rect& network,
    const Yolo11sSegParam& cfg)
{
    cv::Mat enlarged(network.height, network.width, CV_32F);
    const auto xs = MakeMaskAxis(network.x, network.x + network.width, PROTO_WIDTH, cfg.targetWidth);
    for (int row = 0; row < enlarged.rows; ++row) {
        const AxisSample sy = SampleMaskAxis(row + network.y, PROTO_HEIGHT, cfg.targetHeight);
        const float* upperRow = cropped.ptr<float>(sy.first);
        const float* lowerRow = cropped.ptr<float>(sy.second);
        float* output = enlarged.ptr<float>(row);
        for (int column = 0; column < enlarged.cols; ++column) {
            const AxisSample sx = xs[column];
            const float upper = upperRow[sx.first] * (1.0f - sx.weight) + upperRow[sx.second] * sx.weight;
            const float lower = lowerRow[sx.first] * (1.0f - sx.weight) + lowerRow[sx.second] * sx.weight;
            output[column] = upper * (1.0f - sy.weight) + lower * sy.weight;
        }
    }
    return enlarged;
}

cv::Mat RestoreBinaryMask(const cv::Mat& enlarged, const std::vector<AxisSample>& xs,
    const std::vector<AxisSample>& ys, const cv::Point& offset)
{
    cv::Mat binary(static_cast<int>(ys.size()), static_cast<int>(xs.size()), CV_8U);
    for (int row = 0; row < binary.rows; ++row) {
        const AxisSample sy = ys[row];
        const float* upperRow = enlarged.ptr<float>(sy.first + offset.y);
        const float* lowerRow = enlarged.ptr<float>(sy.second + offset.y);
        uint8_t* output = binary.ptr<uint8_t>(row);
        for (int column = 0; column < binary.cols; ++column) {
            const AxisSample sx = xs[column];
            const int first = sx.first + offset.x;
            const int second = sx.second + offset.x;
            const float upper = upperRow[first] * (1.0f - sx.weight) + upperRow[second] * sx.weight;
            const float lower = lowerRow[first] * (1.0f - sx.weight) + lowerRow[second] * sx.weight;
            output[column] = (upper * (1.0f - sy.weight) + lower * sy.weight) > MASK_THRESHOLD ? 1 : 0;
        }
    }
    return binary;
}

cv::Mat BuildFastBinaryMask(const BBox& box, const Yolo11sSegParam& cfg,
    const PostProcParam& parameter, cv::Point& origin)
{
    if (cfg.targetWidth <= 0 || cfg.targetHeight <= 0) {
        return {};
    }
    if (cfg.srcImgWidth <= 0 || cfg.srcImgHeight <= 0) {
        return {};
    }
    const cv::Size unpadded(cfg.targetWidth - PAD_SIDES * parameter.padWidth,
        cfg.targetHeight - PAD_SIDES * parameter.padHeight);
    if (unpadded.width <= 0 || unpadded.height <= 0) {
        return {};
    }
    const cv::Rect valid = GetPrototypeCrop(box, cfg);
    if (valid.empty()) {
        return {};
    }
    const cv::Mat cropped = ComputeCroppedMask(box, parameter, valid);
    double maximum = 0.0;
    cv::minMaxLoc(cropped, nullptr, &maximum);
    if (maximum <= MASK_THRESHOLD) {
        return {};
    }
    const cv::Rect region = GetSourceMaskRegion(box, cfg, unpadded);
    if (region.empty()) {
        return {};
    }
    const auto xs = MakeMaskAxis(region.x, region.x + region.width, unpadded.width, cfg.srcImgWidth);
    const auto ys = MakeMaskAxis(region.y, region.y + region.height, unpadded.height, cfg.srcImgHeight);
    const cv::Point networkStart(xs.front().first + parameter.padWidth, ys.front().first + parameter.padHeight);
    const cv::Point networkEnd(xs.back().second + parameter.padWidth + 1, ys.back().second + parameter.padHeight + 1);
    const cv::Mat enlarged = ResizePrototypeRegion(cropped, cv::Rect(networkStart, networkEnd), cfg);
    origin = region.tl();
    return RestoreBinaryMask(enlarged, xs, ys, cv::Point(parameter.padWidth, parameter.padHeight) - networkStart);
}
#endif

json BuildMaskResult(const BBox& box, const string& fileName,
    const Yolo11sSegParam& cfgParam, const PostProcParam& tmpParam)
{
    float bboxWidth = box.x2 - box.x1;
    float bboxHeight = box.y2 - box.y1;
    if (bboxWidth <= 0 || bboxHeight <= 0) {
        return {};
    }
#ifdef HI3516CV610_MASK_POSTPROCESS
    cv::Point origin;
    cv::Mat maskBinary = BuildFastBinaryMask(box, cfgParam, tmpParam, origin);
    if (maskBinary.empty()) {
        return {};
    }
    auto segmentation = MaskToCocoSegment(box, maskBinary, origin);
#else
    cv::Mat mask = ProcessMask(tmpParam.protosData, box.maskCoeffs, box, cfgParam.targetWidth,
        cfgParam.targetHeight);
    if (mask.empty()) {
        return {};
    }
    cv::Rect roi(tmpParam.padWidth, tmpParam.padHeight,
        cfgParam.targetWidth - PAD_SIDES * tmpParam.padWidth,
        cfgParam.targetHeight - PAD_SIDES * tmpParam.padHeight);
    if (roi.width <= 0 || roi.height <= 0 || roi.x + roi.width > mask.cols || roi.y + roi.height > mask.rows) {
        LOG(WARNING) << "Invalid ROI for mask cropping";
        return {};
    }
    cv::Mat maskBinary;
#ifdef HI3516CV610_MASK_POSTPROCESS
    // Match the Hi3516CV610 evaluation flow by restoring the mask to source-image coordinates.
    cv::Mat originalMask;
    cv::resize(mask(roi), originalMask, cv::Size(cfgParam.srcImgWidth, cfgParam.srcImgHeight),
        0, 0, cv::INTER_LINEAR);
    cv::threshold(originalMask, maskBinary, MASK_THRESHOLD, 1.0f, cv::THRESH_BINARY);
#else
    cv::threshold(mask(roi), maskBinary, MASK_THRESHOLD, 1.0f, cv::THRESH_BINARY);
#endif
    maskBinary.convertTo(maskBinary, CV_8UC1);
    auto segmentation = MaskToCocoSegment(box, maskBinary);
#endif
    if (segmentation == vector<vector<float>> { {} }) {
        return {};
    }
    json result;
    result["image_id"] = stoi(fileName);
    result["category_id"] = box.cocoClassId;
    result["bbox"] = { box.x1, box.y1, bboxWidth, bboxHeight };
    result["score"] = box.score;
    result["segmentation"] = segmentation;
    return result;
}

void SaveJsonResults(const vector<BBox>& results, const string& fileName,
    const Yolo11sSegParam& cfgParam, const PostProcParam& tmpParam)
{
    json jsonResults = json::array();
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& box = results[i];
        if (box.cocoClassId == -1) {
            continue;
        }
        json result = BuildMaskResult(box, fileName, cfgParam, tmpParam);
        if (result.empty()) {
            continue;
        }
        jsonResults.push_back(result);
    }
    string jsonPath = cfgParam.saveJson + "/" + fileName + ".json";
    ofstream jsonFile(jsonPath);
    if (jsonFile.is_open()) {
        jsonFile << jsonResults.dump(JSON_INDENT);
        jsonFile.close();
        LOG(INFO) << "Saved " << jsonResults.size() << " valid results to: " << jsonPath;
    } else {
        LOG(WARNING) << "Failed to open json file: " << jsonPath;
    }
}

template<typename T>
bool SaveBinFile(const string& savePath, const T* data, size_t dataSize)
{
    ofstream binFile(savePath, ios::binary);
    if (!binFile.is_open()) {
        LOG(WARNING) << "无法打开bin文件: " << savePath;
        return false;
    }
    binFile.write(reinterpret_cast<const char*>(data), dataSize);
    binFile.close();
    return true;
}

const float* GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc, std::vector<float>& preds)
{
    preds.clear();

    size_t typeSize = desc.typeSize;
    size_t floatCount = buf.size / (typeSize / BYTE_BIT_NUM);

    if (typeSize == FP16_BIT_NUM) {
        const uint16_t* fp16Preds = reinterpret_cast<const uint16_t*>(buf.data.get());
        preds.resize(floatCount);
        for (size_t i = 0; i < floatCount; ++i) {
            preds[i] = HalfToFloat(fp16Preds[i]);
        }
        return preds.data();
    } else if (typeSize == FP32_BIT_NUM) {
        return reinterpret_cast<const float*>(buf.data.get());
    } else {
        LOG(ERROR) << "output unsupported desc.typeSize: " << typeSize;
        return nullptr;
    }
}

void SaveResult(std::vector<TensorBuf>& outBufs, const vector<BBox>& nmsResult,
    const Yolo11sSegParam& cfgParam, const PostProcParam& tmpParam, const std::string& fileName)
{
    if (!cfgParam.saveBin.empty() && !CreateDirectoryRecursive(cfgParam.saveBin)) {
        LOG(ERROR) << "Failed to create bin directory: " << cfgParam.saveBin;
        return;
    }
    if (!cfgParam.saveBin.empty()) {
        string binPath = cfgParam.saveBin + "/" + fileName + "_output_0.bin";
        SaveBinFile(binPath, tmpParam.detectionsData, outBufs[tmpParam.detBufIdx].size);
        binPath = cfgParam.saveBin + "/" + fileName + "_output_1.bin";
        SaveBinFile(binPath, tmpParam.protosData, outBufs[tmpParam.protoBufIdx].size);
    }
    if (!cfgParam.saveJson.empty() && !CreateDirectoryRecursive(cfgParam.saveJson)) {
        LOG(ERROR) << "Failed to create json directory: " << cfgParam.saveJson;
        return;
    }
    if (!cfgParam.saveJson.empty()) {
        SaveJsonResults(nmsResult, fileName, cfgParam, tmpParam);
    }
}

std::vector<BBox> GetBBox(const float* detectionsData, float confThres)
{
    vector<BBox> boxes;
    for (int j = 0; j < NUM_BOXES; ++j) {
        float cx = detectionsData[0 * NUM_BOXES + j];
        float cy = detectionsData[1 * NUM_BOXES + j];
        float w = detectionsData[2 * NUM_BOXES + j];
        float h = detectionsData[3 * NUM_BOXES + j];

        float maxClsScore = -INFINITY;
        int classId = 0;
        for (int c = 0; c < YOLO80_CLASS_COUNT; ++c) {
            int k = 4 + c;
            float clsScore = detectionsData[k * NUM_BOXES + j];
            if (clsScore > maxClsScore) {
                maxClsScore = clsScore;
                classId = c;
            }
        }

        if (maxClsScore < confThres) {
            continue;
        }

        BBox box;
        box.x1 = cx - w / HALF_VALUE;
        box.y1 = cy - h / HALF_VALUE;
        box.x2 = cx + w / HALF_VALUE;
        box.y2 = cy + h / HALF_VALUE;
        box.score = maxClsScore;
        box.classId = classId;
        box.cocoClassId = -1;

        for (int k = MASK_COEFF_START_IDX; k < BOX_DIM; ++k) {
            box.maskCoeffs.push_back(detectionsData[k * NUM_BOXES + j]);
        }

        boxes.push_back(box);
    }
    return boxes;
}

}  // namespace

int32_t Yolo11sSegProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<Yolo11sSegParam&>(tmp);

    LOG(INFO) << "Processing " << fileList.size() << " images...";

    std::vector<int> imgSize = { cfgParam.targetWidth, cfgParam.targetHeight };
    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        cv::Mat im0 = cv::imread(imgPath);
        if (im0.empty()) {
            LOG(ERROR) << "Read image failed: " << imgPath;
            return FAILED;
        }
        cfgParam.srcImgWidth = im0.cols;
        cfgParam.srcImgHeight = im0.rows;

        // 应用 letterbox
        cv::Mat processed = Letterbox(im0, cv::Size(imgSize[0], imgSize[1]), false);

        // BGR 到 RGB
        cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);

        cv::Mat chwImg = HwcToChw(processed);
        if (!chwImg.isContinuous()) {
            chwImg = chwImg.clone();
        }

        if (cfgParam.platformType == SVP_NNN) {
            // SVP：输入保持 U8 CHW，归一化交由 AIPP(insert_op.cfg) 硬件完成
            ReadImgToBufDpico(chwImg, inDescs[i], inBufs[i]);
        } else {
            // NNN：C++ 侧归一化后转 FP16（对应 atc --input_fp16_nodes="images"）
            cv::Mat doubleTemp;
            chwImg.convertTo(doubleTemp, CV_64FC3);
            doubleTemp /= PIXEL_NORMALIZE_FACTOR;
            doubleTemp.convertTo(chwImg, CV_32FC3);

            ReadImgFileToBuf(chwImg, inDescs[i], inBufs[i]);
        }
        LOG(INFO) << "read end: " << imgPath;
    }

    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t Yolo11sSegProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(INFO) << "====== Start Postprocessing ======";

    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<Yolo11sSegParam&>(tmp);

    if (fileList.size() * OUTPUT_TENSORS != tensorBufs.size()) {
        LOG(ERROR) << "Mismatch between file count and output buffers";
        return FAILED;
    }

    const std::string& imgPath = fileList[0];
    std::string fileName = GetFileName(imgPath);
    PostProcParam tmpParam;

    tmpParam.detBufIdx = 0;
    tmpParam.protoBufIdx = 1;
    // 按输出 tensor 的 size 区分 detection(116*8400) 与 proto(32*160*160)：
    // 两引擎输出顺序可能不同，但 detection 张量 size 恒大于 proto，据此可靠识别。
    if (tensorBufs[tmpParam.protoBufIdx].size > tensorBufs[tmpParam.detBufIdx].size) {
        tmpParam.detBufIdx = 1;
        tmpParam.protoBufIdx = 0;
    }
    std::vector<float> detectionsPreds;
    std::vector<float> protosPreds;
    tmpParam.detectionsData = GetOutDataAsFP32(tensorBufs[tmpParam.detBufIdx], tensorDescs[tmpParam.detBufIdx],
        detectionsPreds);
    tmpParam.protosData = GetOutDataAsFP32(tensorBufs[tmpParam.protoBufIdx], tensorDescs[tmpParam.protoBufIdx],
        protosPreds);

    if (!tmpParam.detectionsData || !tmpParam.protosData) {
        LOG(WARNING) << "Null output buffer";
        return FAILED;
    }

    vector<BBox> boxes = GetBBox(tmpParam.detectionsData, cfgParam.confThres);
    LOG(INFO) << "Boxes before NMS: " << boxes.size();
    vector<BBox> nmsResult = BatchedNMS(boxes, cfgParam.nmsThres);
    LOG(INFO) << "Boxes after NMS: " << nmsResult.size();

    CalculateScaleAndPad(cfgParam.srcImgHeight, cfgParam.srcImgWidth, cfgParam.targetWidth, cfgParam.targetHeight,
        tmpParam);
    ScaleBoxes(nmsResult, cfgParam.srcImgWidth, cfgParam.srcImgHeight, tmpParam);
    const size_t cocoSize = Yolo80ToCoco90.size();
    for (auto& box : nmsResult) {
        if (box.classId >= 0 && static_cast<size_t>(box.classId) < cocoSize) {
            box.cocoClassId = Yolo80ToCoco90[box.classId];
        } else {
            box.cocoClassId = -1;
        }
    }
    SaveResult(tensorBufs, nmsResult, cfgParam, tmpParam, fileName);

    LOG(INFO) << "====== Postprocessing Completed ======";
    return SUCCESS;
}

int32_t Yolo11sSegProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t Yolo11sSegProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

}  // namespace Infer
