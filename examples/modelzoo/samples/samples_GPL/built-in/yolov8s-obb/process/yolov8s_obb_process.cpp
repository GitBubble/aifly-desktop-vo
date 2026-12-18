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

#include "yolov8s_obb_process.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>
#include <opencv2/opencv.hpp>
#include <sstream>

namespace Infer {
namespace {
std::string GetStemName(const std::string &path);
#ifdef CV610_DIRECT_TSV
constexpr std::size_t CV610_CHANNELS = 20;
constexpr std::size_t CV610_CANDIDATES = 21504;
constexpr std::size_t CV610_ELEMENTS = CV610_CHANNELS * CV610_CANDIDATES;
constexpr std::size_t CV610_EXPECTED_BYTES = CV610_ELEMENTS * sizeof(float);
constexpr std::size_t CV610_MAX_NMS = 30000;
constexpr std::size_t CV610_MAX_DETECTIONS = 300;
constexpr int CV610_TSV_PRECISION = 9;
constexpr int CV610_CLASS_COUNT = 15;
constexpr int CV610_CLASS_START_CHANNEL = 4;
constexpr std::size_t CV610_CENTER_X_CHANNEL = 0;
constexpr std::size_t CV610_CENTER_Y_CHANNEL = 1;
constexpr std::size_t CV610_WIDTH_CHANNEL = 2;
constexpr std::size_t CV610_HEIGHT_CHANNEL = 3;
constexpr std::size_t CV610_ANGLE_CHANNEL = 19;
constexpr std::size_t CV610_OUTPUT_DIMENSIONS = 3;
constexpr std::size_t CV610_BATCH_SIZE = 1;
constexpr std::size_t CV610_BATCH_DIMENSION = 0;
constexpr std::size_t CV610_CHANNEL_DIMENSION = 1;
constexpr std::size_t CV610_CANDIDATE_DIMENSION = 2;
constexpr std::size_t CV610_OUTPUT_BITS = 32;
constexpr int CV610_INPUT_WIDTH = 1024;
constexpr int CV610_INPUT_HEIGHT = 1024;
constexpr float CV610_CONFIDENCE_THRESHOLD = 0.01f;
constexpr float CV610_IOU_THRESHOLD = 0.7f;
constexpr float CV610_THRESHOLD_TOLERANCE = 1e-7f;

struct Cv610Detection {
    float cx;
    float cy;
    float width;
    float height;
    float angle;
    float score;
    int classId;
    std::size_t ordinal;
};

struct Cv610Covariance {
    float xx;
    float yy;
    float xy;
};

Cv610Covariance GetCv610Covariance(const Cv610Detection &box)
{
    const float widthVar = box.width * box.width / 12.0f;
    const float heightVar = box.height * box.height / 12.0f;
    const float cosine = std::cos(box.angle);
    const float sine = std::sin(box.angle);
    return {widthVar * cosine * cosine + heightVar * sine * sine,
        widthVar * sine * sine + heightVar * cosine * cosine,
        (widthVar - heightVar) * cosine * sine};
}

float Cv610ProbIoU(const Cv610Detection &first, const Cv610Detection &second)
{
    const Cv610Covariance firstCov = GetCv610Covariance(first);
    const Cv610Covariance secondCov = GetCv610Covariance(second);
    const float dx = first.cx - second.cx;
    const float dy = first.cy - second.cy;
    const float sumXx = firstCov.xx + secondCov.xx;
    const float sumYy = firstCov.yy + secondCov.yy;
    const float sumXy = firstCov.xy + secondCov.xy;
    const float denominator = sumXx * sumYy - sumXy * sumXy + 1e-7f;
    const float term1 = ((sumXx * dy * dy + sumYy * dx * dx) / denominator) * 0.25f;
    const float term2 = (sumXy * (-dx) * dy / denominator) * 0.5f;
    const float firstDet = std::max(0.0f,
        firstCov.xx * firstCov.yy - firstCov.xy * firstCov.xy);
    const float secondDet = std::max(0.0f,
        secondCov.xx * secondCov.yy - secondCov.xy * secondCov.xy);
    const float term3 = 0.5f * std::log(denominator /
        (4.0f * std::sqrt(firstDet * secondDet) + 1e-7f) + 1e-7f);
    const float distance = std::max(1e-7f, std::min(100.0f, term1 + term2 + term3));
    const float hellinger = std::sqrt(1.0f - std::exp(-distance) + 1e-7f);
    return 1.0f - hellinger;
}

bool IsValidCv610Box(const float *rawData, std::size_t candidate, Cv610Detection &box)
{
    box.cx = rawData[CV610_CENTER_X_CHANNEL * CV610_CANDIDATES + candidate];
    box.cy = rawData[CV610_CENTER_Y_CHANNEL * CV610_CANDIDATES + candidate];
    box.width = rawData[CV610_WIDTH_CHANNEL * CV610_CANDIDATES + candidate];
    box.height = rawData[CV610_HEIGHT_CHANNEL * CV610_CANDIDATES + candidate];
    box.angle = rawData[CV610_ANGLE_CHANNEL * CV610_CANDIDATES + candidate];
    return std::isfinite(box.cx) && std::isfinite(box.cy) &&
        std::isfinite(box.width) && std::isfinite(box.height) && std::isfinite(box.angle);
}

bool DecodeCv610Candidates(const float *rawData, float confidenceThreshold,
    std::vector<Cv610Detection> &detections)
{
    detections.clear();
    detections.reserve(CV610_CANDIDATES);
    for (std::size_t candidate = 0; candidate < CV610_CANDIDATES; ++candidate) {
        Cv610Detection box{};
        if (!IsValidCv610Box(rawData, candidate, box)) return false;
        for (int classId = 0; classId < CV610_CLASS_COUNT; ++classId) {
            const float score = rawData[(CV610_CLASS_START_CHANNEL + classId) * CV610_CANDIDATES + candidate];
            if (!std::isfinite(score)) return false;
            if (score > confidenceThreshold) {
                box.score = score;
                box.classId = classId;
                box.ordinal = candidate * CV610_CLASS_COUNT + static_cast<std::size_t>(classId);
                detections.push_back(box);
            }
        }
    }
    return true;
}

bool IsHigherCv610Score(const Cv610Detection &first, const Cv610Detection &second)
{
    if (first.score != second.score) return first.score > second.score;
    return first.ordinal < second.ordinal;
}

void ApplyCv610Nms(float iouThreshold, std::vector<Cv610Detection> &detections)
{
    if (detections.size() > CV610_MAX_NMS) {
        std::stable_sort(detections.begin(), detections.end(), IsHigherCv610Score);
        detections.resize(CV610_MAX_NMS);
    }
    std::stable_sort(detections.begin(), detections.end(), IsHigherCv610Score);
    std::vector<Cv610Detection> kept;
    kept.reserve(std::min(detections.size(), CV610_MAX_DETECTIONS));
    for (std::size_t index = 0; index < detections.size(); ++index) {
        bool suppressed = false;
        for (std::size_t prior = 0; prior < index; ++prior) {
            if (detections[prior].classId == detections[index].classId &&
                Cv610ProbIoU(detections[prior], detections[index]) >= iouThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(detections[index]);
            if (kept.size() == CV610_MAX_DETECTIONS) break;
        }
    }
    detections.swap(kept);
}

bool DecodeCv610Output(const float *rawData, std::size_t elementCount,
    float confidenceThreshold, float iouThreshold, std::vector<Cv610Detection> &detections)
{
    if (rawData == nullptr || elementCount != CV610_ELEMENTS) {
        LOG(ERROR) << "invalid CV610 output tensor size, expected " << CV610_EXPECTED_BYTES
            << " bytes, got " << elementCount * sizeof(float);
        return false;
    }
    if (!DecodeCv610Candidates(rawData, confidenceThreshold, detections)) {
        LOG(ERROR) << "CV610 output tensor contains non-finite values";
        return false;
    }
    ApplyCv610Nms(iouThreshold, detections);
    return true;
}

bool SaveCv610Tsv(const std::vector<Cv610Detection> &detections, const std::string &path)
{
    std::ofstream output(path);
    if (!output.is_open()) {
        LOG(ERROR) << "failed to open CV610 TSV output: " << path;
        return false;
    }
    output << std::fixed << std::setprecision(CV610_TSV_PRECISION);
    output << "# cx\tcy\tw\th\tangle\tscore\tclass_id\n";
    for (const auto &detection : detections) {
        output << detection.cx << '\t' << detection.cy << '\t'
            << detection.width << '\t' << detection.height << '\t'
            << detection.angle << '\t' << detection.score << '\t'
            << detection.classId << '\n';
    }
    output.close();
    if (output.fail()) {
        LOG(ERROR) << "failed to write CV610 TSV output: " << path;
        return false;
    }
    return true;
}

bool IsValidCv610Tensor(const std::vector<std::string> &fileLists,
    const std::vector<TensorBuf> &inBufs, const std::vector<TensorDesc> &descs)
{
    if (fileLists.size() != CV610_BATCH_SIZE || inBufs.size() != CV610_BATCH_SIZE ||
        descs.size() != CV610_BATCH_SIZE) return false;
    const TensorDesc &outputDesc = descs[0];
    return outputDesc.dimCount == CV610_OUTPUT_DIMENSIONS &&
        outputDesc.dims[CV610_BATCH_DIMENSION] == CV610_BATCH_SIZE &&
        outputDesc.dims[CV610_CHANNEL_DIMENSION] == CV610_CHANNELS &&
        outputDesc.dims[CV610_CANDIDATE_DIMENSION] == CV610_CANDIDATES &&
        outputDesc.type == TENSOR_TYPE_FLOAT && outputDesc.typeSize == CV610_OUTPUT_BITS &&
        inBufs[0].size == CV610_EXPECTED_BYTES &&
        inBufs[0].stride == CV610_CANDIDATES * sizeof(float);
}

bool IsValidCv610Config(const Yolov8sObbParam &cfgParam)
{
    return cfgParam.targetWidth == CV610_INPUT_WIDTH &&
        cfgParam.targetHeight == CV610_INPUT_HEIGHT &&
        std::isfinite(cfgParam.confThres) && std::isfinite(cfgParam.nmsThres) &&
        std::abs(cfgParam.confThres - CV610_CONFIDENCE_THRESHOLD) <= CV610_THRESHOLD_TOLERANCE &&
        std::abs(cfgParam.nmsThres - CV610_IOU_THRESHOLD) <= CV610_THRESHOLD_TOLERANCE &&
        !cfgParam.saveTsv.empty();
}

int32_t ProcessCv610Tsv(const std::vector<std::string> &fileLists,
    std::vector<TensorBuf> &inBufs, const Yolov8sObbParam &cfgParam)
{
    const float *rawData = static_cast<const float *>(inBufs[0].GetRawPtr());
    const std::size_t elemCount = inBufs[0].size / sizeof(float);
    std::vector<Cv610Detection> detections;
    if (!DecodeCv610Output(rawData, elemCount, cfgParam.confThres,
        cfgParam.nmsThres, detections) || !CreateDirectoryRecursive(cfgParam.saveTsv)) return FAILED;
    const std::string tsvPath = cfgParam.saveTsv + "/" + GetStemName(fileLists[0]) + ".tsv";
    if (!SaveCv610Tsv(detections, tsvPath)) return FAILED;
    LOG(INFO) << "yolov8s-obb CV610 postprocess finished, " << fileLists[0]
        << ", detections: " << detections.size() << ", TSV: " << tsvPath;
    return SUCCESS;
}
#endif
constexpr int BYTE_BIT_NUM = 8;
constexpr int CHANNEL_COUNT = 3;
constexpr int DOTA_CLASS_COUNT = 15;
constexpr int BOX_DIM_OBB = 5;
constexpr int NUM_ATTRS = BOX_DIM_OBB + DOTA_CLASS_COUNT;
constexpr int NUM_BOXES = 21504;
constexpr int BOX_CX_IDX = 0;
constexpr int BOX_CY_IDX = 1;
constexpr int BOX_W_IDX = 2;
constexpr int BOX_H_IDX = 3;
constexpr int BOX_CLS_START_IDX = 4;
constexpr int BOX_ANGLE_IDX = 19;
constexpr float PIXEL_NORMALIZE_FACTOR = 255.0;
constexpr float MIN_VALUE = 0.0f;
constexpr float HALF_VALUE = 2.0f;
constexpr float PI = 3.14159265358979323846f;
constexpr float RADIAN_TO_DEGREE = 180.0f;
constexpr float AREA_RATIO_LIMIT = 100.0f;
constexpr float DISTANCE_FACTOR = 2.0f;
constexpr float LETTERBOX_EPSILON = 0.1f;
constexpr int LETTERBOX_PAD_VALUE = 114;
constexpr double LETTERBOX_HALF = 2.0;
constexpr float DOTA_TXT_PRECISION = 2;
constexpr int DOTA_CORNER_COUNT = 4;
constexpr int CORNER_FIRST_IDX = 0;
constexpr int CORNER_SECOND_IDX = 1;
constexpr int CORNER_THIRD_IDX = 2;
constexpr int CORNER_FOURTH_IDX = 3;
constexpr int LETTERBOX_PAD_DIVISOR = 2;
constexpr size_t TXT_RESERVE_PER_BOX = 128;

const std::vector<std::string> DOTA_CLASS_NAMES = {
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge", "large-vehicle",
    "small-vehicle", "helicopter", "roundabout", "soccer-ball-field", "swimming-pool"
};

struct OBBBox {
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float angle = 0.0f;
    float score = 0.0f;
    int classId = 0;
    std::string className;
};

struct ScaleParam {
    float scale = 1.0f;
    int padWidth = 0;
    int padHeight = 0;
};

std::string GetStemName(const std::string& path)
{
    const size_t slash = path.find_last_of("/\\");
    const size_t start = (slash == std::string::npos) ? 0 : slash + 1;
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || dot <= start) {
        return path.substr(start);
    }
    return path.substr(start, dot - start);
}

bool Letterbox(const cv::Mat& src, cv::Mat& dst, int targetWidth, int targetHeight)
{
    if (src.empty() || src.cols <= 0 || src.rows <= 0) {
        return false;
    }
    const double ratio = std::min(static_cast<double>(targetWidth) / src.cols,
        static_cast<double>(targetHeight) / src.rows);
    const int unpadWidth = static_cast<int>(std::round(src.cols * ratio));
    const int unpadHeight = static_cast<int>(std::round(src.rows * ratio));
    if (unpadWidth <= 0 || unpadHeight <= 0 || unpadWidth > targetWidth || unpadHeight > targetHeight) {
        return false;
    }

    cv::Mat resized;
    if (src.cols != unpadWidth || src.rows != unpadHeight) {
        cv::resize(src, resized, cv::Size(unpadWidth, unpadHeight), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = src.clone();
    }

    const double padWidth = static_cast<double>(targetWidth - unpadWidth) / LETTERBOX_HALF;
    const double padHeight = static_cast<double>(targetHeight - unpadHeight) / LETTERBOX_HALF;
    const int top = static_cast<int>(std::round(padHeight - LETTERBOX_EPSILON));
    const int bottom = static_cast<int>(std::round(padHeight + LETTERBOX_EPSILON));
    const int left = static_cast<int>(std::round(padWidth - LETTERBOX_EPSILON));
    const int right = static_cast<int>(std::round(padWidth + LETTERBOX_EPSILON));
    cv::copyMakeBorder(resized, dst, top, bottom, left, right, cv::BORDER_CONSTANT,
        cv::Scalar(LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE));
    return dst.cols == targetWidth && dst.rows == targetHeight;
}

bool ConvertToNchwFloat(const cv::Mat& bgrImage, int targetWidth, int targetHeight,
    std::vector<float>& output)
{
    cv::Mat padded;
    if (!Letterbox(bgrImage, padded, targetWidth, targetHeight)) {
        return false;
    }
    if (padded.type() != CV_8UC3) {
        LOG(ERROR) << "unexpected padded image type: " << padded.type();
        return false;
    }

    cv::Mat rgbImage;
    cv::cvtColor(padded, rgbImage, cv::COLOR_BGR2RGB);

    const size_t planeSize = static_cast<size_t>(targetWidth) * targetHeight;
    output.assign(static_cast<size_t>(CHANNEL_COUNT) * planeSize, 0.0f);

    for (int y = 0; y < targetHeight; ++y) {
        const cv::Vec3b* row = rgbImage.ptr<cv::Vec3b>(y);
        if (row == nullptr) {
            return false;
        }
        const size_t offset = static_cast<size_t>(y) * targetWidth;
        for (int x = 0; x < targetWidth; ++x) {
            for (int c = 0; c < CHANNEL_COUNT; ++c) {
                // 与原始实现保持一致：先转 double 除法再转 float，保证逐字节等价
                output[static_cast<size_t>(c) * planeSize + offset + x] =
                    static_cast<float>(static_cast<double>(row[x][c]) / PIXEL_NORMALIZE_FACTOR);
            }
        }
    }
    return true;
}

bool CopyToTensor(const std::vector<float>& inputData, const TensorDesc& desc, TensorBuf& tensorBuf)
{
    if (tensorBuf.GetRawPtr() == nullptr) {
        LOG(ERROR) << "input tensor buffer is null";
        return false;
    }
    const size_t expectedBytes = inputData.size() * sizeof(float);
    if (tensorBuf.size < expectedBytes) {
        LOG(ERROR) << "input tensor buffer too small: " << tensorBuf.size << " < " << expectedBytes;
        return false;
    }
    if (desc.defaultStride == 0) {
        std::memcpy(tensorBuf.GetRawPtr(), inputData.data(), expectedBytes);
        return true;
    }

    const size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
    if (dataSize == 0) {
        LOG(ERROR) << "invalid tensor type size: " << desc.typeSize;
        return false;
    }
    const size_t strideElemNum = tensorBuf.stride / dataSize;
    if (strideElemNum == 0) {
        LOG(ERROR) << "invalid tensor stride: " << tensorBuf.stride;
        return false;
    }
    if (desc.dimCount == 0) {
        LOG(ERROR) << "invalid tensor dim count";
        return false;
    }
    int64_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; ++loop) {
        loopTimes *= static_cast<int64_t>(desc.dims[loop]);
    }
    const int64_t width = static_cast<int64_t>(desc.dims[desc.dimCount - 1]);
    const int64_t srcRows = static_cast<int64_t>(inputData.size()) / width;
    if (loopTimes != srcRows) {
        LOG(ERROR) << "tensor rows mismatch: " << loopTimes << " != " << srcRows;
        return false;
    }
    const size_t rowBytes = static_cast<size_t>(width) * dataSize;
    for (int64_t loop = 0; loop < loopTimes; ++loop) {
        auto* destPtr = static_cast<uint8_t*>(tensorBuf.GetRawPtr()) + loop * tensorBuf.stride;
        const auto* srcPtr = reinterpret_cast<const uint8_t*>(inputData.data()) + loop * rowBytes;
        std::memcpy(destPtr, srcPtr, rowBytes);
    }
    return true;
}

std::vector<cv::Point2f> GetCorners(const OBBBox& box)
{
    std::vector<cv::Point2f> corners(DOTA_CORNER_COUNT);
    const float cosVal = std::cos(box.angle);
    const float sinVal = std::sin(box.angle);
    const float w2 = box.w / HALF_VALUE;
    const float h2 = box.h / HALF_VALUE;
    corners[CORNER_FIRST_IDX] = cv::Point2f(-w2, -h2);
    corners[CORNER_SECOND_IDX] = cv::Point2f(w2, -h2);
    corners[CORNER_THIRD_IDX] = cv::Point2f(w2, h2);
    corners[CORNER_FOURTH_IDX] = cv::Point2f(-w2, h2);
    for (auto& corner : corners) {
        const float xNew = corner.x * cosVal - corner.y * sinVal + box.cx;
        const float yNew = corner.x * sinVal + corner.y * cosVal + box.cy;
        corner.x = xNew;
        corner.y = yNew;
    }
    return corners;
}

float CalculateOBBiou(const OBBBox& box1, const OBBBox& box2)
{
    const float area1 = box1.w * box1.h;
    const float area2 = box2.w * box2.h;
    if (std::max(area1, area2) / std::min(area1, area2) > AREA_RATIO_LIMIT) {
        return 0.0f;
    }
    const cv::RotatedRect rotRect1(cv::Point2f(box1.cx, box1.cy), cv::Size2f(box1.w, box1.h),
        box1.angle * RADIAN_TO_DEGREE / PI);
    const cv::RotatedRect rotRect2(cv::Point2f(box2.cx, box2.cy), cv::Size2f(box2.w, box2.h),
        box2.angle * RADIAN_TO_DEGREE / PI);
    std::vector<cv::Point2f> intersection;
    cv::rotatedRectangleIntersection(rotRect1, rotRect2, intersection);
    if (intersection.empty() || intersection.size() < DOTA_CORNER_COUNT - 1) {
        return 0.0f;
    }
    const float interArea = cv::contourArea(intersection);
    if (interArea <= MIN_VALUE) {
        return 0.0f;
    }
    const float unionArea = area1 + area2 - interArea;
    return unionArea > MIN_VALUE ? interArea / unionArea : MIN_VALUE;
}

std::vector<OBBBox> BatchedNMS(std::vector<OBBBox>& boxes, float iouThres)
{
    if (boxes.empty()) {
        return {};
    }
    std::map<int, std::vector<OBBBox>> classBoxes;
    for (auto& box : boxes) {
        classBoxes[box.classId].push_back(box);
    }
    std::vector<OBBBox> nmsResult;
    for (auto& clsPair : classBoxes) {
        std::vector<OBBBox>& clsBoxes = clsPair.second;
        std::sort(clsBoxes.begin(), clsBoxes.end(), [](const OBBBox& a, const OBBBox& b) {
            return a.score > b.score;
        });
        std::vector<bool> keep(clsBoxes.size(), true);
        for (size_t i = 0; i < clsBoxes.size(); ++i) {
            if (!keep[i]) {
                continue;
            }
            nmsResult.push_back(clsBoxes[i]);
            const OBBBox& boxI = clsBoxes[i];
            for (size_t j = i + 1; j < clsBoxes.size(); ++j) {
                if (!keep[j]) {
                    continue;
                }
                const OBBBox& boxJ = clsBoxes[j];
                const float dx = boxI.cx - boxJ.cx;
                const float dy = boxI.cy - boxJ.cy;
                const float distance = std::sqrt(dx * dx + dy * dy);
                const float maxDiag = std::max(std::sqrt(boxI.w * boxI.w + boxI.h * boxI.h),
                    std::sqrt(boxJ.w * boxJ.w + boxJ.h * boxJ.h));
                if (distance > maxDiag * DISTANCE_FACTOR) {
                    continue;
                }
                const float iou = CalculateOBBiou(boxI, boxJ);
                if (iou > iouThres) {
                    keep[j] = false;
                }
            }
        }
    }
    return nmsResult;
}

ScaleParam CalculateScaleAndPad(int originalHeight, int originalWidth, int targetWidth, int targetHeight)
{
    ScaleParam sp;
    if (originalWidth <= 0 || originalHeight <= 0) {
        return sp;
    }
    const float fWidth = static_cast<float>(originalWidth);
    const float fHeight = static_cast<float>(originalHeight);
    if (fWidth == 0.0f || fHeight == 0.0f) {
        return sp;
    }
    sp.scale = std::min(static_cast<float>(targetWidth) / fWidth,
        static_cast<float>(targetHeight) / fHeight);
    // 与原始实现保持一致：先对缩放后尺寸取整，再做整数除法求 pad
    const int resizedWidth = static_cast<int>(originalWidth * sp.scale);
    const int resizedHeight = static_cast<int>(originalHeight * sp.scale);
    sp.padWidth = (targetWidth - resizedWidth) / LETTERBOX_PAD_DIVISOR;
    sp.padHeight = (targetHeight - resizedHeight) / LETTERBOX_PAD_DIVISOR;
    return sp;
}

void ScaleBoxes(std::vector<OBBBox>& boxes, int originalWidth, int originalHeight,
    const ScaleParam& sp)
{
    if (sp.scale <= MIN_VALUE) {
        return;
    }
    for (auto& box : boxes) {
        box.cx = (box.cx - sp.padWidth) / sp.scale;
        box.cy = (box.cy - sp.padHeight) / sp.scale;
        box.w = box.w / sp.scale;
        box.h = box.h / sp.scale;
        box.cx = std::max(MIN_VALUE, std::min(box.cx, static_cast<float>(originalWidth)));
        box.cy = std::max(MIN_VALUE, std::min(box.cy, static_cast<float>(originalHeight)));
        box.w = std::max(1.0f, std::min(box.w, static_cast<float>(originalWidth)));
        box.h = std::max(1.0f, std::min(box.h, static_cast<float>(originalHeight)));
    }
}

void SortResults(std::vector<OBBBox>& results)
{
    std::sort(results.begin(), results.end(), [](const OBBBox& a, const OBBBox& b) {
        if (a.classId != b.classId) {
            return a.classId < b.classId;
        }
        if (a.score == b.score) {
            return a.cx < b.cx;
        }
        return a.score > b.score;
    });
}

bool ParseBoxes(const float* rawData, size_t elemCount, float confThres, std::vector<OBBBox>& boxes)
{
    if (rawData == nullptr) {
        LOG(ERROR) << "output tensor data is null";
        return false;
    }
    const size_t expectedElemCount = static_cast<size_t>(NUM_BOXES) * NUM_ATTRS;
    if (elemCount != expectedElemCount) {
        LOG(ERROR) << "output element count mismatch, expect " << expectedElemCount
            << ", actual " << elemCount;
        return false;
    }
    boxes.clear();
    for (int boxIdx = 0; boxIdx < NUM_BOXES; ++boxIdx) {
        const float cx = rawData[BOX_CX_IDX * NUM_BOXES + boxIdx];
        const float cy = rawData[BOX_CY_IDX * NUM_BOXES + boxIdx];
        const float w = rawData[BOX_W_IDX * NUM_BOXES + boxIdx];
        const float h = rawData[BOX_H_IDX * NUM_BOXES + boxIdx];
        const float angle = rawData[BOX_ANGLE_IDX * NUM_BOXES + boxIdx];
        int classId = 0;
        float maxClsScore = MIN_VALUE;
        for (int c = 0; c < DOTA_CLASS_COUNT; ++c) {
            const float clsScore = rawData[(BOX_CLS_START_IDX + c) * NUM_BOXES + boxIdx];
            if (clsScore > maxClsScore) {
                maxClsScore = clsScore;
                classId = c;
            }
        }
        if (maxClsScore < confThres) {
            continue;
        }
        OBBBox box;
        box.cx = cx;
        box.cy = cy;
        box.w = w;
        box.h = h;
        box.angle = angle;
        box.score = maxClsScore;
        box.classId = classId;
        box.className = DOTA_CLASS_NAMES[classId];
        boxes.push_back(box);
    }
    return true;
}

bool SaveResultBin(const TensorBuf& outBuf, const std::string& name, const std::string& saveBin)
{
    if (saveBin.empty()) {
        return true;
    }
    if (!CreateDirectoryRecursive(saveBin)) {
        LOG(ERROR) << "failed to create bin directory: " << saveBin;
        return false;
    }
    const std::string binPath = saveBin + "/" + name + "_output_0.bin";
    std::ofstream binFile(binPath, std::ios::binary);
    if (!binFile.is_open()) {
        LOG(ERROR) << "failed to open bin file: " << binPath;
        return false;
    }
    binFile.write(static_cast<const char*>(outBuf.GetRawPtr()),
        static_cast<std::streamsize>(outBuf.size));
    binFile.close();
    if (binFile.fail()) {
        LOG(ERROR) << "failed to write bin file: " << binPath;
        return false;
    }
    return true;
}

bool SaveResultTxt(const std::vector<OBBBox>& sortedResult, const std::string& name,
    const std::string& saveTxt)
{
    if (saveTxt.empty()) {
        return true;
    }
    if (!CreateDirectoryRecursive(saveTxt)) {
        LOG(ERROR) << "failed to create txt directory: " << saveTxt;
        return false;
    }
    const std::string txtPath = saveTxt + "/" + name + ".txt";
    std::string txtBuffer;
    txtBuffer.reserve(sortedResult.size() * TXT_RESERVE_PER_BOX);
    for (const auto& box : sortedResult) {
        const auto corners = GetCorners(box);
        std::ostringstream lineStream;
        lineStream.precision(DOTA_TXT_PRECISION);
        lineStream << std::fixed;
        for (const auto& corner : corners) {
            lineStream << corner.x << " " << corner.y << " ";
        }
        lineStream << box.className << " " << box.score << "\n";
        txtBuffer += lineStream.str();
    }
    std::ofstream txtFile(txtPath);
    if (!txtFile.is_open()) {
        LOG(ERROR) << "failed to open txt file: " << txtPath;
        return false;
    }
    if (!txtBuffer.empty()) {
        txtFile.write(txtBuffer.data(), static_cast<std::streamsize>(txtBuffer.size()));
    }
    txtFile.close();
    if (txtFile.fail()) {
        LOG(ERROR) << "failed to write txt file: " << txtPath;
        return false;
    }
    return true;
}
} // namespace

Yolov8sObbParam* Yolov8sObbProcess::GetProcessParam(std::optional<std::reference_wrapper<std::any>> param)
{
    if (!param.has_value()) {
        LOG(ERROR) << "process param is empty";
        return nullptr;
    }
    try {
        return &std::any_cast<Yolov8sObbParam&>(param->get());
    } catch (const std::bad_any_cast& e) {
        LOG(ERROR) << "process param type mismatch: " << e.what();
        return nullptr;
    }
}

int32_t Yolov8sObbProcess::PreProcess(std::vector<std::string>& fileLists,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& descs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.empty() || outBufs.empty() || descs.empty()) {
        LOG(ERROR) << "invalid empty preprocess input";
        return FAILED;
    }
    if (outBufs.size() < fileLists.size() || descs.size() < fileLists.size()) {
        LOG(ERROR) << "tensor buffer count is less than image count";
        return FAILED;
    }
    auto* cfgParam = GetProcessParam(param);
    if (cfgParam == nullptr) {
        return FAILED;
    }

    for (size_t i = 0; i < fileLists.size(); ++i) {
        const std::string& imgPath = fileLists[i];
        cv::Mat image = cv::imread(imgPath, cv::IMREAD_COLOR);
        if (image.empty()) {
            LOG(ERROR) << "failed to read image: " << imgPath;
            return FAILED;
        }
        cfgParam->srcImgWidth = image.cols;
        cfgParam->srcImgHeight = image.rows;

        std::vector<float> inputData;
        if (!ConvertToNchwFloat(image, cfgParam->targetWidth, cfgParam->targetHeight, inputData)) {
            LOG(ERROR) << "failed to preprocess image: " << imgPath;
            return FAILED;
        }
        if (!CopyToTensor(inputData, descs[i], outBufs[i])) {
            LOG(ERROR) << "failed to copy input tensor, image: " << imgPath;
            return FAILED;
        }
    }
    return SUCCESS;
}

int32_t ProcessLegacyPostprocess(std::vector<std::string> &fileLists,
    std::vector<TensorBuf> &inBufs, const Yolov8sObbParam &cfgParam,
    const float *rawData, std::size_t elemCount)
{
    std::vector<OBBBox> boxes;
    if (!ParseBoxes(rawData, elemCount, cfgParam.confThres, boxes)) return FAILED;
    std::vector<OBBBox> nmsResult = BatchedNMS(boxes, cfgParam.nmsThres);
    const ScaleParam sp = CalculateScaleAndPad(cfgParam.srcImgHeight, cfgParam.srcImgWidth,
        cfgParam.targetWidth, cfgParam.targetHeight);
    ScaleBoxes(nmsResult, cfgParam.srcImgWidth, cfgParam.srcImgHeight, sp);
    SortResults(nmsResult);
    const std::string resultName = GetStemName(fileLists[0]);
    if (!SaveResultBin(inBufs[0], resultName, cfgParam.saveBin) ||
        !SaveResultTxt(nmsResult, resultName, cfgParam.saveTxt)) return FAILED;
    LOG(INFO) << "yolov8s-obb postprocess finished, " << fileLists[0]
        << ", detections: " << nmsResult.size();
    return SUCCESS;
}

int32_t Yolov8sObbProcess::PostProcess(std::vector<std::string>& fileLists,
    std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& descs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.empty() || inBufs.empty() || descs.empty()) {
        LOG(ERROR) << "invalid empty postprocess input";
        return FAILED;
    }
    auto* cfgParam = GetProcessParam(param);
    if (cfgParam == nullptr) {
        return FAILED;
    }
    if (inBufs[0].GetRawPtr() == nullptr) {
        LOG(ERROR) << "output tensor buffer is null";
        return FAILED;
    }

    const float *rawData = static_cast<const float *>(inBufs[0].GetRawPtr());
    const std::size_t elemCount = inBufs[0].size / sizeof(float);

#ifdef CV610_DIRECT_TSV
    if (!IsValidCv610Tensor(fileLists, inBufs, descs)) {
        LOG(ERROR) << "CV610 requires contiguous FP32 [1,20,21504] output, batch size 1";
        return FAILED;
    }
    if (!IsValidCv610Config(*cfgParam)) {
        LOG(ERROR) << "CV610 TSV evaluation requires 1024x1024, conf=0.01, iou=0.7 "
            << "and a nonempty save_result_tsv directory (max_det=300)";
        return FAILED;
    }
    return ProcessCv610Tsv(fileLists, inBufs, *cfgParam);
#else
    return ProcessLegacyPostprocess(fileLists, inBufs, *cfgParam, rawData, elemCount);
#endif
}

int32_t Yolov8sObbProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    (void)inBufs;
    (void)inDescs;
    (void)outBufs;
    (void)outDescs;
    (void)param;
    LOG(ERROR) << "tensor based preprocess is not implemented";
    return FAILED;
}

int32_t Yolov8sObbProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    (void)inBufs;
    (void)inDescs;
    (void)outBufs;
    (void)outDescs;
    (void)param;
    LOG(ERROR) << "tensor based postprocess is not implemented";
    return FAILED;
}
} // namespace Infer
