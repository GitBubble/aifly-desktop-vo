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

#include "yolov9s_process.h"

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace Infer {

constexpr int BYTE_BIT_NUM = 8;
constexpr int FP16_BIT_NUM = 16;
constexpr int FP32_BIT_NUM = 32;
constexpr float PIXEL_NORMALIZE_FACTOR = 255.0f;
constexpr int CHANNEL_COUNT = 3;
constexpr int PAD_COLOR_VAL = 114;
constexpr mode_t DIR_MODE = 0777;
constexpr mode_t FILE_MODE = 0666;

constexpr int NUM_CLASSES = 80;
constexpr int BBOX_SIZE = 84;
constexpr int BBOX_NUM = 8400;
constexpr int MAX_DET = 300;
constexpr float ROUND_EPSILON = 0.1f;
constexpr float HALF_DIVISOR = 2.0f;
constexpr float HALF_FACTOR = 0.5f;
constexpr size_t STRIDE_COPY_MIN_DIM_COUNT = 2;

struct BBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int classId = 0;
};

struct ContentRect {
    int x1 = 0;
    int y1 = 0;
    int x2 = 0;
    int y2 = 0;
};

static bool EnsureSubDir(const std::string& sub)
{
    struct stat subInfo;
    if (stat(sub.c_str(), &subInfo) != 0) {
        if (mkdir(sub.c_str(), DIR_MODE) != 0) {
            return false;
        }
        chmod(sub.c_str(), DIR_MODE);
        return true;
    }
    if (!S_ISDIR(subInfo.st_mode)) {
        return false;
    }
    return true;
}

static bool EnsureDir(const std::string& path)
{
    struct stat info;
    if (stat(path.c_str(), &info) == 0) {
        return S_ISDIR(info.st_mode) && chmod(path.c_str(), DIR_MODE) == 0;
    }
    size_t pos = (!path.empty() && path[0] == '/') ? 1 : 0;
    while (pos <= path.size()) {
        size_t next = path.find('/', pos);
        std::string sub = (next == std::string::npos) ? path : path.substr(0, next);
        if (!sub.empty()) {
            if (!EnsureSubDir(sub)) {
                return false;
            }
        }
        if (next == std::string::npos) {
            break;
        }
        pos = next + 1;
    }
    return chmod(path.c_str(), DIR_MODE) == 0;
}

static std::string Stem(const std::string& path)
{
    const size_t slash = path.find_last_of("/\\");
    const size_t start = (slash == std::string::npos) ? 0 : slash + 1;
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || dot <= start) {
        return path.substr(start);
    }
    return path.substr(start, dot - start);
}

// ============================================================================
// 预处理：纯计算（图像变换，不触碰模型输入/输出 buffer）
// ============================================================================

static cv::Mat LetterBox(const cv::Mat& img, const cv::Size& targetSize)
{
    cv::Size shape = img.size();

    double r = std::min(static_cast<double>(targetSize.width) / shape.width,
        static_cast<double>(targetSize.height) / shape.height);
    r = std::min(r, 1.0);

    cv::Size unpad(static_cast<int>(std::round(shape.width * r)),
        static_cast<int>(std::round(shape.height * r)));

    double w = (targetSize.width - unpad.width) / HALF_DIVISOR;
    double h = (targetSize.height - unpad.height) / HALF_DIVISOR;
    cv::Mat resized;
    if (shape != unpad) {
        cv::resize(img, resized, unpad, 0, 0, cv::INTER_LINEAR);
    } else {
        resized = img.clone();
    }
    int top = static_cast<int>(std::round(h - ROUND_EPSILON));
    int bottom = static_cast<int>(std::round(h + ROUND_EPSILON));
    int left = static_cast<int>(std::round(w - ROUND_EPSILON));
    int right = static_cast<int>(std::round(w + ROUND_EPSILON));

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
        cv::BORDER_CONSTANT, cv::Scalar(PAD_COLOR_VAL, PAD_COLOR_VAL, PAD_COLOR_VAL));

    return padded;
}

static bool HwcToChw(const cv::Mat& hwcImg, cv::Mat& chwImg)
{
    if (hwcImg.empty() || hwcImg.channels() != CHANNEL_COUNT) {
        return false;
    }
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);

    chwImg = cv::Mat(CHANNEL_COUNT, hwcImg.rows * hwcImg.cols, hwcImg.depth());
    chwImg = cv::Scalar(0);

    for (int channelIdx = 0; channelIdx < CHANNEL_COUNT; ++channelIdx) {
        cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
        flatChannel.copyTo(chwImg.row(channelIdx));
    }
    return true;
}

// 预缩放：按比例缩放使长边等于目标尺寸（允许放大，与原实现一致）
static void PreScaleImage(cv::Mat& img, const cv::Size& targetSize)
{
    int h0 = img.rows;
    int w0 = img.cols;
    double preR = std::min(static_cast<double>(targetSize.width) / w0,
        static_cast<double>(targetSize.height) / h0);
    if (preR != 1.0) {
        int newW = std::min(static_cast<int>(std::ceil(w0 * preR)), targetSize.width);
        int newH = std::min(static_cast<int>(std::ceil(h0 * preR)), targetSize.height);
        cv::resize(img, img, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
    }
}

// 图像变换流水线：预缩放 → letterbox → BGR2RGB → 归一化 → HWC转CHW
static bool TransformImage(cv::Mat& img, const cv::Size& targetSize, cv::Mat& chwImg)
{
    PreScaleImage(img, targetSize);

    cv::Mat processed = LetterBox(img, targetSize);

    cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);

    cv::Mat floatImg;
    processed.convertTo(floatImg, CV_32FC3, 1.0 / PIXEL_NORMALIZE_FACTOR);

    if (!HwcToChw(floatImg, chwImg)) {
        return false;
    }
    if (chwImg.empty()) {
        return false;
    }
    if (!chwImg.isContinuous()) {
        chwImg = chwImg.clone();
    }
    return true;
}

// ============================================================================
// 预处理：tensor 写入（带边界校验，写入失败返回 false）
// ============================================================================

static bool CopyToTensorDpico(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
{
    (void)desc;
    const size_t matTotalBytes = mat.total() * mat.elemSize();
    if (inBuf.GetRawPtr() == nullptr || matTotalBytes > inBuf.size) {
        return false;
    }
    std::copy_n(static_cast<const uint8_t*>(mat.data), matTotalBytes,
        static_cast<uint8_t*>(inBuf.GetRawPtr()));
    return true;
}

// stride==0 的连续整块写入（fp32 直拷 / fp16 逐元素转换后整块写入）
static bool CopyContiguousDlite(const float* srcData, size_t floatCount,
    const TensorDesc& desc, TensorBuf& inBuf, bool isFp32)
{
    if (desc.defaultSize > inBuf.size) {
        return false;
    }
    if (isFp32) {
        if (desc.defaultSize > floatCount * sizeof(float) || desc.defaultSize % sizeof(float) != 0) {
            return false;
        }
        std::copy_n(srcData, desc.defaultSize / sizeof(float),
            static_cast<float*>(inBuf.GetRawPtr()));
    } else {
        std::vector<uint16_t> fp16Data(floatCount);
        for (size_t i = 0; i < floatCount; ++i) {
            fp16Data[i] = FloatToHalf(srcData[i]);
        }
        if (desc.defaultSize > fp16Data.size() * sizeof(uint16_t) ||
            desc.defaultSize % sizeof(uint16_t) != 0) {
            return false;
        }
        std::copy_n(fp16Data.data(), desc.defaultSize / sizeof(uint16_t),
            static_cast<uint16_t*>(inBuf.GetRawPtr()));
    }
    return true;
}

// stride>0 的按行写入（fp32 行拷 / fp16 逐元素转换）
static bool CopyStridedDlite(const float* srcData, size_t floatCount,
    const TensorDesc& desc, TensorBuf& inBuf, bool isFp32)
{
    if (desc.dimCount < STRIDE_COPY_MIN_DIM_COUNT) {
        return false;
    }
    int64_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; ++loop) {
        loopTimes *= static_cast<int64_t>(desc.dims[loop]);
    }
    const int64_t width = static_cast<int64_t>(desc.dims[desc.dimCount - 1]);
    const size_t lineSize = static_cast<size_t>(width) * desc.typeSize / BYTE_BIT_NUM;
    const size_t dstStride = inBuf.stride == 0 ? desc.defaultStride : inBuf.stride;
    if (dstStride < lineSize) {
        return false;
    }
    if (static_cast<size_t>(loopTimes) * static_cast<size_t>(width) > floatCount) {
        return false;
    }
    const size_t requiredBytes = (static_cast<size_t>(loopTimes) - 1) * dstStride + lineSize;
    if (requiredBytes > inBuf.size) {
        return false;
    }
    uint8_t* dstBase = static_cast<uint8_t*>(inBuf.GetRawPtr());
    for (int64_t loop = 0; loop < loopTimes; ++loop) {
        void* destPtr = dstBase + loop * dstStride;
        const float* srcPtr = srcData + loop * width;
        if (isFp32) {
            std::copy_n(srcPtr, width, static_cast<float*>(destPtr));
        } else {
            uint16_t* dstHalf = static_cast<uint16_t*>(destPtr);
            for (int64_t i = 0; i < width; ++i) {
                dstHalf[i] = FloatToHalf(srcPtr[i]);
            }
        }
    }
    return true;
}

static bool CopyToTensorDlite(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
{
    const float* srcData = mat.ptr<float>();
    const bool isFp32 = (desc.typeSize == FP32_BIT_NUM);
    if (srcData == nullptr || inBuf.GetRawPtr() == nullptr) {
        return false;
    }
    const size_t floatCount = mat.total();
    if (desc.defaultStride == 0) {
        return CopyContiguousDlite(srcData, floatCount, desc, inBuf, isFp32);
    }
    return CopyStridedDlite(srcData, floatCount, desc, inBuf, isFp32);
}

static bool CopyToTensor(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& buf, bool isDpico)
{
    if (isDpico) {
        return CopyToTensorDpico(mat, desc, buf);
    }
    return CopyToTensorDlite(mat, desc, buf);
}

// ============================================================================
// 后处理：纯计算（不落盘、不修改模型输出原始数据）
// ============================================================================

static float CalculateScale(int originalHeight, int originalWidth, int targetWidth, int targetHeight)
{
    if (originalWidth == 0 || originalHeight == 0 || targetWidth == 0 || targetHeight == 0) {
        return 0.0f;
    }
    return std::min(static_cast<float>(targetWidth) / originalWidth,
        static_cast<float>(targetHeight) / originalHeight);
}

static ContentRect CalculateContentRect(
    int originalHeight, int originalWidth, int targetWidth, int targetHeight, float scale)
{
    const int resizedWidth = std::min(
        static_cast<int>(std::ceil(static_cast<float>(originalWidth) * scale)), targetWidth);
    const int resizedHeight = std::min(
        static_cast<int>(std::ceil(static_cast<float>(originalHeight) * scale)), targetHeight);

    const int x1 = static_cast<int>(std::round(
        (static_cast<float>(targetWidth) - static_cast<float>(resizedWidth)) / HALF_DIVISOR - ROUND_EPSILON));
    const int y1 = static_cast<int>(std::round(
        (static_cast<float>(targetHeight) - static_cast<float>(resizedHeight)) / HALF_DIVISOR - ROUND_EPSILON));
    return { x1, y1, x1 + resizedWidth, y1 + resizedHeight };
}

static BBox ScaleBboxToOriginal(const BBox& box, float scale, const ContentRect& contentRect,
    float boundWidth, float boundHeight)
{
    BBox boxNew;
    if (scale == 0.0f) {
        return box;
    }
    boxNew.x1 = std::max(0.0f, std::min((box.x1 - contentRect.x1) / scale, boundWidth));
    boxNew.y1 = std::max(0.0f, std::min((box.y1 - contentRect.y1) / scale, boundHeight));
    boxNew.x2 = std::max(0.0f, std::min((box.x2 - contentRect.x1) / scale, boundWidth));
    boxNew.y2 = std::max(0.0f, std::min((box.y2 - contentRect.y1) / scale, boundHeight));
    boxNew.score = box.score;
    boxNew.classId = box.classId;
    return boxNew;
}

static float CalculateIoU(const BBox& box1, const BBox& box2)
{
    float interX1 = std::max(box1.x1, box2.x1);
    float interY1 = std::max(box1.y1, box2.y1);
    float interX2 = std::min(box1.x2, box2.x2);
    float interY2 = std::min(box1.y2, box2.y2);

    float interArea = std::max(0.0f, interX2 - interX1) * std::max(0.0f, interY2 - interY1);

    float area1 = (box1.x2 - box1.x1) * (box1.y2 - box1.y1);
    float area2 = (box2.x2 - box2.x1) * (box2.y2 - box2.y1);

    float unionArea = area1 + area2 - interArea;

    if (unionArea <= 0.0f) {
        return 0.0f;
    }
    return interArea / unionArea;
}

static std::vector<BBox> NMS(std::vector<BBox>& boxes, float iouThres)
{
    std::vector<BBox> result;

    std::sort(boxes.begin(), boxes.end(),
        [](const BBox& a, const BBox& b) { return a.score > b.score; });

    std::vector<bool> keep(boxes.size(), true);

    for (size_t i = 0; i < boxes.size(); ++i) {
        if (!keep[i]) {
            continue;
        }
        result.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (!keep[j]) {
                continue;
            }
            if (CalculateIoU(boxes[i], boxes[j]) > iouThres) {
                keep[j] = false;
            }
        }
    }
    return result;
}

static std::vector<BBox> MulticlassNms(std::vector<BBox>& boxes, float iouThres)
{
    std::vector<BBox> result;

    std::sort(boxes.begin(), boxes.end(),
        [](const BBox& a, const BBox& b) { return a.classId < b.classId; });

    int currentClass = -1;
    std::vector<BBox> classBoxes;
    for (const auto& box : boxes) {
        if (box.classId != currentClass) {
            if (!classBoxes.empty()) {
                auto nmsResult = NMS(classBoxes, iouThres);
                result.insert(result.end(), nmsResult.begin(), nmsResult.end());
                classBoxes.clear();
            }
            currentClass = box.classId;
        }
        classBoxes.push_back(box);
    }
    if (!classBoxes.empty()) {
        auto nmsResult = NMS(classBoxes, iouThres);
        result.insert(result.end(), nmsResult.begin(), nmsResult.end());
    }
    return result;
}

// 解析原始输出（只读访问，不修改模型输出数据）
static std::vector<BBox> ParseBoxes(const float* data, float confThres)
{
    const float* xData = data;
    const float* yData = xData + BBOX_NUM;
    const float* wData = yData + BBOX_NUM;
    const float* hData = wData + BBOX_NUM;
    const float* scoresBase = hData + BBOX_NUM;
    std::vector<BBox> bboxs;

    for (int i = 0; i < BBOX_NUM; ++i) {
        int classId = 0;
        float maxScore = scoresBase[i];
        for (int c = 1; c < NUM_CLASSES; ++c) {
            float score = scoresBase[c * BBOX_NUM + i];
            if (score > maxScore) {
                maxScore = score;
                classId = c;
            }
        }
        if (maxScore >= confThres) {
            float halfW = wData[i] * HALF_FACTOR;
            float halfH = hData[i] * HALF_FACTOR;
            float x1 = xData[i] - halfW;
            float y1 = yData[i] - halfH;
            float x2 = xData[i] + halfW;
            float y2 = yData[i] + halfH;
            bboxs.push_back({ x1, y1, x2, y2, maxScore, classId });
        }
    }
    return bboxs;
}

static std::vector<BBox> ComputeDetections(const float* rawData, float confThres, float iouThres)
{
    std::vector<BBox> bboxs = ParseBoxes(rawData, confThres);
    std::vector<BBox> result = MulticlassNms(bboxs, iouThres);
    std::sort(result.begin(), result.end(), [](const BBox& a, const BBox& b) { return a.score > b.score; });
    if (result.size() > static_cast<size_t>(MAX_DET)) {
        result.resize(MAX_DET);
    }
    return result;
}

static std::vector<BBox> ScaleDetectionsToOriginal(const std::vector<BBox>& bboxs, const Yolov9sParam& cfg)
{
    if (cfg.srcImgWidth <= 0 || cfg.srcImgHeight <= 0) {
        LOG(ERROR) << "invalid source image size for coordinate restore";
        return {};
    }
    const float scale = CalculateScale(cfg.srcImgHeight, cfg.srcImgWidth, cfg.targetWidth, cfg.targetHeight);
    if (scale <= 0.0f) {
        LOG(ERROR) << "invalid scale for coordinate restore";
        return {};
    }
    const ContentRect contentRect = CalculateContentRect(cfg.srcImgHeight, cfg.srcImgWidth, cfg.targetWidth,
        cfg.targetHeight, scale);
    std::vector<BBox> scaled;
    scaled.reserve(bboxs.size());
    for (const auto& box : bboxs) {
        scaled.push_back(ScaleBboxToOriginal(box, scale, contentRect,
            static_cast<float>(cfg.targetWidth), static_cast<float>(cfg.targetHeight)));
    }
    return scaled;
}

// ============================================================================
// 后处理：纯 I/O（目录创建/文件写入，失败返回 FAILED）
// ============================================================================

static int32_t SaveResultBin(const float* rawData, size_t dataBytes, const std::string& name,
    const std::string& saveBin)
{
    if (saveBin.empty()) {
        return SUCCESS;
    }
    if (!EnsureDir(saveBin)) {
        LOG(ERROR) << "failed to create result bin directory: " << saveBin;
        return FAILED;
    }
    const std::string binFilePath = saveBin + "/" + name + ".bin";
    std::ofstream binFile(binFilePath, std::ios::binary);
    if (!binFile.is_open()) {
        LOG(ERROR) << "failed to open result bin: " << binFilePath;
        return FAILED;
    }
    binFile.write(static_cast<const char*>(static_cast<const void*>(rawData)),
        static_cast<std::streamsize>(dataBytes));
    binFile.close();
    if (binFile.fail()) {
        LOG(ERROR) << "failed to write result bin: " << binFilePath;
        return FAILED;
    }
    if (chmod(binFilePath.c_str(), FILE_MODE) != 0) {
        LOG(ERROR) << "failed to set result bin permissions: " << binFilePath;
        return FAILED;
    }
    return SUCCESS;
}

static int32_t SaveResultTxt(const std::vector<BBox>& scaledBoxes, const std::string& name,
    const std::string& saveTxt)
{
    if (saveTxt.empty()) {
        return SUCCESS;
    }
    if (!EnsureDir(saveTxt)) {
        LOG(ERROR) << "failed to create result txt directory: " << saveTxt;
        return FAILED;
    }
    const std::string txtFilePath = saveTxt + "/" + name + "_result.txt";
    std::ofstream txtFile(txtFilePath, std::ios::out);
    if (!txtFile.is_open()) {
        LOG(ERROR) << "failed to open result txt: " << txtFilePath;
        return FAILED;
    }
    for (const auto& box : scaledBoxes) {
        txtFile << "Class " << box.classId << " | Score: " << box.score
                << " | Box: [" << box.x1 << ", " << box.y1 << ", "
                << box.x2 << ", " << box.y2 << "]\n";
    }
    txtFile.close();
    if (txtFile.fail()) {
        LOG(ERROR) << "failed to write result txt: " << txtFilePath;
        return FAILED;
    }
    if (chmod(txtFilePath.c_str(), FILE_MODE) != 0) {
        LOG(ERROR) << "failed to set result txt permissions: " << txtFilePath;
        return FAILED;
    }
    return SUCCESS;
}

// ============================================================================
// Yolov9sProcess 实现
// ============================================================================

int32_t Yolov9sProcess::PreProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& outBufs,
    std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.empty() || outBufs.empty() || descs.empty()) {
        LOG(ERROR) << "invalid empty preprocess input";
        return FAILED;
    }
    if (outBufs.size() < fileLists.size() || descs.size() < fileLists.size()) {
        LOG(ERROR) << "tensor buffer count is less than image count";
        return FAILED;
    }

    Yolov9sParam* cfgParam = std::any_cast<Yolov9sParam>(&param->get());
    if (cfgParam == nullptr) {
        LOG(ERROR) << "invalid preprocess param type, expect Yolov9sParam";
        return FAILED;
    }

    LOG(INFO) << "Detected " << (cfgParam->platformType == SVP_NNN ? "SVP_NNN " : "NNN ");
    LOG(INFO) << "Processing file num: " << fileLists.size();

    for (size_t i = 0; i < fileLists.size(); ++i) {
        LOG(INFO) << "imgPath: " << fileLists[i];
        cv::Mat im0 = cv::imread(fileLists[i], cv::IMREAD_COLOR);
        if (im0.empty()) {
            LOG(ERROR) << "failed to read image: " << fileLists[i];
            return FAILED;
        }
        cfgParam->srcImgHeight = im0.rows;
        cfgParam->srcImgWidth = im0.cols;

        const cv::Size imgSize = cv::Size(cfgParam->targetWidth, cfgParam->targetHeight);
        cv::Mat chwImg;
        if (!TransformImage(im0, imgSize, chwImg)) {
            LOG(ERROR) << "failed to preprocess image: " << fileLists[i];
            return FAILED;
        }
        if (!CopyToTensor(chwImg, descs[i], outBufs[i], cfgParam->platformType == SVP_NNN)) {
            LOG(ERROR) << "failed to copy input tensor, image: " << fileLists[i];
            return FAILED;
        }
        LOG(INFO) << "read end: " << fileLists[i];
    }

    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t Yolov9sProcess::PostProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.empty() || inBufs.empty() || descs.empty()) {
        LOG(ERROR) << "invalid empty postprocess input";
        return FAILED;
    }
    if (fileLists.size() != inBufs.size()) {
        LOG(ERROR) << "file list size does not match output buffer count";
        return FAILED;
    }

    Yolov9sParam* cfgParam = std::any_cast<Yolov9sParam>(&param->get());
    if (cfgParam == nullptr) {
        LOG(ERROR) << "invalid postprocess param type, expect Yolov9sParam";
        return FAILED;
    }

    const TensorBuf& outBuf = inBufs[0];
    const TensorDesc& outDesc = descs[0];
    // 原始输出数据全程只读
    const float* rawData = static_cast<const float*>(outBuf.GetRawPtr());
    if (rawData == nullptr) {
        LOG(ERROR) << "model output data is null";
        return FAILED;
    }
    if (outDesc.typeSize != FP32_BIT_NUM) {
        LOG(ERROR) << "unsupported output typeSize: " << outDesc.typeSize << " bits, expect fp32";
        return FAILED;
    }
    const size_t elemCount = outBuf.size / sizeof(float);
    if (elemCount < static_cast<size_t>(BBOX_SIZE) * BBOX_NUM) {
        LOG(ERROR) << "model output size mismatch: " << elemCount << " floats, expect at least "
                   << BBOX_SIZE * BBOX_NUM;
        return FAILED;
    }

    const std::string& imgPath = fileLists[0];

    // 纯计算链：解析 → 多类NMS → 坐标还原
    std::vector<BBox> bboxs = ComputeDetections(rawData, cfgParam->confThres, cfgParam->nmsThres);
    std::vector<BBox> scaledBoxes = ScaleDetectionsToOriginal(bboxs, *cfgParam);

    // 纯 I/O 链：保存原始输出与后处理结果
    const std::string fileName = Stem(imgPath);
    if (SaveResultBin(rawData, outBuf.size, fileName, cfgParam->saveBin) != SUCCESS) {
        return FAILED;
    }
    if (SaveResultTxt(scaledBoxes, fileName, cfgParam->saveTxt) != SUCCESS) {
        return FAILED;
    }

    LOG(INFO) << "Finished data postprocess successfully, " << imgPath;
    return SUCCESS;
}

int32_t Yolov9sProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    (void)param;
    (void)inBufs;
    (void)inDescs;
    (void)outBufs;
    (void)outDescs;
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t Yolov9sProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    (void)param;
    (void)inBufs;
    (void)inDescs;
    (void)outBufs;
    (void)outDescs;
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

} // namespace Infer
