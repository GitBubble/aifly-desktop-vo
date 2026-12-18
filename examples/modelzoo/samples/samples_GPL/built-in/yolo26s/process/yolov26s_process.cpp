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

#include "yolov26s_process.h"

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <vector>
#include "utils.h"

namespace Infer {

constexpr int YOLO_INPUT_WIDTH = 640;
constexpr int YOLO_INPUT_HEIGHT = 640;
constexpr int YOLO_CHANNELS = 3;
constexpr int BYTE_BIT_NUM = 8;
constexpr int FP16_BIT_NUM = 16;
constexpr int FP32_BIT_NUM = 32;
constexpr float PIXEL_SCALE = 1.0f / 255.0f;
const cv::Scalar LETTERBOX_COLOR(114, 114, 114);
constexpr mode_t DIR_MODE = 0777;
constexpr mode_t FILE_MODE = 0666;

constexpr int RAW_BOX_DIMS = 4;
constexpr int RAW_CLASS_COUNT = 80;
constexpr int RAW_CHANNEL_COUNT = RAW_BOX_DIMS + RAW_CLASS_COUNT;
constexpr int RAW_BOX_COUNT = 8400;
constexpr int TOPK_COUNT = 300;
constexpr float ROUND_EPSILON = 0.1f;
constexpr float HALF_DIV_F = 2.0f;
constexpr double HALF_DIV_D = 2.0;
constexpr float SAFE_DIV_EPSILON = 1e-6f;
constexpr int B_CHANNEL_INDEX = 2;
constexpr int EXPECTED_BATCH_SIZE = 1;
constexpr size_t ESTIMATED_BYTES_PER_LINE = 200;
constexpr int BGR_R_INDEX = 2;
constexpr int BOX_X1_OFFSET = 0;
constexpr int BOX_Y1_OFFSET = 1;
constexpr int BOX_X2_OFFSET = 2;
constexpr int BOX_Y2_OFFSET = 3;
constexpr int TRANSPOSE_DIM_COUNT = 3;
constexpr int TRANSPOSE_CHANNEL_DIM = 2;

struct BBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int classId = 0;
    size_t order = 0;
};

struct ScoredIndex {
    float score = 0.0f;
    size_t index = 0;
};

struct RawTensorView {
    const float* data = nullptr;
    size_t rowStride = 0;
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
    const size_t slash = path.find_last_of('/');
    const size_t start = (slash == std::string::npos) ? 0 : slash + 1;
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || dot <= start) {
        return path.substr(start);
    }
    return path.substr(start, dot - start);
}

static BBox ScaleBox(const BBox& box, int imageWidth, int imageHeight)
{
    if (imageWidth <= 0 || imageHeight <= 0) {
        return box;
    }
    const float fHeight = static_cast<float>(imageHeight);
    const float fWidth = static_cast<float>(imageWidth);
    if (fHeight == 0.0f || fWidth == 0.0f) {
        return box;
    }
    const float ratio = std::min(
        static_cast<float>(YOLO_INPUT_HEIGHT) / fHeight,
        static_cast<float>(YOLO_INPUT_WIDTH) / fWidth);
    if (ratio == 0.0f) {
        return box;
    }
    const float invRatio = 1.0f / std::max(ratio, SAFE_DIV_EPSILON);
    const int resizeWidth = static_cast<int>(std::round(imageWidth * ratio));
    const int resizeHeight = static_cast<int>(std::round(imageHeight * ratio));
    const int padX = static_cast<int>(std::round(((YOLO_INPUT_WIDTH - resizeWidth) / HALF_DIV_F) - ROUND_EPSILON));
    const int padY = static_cast<int>(std::round(((YOLO_INPUT_HEIGHT - resizeHeight) / HALF_DIV_F) - ROUND_EPSILON));

    BBox scaled = box;
    scaled.x1 = std::max(0.0f, std::min((box.x1 - padX) * invRatio, static_cast<float>(imageWidth)));
    scaled.y1 = std::max(0.0f, std::min((box.y1 - padY) * invRatio, static_cast<float>(imageHeight)));
    scaled.x2 = std::max(0.0f, std::min((box.x2 - padX) * invRatio, static_cast<float>(imageWidth)));
    scaled.y2 = std::max(0.0f, std::min((box.y2 - padY) * invRatio, static_cast<float>(imageHeight)));
    return scaled;
}

static size_t GetTensorBytes(const TensorDesc& desc)
{
    if (desc.dimCount == 0 || desc.typeSize == 0) {
        return 0;
    }
    size_t elemCount = 1;
    for (size_t i = 0; i < desc.dimCount; ++i) {
        if (desc.dims[i] == 0 || elemCount > (SIZE_MAX / desc.dims[i])) {
            return 0;
        }
        elemCount *= desc.dims[i];
    }
    if (elemCount > (SIZE_MAX / desc.typeSize)) {
        return 0;
    }
    return elemCount * desc.typeSize / BYTE_BIT_NUM;
}

static size_t GetOutputElementCount(const TensorDesc& desc, const TensorBuf& outBuf)
{
    size_t elemCount = 1;
    if (desc.dimCount > 0) {
        for (size_t i = 0; i < desc.dimCount; ++i) {
            if (desc.dims[i] == 0 || elemCount > (SIZE_MAX / desc.dims[i])) {
                return 0;
            }
            elemCount *= desc.dims[i];
        }
        return elemCount;
    }
    return outBuf.size / sizeof(float);
}

static bool Letterbox(const cv::Mat& src, cv::Mat& dst)
{
    if (src.empty() || src.cols <= 0 || src.rows <= 0) {
        return false;
    }
    const double ratio = std::min(static_cast<double>(YOLO_INPUT_HEIGHT) / src.rows,
        static_cast<double>(YOLO_INPUT_WIDTH) / src.cols);
    const int resizeWidth = static_cast<int>(std::round(src.cols * ratio));
    const int resizeHeight = static_cast<int>(std::round(src.rows * ratio));
    if (resizeWidth <= 0 || resizeHeight <= 0 || resizeWidth > YOLO_INPUT_WIDTH || resizeHeight > YOLO_INPUT_HEIGHT) {
        return false;
    }

    cv::Mat resized;
    if (src.cols != resizeWidth || src.rows != resizeHeight) {
        cv::resize(src, resized, cv::Size(resizeWidth, resizeHeight), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = src.clone();
    }

    const double padWidth = static_cast<double>(YOLO_INPUT_WIDTH - resizeWidth) / HALF_DIV_D;
    const double padHeight = static_cast<double>(YOLO_INPUT_HEIGHT - resizeHeight) / HALF_DIV_D;
    const int top = static_cast<int>(std::round(padHeight - ROUND_EPSILON));
    const int bottom = static_cast<int>(std::round(padHeight + ROUND_EPSILON));
    const int left = static_cast<int>(std::round(padWidth - ROUND_EPSILON));
    const int right = static_cast<int>(std::round(padWidth + ROUND_EPSILON));
    cv::copyMakeBorder(resized, dst, top, bottom, left, right, cv::BORDER_CONSTANT, LETTERBOX_COLOR);
    return dst.cols == YOLO_INPUT_WIDTH && dst.rows == YOLO_INPUT_HEIGHT;
}

static bool ConvertToNchwFloat(const cv::Mat& bgrImage, std::vector<float>& output)
{
    cv::Mat padded;
    if (!Letterbox(bgrImage, padded)) {
        return false;
    }
    if (padded.type() != CV_8UC3) {
        LOG(ERROR) << "unexpected padded image type: " << padded.type();
        return false;
    }

    const size_t planeSize = static_cast<size_t>(YOLO_INPUT_WIDTH) * YOLO_INPUT_HEIGHT;
    output.assign(static_cast<size_t>(YOLO_CHANNELS) * planeSize, 0.0f);

    float* rPlane = output.data();
    float* gPlane = output.data() + planeSize;
    float* bPlane = output.data() + B_CHANNEL_INDEX * planeSize;

    for (int y = 0; y < YOLO_INPUT_HEIGHT; ++y) {
        const cv::Vec3b* row = padded.ptr<cv::Vec3b>(y);
        if (row == nullptr) {
            return false;
        }
        const size_t offset = static_cast<size_t>(y) * YOLO_INPUT_WIDTH;
        for (int x = 0; x < YOLO_INPUT_WIDTH; ++x) {
            rPlane[offset + x] = static_cast<float>(row[x][BGR_R_INDEX]) * PIXEL_SCALE;
            gPlane[offset + x] = static_cast<float>(row[x][1]) * PIXEL_SCALE;
            bPlane[offset + x] = static_cast<float>(row[x][0]) * PIXEL_SCALE;
        }
    }
    return true;
}

static bool CopyToTensor(const std::vector<float>& inputData, const TensorDesc& desc, TensorBuf& tensorBuf)
{
    if (tensorBuf.GetRawPtr() == nullptr) {
        return false;
    }
    const size_t expectedBytes = inputData.size() * sizeof(float);
    const size_t tensorBytes = GetTensorBytes(desc);
    if (tensorBuf.size < expectedBytes || (tensorBytes != 0 && tensorBytes < expectedBytes)) {
        return false;
    }
    if (desc.defaultStride == 0) {
        std::memcpy(tensorBuf.GetRawPtr(), inputData.data(), expectedBytes);
        return true;
    }

    const size_t width = static_cast<size_t>(YOLO_INPUT_WIDTH);
    const size_t lineBytes = width * sizeof(float);
    const size_t lineCount = inputData.size() / width;
    if (desc.defaultStride < lineBytes || lineCount > (SIZE_MAX / desc.defaultStride)) {
        return false;
    }
    const size_t requiredBytes = ((lineCount - 1) * desc.defaultStride) + lineBytes;
    if (tensorBuf.size < requiredBytes) {
        return false;
    }
    auto* dst = static_cast<uint8_t*>(tensorBuf.GetRawPtr());
    const auto* src = reinterpret_cast<const uint8_t*>(inputData.data());
    for (size_t line = 0; line < lineCount; ++line) {
        std::memcpy(dst + (line * desc.defaultStride), src + (line * lineBytes), lineBytes);
    }
    return true;
}

static void TopKInPlace(std::vector<ScoredIndex>& values, size_t k)
{
    const size_t keepCount = std::min(k, values.size());
    const auto compare = [](const ScoredIndex& lhs, const ScoredIndex& rhs) {
        if (lhs.score == rhs.score) {
            return lhs.index < rhs.index;
        }
        return lhs.score > rhs.score;
    };
    if (values.size() > keepCount) {
        std::nth_element(values.begin(), values.begin() + keepCount, values.end(), compare);
        std::sort(values.begin(), values.begin() + keepCount, compare);
        values.resize(keepCount);
    } else {
        std::sort(values.begin(), values.end(), compare);
    }
}

static void CollectAnchorScores(const RawTensorView& tensor,
    std::vector<ScoredIndex>& anchorScores)
{
    anchorScores.reserve(RAW_BOX_COUNT);
    for (size_t boxIndex = 0; boxIndex < RAW_BOX_COUNT; ++boxIndex) {
        const size_t base = boxIndex * tensor.rowStride;
        float maxScore = tensor.data[base + RAW_BOX_DIMS];
        for (size_t classIndex = 1; classIndex < RAW_CLASS_COUNT; ++classIndex) {
            maxScore = std::max(maxScore, tensor.data[base + RAW_BOX_DIMS + classIndex]);
        }
        anchorScores.push_back({ maxScore, boxIndex });
    }
    TopKInPlace(anchorScores, TOPK_COUNT);
}

static void CollectClassScores(const RawTensorView& tensor,
    const std::vector<ScoredIndex>& anchorScores, std::vector<ScoredIndex>& classScores)
{
    classScores.reserve(static_cast<size_t>(TOPK_COUNT) * RAW_CLASS_COUNT);
    for (size_t rank = 0; rank < anchorScores.size(); ++rank) {
        const size_t boxIndex = anchorScores[rank].index;
        const size_t base = boxIndex * tensor.rowStride;
        for (size_t classIndex = 0; classIndex < RAW_CLASS_COUNT; ++classIndex) {
            const float score = tensor.data[base + RAW_BOX_DIMS + classIndex];
            const size_t flatIndex = (rank * RAW_CLASS_COUNT) + classIndex;
            classScores.push_back({ score, flatIndex });
        }
    }
    TopKInPlace(classScores, TOPK_COUNT);
}

static bool BuildBoxesFromScores(const RawTensorView& tensor,
    const std::vector<ScoredIndex>& anchorScores,
    const std::vector<ScoredIndex>& classScores, float confThres, std::vector<BBox>& boxes)
{
    boxes.clear();
    boxes.reserve(TOPK_COUNT);
    for (size_t i = 0; i < classScores.size(); ++i) {
        const ScoredIndex& candidate = classScores[i];
        const size_t rank = candidate.index / RAW_CLASS_COUNT;
        const size_t classIndex = candidate.index % RAW_CLASS_COUNT;
        if (rank >= anchorScores.size()) {
            return false;
        }
        const size_t boxIndex = anchorScores[rank].index;
        const size_t base = boxIndex * tensor.rowStride;
        BBox box;
        box.x1 = tensor.data[base + BOX_X1_OFFSET];
        box.y1 = tensor.data[base + BOX_Y1_OFFSET];
        box.x2 = tensor.data[base + BOX_X2_OFFSET];
        box.y2 = tensor.data[base + BOX_Y2_OFFSET];
        box.score = candidate.score;
        box.classId = static_cast<int>(classIndex);
        box.order = i;

        if (box.score < confThres) {
            continue;
        }
        if (!std::isfinite(box.x1) || !std::isfinite(box.y1) || !std::isfinite(box.x2) ||
            !std::isfinite(box.y2) || !std::isfinite(box.score)) {
            continue;
        }
        if (box.x2 <= box.x1 || box.y2 <= box.y1) {
            continue;
        }
        boxes.push_back(box);
    }
    std::sort(boxes.begin(), boxes.end(), [](const BBox& lhs, const BBox& rhs) {
        if (lhs.score != rhs.score) {
            return lhs.score > rhs.score;
        }
        if (lhs.classId != rhs.classId) {
            return lhs.classId < rhs.classId;
        }
        return lhs.order < rhs.order;
    });
    return true;
}

static bool BuildDetectionsFromTransposeOutput(const RawTensorView& tensor,
    float confThres, std::vector<BBox>& boxes)
{
    if (tensor.data == nullptr) {
        return false;
    }

    std::vector<ScoredIndex> anchorScores;
    CollectAnchorScores(tensor, anchorScores);

    std::vector<ScoredIndex> classScores;
    CollectClassScores(tensor, anchorScores, classScores);

    return BuildBoxesFromScores(tensor, anchorScores, classScores, confThres, boxes);
}

static bool IsTransposeShape(const TensorDesc& desc)
{
    return desc.dimCount == TRANSPOSE_DIM_COUNT && desc.dims[0] == EXPECTED_BATCH_SIZE &&
        desc.dims[1] == RAW_BOX_COUNT && desc.dims[TRANSPOSE_CHANNEL_DIM] == RAW_CHANNEL_COUNT;
}

static const float* GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc,
    std::vector<float>& converted)
{
    if (buf.GetRawPtr() == nullptr || desc.typeSize == 0) {
        return nullptr;
    }
    const size_t elemBytes = desc.typeSize / BYTE_BIT_NUM;
    const size_t floatCount = buf.size / elemBytes;

    if (desc.typeSize == FP16_BIT_NUM) {
        const auto* fp16Data = reinterpret_cast<const uint16_t*>(buf.GetRawPtr());
        converted.resize(floatCount);
        for (size_t i = 0; i < floatCount; ++i) {
            converted[i] = HalfToFloat(fp16Data[i]);
        }
        return converted.data();
    }
    if (desc.typeSize == FP32_BIT_NUM) {
        const size_t byteCount = floatCount * sizeof(float);
        converted.resize(floatCount);
        std::memcpy(converted.data(), buf.GetRawPtr(), byteCount);
        return converted.data();
    }
    LOG(ERROR) << "unsupported output typeSize: " << desc.typeSize << " bits";
    return nullptr;
}

static bool ParseBoxes(const float* data, const TensorDesc& outDesc, const TensorBuf& outBuf,
    float confThres, std::vector<BBox>& boxes)
{
    if (data == nullptr) {
        return false;
    }
    if (IsTransposeShape(outDesc)) {
        size_t rowStride = RAW_CHANNEL_COUNT;
        if (outDesc.defaultStride > 0) {
            rowStride = outDesc.defaultStride / sizeof(float);
        }
        LOG(INFO) << "output transpose row stride: " << rowStride << " floats";
        const RawTensorView tensor{data, rowStride};
        return BuildDetectionsFromTransposeOutput(tensor, confThres, boxes);
    }
    LOG(ERROR) << "unsupported yolo26s output shape, expect [1,8400,84]";
    return false;
}

static int32_t SaveResultBin(const float* rawData, size_t elemCount, const std::string& name,
    const std::string& saveBin)
{
    if (saveBin.empty()) {
        return SUCCESS;
    }
    if (!EnsureDir(saveBin)) {
        LOG(ERROR) << "failed to create result bin directory";
        return FAILED;
    }
    const std::string binFilePath = saveBin + "/" + name + "_result.bin";
    std::ofstream binFile(binFilePath, std::ios::binary);
    if (!binFile.is_open()) {
        LOG(ERROR) << "failed to open result bin";
        return FAILED;
    }
    const auto* data = static_cast<const char*>(static_cast<const void*>(rawData));
    const size_t dataBytes = elemCount * sizeof(float);
    binFile.write(data, static_cast<std::streamsize>(dataBytes));
    binFile.close();
    if (chmod(binFilePath.c_str(), FILE_MODE) != 0) {
        LOG(ERROR) << "failed to set result bin permissions";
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
        LOG(ERROR) << "failed to create result txt directory";
        return FAILED;
    }

    const std::string txtFilePath = saveTxt + "/" + name + "_result.txt";

    std::string txtBuffer;
    txtBuffer.reserve(scaledBoxes.size() * ESTIMATED_BYTES_PER_LINE);
    for (const auto& box : scaledBoxes) {
        if (!std::isfinite(box.x1) || !std::isfinite(box.y1) || !std::isfinite(box.x2) ||
            !std::isfinite(box.y2) || !std::isfinite(box.score)) {
            continue;
        }
        if (box.x2 <= box.x1 || box.y2 <= box.y1) {
            continue;
        }
        std::ostringstream lineStream;
        lineStream << "Class " << box.classId << " | Score: " << box.score
            << " | Box: [" << box.x1 << ", " << box.y1 << ", " << box.x2 << ", " << box.y2 << "]\n";
        txtBuffer += lineStream.str();
    }

    std::ofstream txtFile(txtFilePath);
    if (!txtFile.is_open()) {
        LOG(ERROR) << "failed to open result txt";
        return FAILED;
    }
    if (!txtBuffer.empty()) {
        txtFile.write(txtBuffer.data(), static_cast<std::streamsize>(txtBuffer.size()));
    }
    txtFile.close();
    if (chmod(txtFilePath.c_str(), FILE_MODE) != 0) {
        LOG(ERROR) << "failed to set result txt permissions";
        return FAILED;
    }
    return SUCCESS;
}

int32_t Yolov26sProcess::PreProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& outBufs,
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

    auto& cfgParam = std::any_cast<Yolov26sParam&>(param->get());

    for (size_t i = 0; i < fileLists.size(); ++i) {
        cv::Mat image = cv::imread(fileLists[i], cv::IMREAD_COLOR);
        if (image.empty()) {
            LOG(ERROR) << "failed to read image: " << fileLists[i];
            return FAILED;
        }
        cfgParam.srcImgWidth = image.cols;
        cfgParam.srcImgHeight = image.rows;

        std::vector<float> inputData;
        if (!ConvertToNchwFloat(image, inputData)) {
            LOG(ERROR) << "failed to preprocess image: " << fileLists[i];
            return FAILED;
        }
        if (!CopyToTensor(inputData, descs[i], outBufs[i])) {
            LOG(ERROR) << "failed to copy input tensor";
            return FAILED;
        }
    }
    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t Yolov26sProcess::PostProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.empty() || inBufs.empty() || descs.empty()) {
        LOG(ERROR) << "invalid empty postprocess input";
        return FAILED;
    }

    auto& cfgParam = std::any_cast<Yolov26sParam&>(param->get());
    const int imageWidth = cfgParam.srcImgWidth;
    const int imageHeight = cfgParam.srcImgHeight;

    std::vector<float> convertedData;
    const float* floatData = GetOutDataAsFP32(inBufs[0], descs[0], convertedData);
    if (floatData == nullptr) {
        LOG(ERROR) << "failed to convert output data to float32";
        return FAILED;
    }

    std::vector<BBox> boxes;
    if (!ParseBoxes(floatData, descs[0], inBufs[0], cfgParam.confThres, boxes)) {
        LOG(ERROR) << "failed to parse yolo26s output";
        return FAILED;
    }

    std::vector<BBox> scaledBoxes;
    scaledBoxes.reserve(boxes.size());
    for (const auto& box : boxes) {
        scaledBoxes.push_back(ScaleBox(box, imageWidth, imageHeight));
    }

    const size_t elemCount = GetOutputElementCount(descs[0], inBufs[0]);
    const std::string resultName = Stem(fileLists[0]);
    if (SaveResultBin(floatData, elemCount, resultName, cfgParam.saveBin) != SUCCESS) {
        return FAILED;
    }
    if (SaveResultTxt(scaledBoxes, resultName, cfgParam.saveTxt) != SUCCESS) {
        return FAILED;
    }
    LOG(INFO) << "Finished yolo26s postprocess successfully, " << fileLists[0];
    return SUCCESS;
}

int32_t Yolov26sProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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

int32_t Yolov26sProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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
