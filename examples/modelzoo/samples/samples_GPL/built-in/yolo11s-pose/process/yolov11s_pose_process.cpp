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

#include "yolov11s_pose_process.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace Infer {

constexpr int BYTE_BIT_NUM = 8;
constexpr int FP16_BIT_NUM = 16;
constexpr int FP32_BIT_NUM = 32;
constexpr int PIXEL_CHANNEL_NUM = 3;
constexpr float PAD_ADJUST_OFFSET = 0.1f;
constexpr int PAD_COLOR_BLUE = 114;
constexpr int PAD_COLOR_GREEN = 114;
constexpr int PAD_COLOR_RED = 114;
constexpr float PIXEL_SCALE = 1.0f / 255.0f;

constexpr int NUM_BOXES = 8400;
constexpr int BOX_DIM = 56;
constexpr int KEY_POINT_NUM = 17;
constexpr int KEY_POINT_VALUE_COUNT = 3;
constexpr int KEY_POINT_TOTAL = KEY_POINT_NUM * KEY_POINT_VALUE_COUNT;
constexpr int COORDINATE_OFFSET = 4;
constexpr int CENTER_ALIGN_DIVISOR = 2;
constexpr int DECIMAL_BASE = 10;
constexpr int FRACTION_DIGITS = 6;
constexpr int MAX_DIGIT_VALUE = 9;
constexpr int DIGIT_CHAR_BASE = static_cast<int>('0');
constexpr size_t TXT_LINE_MAX_BYTES = 800;
constexpr int PATH_AFTER_SEP_STEP = 1;
constexpr int64_t DIM_PRODUCT_INIT = 1;
constexpr int NEXT_DIM_STEP = 1;
constexpr int LAST_DIM_OFFSET = 1;
constexpr int NEXT_BOX_STEP = 1;
constexpr int MIN_DIM_SIZE = 1;
constexpr int KP_OFFSET_Y = 1;
constexpr int CX_ROW = 0;
constexpr int CY_ROW = 1;
constexpr int W_ROW = 2;
constexpr int H_ROW = 3;
constexpr char PERSON_CLASS_ID_CHAR = '1';
constexpr int R_PLANE_INDEX = 0;
constexpr int G_PLANE_INDEX = 1;
constexpr int B_PLANE_INDEX = 2;
constexpr int BGR_B_INDEX = 0;
constexpr int BGR_G_INDEX = 1;
constexpr int SCORE_INDEX = COORDINATE_OFFSET;
constexpr int KEY_POINT_BASE = COORDINATE_OFFSET + 1;
constexpr int MAX_DET = 300;
constexpr int PRE_NMS_TOP_K = 300;
constexpr float HALF_DIV = 2.0f;
constexpr float SAFE_DIV_EPSILON = 1e-6f;
constexpr mode_t FILE_MODE = 0666;
constexpr int EXPECTED_TOTAL_ELEMENTS = NUM_BOXES * BOX_DIM;
constexpr int BGR_R_INDEX = 2;

struct NmsBBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int anchorIndex = 0;
};

struct PostProcParam {
    float scale = 0.0f;
    int padWidth = 0;
    int padHeight = 0;
};

static std::string GetFileName(const std::string& path)
{
    const size_t sep = path.find_last_of("/\\");
    const size_t start = (sep == std::string::npos) ? 0 : sep + PATH_AFTER_SEP_STEP;
    const size_t end = path.find_last_of('.');
    if (end == std::string::npos || end <= start) {
        return path.substr(start);
    }
    return path.substr(start, end - start);
}

static cv::Mat Letterbox(const cv::Mat& img, const cv::Size& targetSize)
{
    const cv::Size shape = img.size();
    const double ratio = std::min(static_cast<double>(targetSize.width) / shape.width,
        static_cast<double>(targetSize.height) / shape.height);
    const cv::Size unpad(static_cast<int>(std::round(shape.width * ratio)),
        static_cast<int>(std::round(shape.height * ratio)));
    cv::Mat resized;
    if (shape != unpad) {
        cv::resize(img, resized, unpad, 0, 0, cv::INTER_LINEAR);
    } else {
        resized = img.clone();
    }
    const double w = (targetSize.width - unpad.width) / HALF_DIV;
    const double h = (targetSize.height - unpad.height) / HALF_DIV;
    const int top = static_cast<int>(std::round(h - PAD_ADJUST_OFFSET));
    const int bottom = static_cast<int>(std::round(h + PAD_ADJUST_OFFSET));
    const int left = static_cast<int>(std::round(w - PAD_ADJUST_OFFSET));
    const int right = static_cast<int>(std::round(w + PAD_ADJUST_OFFSET));
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT,
        cv::Scalar(PAD_COLOR_BLUE, PAD_COLOR_GREEN, PAD_COLOR_RED));
    return padded;
}

static std::vector<float> ConvertToNchwFloat(const cv::Mat& bgrImage, int targetWidth, int targetHeight)
{
    if (bgrImage.empty() || bgrImage.type() != CV_8UC3) {
        LOG(ERROR) << "invalid input image for NCHW conversion";
        return {};
    }
    cv::Mat padded = Letterbox(bgrImage, cv::Size(targetWidth, targetHeight));
    if (padded.empty() || padded.cols != targetWidth || padded.rows != targetHeight) {
        LOG(ERROR) << "letterbox failed";
        return {};
    }
    const size_t planeSize = static_cast<size_t>(targetWidth) * targetHeight;
    std::vector<float> output(PIXEL_CHANNEL_NUM * planeSize, 0.0f);
    float* rPlane = output.data() + R_PLANE_INDEX * planeSize;
    float* gPlane = output.data() + G_PLANE_INDEX * planeSize;
    float* bPlane = output.data() + B_PLANE_INDEX * planeSize;
    for (int y = 0; y < targetHeight; ++y) {
        const cv::Vec3b* row = padded.ptr<cv::Vec3b>(y);
        if (row == nullptr) {
            return {};
        }
        const size_t offset = static_cast<size_t>(y) * targetWidth;
        for (int x = 0; x < targetWidth; ++x) {
            rPlane[offset + x] = static_cast<float>(row[x][BGR_R_INDEX]) * PIXEL_SCALE;
            gPlane[offset + x] = static_cast<float>(row[x][BGR_G_INDEX]) * PIXEL_SCALE;
            bPlane[offset + x] = static_cast<float>(row[x][BGR_B_INDEX]) * PIXEL_SCALE;
        }
    }
    return output;
}

static int32_t CopyContiguousData(const float* srcData, size_t srcCount, const TensorDesc& desc, TensorBuf& inBuf)
{
    if (desc.typeSize == FP32_BIT_NUM) {
        if (inBuf.size < desc.defaultSize) {
            LOG(ERROR) << "buffer size smaller than required: " << inBuf.size << " < " << desc.defaultSize;
            return FAILED;
        }
        std::memcpy(inBuf.GetRawPtr(), srcData, srcCount * sizeof(float));
        return SUCCESS;
    }
    if (desc.typeSize == FP16_BIT_NUM) {
        if (inBuf.size < desc.defaultSize) {
            LOG(ERROR) << "buffer size smaller than required: " << inBuf.size << " < " << desc.defaultSize;
            return FAILED;
        }
        std::vector<uint16_t> fp16Data(srcCount);
        for (size_t i = 0; i < srcCount; ++i) {
            fp16Data[i] = FloatToHalf(srcData[i]);
        }
        std::memcpy(inBuf.GetRawPtr(), fp16Data.data(), srcCount * sizeof(uint16_t));
        return SUCCESS;
    }
    LOG(ERROR) << "unsupported desc.typeSize: " << desc.typeSize;
    return FAILED;
}

static int32_t CopyStridedData(const float* srcData, const TensorDesc& desc, TensorBuf& inBuf)
{
    const size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
    const int64_t loopTimes = [desc]() {
        int64_t t = DIM_PRODUCT_INIT;
        for (size_t i = 0; i + NEXT_DIM_STEP < desc.dimCount; ++i) {
            t *= static_cast<int64_t>(desc.dims[i]);
        }
        return t;
    }();
    const int64_t width = static_cast<int64_t>(desc.dims[desc.dimCount - LAST_DIM_OFFSET]);
    const size_t strideElemNum = inBuf.stride / dataSize;
    if (strideElemNum == 0 || width <= 0 || loopTimes <= 0) {
        LOG(ERROR) << "invalid stride copy params";
        return FAILED;
    }
    for (int64_t loop = 0; loop < loopTimes; ++loop) {
        float* destPtr = static_cast<float*>(inBuf.GetRawPtr()) + loop * strideElemNum;
        const float* srcPtr = srcData + loop * width;
        std::memcpy(destPtr, srcPtr, static_cast<size_t>(width) * dataSize);
    }
    return SUCCESS;
}

static int32_t CopyImageToTensor(const float* srcData, size_t srcCount, const TensorDesc& desc, TensorBuf& inBuf)
{
    if (inBuf.GetRawPtr() == nullptr) {
        LOG(ERROR) << "input tensor buffer is null";
        return FAILED;
    }
    if (srcData == nullptr || srcCount == 0) {
        LOG(ERROR) << "invalid source data";
        return FAILED;
    }
    if (desc.defaultStride == 0) {
        return CopyContiguousData(srcData, srcCount, desc, inBuf);
    }
    return CopyStridedData(srcData, desc, inBuf);
}

static std::vector<NmsBBox> Nms(std::vector<NmsBBox>& boxes, float iouThres)
{
    if (boxes.empty()) {
        return {};
    }
    std::sort(boxes.begin(), boxes.end(), [](const NmsBBox& a, const NmsBBox& b) {
        return a.score > b.score;
    });
    std::vector<NmsBBox> nmsResult;
    nmsResult.reserve(MAX_DET);
    std::vector<bool> keep(boxes.size(), true);
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (!keep[i]) {
            continue;
        }
        nmsResult.push_back(boxes[i]);
        if (nmsResult.size() >= static_cast<size_t>(MAX_DET)) {
            break;
        }
        const NmsBBox& boxI = boxes[i];
        const float areaI = (boxI.x2 - boxI.x1) * (boxI.y2 - boxI.y1);
        for (size_t j = i + NEXT_BOX_STEP; j < boxes.size(); ++j) {
            if (!keep[j]) {
                continue;
            }
            const NmsBBox& boxJ = boxes[j];
            const float interLeft = std::max(boxI.x1, boxJ.x1);
            const float interTop = std::max(boxI.y1, boxJ.y1);
            const float interRight = std::min(boxI.x2, boxJ.x2);
            const float interBottom = std::min(boxI.y2, boxJ.y2);
            const float interArea = std::max(0.0f, interRight - interLeft) *
                std::max(0.0f, interBottom - interTop);
            const float areaJ = (boxJ.x2 - boxJ.x1) * (boxJ.y2 - boxJ.y1);
            const float unionArea = areaI + areaJ - interArea;
            const float iou = (unionArea > 0.0f) ? interArea / unionArea : 0.0f;
            if (iou > iouThres) {
                keep[j] = false;
            }
        }
    }
    return nmsResult;
}

static void CalculateScaleAndPad(int originalHeight, int originalWidth, int targetWidth, int targetHeight,
    PostProcParam& tmpParam)
{
    if (originalWidth <= 0 || originalHeight <= 0) {
        tmpParam.scale = 0.0f;
        tmpParam.padWidth = 0;
        tmpParam.padHeight = 0;
        return;
    }
    tmpParam.scale = std::min(static_cast<float>(targetWidth) / std::max(originalWidth, MIN_DIM_SIZE),
        static_cast<float>(targetHeight) / std::max(originalHeight, MIN_DIM_SIZE));
    const float newWidth = originalWidth * tmpParam.scale;
    const float newHeight = originalHeight * tmpParam.scale;
    const int dw = targetWidth - static_cast<int>(newWidth);
    const int dh = targetHeight - static_cast<int>(newHeight);
    tmpParam.padWidth = dw / CENTER_ALIGN_DIVISOR;
    tmpParam.padHeight = dh / CENTER_ALIGN_DIVISOR;
}

static void ScaleBoxesAndKeypoints(std::vector<NmsBBox>& boxes,
    std::vector<std::array<float, KEY_POINT_TOTAL>>& keypoints,
    int originalWidth, int originalHeight, const PostProcParam& tmpParam)
{
    if (tmpParam.scale < SAFE_DIV_EPSILON) {
        return;
    }
    const float invScale = 1.0f / tmpParam.scale;
    const float maxWidth = static_cast<float>(originalWidth);
    const float maxHeight = static_cast<float>(originalHeight);
    for (size_t i = 0; i < boxes.size(); ++i) {
        NmsBBox& box = boxes[i];
        box.x1 = std::max(0.0f, std::min((box.x1 - tmpParam.padWidth) * invScale, maxWidth));
        box.y1 = std::max(0.0f, std::min((box.y1 - tmpParam.padHeight) * invScale, maxHeight));
        box.x2 = std::max(0.0f, std::min((box.x2 - tmpParam.padWidth) * invScale, maxWidth));
        box.y2 = std::max(0.0f, std::min((box.y2 - tmpParam.padHeight) * invScale, maxHeight));
        if (i < keypoints.size()) {
            auto& kps = keypoints[i];
            for (size_t k = 0; k + KEY_POINT_VALUE_COUNT <= KEY_POINT_TOTAL; k += KEY_POINT_VALUE_COUNT) {
                kps[k] = std::max(0.0f, std::min((kps[k] - tmpParam.padWidth) * invScale, maxWidth));
                kps[k + KP_OFFSET_Y] = std::max(0.0f, std::min((kps[k + KP_OFFSET_Y] - tmpParam.padHeight)
                    * invScale, maxHeight));
            }
        }
    }
}

static const float* GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc, std::vector<float>& preds)
{
    preds.clear();
    if (buf.GetRawPtr() == nullptr || desc.typeSize == 0) {
        LOG(ERROR) << "invalid output buffer or typeSize";
        return nullptr;
    }
    const size_t elemBytes = desc.typeSize / BYTE_BIT_NUM;
    if (elemBytes == 0 || buf.size < elemBytes) {
        LOG(ERROR) << "invalid element bytes or buffer size";
        return nullptr;
    }
    const size_t floatCount = buf.size / elemBytes;
    if (desc.typeSize == FP16_BIT_NUM) {
        const auto* fp16Data = static_cast<const uint16_t*>(buf.GetRawPtr());
        preds.resize(floatCount);
        for (size_t i = 0; i < floatCount; ++i) {
            preds[i] = HalfToFloat(fp16Data[i]);
        }
        return preds.data();
    }
    if (desc.typeSize == FP32_BIT_NUM) {
        return static_cast<const float*>(buf.GetRawPtr());
    }
    LOG(ERROR) << "unsupported output typeSize: " << desc.typeSize;
    return nullptr;
}

static std::vector<NmsBBox> GetBBoxFast(const float* data, size_t totalElements, float confThres)
{
    std::vector<NmsBBox> boxes;
    if (data == nullptr) {
        LOG(ERROR) << "GetBBoxFast data is null";
        return boxes;
    }
    if (totalElements != static_cast<size_t>(EXPECTED_TOTAL_ELEMENTS)) {
        LOG(ERROR) << "output size mismatch, expected " << EXPECTED_TOTAL_ELEMENTS << " got " << totalElements;
        return boxes;
    }
    for (int j = 0; j < NUM_BOXES; ++j) {
        const float score = data[SCORE_INDEX * NUM_BOXES + j];
        if (score < confThres) {
            continue;
        }
        const float cx = data[CX_ROW * NUM_BOXES + j];
        const float cy = data[CY_ROW * NUM_BOXES + j];
        const float w = data[W_ROW * NUM_BOXES + j];
        const float h = data[H_ROW * NUM_BOXES + j];
        NmsBBox box;
        box.x1 = cx - w / HALF_DIV;
        box.y1 = cy - h / HALF_DIV;
        box.x2 = cx + w / HALF_DIV;
        box.y2 = cy + h / HALF_DIV;
        box.score = score;
        box.anchorIndex = j;
        boxes.push_back(box);
    }
    std::sort(boxes.begin(), boxes.end(), [](const NmsBBox& a, const NmsBBox& b) {
        return a.score > b.score;
    });
    if (boxes.size() > static_cast<size_t>(PRE_NMS_TOP_K)) {
        boxes.resize(PRE_NMS_TOP_K);
    }
    return boxes;
}

static void FillKeypoints(const float* data, const std::vector<NmsBBox>& boxes,
    std::vector<std::array<float, KEY_POINT_TOTAL>>& keypoints)
{
    if (data == nullptr || boxes.empty()) {
        return;
    }
    keypoints.resize(boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        const int j = boxes[i].anchorIndex;
        auto& kps = keypoints[i];
        for (int k = 0; k < KEY_POINT_NUM; ++k) {
            const int kpBase = KEY_POINT_BASE + k * KEY_POINT_VALUE_COUNT;
            for (int v = 0; v < KEY_POINT_VALUE_COUNT; ++v) {
                kps[k * KEY_POINT_VALUE_COUNT + v] = data[(kpBase + v) * NUM_BOXES + j];
            }
        }
    }
}

static void AppendFloat(std::string& out, float val)
{
    if (val < 0.0f) {
        out += '-';
        val = -val;
    }
    if (!std::isfinite(val)) {
        out += "0.000000";
        return;
    }
    uint32_t intPart = static_cast<uint32_t>(val);
    float frac = val - static_cast<float>(intPart);
    if (intPart == 0) {
        out += '0';
    } else {
        char tmp[12];
        int len = 0;
        while (intPart > 0) {
            tmp[len++] = static_cast<char>(DIGIT_CHAR_BASE + static_cast<int>(intPart % DECIMAL_BASE));
            intPart /= DECIMAL_BASE;
        }
        while (len > 0) {
            out += tmp[--len];
        }
    }
    out += '.';
    for (int i = 0; i < FRACTION_DIGITS; ++i) {
        frac *= DECIMAL_BASE;
        int digit = static_cast<int>(frac);
        if (digit < 0) { digit = 0; }
        if (digit > MAX_DIGIT_VALUE) { digit = MAX_DIGIT_VALUE; }
        out += static_cast<char>(DIGIT_CHAR_BASE + digit);
        frac -= static_cast<float>(digit);
    }
}

static int32_t SaveTxtResults(const std::vector<NmsBBox>& results,
    const std::vector<std::array<float, KEY_POINT_TOTAL>>& keypoints,
    const std::string& saveTxt, const std::string& fileName)
{
    if (saveTxt.empty()) {
        return SUCCESS;
    }
    if (!CreateDirectoryRecursive(saveTxt)) {
        LOG(ERROR) << "failed to create txt directory: " << saveTxt;
        return FAILED;
    }
    const std::string txtPath = saveTxt + "/" + fileName + ".txt";
    const int fd = open(txtPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, FILE_MODE);
    if (fd < 0) {
        LOG(ERROR) << "failed to open txt file: " << txtPath;
        return FAILED;
    }
    std::string buf;
    buf.reserve(results.size() * TXT_LINE_MAX_BYTES);
    for (size_t i = 0; i < results.size(); ++i) {
        const NmsBBox& box = results[i];
        const float width = box.x2 - box.x1;
        const float height = box.y2 - box.y1;
        buf += PERSON_CLASS_ID_CHAR;
        buf += ' ';
        AppendFloat(buf, box.score);
        buf += ' ';
        AppendFloat(buf, box.x1);
        buf += ' ';
        AppendFloat(buf, box.y1);
        buf += ' ';
        AppendFloat(buf, width);
        buf += ' ';
        AppendFloat(buf, height);
        const auto& kps = keypoints[i];
        for (size_t k = 0; k < KEY_POINT_TOTAL; ++k) {
            buf += ' ';
            AppendFloat(buf, kps[k]);
        }
        buf += '\n';
    }
    const ssize_t written = write(fd, buf.data(), buf.size());
    close(fd);
    if (written < 0 || static_cast<size_t>(written) != buf.size()) {
        LOG(ERROR) << "failed to write txt file: " << txtPath;
        return FAILED;
    }
    return SUCCESS;
}

static int32_t SaveBinResult(const TensorBuf& outBuf, const std::string& saveBin, const std::string& fileName)
{
    if (saveBin.empty()) {
        return SUCCESS;
    }
    if (!CreateDirectoryRecursive(saveBin)) {
        LOG(ERROR) << "failed to create bin directory: " << saveBin;
        return FAILED;
    }
    const std::string binPath = saveBin + "/" + fileName + "_output_0.bin";
    std::ofstream binFile(binPath, std::ios::binary);
    if (!binFile.is_open()) {
        LOG(ERROR) << "failed to open bin file: " << binPath;
        return FAILED;
    }
    binFile.write(static_cast<const char*>(outBuf.GetRawPtr()), static_cast<std::streamsize>(outBuf.size));
    binFile.close();
    if (chmod(binPath.c_str(), FILE_MODE) != 0) {
        LOG(ERROR) << "failed to set bin permissions";
        return FAILED;
    }
    return SUCCESS;
}

struct DetectionOutput {
    std::vector<NmsBBox> nmsResult;
    std::vector<std::array<float, KEY_POINT_TOTAL>> keypoints;
};

static int32_t ParseDetections(TensorBuf& inBuf, TensorDesc& desc, const Yolov11sPoseParam& cfgParam,
    DetectionOutput& output)
{
    std::vector<float> detectionsPreds;
    const float* data = GetOutDataAsFP32(inBuf, desc, detectionsPreds);
    if (data == nullptr) {
        LOG(ERROR) << "failed to convert output to float32";
        return FAILED;
    }
    const size_t totalElements = detectionsPreds.size() > 0 ? detectionsPreds.size() :
        (inBuf.size / sizeof(float));

    std::vector<NmsBBox> boxes = GetBBoxFast(data, totalElements, cfgParam.confThres);

    output.nmsResult = Nms(boxes, cfgParam.nmsThres);
    if (output.nmsResult.size() > static_cast<size_t>(MAX_DET)) {
        output.nmsResult.resize(MAX_DET);
    }

    FillKeypoints(data, output.nmsResult, output.keypoints);
    return SUCCESS;
}

int32_t Yolov11sPoseProcess::PreProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& outBufs,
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
    auto& cfgParam = std::any_cast<Yolov11sPoseParam&>(param->get());
    for (size_t i = 0; i < fileLists.size(); ++i) {
        const std::string imgPath = fileLists[i];
        cv::Mat im0 = cv::imread(imgPath, cv::IMREAD_COLOR);
        if (im0.empty()) {
            LOG(ERROR) << "failed to read image: " << imgPath;
            return FAILED;
        }
        cfgParam.srcImgWidth = im0.cols;
        cfgParam.srcImgHeight = im0.rows;
        std::vector<float> nchwData = ConvertToNchwFloat(im0, cfgParam.targetWidth, cfgParam.targetHeight);
        if (nchwData.empty()) {
            LOG(ERROR) << "failed to preprocess image: " << imgPath;
            return FAILED;
        }
        if (CopyImageToTensor(nchwData.data(), nchwData.size(), descs[i], outBufs[i]) != SUCCESS) {
            LOG(ERROR) << "failed to copy input tensor: " << imgPath;
            return FAILED;
        }
    }
    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t Yolov11sPoseProcess::PostProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.empty() || inBufs.empty() || descs.empty()) {
        LOG(ERROR) << "invalid empty postprocess input";
        return FAILED;
    }
    auto& cfgParam = std::any_cast<Yolov11sPoseParam&>(param->get());
    const size_t imgIdx = 0;
    const std::string fileName = GetFileName(fileLists[imgIdx]);
    if (inBufs[imgIdx].GetRawPtr() == nullptr) {
        LOG(ERROR) << "output buffer is null, image: " << fileLists[imgIdx];
        return FAILED;
    }

    DetectionOutput detOutput;
    if (ParseDetections(inBufs[imgIdx], descs[imgIdx], cfgParam, detOutput) != SUCCESS) {
        return FAILED;
    }

    PostProcParam tmpParam;
    CalculateScaleAndPad(cfgParam.srcImgHeight, cfgParam.srcImgWidth, cfgParam.targetWidth,
        cfgParam.targetHeight, tmpParam);
    ScaleBoxesAndKeypoints(detOutput.nmsResult, detOutput.keypoints, cfgParam.srcImgWidth,
        cfgParam.srcImgHeight, tmpParam);

    SaveBinResult(inBufs[imgIdx], cfgParam.saveBin, fileName);
    SaveTxtResults(detOutput.nmsResult, detOutput.keypoints, cfgParam.saveTxt, fileName);
    LOG(INFO) << "Finished yolo11s-pose postprocess successfully, " << fileLists[0];
    return SUCCESS;
}

int32_t Yolov11sPoseProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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

int32_t Yolov11sPoseProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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
