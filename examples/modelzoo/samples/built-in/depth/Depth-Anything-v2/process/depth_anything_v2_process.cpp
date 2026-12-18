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

#include "depth_anything_v2_process.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include "log.h"
#include "utils.h"

namespace Infer {
namespace {

constexpr int BYTE_BIT_NUM = 8;
constexpr double ROUND_HALF = 0.5;
constexpr double ROUND_FACTOR = 2.0;
constexpr int MULTIPLE_OF_2 = 2;
constexpr int MULTIPLE_OF_3 = 3;
constexpr float MAX_DEPTH_VALUE = 255.0f;
constexpr int PAD_DIVISOR = 2;
constexpr int DIM_HEIGHT = 1;
constexpr int DIM_WIDTH = 2;
constexpr int NORM_CHANNEL_R = 0;
constexpr int NORM_CHANNEL_G = 1;
constexpr int NORM_CHANNEL_B = 2;

double RoundHalfToEven(double d)
{
    double i;
    double f = std::modf(d, &i);
    if (std::abs(f) == ROUND_HALF) {
        if (std::fmod(std::abs(i), ROUND_FACTOR) == 1.0) {
            return i + (i > 0 ? 1.0 : -1.0);
        } else {
            return i;
        }
    }
    return std::round(d);
}

}

int DepthAnythingV2Process::ConstrainToMultipleOf(double x, int multipleOf, int minVal, int maxVal)
{
    if (multipleOf <= 0) {
        return static_cast<int>(x);
    }
    double ratio = x / static_cast<double>(multipleOf);
    int y = static_cast<int>(RoundHalfToEven(ratio) * multipleOf);
    if (maxVal > 0 && y > maxVal) {
        y = static_cast<int>(std::floor(ratio) * multipleOf);
    }
    if (y < minVal) {
        y = static_cast<int>(std::ceil(ratio) * multipleOf);
    }
    return y;
}

cv::Mat DepthAnythingV2Process::ResizeInput(ResizeParam &param)
{
    int h = param.img.rows;
    int w = param.img.cols;

    double scaleHeight = static_cast<double>(param.inputSize) / h;
    double scaleWidth = static_cast<double>(param.inputSize) / w;

    if (scaleWidth < scaleHeight) {
        scaleHeight = scaleWidth;
    } else {
        scaleWidth = scaleHeight;
    }

    int newH = ConstrainToMultipleOf(scaleHeight * h, param.ensureMultipleOf, 0, param.inputSize);
    int newW = ConstrainToMultipleOf(scaleWidth * w, param.ensureMultipleOf, 0, param.inputSize);

    cv::Mat resized;
    cv::resize(param.img, resized, cv::Size(newW, newH), 0, 0, cv::INTER_CUBIC);

    int padH = param.inputSize - newH;
    int padW = param.inputSize - newW;

    param.topPad = padH / PAD_DIVISOR;
    param.bottomPad = padH - param.topPad;
    param.leftPad = padW / PAD_DIVISOR;
    param.rightPad = padW - param.leftPad;

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, param.topPad, param.bottomPad, param.leftPad, param.rightPad,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return padded;
}

cv::Mat DepthAnythingV2Process::HwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == MULTIPLE_OF_3);
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);

    cv::Mat chwMat(MULTIPLE_OF_3, hwcImg.rows * hwcImg.cols, hwcImg.depth());
    chwMat = cv::Scalar(0);

    for (int channelIdx = 0; channelIdx < MULTIPLE_OF_3; ++channelIdx) {
        cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
        flatChannel.copyTo(chwMat.row(channelIdx));
    }
    return chwMat;
}

bool DepthAnythingV2Process::ReadImgToBufDpico(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
{
    auto* bufPtr = static_cast<uint8_t*>(inBuf.GetRawPtr());
    size_t width = desc.dims[desc.dimCount - 1];
    size_t lineSize = width * desc.typeSize / BYTE_BIT_NUM;
    for (size_t i = 0; i < desc.dims[DIM_HEIGHT] * desc.dims[DIM_WIDTH]; i++) {
        std::copy_n(mat.data + i * lineSize, lineSize, bufPtr + i * desc.defaultStride);
    }
    return true;
}

bool DepthAnythingV2Process::ReadImgToBufDlite(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
{
    constexpr int fp16BitNum = 16;
    constexpr int fp32BitNum = 32;
    if (desc.typeSize == fp16BitNum) {
        LOG(INFO) << "ReadImgToBufDlite FP16_BIT_NUM";
        size_t dataCount = mat.total();
        const float* srcData = mat.ptr<float>();
        std::vector<uint16_t> fp16Data(dataCount);
        for (size_t i = 0; i < dataCount; ++i) {
            fp16Data[i] = FloatToHalf(srcData[i]);
        }
        if (desc.defaultStride == 0) {
            std::copy_n(fp16Data.data(), dataCount, static_cast<uint16_t*>(inBuf.GetRawPtr()));
        } else {
            size_t loopTimes = 1;
            for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
                loopTimes *= desc.dims[loop];
            }
            size_t width = desc.dims[desc.dimCount - 1];
            size_t lineSize = width * desc.typeSize / BYTE_BIT_NUM;
            for (size_t loop = 0; loop < loopTimes; loop++) {
                auto* dst = static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * desc.defaultStride;
                std::copy_n(reinterpret_cast<const uint8_t*>(fp16Data.data()) + loop * lineSize, lineSize, dst);
            }
        }
    } else {
        LOG(INFO) << "ReadImgToBufDlite FP32_BIT_NUM";
        size_t matTotalBytes = mat.total() * mat.elemSize();
        if (desc.defaultStride == 0) {
            std::copy_n(mat.data, matTotalBytes, static_cast<uint8_t*>(inBuf.GetRawPtr()));
        } else {
            size_t loopTimes = 1;
            for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
                loopTimes *= desc.dims[loop];
            }
            size_t width = desc.dims[desc.dimCount - 1];
            size_t lineSize = width * desc.typeSize / BYTE_BIT_NUM;
            for (size_t loop = 0; loop < loopTimes; loop++) {
                auto* dst = static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * desc.defaultStride;
                std::copy_n(mat.data + loop * lineSize, lineSize, dst);
            }
        }
    }
    return true;
}

bool DepthAnythingV2Process::ExtractTensorData(TensorBuf& outBuf, TensorDesc& outDesc,
                                               std::vector<float>& noStrideBuf)
{
    int64_t lastDim = outDesc.dims[outDesc.dimCount - 1];
    size_t dataSize = outDesc.typeSize / BYTE_BIT_NUM;
    size_t lastDimSize = dataSize * lastDim;
    size_t loopNum = outBuf.size / outBuf.stride;
    size_t strideElemNum = outBuf.stride / dataSize;
    size_t invalidSize = outBuf.stride - lastDimSize;
    float* outData = static_cast<float*>(outBuf.GetRawPtr());
    size_t outSize = outBuf.size / dataSize;

    if (invalidSize == 0) {
        LOG(INFO) << "not stride invalid space, return directly";
        noStrideBuf.assign(outData, outData + outSize);
    } else {
        std::vector<float> tempBuf(outData, outData + outSize);
        for (size_t i = 0; i < loopNum; ++i) {
            size_t offset = i * strideElemNum;
            for (int64_t index = 0; index < lastDim; index++) {
                noStrideBuf.push_back(tempBuf[offset + index]);
            }
        }
    }

    if (noStrideBuf.empty()) {
        LOG(ERROR) << "noStrideBuf malloc fail";
        return false;
    }
    return true;
}

cv::Mat DepthAnythingV2Process::VisualizeDepthMap(const cv::Mat& depthMap, const std::string& outputPath)
{
    CV_Assert(depthMap.type() == CV_32FC1 || depthMap.type() == CV_64FC1);
    cv::Mat processedDepth = depthMap.clone();

    double minVal = std::numeric_limits<double>::max();
    double maxVal = std::numeric_limits<double>::lowest();

    if (processedDepth.type() == CV_32FC1) {
        for (int i = 0; i < processedDepth.rows; ++i) {
            for (int j = 0; j < processedDepth.cols; ++j) {
                UpdateDepthPixel(processedDepth, i, j, minVal, maxVal);
            }
        }
    }

    if (minVal > maxVal) {
        minVal = 0;
        maxVal = 1;
    }

    if (maxVal > minVal) {
        processedDepth.convertTo(processedDepth, CV_32F, MAX_DEPTH_VALUE / (maxVal - minVal),
                                 -minVal * MAX_DEPTH_VALUE / (maxVal - minVal));
    } else {
        processedDepth = cv::Mat::zeros(processedDepth.size(), CV_32F);
    }

    processedDepth.convertTo(processedDepth, CV_8U);
    cv::applyColorMap(processedDepth, processedDepth, cv::COLORMAP_JET);

    if (!outputPath.empty()) {
        cv::imwrite(outputPath, processedDepth);
        LOG(INFO) << "save jpg success";
    }
    return processedDepth;
}

void DepthAnythingV2Process::UpdateDepthPixel(cv::Mat& depth, int row, int col,
    double& minVal, double& maxVal)
{
    float value = depth.at<float>(row, col);
    if (std::isnan(value) || std::isinf(value)) {
        depth.at<float>(row, col) = 0.0f;
    } else if (value > 0) {
        minVal = std::min(minVal, static_cast<double>(value));
        maxVal = std::max(maxVal, static_cast<double>(value));
    }
}

int32_t DepthAnythingV2Process::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<DepthAnythingV2Param&>(tmp);

    bool isDpico = (cfgParam.platformType == PlatformType::SVP_NNN);
    LOG(INFO) << "Detected " << (isDpico ? "dpico " : "dlite ");
    LOG(INFO) << "Processing file num: " << fileList.size();

    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        LOG(INFO) << "imgPath: " << imgPath;
        cv::Mat im0 = cv::imread(imgPath);
        if (im0.empty()) {
            LOG(ERROR) << "Failed to read image: " << imgPath;
            return FAILED;
        }

        cfgParam.origImgWidth = im0.cols;
        cfgParam.origImgHeight = im0.rows;

        ResizeParam resizeParam{im0, cfgParam.inputSize, cfgParam.ensureMultipleOf};
        cv::Mat processed = ResizeInput(resizeParam);

        cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);

        cv::Mat floatImg;
        processed.convertTo(floatImg, CV_32FC3, 1.0 / MAX_DEPTH_VALUE);

        std::vector<cv::Mat> channels(MULTIPLE_OF_3);
        cv::split(floatImg, channels);
        channels[NORM_CHANNEL_R] = (channels[NORM_CHANNEL_R] - 0.485f) / 0.229f;
        channels[NORM_CHANNEL_G] = (channels[NORM_CHANNEL_G] - 0.456f) / 0.224f;
        channels[NORM_CHANNEL_B] = (channels[NORM_CHANNEL_B] - 0.406f) / 0.225f;
        cv::merge(channels, floatImg);

        cv::Mat finalImg = HwcToChw(floatImg);
        if (!finalImg.isContinuous()) {
            finalImg = finalImg.clone();
        }

        if (isDpico) {
            ReadImgToBufDpico(finalImg, inDescs[i], inBufs[i]);
        } else {
            ReadImgToBufDlite(finalImg, inDescs[i], inBufs[i]);
        }
        LOG(INFO) << "read end: " << imgPath;
    }

    LOG(INFO) << "DepthAnythingV2 PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t DepthAnythingV2Process::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<DepthAnythingV2Param&>(tmp);

    LOG(INFO) << "start post";
    const std::string& filePath = fileList[0];

    std::string binPath = cfgParam.saveResultBin;
    std::string jpgPath = cfgParam.saveResultJpg;
    if (!binPath.empty() && !CreateDirectoryRecursive(binPath)) {
        LOG(ERROR) << "Create result bin directory failed: " << binPath;
        return FAILED;
    }
    if (!jpgPath.empty() && !CreateDirectoryRecursive(jpgPath)) {
        LOG(ERROR) << "Create result jpg directory failed: " << jpgPath;
        return FAILED;
    }

    std::vector<float> temp;
    if (tensorDescs[0].defaultStride == 0) {
        tensorDescs[0].defaultStride =
            tensorDescs[0].dims[tensorDescs[0].dimCount - 1] * tensorDescs[0].typeSize / BYTE_BIT_NUM;
        tensorBufs[0].stride = tensorDescs[0].defaultStride;
    }
    if (!ExtractTensorData(tensorBufs[0], tensorDescs[0], temp)) {
        return FAILED;
    }

    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");
    std::string fileName = filePath.substr(start + 1, end - start - 1);

    cv::Mat resizedDepth = CropAndResizeDepth(temp, cfgParam);
    SaveDepthResult(resizedDepth, fileName, binPath, jpgPath, temp);

    return SUCCESS;
}

cv::Mat DepthAnythingV2Process::CropAndResizeDepth(const std::vector<float>& temp,
    const DepthAnythingV2Param& cfgParam)
{
    int h = cfgParam.origImgHeight;
    int w = cfgParam.origImgWidth;
    int inputSize = cfgParam.inputSize;
    int ensureMultipleOf = cfgParam.ensureMultipleOf;

    double scaleHeight = static_cast<double>(inputSize) / h;
    double scaleWidth = static_cast<double>(inputSize) / w;
    if (scaleWidth < scaleHeight) {
        scaleHeight = scaleWidth;
    } else {
        scaleWidth = scaleHeight;
    }

    int newH = ConstrainToMultipleOf(scaleHeight * h, ensureMultipleOf, 0, inputSize);
    int newW = ConstrainToMultipleOf(scaleWidth * w, ensureMultipleOf, 0, inputSize);

    int padH = inputSize - newH;
    int padW = inputSize - newW;
    int topPad = padH / PAD_DIVISOR;
    int bottomPad = padH - topPad;
    int leftPad = padW / PAD_DIVISOR;
    int rightPad = padW - leftPad;

    cv::Mat inferenceResult(inputSize, inputSize, CV_32FC1, const_cast<float*>(temp.data()));
    int cropHeight = inputSize - bottomPad - topPad;
    int cropWidth = inputSize - rightPad - leftPad;
    cv::Rect roi(leftPad, topPad, cropWidth, cropHeight);
    cv::Mat croppedArray = inferenceResult(roi);

    cv::Mat resizedDepth;
    cv::resize(croppedArray, resizedDepth, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    return resizedDepth;
}

void DepthAnythingV2Process::SaveDepthResult(const cv::Mat& resizedDepth, const std::string& fileName,
                                             const std::string& binPath, const std::string& jpgPath,
                                             std::vector<float>& temp)
{
    if (!binPath.empty()) {
        std::string binName = binPath + "/" + fileName + "_0.bin";
        std::ofstream fout(binName, std::ios::out | std::ios::binary);
        if (fout.good()) {
            fout.write(reinterpret_cast<const char*>(resizedDepth.data),
                       resizedDepth.total() * resizedDepth.elemSize());
            fout.close();
        } else {
            LOG(ERROR) << "Failed to save bin file";
        }
    }
    temp.clear();
    temp.shrink_to_fit();

    if (!jpgPath.empty()) {
        std::string jpgName = jpgPath + "/" + fileName + ".jpg";
        VisualizeDepthMap(resizedDepth, jpgName);
    }
}

int32_t DepthAnythingV2Process::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t DepthAnythingV2Process::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

}
