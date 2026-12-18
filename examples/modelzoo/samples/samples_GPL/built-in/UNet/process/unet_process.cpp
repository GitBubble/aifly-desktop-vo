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

#include "unet_process.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "PillowResize/PillowResize.hpp"
#include "log.h"
#include "utils.h"

namespace Infer {
namespace {

constexpr int BYTE_BIT_NUM = 8;

constexpr int RGB_CHANNELS = 3;
constexpr double NORMALIZED = 255.0;
constexpr float THRESHOLD_VALUE = 0.5f;
constexpr float MAX_BINARY_VALUE = 1.0f;

}

cv::Mat UnetProcess::PillowResizeNoRatio(const cv::Mat& img, int targetSize)
{
    if (targetSize <= 0) {
        return img;
    }
    return PillowResize::resize(img, cv::Size(targetSize, targetSize), PillowResize::INTERPOLATION_BILINEAR);
}

cv::Mat UnetProcess::HwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == RGB_CHANNELS);
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);

    cv::Mat chwMat(RGB_CHANNELS, hwcImg.rows * hwcImg.cols, hwcImg.depth());
    chwMat = cv::Scalar(0);

    for (int channelIdx = 0; channelIdx < RGB_CHANNELS; ++channelIdx) {
        cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
        flatChannel.copyTo(chwMat.row(channelIdx));
    }
    return chwMat;
}

cv::Mat UnetProcess::ProcessSingleImage(const std::string& imgPath, int resize)
{
    cv::Mat img = cv::imread(imgPath, cv::IMREAD_UNCHANGED);
    if (img.empty()) {
        LOG(ERROR) << "Failed to read image: " << imgPath;
        return {};
    }
    cv::Mat rgbMat;
    cv::cvtColor(img, rgbMat, cv::COLOR_BGR2RGB);
    cv::Mat image = PillowResizeNoRatio(rgbMat, resize);

    image.convertTo(image, CV_32FC3);
    cv::Mat doubleTemp;
    image.convertTo(doubleTemp, CV_64FC3);
    doubleTemp /= NORMALIZED;
    doubleTemp.convertTo(image, CV_32FC3);
    image = HwcToChw(image);
    return image;
}

bool UnetProcess::ReadImgFileToBuf(cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf)
{
    if (desc.defaultStride == 0) {
        desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
        inBuf.stride = desc.defaultStride;
    }
    int64_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
        loopTimes *= desc.dims[loop];
    }

    int64_t width = desc.dims[desc.dimCount - 1];
    size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
    size_t strideElemNum = inBuf.stride / dataSize;

    const float* srcData = chwImg.ptr<float>();

    for (int64_t loop = 0; loop < loopTimes; loop++) {
        float* destPtr = static_cast<float*>(inBuf.GetRawPtr()) + loop * strideElemNum;
        const float* srcPtr = srcData + loop * width;
        if (destPtr == nullptr || srcPtr == nullptr) {
            LOG(ERROR) << "Null pointer detected";
            return false;
        }
        std::copy_n(srcPtr, width, destPtr);
    }
    return true;
}

int32_t UnetProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<UnetParam&>(tmp);

    LOG(INFO) << "start UnetPreprocess";
    for (size_t i = 0; i < fileList.size(); ++i) {
        cv::Mat image = ProcessSingleImage(fileList[i], cfgParam.resize);
        if (image.empty()) {
            LOG(ERROR) << "fail to preprocess " << fileList[i];
            return FAILED;
        }

        size_t imageSize = image.total() * image.elemSize();
        if (inBufs[i].size != imageSize) {
            inBufs[i] = TensorBuf(imageSize, 0);
        }
        if (!image.isContinuous()) {
            image = image.clone();
        }

        if (!ReadImgFileToBuf(image, inDescs[i], inBufs[i])) {
            LOG(ERROR) << "fail to memcpy";
            return FAILED;
        }
    }
    return SUCCESS;
}

int32_t UnetProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<UnetParam&>(tmp);

    if (tensorBufs.empty() || fileList.empty()) {
        LOG(INFO) << "tensorBufs or fileList empty, NO OUT";
        return FAILED;
    }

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

    for (size_t i = 0; i < tensorBufs.size(); i++) {
        cv::Mat maskBinary = ProcessMask(tensorBufs[i], tensorDescs[i]);
        SaveResult(tensorBufs[i], maskBinary, fileList[i], binPath, jpgPath);
    }
    LOG(INFO) << "dump final data success " << fileList[0];
    return SUCCESS;
}

cv::Mat UnetProcess::ProcessMask(const TensorBuf& buf, const TensorDesc& desc)
{
    TensorDesc localDesc = desc;
    if (localDesc.defaultStride == 0) {
        localDesc.defaultStride = localDesc.dims[localDesc.dimCount - 1] * localDesc.typeSize / BYTE_BIT_NUM;
    }
    float* data = static_cast<float*>(buf.GetRawPtr());
    size_t size = localDesc.dims[localDesc.dimCount - 1];
    cv::Mat mask(static_cast<int>(size), static_cast<int>(size), CV_32FC1, data);
    cv::Mat maskSigmoid;
    cv::Mat transformMat = cv::Mat::eye(1, 1, CV_32F);
    cv::transform(mask, maskSigmoid, transformMat);
    maskSigmoid.forEach<float>([](float& pixel, const int* /* position */) -> void {
        pixel = 1.0f / (1.0f + exp(-pixel));
    });
    cv::Mat maskBinary;
    cv::threshold(maskSigmoid, maskBinary, THRESHOLD_VALUE, MAX_BINARY_VALUE, cv::THRESH_BINARY);
    maskBinary.convertTo(maskBinary, CV_8UC1, NORMALIZED);
    return maskBinary;
}

std::string UnetProcess::GetFileName(const std::string& filePath)
{
    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");
    if (start != std::string::npos && end != std::string::npos && end > start) {
        return filePath.substr(start + 1, end - start - 1);
    }
    return filePath;
}

void UnetProcess::SaveResult(const TensorBuf& buf, const cv::Mat& maskBinary,
                             const std::string& filePath,
                             const std::string& binPath, const std::string& jpgPath)
{
    std::string fileName = GetFileName(filePath);
    if (!jpgPath.empty()) {
        std::string imgName = jpgPath + "/" + fileName + ".jpg";
        cv::imwrite(imgName, maskBinary);
    }
    if (!binPath.empty()) {
        std::string binFile = binPath + "/" + fileName + "_0.bin";
        std::ofstream file(binFile, std::ios::binary);
        if (file.is_open()) {
            file.write(static_cast<const char*>(buf.GetRawPtr()), buf.size);
            file.close();
        } else {
            LOG(ERROR) << "open " << filePath << " result bin failed";
        }
    }
}

int32_t UnetProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t UnetProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

}
