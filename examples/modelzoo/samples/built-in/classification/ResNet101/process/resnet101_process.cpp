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

#include "resnet101_process.h"
#include <algorithm>
#include <fstream>
#include <map>
#include <regex>
#include <cstring>
#include <sys/stat.h>
#include "log.h"
#include "mdl_base.h"

namespace Infer {

constexpr int RGB_CHANNELS = 3;
constexpr int HALF_DIVISOR = 2;
constexpr int TOP_K = 5;
constexpr int RGBA_CHANNELS = 4;

cv::Mat ResNet101Process::PillowResizeKeepRatio(const cv::Mat& img, int targetSize,
    int32_t interpolation)
{
    if (targetSize <= 0) {
        return img;
    }
    int width = img.cols;
    int height = img.rows;
    if ((width <= height && width == targetSize) || (height <= width && height == targetSize)) {
        return img;
    }
    cv::Mat targetImg;
    if (width < height) {
        int newWidth = targetSize;
        int newHeight = static_cast<int>(height * static_cast<float>(targetSize) / width);
        targetImg = PillowResize::resize(img, cv::Size(newWidth, newHeight), interpolation);
    } else {
        int newHeight = targetSize;
        int newWidth = static_cast<int>(width * static_cast<float>(targetSize) / height);
        targetImg = PillowResize::resize(img, cv::Size(newWidth, newHeight), interpolation);
    }
    return targetImg;
}

cv::Mat ResNet101Process::CenterCrop(const cv::Mat& img, int cropSize)
{
    if (cropSize <= 0) {
        return img;
    }
    int width = img.cols;
    int height = img.rows;
    int startX = std::max(0, (width - cropSize) / HALF_DIVISOR);
    int startY = std::max(0, (height - cropSize) / HALF_DIVISOR);
    int cropWidth = std::min(cropSize, width - startX);
    int cropHeight = std::min(cropSize, height - startY);
    return img(cv::Rect(startX, startY, cropWidth, cropHeight)).clone();
}

cv::Mat ResNet101Process::HwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == RGB_CHANNELS);
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);
    cv::Mat chwMat(RGB_CHANNELS, hwcImg.rows * hwcImg.cols, hwcImg.depth());
    for (int c = 0; c < RGB_CHANNELS; ++c) {
        channels[c].reshape(1, 1).copyTo(chwMat.row(c));
    }
    return chwMat;
}

cv::Mat ResNet101Process::ConvertImageToRgb(const std::string& filename)
{
    cv::Mat img = cv::imread(filename, cv::IMREAD_UNCHANGED);
    if (img.empty()) {
        LOG(ERROR) << "fail to imread, path : " << filename;
        return {};
    }
    cv::Mat rgbMat;
    if (img.channels() == RGB_CHANNELS) {
        cv::cvtColor(img, rgbMat, cv::COLOR_BGR2RGB);
    } else if (img.channels() == RGBA_CHANNELS) {
        cv::cvtColor(img, rgbMat, cv::COLOR_BGRA2RGB);
    } else if (img.channels() == 1) {
        cv::cvtColor(img, rgbMat, cv::COLOR_GRAY2RGB);
    } else {
        return {};
    }
    return rgbMat;
}

int32_t ResNet101Process::PreProcess(std::vector<std::string>& fileList,
    std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<ResNet101Param&>(tmp);

    for (size_t i = 0; i < fileList.size(); ++i) {
        cv::Mat rgbMat = ConvertImageToRgb(fileList[i]);
        if (rgbMat.empty()) {
            LOG(ERROR) << "fail to convert image to rgb";
            return FAILED;
        }
        cv::Mat image = CenterCrop(
            PillowResizeKeepRatio(rgbMat, cfgParam.resizeValue),
            cfgParam.centerCropValue);
        image.convertTo(image, CV_8U);
        if (cfgParam.chwFlag) {
            image = HwcToChw(image);
        }
        if (!image.isContinuous()) {
            image = image.clone();
        }
        size_t imageSize = image.total() * image.elemSize();
        if (!PadDataToTensorBuf(image.data, imageSize, inDescs[i], inBufs[i])) {
            LOG(ERROR) << "fail to pad data";
            return FAILED;
        }
    }
    return SUCCESS;
}

int32_t ResNet101Process::PostProcess(std::vector<std::string>& fileList,
    std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<ResNet101Param&>(tmp);

    if (tensorBufs.size() != 1 || fileList.size() != 1) {
        return FAILED;
    }

    size_t num = tensorBufs[0].size / sizeof(float);
    std::vector<std::pair<float, size_t>> result(num);
    float* outData = static_cast<float*>(tensorBufs[0].GetRawPtr());
    for (size_t j = 0; j < num; ++j) {
        result[j].first = outData[j];
        result[j].second = j;
    }
    std::sort(result.begin(), result.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    PrintTopK(result, fileList[0]);

    if (!cfgParam.saveResultTxt.empty()) {
        if (SaveTxtResult(result, fileList[0], cfgParam.saveResultTxt) != SUCCESS) {
            return FAILED;
        }
    }

    if (!cfgParam.saveResultBin.empty()) {
        SaveBinResult(tensorBufs[0], fileList[0], cfgParam.saveResultBin);
    }

    return SUCCESS;
}

void ResNet101Process::PrintTopK(const std::vector<std::pair<float, size_t>>& result,
                                 const std::string& filePath)
{
    LOG(INFO) << filePath << " inference result top 5:";
    int cnt = 0;
    for (auto it = result.begin(); it != result.end(); ++it) {
        if (++cnt > TOP_K) {
            break;
        }
        LOG(INFO) << "top " << cnt << ": index[" << it->second << "] value[" << it->first << "]";
    }
}

int32_t ResNet101Process::SaveTxtResult(const std::vector<std::pair<float, size_t>>& result,
                                        const std::string& filePath, const std::string& savePath)
{
    if (!CreateDirectoryRecursive(savePath)) {
        LOG(ERROR) << "Create result txt directory failed: " << savePath;
        return FAILED;
    }
    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");
    std::string fileName = filePath.substr(start, end - start);
    std::string txtFile = savePath + fileName + "_0.txt";
    std::ofstream fout(txtFile, std::ios::out | std::ios::trunc);
    if (!fout.good()) {
        LOG(ERROR) << "create output file failed " << txtFile;
        return FAILED;
    }
    for (auto& t : result) {
        fout << t.second << "," << t.first << "\n";
    }
    fout.close();
    return SUCCESS;
}

int32_t ResNet101Process::SaveBinResult(const TensorBuf& tensorBuf,
                                        const std::string& filePath, const std::string& savePath)
{
    if (!CreateDirectoryRecursive(savePath)) {
        LOG(ERROR) << "Create result bin directory failed: " << savePath;
        return FAILED;
    }
    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");
    std::string fileName = filePath.substr(start, end - start);
    std::string binFile = savePath + fileName + "_0.bin";
    std::ofstream fout(binFile, std::ios::out | std::ios::binary | std::ios::trunc);
    if (fout.good()) {
        fout.write(static_cast<const char*>(tensorBuf.GetRawPtr()), tensorBuf.size);
        fout.close();
    }
    return SUCCESS;
}

int32_t ResNet101Process::PreProcess(std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t ResNet101Process::PostProcess(std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

}
