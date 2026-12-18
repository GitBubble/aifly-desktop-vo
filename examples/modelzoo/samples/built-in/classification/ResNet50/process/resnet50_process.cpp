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

#include "resnet50_process.h"
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>
#include <sys/stat.h>
#include <sys/types.h>
#include <regex>
#include "log.h"
#include "PillowResize/PillowResize.hpp"
#include "mdl_base.h"
#include "utils.h"

namespace Infer {
    constexpr int RGB_CHANNELS = 3;   // RGB图像通道数
    constexpr int RGBA_CHANNELS = 4;  // RGBA图像通道数
    constexpr int TOPN = 5;           // 输出Top N分类结果
    constexpr int REGEX_MATCH_SIZE = 3;  // 正则匹配组数：整体匹配+宽度+高度
    constexpr int UV_HALF_SIZE_DIVISOR = 2;  // UV数据分U和V两个平面，各占一半

    cv::Mat ResNet50Process::PillowResizeKeepRatio(const cv::Mat& img, int targetSize)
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
            targetImg = PillowResize::resize(img, cv::Size(newWidth, newHeight), PillowResize::INTERPOLATION_BILINEAR);
        } else {
            int newHeight = targetSize;
            int newWidth = static_cast<int>(width * static_cast<float>(targetSize) / height);
            targetImg = PillowResize::resize(img, cv::Size(newWidth, newHeight), PillowResize::INTERPOLATION_BILINEAR);
        }

        return targetImg;
    }

    cv::Mat ResNet50Process::CenterCrop(const cv::Mat& img, int cropSize)
    {
        if (cropSize <= 0) {
            return img;
        }
        int width = img.cols;
        int height = img.rows;

        int startX = std::max(0, (width - cropSize) / 2);
        int startY = std::max(0, (height - cropSize) / 2);
        int cropWidth = std::min(cropSize, width - startX);
        int cropHeight = std::min(cropSize, height - startY);

        return img(cv::Rect(startX, startY, cropWidth, cropHeight)).clone();
    }

    cv::Mat ResNet50Process::HwcToChw(const cv::Mat& hwcImg)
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

    static std::string GetFileExtension(const std::string& filename)
    {
        size_t dotPos = filename.find_last_of('.');
        if (dotPos == std::string::npos) {
            return "";
        }
        std::string ext = filename.substr(dotPos + 1);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        return ext;
    }

    static bool ParseYuvDimensions(const std::string& filename, int& width, int& height)
    {
        std::regex pattern(R"(_(\d+)\*(\d+))");
        std::smatch matches;

        if (std::regex_search(filename, matches, pattern) && matches.size() == REGEX_MATCH_SIZE) {
            try {
                width = std::stoi(matches[1].str());
                height = std::stoi(matches[2].str());  // matches[2]为高度
                return (width > 0 && height > 0);
            } catch (...) {
                return false;
            }
        }
        return false;
    }

    static bool Yuv420SpToRgb(const unsigned char* yuvData, int width, int height, cv::Mat& rgbMat)
    {
        if (yuvData == nullptr || width <= 0 || height <= 0) {
            return false;
        }

        int ySize = width * height;
        int uvSize = ySize / 2;

        cv::Mat yuvI420(height + height / 2, width, CV_8UC1);  // YUV420格式：U/V平面高度为Y的一半
        if (yuvI420.empty()) {
            return false;
        }
        // 目标缓冲区yuvI420大小为ySize，源数据大小也为ySize，已确保安全
        std::copy_n(yuvData, ySize, yuvI420.data);
        auto uPtr = yuvI420.data + ySize;
        auto vPtr = uPtr + uvSize / UV_HALF_SIZE_DIVISOR;  // UV数据分U和V两个平面，各占一半
        const unsigned char* vuPtr = yuvData + ySize;

        for (int i = 0; i < uvSize / UV_HALF_SIZE_DIVISOR; ++i) {
            vPtr[i] = vuPtr[2 * i];      // NV12格式VU交替排列，步长为2
            uPtr[i] = vuPtr[2 * i + 1];  // NV12格式VU交替排列，步长为2
        }

        cv::cvtColor(yuvI420, rgbMat, cv::COLOR_YUV2RGB_I420);
        return !rgbMat.empty();
    }

    bool ResNet50Process::ConvertImageToRgb(const std::string& filename, cv::Mat& rgbMat)
    {
        std::string ext = GetFileExtension(filename);
        if (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp") {
            cv::Mat img = cv::imread(filename, cv::IMREAD_UNCHANGED);
            if (img.empty()) {
                LOG(ERROR) << "fail to imread, path : " << filename;
                return false;
            }

            if (img.channels() == RGB_CHANNELS) {
                cv::cvtColor(img, rgbMat, cv::COLOR_BGR2RGB);
            } else if (img.channels() == RGBA_CHANNELS) {
                cv::cvtColor(img, rgbMat, cv::COLOR_BGRA2RGB);
            } else if (img.channels() == 1) {
                cv::cvtColor(img, rgbMat, cv::COLOR_GRAY2RGB);
            } else {
                return false;
            }
        } else if (ext == "yuv420sp") {
            int yuvWidth = 0;
            int yuvHeight = 0;
            if (!ParseYuvDimensions(filename, yuvWidth, yuvHeight)) {
                return false;
            }

            int ySize = yuvWidth * yuvHeight;
            int uvSize = ySize / 2;
            int totalSize = ySize + uvSize;

            std::vector<unsigned char> yuvData(totalSize);
            std::ifstream file(filename, std::ios::binary);
            std::string fileContent(totalSize, '\0');
            if (!file.read(fileContent.data(), totalSize)) {
                return false;
            }
            std::copy_n(fileContent.begin(), totalSize, yuvData.begin());

            Yuv420SpToRgb(yuvData.data(), yuvWidth, yuvHeight, rgbMat);
        } else {
            LOG(ERROR) << "fail to convert image to rgb";
            return false;
        }
        return true;
    }

    cv::Mat ResNet50Process::ProcessSingleImage(const std::string& imgPath, int resize, int centerCrop,
        PlatformType platformType)
    {
        cv::Mat rgbMat;
        if (!ConvertImageToRgb(imgPath, rgbMat)) {
            LOG(ERROR) << "fail to convert image to rgb";
            return {};
        }
        int effectiveCrop = centerCrop;
        if (platformType == PlatformType::NNN) {
            effectiveCrop = resize;
        }
        cv::Mat image = CenterCrop(PillowResizeKeepRatio(rgbMat, resize), effectiveCrop);
        image.convertTo(image, CV_8U);
        if (platformType == PlatformType::SVP_NNN) {
            image = HwcToChw(image);
        }
        return image.clone();
    }

    void ResNet50Process::PrintTop5AndSaveResult(std::vector<TensorBuf>& tensorBufs, const std::string& filePath,
        const ResNet50Param& cfgParam)
    {
        size_t num = tensorBufs[0].size / sizeof(float);
        std::vector<std::pair<float, size_t>> result(num);

        float *outData = static_cast<float*>(tensorBufs[0].GetRawPtr());
        for (size_t j = 0; j < num; ++j) {
            result[j].first = *outData;
            result[j].second = j;
            outData++;
        }
        std::sort(result.begin(), result.end(),
                  [](const auto& a, const auto& b) {
                      return a.first > b.first;
                  });
        LOG(INFO) << filePath << " inference result top 5:";
        int cnt = 0;
        for (auto it = result.begin(); it != result.end(); ++it) {
            if (++cnt > TOPN) {
                break;
            }
            LOG(INFO) << "top " << cnt << ": index[" << it->second << "] value[" << it->first << "]";
        }

        std::string txtPath = cfgParam.saveTxt;
        if (!txtPath.empty() && !CreateDirectoryRecursive(txtPath)) {
            LOG(ERROR) << "Create output txt directory failed: " << txtPath;
            return;
        }

        size_t start = filePath.find_last_of("/");
        size_t end = filePath.find_last_of(".");
        std::string fileName = filePath.substr(start, end - start);

        if (!txtPath.empty()) {
            std::string binFile = txtPath + "/" + fileName + "_0.txt";
            std::ofstream fout(binFile, std::ios::out | std::ios::trunc);
            if (fout.good() == false) {
                LOG(ERROR) << "create output file failed " << binFile;
                return;
            }
            for (auto &t : result) {
                fout << t.second << "," << t.first << "\n";
            }
            fout.close();
        }
    }

    int32_t ResNet50Process::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<ResNet50Param&>(tmp);

        for (size_t i = 0; i < fileList.size(); ++i) {
            cv::Mat image = ProcessSingleImage(fileList[i], cfgParam.resize, cfgParam.centerCrop,
                cfgParam.platformType);
            if (image.empty()) {
                LOG(ERROR) << "fail to preprocess " << fileList[i];
                return FAILED;
            }
            size_t imageSize = image.total() * image.elemSize();
            if (!image.isContinuous()) {
                image = image.clone();
            }
            if (!PadDataToTensorBuf(image.data, imageSize, inDescs[i], inBufs[i])) {
                LOG(ERROR) << "fail to pad data";
                return FAILED;
            }
        }
        return SUCCESS;
    }

    int32_t ResNet50Process::PostProcess(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<ResNet50Param&>(tmp);
        if (tensorBufs.size() != 1 || fileList.size() != 1) {
            LOG(ERROR) << "tensorBufs or fileList size mismatch";
            return FAILED;
        }

        PrintTop5AndSaveResult(tensorBufs, fileList[0], cfgParam);
        LOG(INFO) << "dump final data success " << fileList[0];
        return SUCCESS;
    }

    int32_t ResNet50Process::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t ResNet50Process::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

}
