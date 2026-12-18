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

#include "vit_process.h"
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>
#include <sys/stat.h>
#include <sys/types.h>
#include <regex>
#include <iterator>
#include "log.h"
#include "PillowResize/PillowResize.hpp"
#include "mdl_base.h"
#include "utils.h"

namespace Infer {

constexpr int K_RGB_CHANNELS = 3;
constexpr int K_RGBA_CHANNELS = 4;
constexpr int K_GRAY_CHANNELS = 1;
constexpr size_t K_MATCH_GROUP_NUM = 3;
constexpr size_t K_HEIGHT_MATCH_GROUP = 2;
constexpr double K_PIXEL_MAX_VALUE = 255.0;
constexpr int K_TOP_K = 5;
constexpr int K_YUV_CHROMA_RATIO = 2;
constexpr int K_UV_INTERLEAVE_STEP = 2;
constexpr int K_CENTER_DIVISOR = 2;
constexpr float K_NORM_MEAN = 0.5f;
constexpr float K_NORM_STD = 0.5f;
constexpr int K_FILE_INDEX_0 = 0;

    cv::Mat VitProcess::PillowResizeKeepRatio(const cv::Mat& img, int targetSize)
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
            targetImg = PillowResize::resize(img, cv::Size(newWidth, newHeight), PillowResize::INTERPOLATION_BICUBIC);
        } else {
            int newHeight = targetSize;
            int newWidth = static_cast<int>(width * static_cast<float>(targetSize) / height);
            targetImg = PillowResize::resize(img, cv::Size(newWidth, newHeight), PillowResize::INTERPOLATION_BICUBIC);
        }

        return targetImg;
    }

    cv::Mat VitProcess::CenterCrop(const cv::Mat& img, int cropSize)
    {
        if (cropSize <= 0) {
            return img;
        }
        int width = img.cols;
        int height = img.rows;

        int startX = std::max(0, (width - cropSize) / K_CENTER_DIVISOR);
        int startY = std::max(0, (height - cropSize) / K_CENTER_DIVISOR);
        int cropWidth = std::min(cropSize, width - startX);
        int cropHeight = std::min(cropSize, height - startY);

        return img(cv::Rect(startX, startY, cropWidth, cropHeight)).clone();
    }

    cv::Mat VitProcess::HwcToChw(const cv::Mat& hwcImg)
    {
        CV_Assert(!hwcImg.empty() && hwcImg.channels() == K_RGB_CHANNELS);
        std::vector<cv::Mat> channels;
        cv::split(hwcImg, channels);

        cv::Mat chwMat(K_RGB_CHANNELS, hwcImg.rows * hwcImg.cols, hwcImg.depth());
        chwMat = cv::Scalar(0);

        for (int channelIdx = 0; channelIdx < K_RGB_CHANNELS; ++channelIdx) {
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
        std::regex pattern(R"(_(\d*)\*(\d*))");
        std::smatch matches;

        if (std::regex_search(filename, matches, pattern) && matches.size() == K_MATCH_GROUP_NUM) {
            try {
                width = std::stoi(matches[1].str());
                height = std::stoi(matches[K_HEIGHT_MATCH_GROUP].str());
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
        int uvSize = ySize / K_YUV_CHROMA_RATIO;
        int uPlaneSize = uvSize / K_YUV_CHROMA_RATIO;

        cv::Mat yuvI420(height + height / K_YUV_CHROMA_RATIO, width, CV_8UC1);
        if (yuvI420.empty()) {
            return false;
        }
        std::copy_n(yuvData, ySize, yuvI420.data);
        // NV12(VU 交错) → I420：U 平面在 Y 之后，V 平面在 U 之后
        const int uRows = height / (K_YUV_CHROMA_RATIO * K_YUV_CHROMA_RATIO);
        const int uRowStart = height;
        const int vRowStart = height + uRows;
        for (int row = 0; row < uRows; ++row) {
            for (int col = 0; col < width; ++col) {
                int idx = row * width + col;
                yuvI420.at<unsigned char>(uRowStart + row, col) =
                    yuvData[ySize + K_UV_INTERLEAVE_STEP * idx + 1];
                yuvI420.at<unsigned char>(vRowStart + row, col) =
                    yuvData[ySize + K_UV_INTERLEAVE_STEP * idx];
            }
        }

        cv::cvtColor(yuvI420, rgbMat, cv::COLOR_YUV2RGB_I420);
        return !rgbMat.empty();
    }

    bool VitProcess::ConvertImageToRgb(const std::string& filename, cv::Mat& rgbMat)
    {
        std::string ext = GetFileExtension(filename);
        if (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp") {
            cv::Mat img = cv::imread(filename, cv::IMREAD_UNCHANGED);
            if (img.empty()) {
                LOG(ERROR) << "fail to imread, path : " << filename;
                return false;
            }

            if (img.channels() == K_RGB_CHANNELS) {
                cv::cvtColor(img, rgbMat, cv::COLOR_BGR2RGB);
            } else if (img.channels() == K_RGBA_CHANNELS) {
                cv::cvtColor(img, rgbMat, cv::COLOR_BGRA2RGB);
            } else if (img.channels() == K_GRAY_CHANNELS) {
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
            int uvSize = ySize / K_YUV_CHROMA_RATIO;
            int totalSize = ySize + uvSize;

            std::ifstream file(filename, std::ios::binary);
            std::vector<unsigned char> yuvData((std::istreambuf_iterator<char>(file)),
                std::istreambuf_iterator<char>());
            if (static_cast<int>(yuvData.size()) != totalSize) {
                return false;
            }

            Yuv420SpToRgb(yuvData.data(), yuvWidth, yuvHeight, rgbMat);
        } else {
            LOG(ERROR) << "fail to convert image to rgb";
            return false;
        }
        return true;
    }

    static void Normalization(cv::Mat& pic, const std::vector<float>& avgs, const std::vector<float>& varis)
    {
        if (pic.empty()) {
            throw std::invalid_argument("Error: Input image is empty!");
        }
        if (avgs.size() != varis.size()) {
            throw std::invalid_argument("Error: avgs and varis size must be equal!");
        }
        const int channelNum = pic.channels();
        if ((int)avgs.size() != channelNum) {
            throw std::invalid_argument(
                "Error: avgs/varis size(" + std::to_string(avgs.size()) +
                ") not match image channels(" + std::to_string(channelNum) + ")!"
            );
        }
        for (int chn = 0; chn < channelNum; ++chn) {
            const float avg = avgs[chn];
            const float vari = varis[chn];

            for (int row = 0; row < pic.rows; ++row) {
                float* rowPtr = pic.ptr<float>(row);
                for (int col = 0; col < pic.cols; ++col) {
                    const int idx = col * channelNum + chn;
                    rowPtr[idx] = (rowPtr[idx] - avg) / vari;
                }
            }
        }
    }

    cv::Mat VitProcess::ProcessSingleImage(const std::string& imgPath, int resize, int centerCrop,
        PlatformType platformType)
    {
        cv::Mat rgbMat;
        if (!ConvertImageToRgb(imgPath, rgbMat)) {
            LOG(ERROR) << "fail to convert image to rgb";
            return {};
        }
        cv::Mat image = CenterCrop(PillowResizeKeepRatio(rgbMat, resize), centerCrop);

        if (platformType == SVP_NNN) {
            // SVP_NNN: AIPP不做归一化，C++侧完成 float32 + normalize(0.5, 0.5)
            image.convertTo(image, CV_32F, 1.0 / K_PIXEL_MAX_VALUE);
            std::vector<float> avgs = {K_NORM_MEAN, K_NORM_MEAN, K_NORM_MEAN};
            std::vector<float> varis = {K_NORM_STD, K_NORM_STD, K_NORM_STD};
            Normalization(image, avgs, varis);
        } else {
            // NNN: AIPP做归一化(min_chn/var_reci_chn)，C++侧只给 uint8
            image.convertTo(image, CV_8U);
        }

        image = HwcToChw(image);
        return image.clone();
    }

    void VitProcess::PrintTop5AndSaveResult(std::vector<TensorBuf>& tensorBufs, const std::string& filePath,
        const VitParam& cfgParam)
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
        LOG(INFO) << filePath << " inference result top " << K_TOP_K << ":";
        int cnt = 0;
        for (auto it = result.begin(); it != result.end(); ++it) {
            if (++cnt > K_TOP_K) {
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
            std::string binFile = txtPath + "/" + fileName + "_" + std::to_string(K_FILE_INDEX_0) + ".txt";
            std::ofstream fout(binFile, std::ios::out | std::ios::trunc);
            if (fout.good() == false) {
                LOG(ERROR) << "create output file failed " << binFile;
                return;
            }
            int writeCnt = 0;
            for (auto &t : result) {
                if (++writeCnt > K_TOP_K) break;
                fout << t.second << "," << t.first << "\n";
            }
            fout.close();
        }
    }

    int32_t VitProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<VitParam&>(tmp);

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

    int32_t VitProcess::PostProcess(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<VitParam&>(tmp);
        if (tensorBufs.size() != 1 || fileList.size() != 1) {
            LOG(ERROR) << "tensorBufs or fileList size mismatch";
            return FAILED;
        }

        PrintTop5AndSaveResult(tensorBufs, fileList[0], cfgParam);
        LOG(INFO) << "dump final data success " << fileList[0];
        return SUCCESS;
    }

    int32_t VitProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t VitProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

}
