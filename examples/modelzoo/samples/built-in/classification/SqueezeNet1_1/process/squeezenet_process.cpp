/*
 * Copyright (c) ModelZoo. 2025-2026. All rights reserved.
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

#include "squeezenet_process.h"
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <limits>
#include <sys/stat.h>
#include <sys/types.h>
#include <regex>
#include "log.h"
#include "PillowResize/PillowResize.hpp"
#include "mdl_base.h"
#include "utils.h"

namespace Infer {
    constexpr int CHANNEL_NUM = 3;
    constexpr int TOP_K = 5;
    constexpr int UV_DIVISOR = 2;
    constexpr int REGEX_HEIGHT_GROUP = 2;
    constexpr int IMG_CHANNELS_3 = 3;
    constexpr int IMG_CHANNELS_4 = 4;
    constexpr int IMG_CHANNELS_1 = 1;
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
    constexpr int JPEG_SEGMENT_LENGTH_BYTES = 2;
    constexpr int JPEG_SOF_MIN_LENGTH = 8;
    constexpr int JPEG_SCALE_STEP = 2;
    constexpr int JPEG_HALF_SCALE = 2;
    constexpr int JPEG_QUARTER_SCALE = 4;
    constexpr int JPEG_MAX_SCALE = 8;
    constexpr unsigned int JPEG_HALF_SCALE_SHIFT = 1;
    constexpr unsigned int JPEG_QUARTER_SCALE_SHIFT = 2;
    constexpr unsigned int JPEG_EIGHTH_SCALE_SHIFT = 3;
#endif

    cv::Mat SqueezeNetProcess::PillowResizeKeepRatio(const cv::Mat& img, int targetSize)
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

    cv::Mat SqueezeNetProcess::CenterCrop(const cv::Mat& img, int cropSize)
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

    cv::Mat SqueezeNetProcess::HwcToChw(const cv::Mat& hwcImg)
    {
        CV_Assert(!hwcImg.empty() && hwcImg.channels() == CHANNEL_NUM);
        std::vector<cv::Mat> channels;
        cv::split(hwcImg, channels);

        cv::Mat chwMat(CHANNEL_NUM, hwcImg.rows * hwcImg.cols, hwcImg.depth());
        chwMat = cv::Scalar(0);

        for (int channelIdx = 0; channelIdx < CHANNEL_NUM; ++channelIdx) {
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
        
        if (std::regex_search(filename, matches, pattern) && matches.size() == UV_DIVISOR + 1) {
            try {
                width = std::stoi(matches[1].str());
                height = std::stoi(matches[REGEX_HEIGHT_GROUP].str());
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
        int uvSize = ySize / UV_DIVISOR;

        cv::Mat yuvI420(height + height / UV_DIVISOR, width, CV_8UC1);
        if (yuvI420.empty()) {
            return false;
        }
        std::copy_n(yuvData, ySize, yuvI420.data);
        cv::Mat uPlane = yuvI420.rowRange(height, height + uvSize / (UV_DIVISOR * 2));
        cv::Mat vPlane = yuvI420.rowRange(height + uvSize / (UV_DIVISOR * 2), height + height / 2);
        std::vector<uint8_t> vuData(yuvData + ySize, yuvData + ySize + uvSize);

        for (int i = 0; i < uvSize / UV_DIVISOR; ++i) {
            vPlane.at<uint8_t>(0, i) = vuData[UV_DIVISOR * i];
            uPlane.at<uint8_t>(0, i) = vuData[UV_DIVISOR * i + 1];
        }

        cv::cvtColor(yuvI420, rgbMat, cv::COLOR_YUV2RGB_I420);
        return !rgbMat.empty();
    }

#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
// Read only JPEG marker metadata; do not allocate a full-resolution image.
static bool ReadJpegSize(const std::string& filename, int& width, int& height)
{
    std::ifstream file(filename, std::ios::binary);
    auto readWord = [&file]() -> int {
        int high = file.get();
        int low = file.get();
        return high < 0 || low < 0 ? -1 : (high << 8) | low;
    };
    if (readWord() != 0xffd8) {
        return false;
    }
    while (file) {
        int prefix = file.get();
        if (prefix != 0xff) {
            return false;
        }
        int marker;
        do {
            marker = file.get();
        } while (marker == 0xff);
        if (marker < 0 || marker == 0xda || marker == 0xd9) {
            return false;
        }
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
            continue;
        }
        int length = readWord();
        if (length < JPEG_SEGMENT_LENGTH_BYTES) {
            return false;
        }
        bool isSof = marker >= 0xc0 && marker <= 0xcf &&
            marker != 0xc4 && marker != 0xc8 && marker != 0xcc;
        if (isSof) {
            if (length < JPEG_SOF_MIN_LENGTH || file.get() < 0) {
                return false;
            }
            height = readWord();
            width = readWord();
            return width > 0 && height > 0;
        }
        file.seekg(length - JPEG_SEGMENT_LENGTH_BYTES, std::ios::cur);
    }
    return false;
}

static uint64_t GetDecodedPixelCount(int width, int height, int scale)
{
    if (width <= 0 || height <= 0 || scale <= 0) {
        return std::numeric_limits<uint64_t>::max();
    }
    unsigned int shift = 0;
    switch (scale) {
        case 1: shift = 0; break;
        case JPEG_HALF_SCALE: shift = JPEG_HALF_SCALE_SHIFT; break;
        case JPEG_QUARTER_SCALE: shift = JPEG_QUARTER_SCALE_SHIFT; break;
        case JPEG_MAX_SCALE: shift = JPEG_EIGHTH_SCALE_SHIFT; break;
        default: return std::numeric_limits<uint64_t>::max();
    }
    // JPEG decoding supports only 1/2/4/8; round up using the equivalent shift.
    const uint64_t rounding = static_cast<uint64_t>(scale) - 1;
    return ((static_cast<uint64_t>(width) + rounding) >> shift) *
        ((static_cast<uint64_t>(height) + rounding) >> shift);
}

static bool SelectJpegReadMode(const std::string& filename, int& readMode, int targetResize)
{
    int width = 0;
    int height = 0;
    if (!ReadJpegSize(filename, width, height)) {
        LOG(ERROR) << "Failed to read JPEG dimensions: " << filename;
        return false;
    }
    // Bound the decoded raster to 1 Mi pixels for this memory-constrained board.
    constexpr uint64_t maxDecodedPixels = 1024ULL * 1024ULL;
    int divisor = 1;
    while (GetDecodedPixelCount(width, height, divisor) > maxDecodedPixels && divisor < JPEG_MAX_SCALE) {
        int nextScale = divisor * JPEG_SCALE_STEP;
        if (nextScale <= 0) {
            return false;
        }
        if ((std::min(width, height) + nextScale - 1) / nextScale < targetResize) {
            break;
        }
        divisor = nextScale;
    }
    if (GetDecodedPixelCount(width, height, divisor) > maxDecodedPixels) {
        LOG(ERROR) << "JPEG exceeds decoded pixel budget: " << width << "x" << height;
        return false;
    }
    readMode = cv::IMREAD_UNCHANGED;
    if (divisor > 1) {
        int mode = divisor == JPEG_HALF_SCALE ? cv::IMREAD_REDUCED_COLOR_2 :
            (divisor == JPEG_QUARTER_SCALE ? cv::IMREAD_REDUCED_COLOR_4 : cv::IMREAD_REDUCED_COLOR_8);
        readMode = mode | cv::IMREAD_IGNORE_ORIENTATION;
        LOG(INFO) << "JPEG reduced decode: " << width << "x" << height << " /" << divisor;
    }
    return true;
}

#endif

    bool SqueezeNetProcess::ConvertImageToRgb(const std::string& filename, cv::Mat& rgbMat, int resize)
    {
        std::string ext = GetFileExtension(filename);
        if (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp") {
            int readMode = cv::IMREAD_UNCHANGED;
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
            if ((ext == "jpg" || ext == "jpeg") && !SelectJpegReadMode(filename, readMode, resize)) {
                return false;
            }
#endif
            cv::Mat img = cv::imread(filename, readMode);
            if (img.empty()) {
                LOG(ERROR) << "fail to imread, path : " << filename;
                return false;
            }
            
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
            img = PillowResizeKeepRatio(img, resize);
#endif
            if (img.channels() == IMG_CHANNELS_3) {
                cv::cvtColor(img, rgbMat, cv::COLOR_BGR2RGB);
            } else if (img.channels() == IMG_CHANNELS_4) {
                cv::cvtColor(img, rgbMat, cv::COLOR_BGRA2RGB);
            } else if (img.channels() == IMG_CHANNELS_1) {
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
            int uvSize = ySize / UV_DIVISOR;
            int totalSize = ySize + uvSize;
            
            std::vector<unsigned char> yuvData(totalSize);
            std::ifstream file(filename, std::ios::binary);
            std::string buffer(totalSize, '\0');
            if (!file.read(&buffer[0], totalSize)) {
                return false;
            }
            std::copy_n(buffer.data(), totalSize, yuvData.data());
            
            Yuv420SpToRgb(yuvData.data(), yuvWidth, yuvHeight, rgbMat);
        } else {
            LOG(ERROR) << "fail to convert image to rgb";
            return false;
        }
        return true;
    }

    cv::Mat SqueezeNetProcess::ProcessSingleImage(const std::string& imgPath, int resize, int centerCrop)
    {
        cv::Mat rgbMat;
        if (!ConvertImageToRgb(imgPath, rgbMat, resize)) {
            LOG(ERROR) << "fail to convert image to rgb";
            return {};
        }
        cv::Mat image = CenterCrop(PillowResizeKeepRatio(rgbMat, resize), centerCrop);
        image.convertTo(image, CV_8U);
        return image.clone();
    }

    void SqueezeNetProcess::PrintTop5AndSaveResult(std::vector<TensorBuf>& tensorBufs, const std::string& filePath,
        const SqueezeNetParam& cfgParam)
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
        LOG(INFO) << filePath << " inference result top " << TOP_K << ":";
        int cnt = 0;
        for (auto it = result.begin(); it != result.end(); ++it) {
            if (++cnt > TOP_K) {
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

    int32_t SqueezeNetProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<SqueezeNetParam&>(tmp);

        for (size_t i = 0; i < fileList.size(); ++i) {
            cv::Mat image = ProcessSingleImage(fileList[i], cfgParam.resize, cfgParam.centerCrop);
            if (image.empty()) {
                LOG(ERROR) << "fail to preprocess " << fileList[i];
                return FAILED;
            }
            image = HwcToChw(image);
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

    int32_t SqueezeNetProcess::PostProcess(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<SqueezeNetParam&>(tmp);
        if (tensorBufs.size() != 1 || fileList.size() != 1) {
            LOG(ERROR) << "tensorBufs or fileList size mismatch";
            return FAILED;
        }

        PrintTop5AndSaveResult(tensorBufs, fileList[0], cfgParam);
        LOG(INFO) << "dump final data success " << fileList[0];
        return SUCCESS;
    }

    int32_t SqueezeNetProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t SqueezeNetProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

}
