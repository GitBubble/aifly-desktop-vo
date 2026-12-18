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

#include "mobilenetv2_process.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <regex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sys/stat.h>
#include <opencv2/opencv.hpp>
#include "PillowResize/PillowResize.hpp"
#include "log.h"
#include "utils.h"

namespace Infer {

constexpr int BYTE_BIT_NUM = 8;
constexpr int FP16_BIT_NUM = 16;
constexpr int FP32_BIT_NUM = 32;
constexpr int CHANNEL_COUNT = 3;
constexpr int TOP_K = 5;
constexpr int RGB_CHANNELS = 3;
constexpr int RGBA_CHANNELS = 4;
constexpr int YUV_UV_DIVISOR = 2;
constexpr int YUV_INTERLEAVE_STRIDE = 2;
constexpr int REGEX_MATCH_COUNT = 3;
constexpr int REGEX_HEIGHT_GROUP = 2;
constexpr mode_t DIR_PERMISSIONS = 0777;
constexpr int RESIZE_SIZE = 256;
constexpr int CENTER_CROP_SIZE = 224;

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

struct MobileNetV2Options {
    int resizeValue;
    int centerCropValue;
    bool chwFlag;
    std::string dtypeStr = "uint8";
    int32_t interpolationValue = PillowResize::INTERPOLATION_BILINEAR;
};

static cv::Mat PillowResizeKeepRatio(const cv::Mat& img, int targetSize,
    int32_t interpolation = PillowResize::INTERPOLATION_BILINEAR)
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

static cv::Mat CenterCrop(const cv::Mat& img, int cropSize)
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

static cv::Mat hwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == CHANNEL_COUNT);
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);

    cv::Mat chwMat(CHANNEL_COUNT, hwcImg.rows * hwcImg.cols, hwcImg.depth());
    chwMat = cv::Scalar(0);

    for (int channelIdx = 0; channelIdx < CHANNEL_COUNT; ++channelIdx) {
        cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
        flatChannel.copyTo(chwMat.row(channelIdx));
    }

    return chwMat;
}

static int SelectDtype(const std::string& typeStr)
{
    static const std::unordered_map<std::string, int> typeMap = {
        {"uint8",   CV_8U},
        {"int8",    CV_8S},
        {"int16",   CV_16S},
        {"int32",   CV_32S},
        {"float32", CV_32F}
    };
    auto it = typeMap.find(typeStr);
    return (it != typeMap.end()) ? it->second : CV_8U;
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

    if (std::regex_search(filename, matches, pattern) && matches.size() == REGEX_MATCH_COUNT) {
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
        if (file.get() != 0xff) {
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
        const bool isSof = marker >= 0xc0 && marker <= 0xcf &&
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
    const uint64_t rounding = static_cast<uint64_t>(scale) - 1;
    return ((static_cast<uint64_t>(width) + rounding) >> shift) *
        ((static_cast<uint64_t>(height) + rounding) >> shift);
}

static bool SelectJpegReadMode(const std::string& filename, int& readMode)
{
    int width = 0;
    int height = 0;
    if (!ReadJpegSize(filename, width, height)) {
        LOG(ERROR) << "Failed to read JPEG dimensions: " << filename;
        return false;
    }

    int scale = 1;
    constexpr uint64_t maxDecodedPixels = 1024ULL * 1024ULL;
    while (GetDecodedPixelCount(width, height, scale) > maxDecodedPixels && scale < JPEG_MAX_SCALE) {
        const int nextScale = scale * JPEG_SCALE_STEP;
        if ((std::min(width, height) + nextScale - 1) / nextScale < RESIZE_SIZE) {
            break;
        }
        scale = nextScale;
    }
    if (GetDecodedPixelCount(width, height, scale) > maxDecodedPixels) {
        LOG(ERROR) << "JPEG exceeds decoded pixel budget: " << width << "x" << height;
        return false;
    }

    readMode = cv::IMREAD_COLOR;
    if (scale > 1) {
        readMode = (scale == JPEG_HALF_SCALE ? cv::IMREAD_REDUCED_COLOR_2 :
            (scale == JPEG_QUARTER_SCALE ? cv::IMREAD_REDUCED_COLOR_4 : cv::IMREAD_REDUCED_COLOR_8)) |
            cv::IMREAD_IGNORE_ORIENTATION;
        LOG(INFO) << "JPEG reduced decode: " << width << "x" << height << " /" << scale;
    }
    return true;
}
#endif

static bool Yuv420SpToRgb(const uint8_t* yuvData, int width, int height, cv::Mat& bgrMat)
{
    if (yuvData == nullptr || width <= 0 || height <= 0) {
        return false;
    }

    int ySize = width * height;
    int uvSize = ySize / YUV_UV_DIVISOR;

    cv::Mat yuvI420(height + height / YUV_UV_DIVISOR, width, CV_8UC1);
    if (yuvI420.empty()) {
        return false;
    }
    std::copy_n(yuvData, ySize, yuvI420.data);
    auto uPtr = yuvI420.data + ySize;
    auto vPtr = uPtr + uvSize / YUV_UV_DIVISOR;
    const auto vuPtr = yuvData + ySize;

    for (int i = 0; i < uvSize / YUV_UV_DIVISOR; ++i) {
        vPtr[i] = vuPtr[YUV_INTERLEAVE_STRIDE * i];
        uPtr[i] = vuPtr[YUV_INTERLEAVE_STRIDE * i + 1];
    }

    cv::cvtColor(yuvI420, bgrMat, cv::COLOR_YUV2BGR_I420);
    return !bgrMat.empty();
}

// Decode into a BGR image and defer the BGR->RGB conversion until after the
// 224x224 crop.  Converting a large JPEG immediately creates a second full
// resolution buffer (6240x4160x3 is about 78 MB on the failing sample).
static bool ConvertImageToBgr(const std::string& filename, cv::Mat& bgrMat)
{
    std::string ext = GetFileExtension(filename);
    if (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp") {
        int imreadFlag = cv::IMREAD_UNCHANGED;
        if (ext == "jpg" || ext == "jpeg") {
            imreadFlag = cv::IMREAD_COLOR;
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
            if (!SelectJpegReadMode(filename, imreadFlag)) {
                return false;
            }
#endif
        }
        cv::Mat img = cv::imread(filename, imreadFlag);
        if (img.empty()) {
            LOG(ERROR) << "fail to imread, path : " << filename;
            return false;
        }

        if (img.channels() == RGB_CHANNELS) {
            bgrMat = std::move(img);
        } else if (img.channels() == RGBA_CHANNELS) {
            cv::cvtColor(img, bgrMat, cv::COLOR_BGRA2BGR);
        } else if (img.channels() == 1) {
            cv::cvtColor(img, bgrMat, cv::COLOR_GRAY2BGR);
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
        int uvSize = ySize / YUV_UV_DIVISOR;
        int totalSize = ySize + uvSize;

        std::string yuvDataStr(totalSize, '\0');
        std::ifstream file(filename, std::ios::binary);
        if (!file.read(yuvDataStr.data(), totalSize)) {
            return false;
        }

        Yuv420SpToRgb(reinterpret_cast<const uint8_t*>(yuvDataStr.data()), yuvWidth, yuvHeight, bgrMat);
    } else {
        LOG(ERROR) << "fail to convert image to rgb";
        return false;
    }
    return true;
}

static cv::Mat ProcessSingleImage(const std::string& imgPath, const MobileNetV2Options& options)
{
    cv::Mat bgrMat;
    if (!ConvertImageToBgr(imgPath, bgrMat)) {
        LOG(ERROR) << "fail to convert image to rgb";
        return {};
    }
    cv::Mat resized = PillowResizeKeepRatio(bgrMat, options.resizeValue, options.interpolationValue);
    bgrMat.release();
    cv::Mat image = CenterCrop(resized, options.centerCropValue);
    resized.release();
    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
    image.convertTo(image, SelectDtype(options.dtypeStr));
    if (options.chwFlag) {
        image = hwcToChw(image);
    }
    return image.clone();
}

static std::vector<std::pair<float, size_t>> ComputeTopK(const std::vector<TensorBuf>& tensorBufs)
{
    size_t num = tensorBufs[0].size / sizeof(float);
    std::vector<std::pair<float, size_t>> result(num);

    const float* outData = static_cast<const float*>(tensorBufs[0].GetRawPtr());
    for (size_t j = 0; j < num; ++j) {
        result[j].first = outData[j];
        result[j].second = j;
    }
    std::sort(result.begin(), result.end(),
              [](const auto& a, const auto& b) {
                  return a.first > b.first;
              });
    return result;
}

static void LogTop5(const std::vector<std::pair<float, size_t>>& result, const std::string& fileName)
{
    LOG(INFO) << fileName << " inference result top 5:";
    int cnt = 0;
    for (auto it = result.begin(); it != result.end(); ++it) {
        if (++cnt > TOP_K) {
            break;
        }
        LOG(INFO) << "top " << cnt << ": index[" << it->second << "] value[" << it->first << "]";
    }
}

static bool SaveResult(const std::vector<std::pair<float, size_t>>& result, const std::string& filePath,
    const std::string& saveTxtPath)
{
    if (saveTxtPath.empty()) {
        return true;
    }
    if (!CreateDirectoryRecursive(saveTxtPath)) {
        LOG(ERROR) << "failed to create directory " << saveTxtPath;
        return false;
    }
    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");
    std::string fileName = filePath.substr(start, end - start);
    std::string txtFile = saveTxtPath + fileName + "_0.txt";
    std::ofstream fout(txtFile, std::ios::out | std::ios::trunc);
    if (fout.good() == false) {
        LOG(ERROR) << "create output file failed " << txtFile;
        return false;
    }
    for (const auto& t : result) {
        fout << t.second << "," << t.first << "\n";
    }
    fout.close();
    return true;
}

const float* MobileNetV2Process::GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc,
    std::vector<float>& preds)
{
    preds.clear();

    size_t typeSize = desc.typeSize;
    size_t floatCount = buf.size / (typeSize / BYTE_BIT_NUM);

    if (typeSize == FP16_BIT_NUM) {
        const uint16_t* fp16Preds = reinterpret_cast<const uint16_t*>(buf.GetRawPtr());
        if (fp16Preds == nullptr) {
            LOG(ERROR) << "output buffer is null";
            return nullptr;
        }
        preds.resize(floatCount);
        for (size_t i = 0; i < floatCount; ++i) {
            preds[i] = HalfToFloat(fp16Preds[i]);
        }
        return preds.data();
    } else if (typeSize == FP32_BIT_NUM) {
        const float* fp32Preds = reinterpret_cast<const float*>(buf.GetRawPtr());
        if (fp32Preds == nullptr) {
            LOG(ERROR) << "output buffer is null";
            return nullptr;
        }
        return fp32Preds;
    } else {
        LOG(ERROR) << "output unsupported desc.typeSize: " << typeSize;
        return nullptr;
    }
}

int32_t MobileNetV2Process::PreProcess(std::vector<std::string>& fileLists,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& descs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.empty()) {
        LOG(ERROR) << "fileList is empty";
        return FAILED;
    }
    if (!param.has_value()) {
        LOG(ERROR) << "param has no value";
        return FAILED;
    }
    std::any &tmp = param->get();
    MobileNetV2Param *cfgParam;
    try {
        cfgParam = &std::any_cast<MobileNetV2Param&>(tmp);
    } catch (const std::bad_any_cast& e) {
        LOG(ERROR) << "any_cast failed: " << e.what();
        return FAILED;
    }

    if (cfgParam->platformType == SVP_NNN) {
        cfgParam->resizeSize = RESIZE_SIZE;
        cfgParam->centerCropSize = CENTER_CROP_SIZE;
        cfgParam->isChw = 1;
    } else {
        cfgParam->resizeSize = RESIZE_SIZE;
        cfgParam->centerCropSize = CENTER_CROP_SIZE;
        cfgParam->isChw = 0;
    }

    MobileNetV2Options options{cfgParam->resizeSize, cfgParam->centerCropSize,
        cfgParam->isChw != 0};

    for (size_t i = 0; i < fileLists.size(); ++i) {
        cv::Mat image = ProcessSingleImage(fileLists[i], options);
        if (image.empty()) {
            LOG(ERROR) << "Failed to process image: " << fileLists[i];
            return FAILED;
        }

        size_t imageSize = image.total() * image.elemSize();
        if (!image.isContinuous()) {
            image = image.clone();
        }
        if (!PadDataToTensorBuf(image.data, imageSize, descs[i], outBufs[i])) {
            LOG(ERROR) << "Failed to pad data to tensor buffer";
            return FAILED;
        }
    }
    return SUCCESS;
}

int32_t MobileNetV2Process::PostProcess(std::vector<std::string>& fileLists,
    std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& descs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (inBufs.size() != 1 || fileLists.size() != 1) {
        LOG(ERROR) << "Invalid tensor buffer or file list size";
        return FAILED;
    }
    if (!param.has_value()) {
        LOG(ERROR) << "param has no value";
        return FAILED;
    }
    MobileNetV2Param *cfgParam;
    try {
        cfgParam = &std::any_cast<MobileNetV2Param&>(param->get());
    } catch (const std::bad_any_cast& e) {
        LOG(ERROR) << "any_cast failed: " << e.what();
        return FAILED;
    }

    std::vector<float> detectionsPreds;
    const float* data = GetOutDataAsFP32(inBufs[0], descs[0], detectionsPreds);
    if (data == nullptr) {
        LOG(ERROR) << "Failed to get output data as FP32";
        return FAILED;
    }

    std::vector<std::pair<float, size_t>> result;
    size_t num = inBufs[0].size / sizeof(float);
    result.resize(num);
    for (size_t j = 0; j < num; ++j) {
        result[j].first = data[j];
        result[j].second = j;
    }
    std::sort(result.begin(), result.end(),
              [](const auto& a, const auto& b) {
                  return a.first > b.first;
              });

    LogTop5(result, fileLists[0]);
    if (!SaveResult(result, fileLists[0], cfgParam->saveTxt)) {
        LOG(ERROR) << "Failed to save result";
        return FAILED;
    }
    return SUCCESS;
}

int32_t MobileNetV2Process::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    (void)inBufs;
    (void)inDescs;
    (void)outBufs;
    (void)outDescs;
    (void)param;
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t MobileNetV2Process::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    (void)inBufs;
    (void)inDescs;
    (void)outBufs;
    (void)outDescs;
    (void)param;
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

} // namespace Infer
