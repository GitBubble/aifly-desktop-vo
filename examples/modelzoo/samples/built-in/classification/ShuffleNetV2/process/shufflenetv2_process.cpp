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

#include "shufflenetv2_process.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sys/stat.h>
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
#include <sstream>
#endif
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
constexpr int RESIZE_SIZE = 256;
constexpr int CENTER_CROP_SIZE = 224;

struct ShuffleNetV2Options {
    int resizeValue;
    int centerCropValue;
    bool chwFlag;
    std::string dtypeStr = "uint8";
    int32_t interpolationValue = PillowResize::INTERPOLATION_BILINEAR;
    bool optimizeDecode = false;
};

#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
constexpr uint64_t MAX_JPEG_PIXELS = 2100000;
constexpr int MIN_JPEG_SIDE = 256;
constexpr int JPEG_SEGMENT_LENGTH_BYTES = 2;
constexpr int JPEG_SOF_MIN_LENGTH = 8;
constexpr int JPEG_READ_MODES[] = {
    cv::IMREAD_COLOR, cv::IMREAD_REDUCED_COLOR_2,
    cv::IMREAD_REDUCED_COLOR_4, cv::IMREAD_REDUCED_COLOR_8
};

static cv::Size ReadJpegSize(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open input image");
    }
    auto readWord = [&file]() -> int {
        const int high = file.get();
        const int low = file.get();
        return high < 0 || low < 0 ? -1 : (high << 8) | low;
    };
    const int signature = readWord();
    if (signature < 0) {
        throw std::runtime_error("Cannot read image signature");
    }
    if (signature != 0xffd8) {
        return {};
    }
    while (file) {
        if (file.get() != 0xff) {
            break;
        }
        int marker = file.get();
        while (marker == 0xff) {
            marker = file.get();
        }
        if (marker < 0 || marker == 0xda || marker == 0xd9) {
            break;
        }
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
            continue;
        }
        const int length = readWord();
        if (length < JPEG_SEGMENT_LENGTH_BYTES) {
            break;
        }
        const bool isSof = marker >= 0xc0 && marker <= 0xcf &&
            marker != 0xc4 && marker != 0xc8 && marker != 0xcc;
        if (isSof) {
            if (length < JPEG_SOF_MIN_LENGTH || file.get() < 0) {
                break;
            }
            const int height = readWord();
            const int width = readWord();
            if (width > 0 && height > 0) {
                return {width, height};
            }
            break;
        }
        file.seekg(length - JPEG_SEGMENT_LENGTH_BYTES, std::ios::cur);
    }
    throw std::runtime_error("Invalid or unsupported JPEG header");
}

static int GetImageReadMode(const std::string& path)
{
    const cv::Size size = ReadJpegSize(path);
    if (size.empty()) {
        return cv::IMREAD_UNCHANGED;
    }
    const uint64_t pixels = static_cast<uint64_t>(size.width) * size.height;
    for (size_t i = 0; i < std::size(JPEG_READ_MODES); ++i) {
        const int scale = 1U << i;
        const int width = (size.width + scale - 1) / scale;
        const int height = (size.height + scale - 1) / scale;
        const uint64_t decodedPixels = static_cast<uint64_t>(width) * height;
        if (decodedPixels <= MAX_JPEG_PIXELS &&
            (pixels <= MAX_JPEG_PIXELS || std::min(width, height) >= MIN_JPEG_SIDE)) {
            return JPEG_READ_MODES[i] | cv::IMREAD_IGNORE_ORIENTATION;
        }
    }
    throw std::runtime_error("JPEG cannot meet the 2100000-pixel limit and minimum side 256 "
        "with decoding scales 1, 1/2, 1/4 or 1/8");
}

static cv::Mat ReadImage(const std::string& path)
{
    const int readMode = GetImageReadMode(path);
    cv::Mat image = cv::imread(path, readMode);
    if (image.empty()) {
        throw std::runtime_error("Image decoding failed");
    }
    if (readMode != cv::IMREAD_UNCHANGED &&
        (image.type() != CV_8UC3 || static_cast<uint64_t>(image.rows) * image.cols > MAX_JPEG_PIXELS)) {
        throw std::runtime_error("JPEG decoder returned an unexpected image size or type");
    }
    return image;
}
#endif

static bool ReadImgFileToBuf(const cv::Mat& image, TensorDesc& desc, TensorBuf& buf)
{
    const bool matchingType =
        (desc.type == TENSOR_TYPE_UINT8 && image.depth() == CV_8U) ||
        (desc.type == TENSOR_TYPE_INT8 && image.depth() == CV_8S) ||
        (desc.type == TENSOR_TYPE_INT16 && image.depth() == CV_16S) ||
        (desc.type == TENSOR_TYPE_INT32 && image.depth() == CV_32S) ||
        (desc.type == TENSOR_TYPE_FLOAT && image.depth() == CV_32F);
    if (!matchingType || desc.typeSize != image.elemSize1() * BYTE_BIT_NUM ||
        desc.dimCount == 0 || desc.dimCount > MAX_TENSOR_DIM ||
        image.empty() || !image.isContinuous() || buf.GetRawPtr() == nullptr) {
        return false;
    }
    const size_t limit = std::numeric_limits<size_t>::max();
    size_t rows = 1;
    for (size_t i = 0; i + 1 < desc.dimCount; ++i) {
        if (desc.dims[i] == 0 || rows > limit / desc.dims[i]) {
            return false;
        }
        rows *= desc.dims[i];
    }
    const size_t width = desc.dims[desc.dimCount - 1];
    const size_t elementBytes = image.elemSize1();
    if (elementBytes == 0 || desc.typeSize == 0 || width == 0 || width > limit / desc.typeSize) {
        return false;
    }
    const size_t rowBytes = width * elementBytes;
    if (rows > limit / rowBytes || image.total() > limit / static_cast<size_t>(image.channels()) ||
        image.total() * image.channels() != rows * width) {
        return false;
    }
    const size_t stride = buf.stride ? buf.stride : (desc.defaultStride ? desc.defaultStride : rowBytes);
    if (stride < rowBytes || stride % elementBytes != 0 ||
        (rows - 1) > (limit - rowBytes) / stride || buf.size < (rows - 1) * stride + rowBytes) {
        return false;
    }
    if (desc.defaultStride == 0) {
        desc.defaultStride = stride;
    }
    buf.stride = stride;
    return PadDataToTensorBuf(image.data, rows * rowBytes, desc, buf);
}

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

static bool Yuv420SpToRgb(const uint8_t* yuvData, int width, int height, cv::Mat& rgbMat)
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

    cv::cvtColor(yuvI420, rgbMat, cv::COLOR_YUV2RGB_I420);
    return !rgbMat.empty();
}

static bool ConvertImageToRgb(const std::string& filename, cv::Mat& rgbMat)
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
        int uvSize = ySize / YUV_UV_DIVISOR;
        int totalSize = ySize + uvSize;

        std::string yuvDataStr(totalSize, '\0');
        std::ifstream file(filename, std::ios::binary);
        if (!file.read(yuvDataStr.data(), totalSize)) {
            return false;
        }

        Yuv420SpToRgb(reinterpret_cast<const uint8_t*>(yuvDataStr.data()), yuvWidth, yuvHeight, rgbMat);
    } else {
        LOG(ERROR) << "fail to convert image to rgb";
        return false;
    }
    return true;
}

static cv::Mat ProcessSingleImage(const std::string& imgPath, const ShuffleNetV2Options& options)
{
    cv::Mat rgbMat;
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
    const std::string ext = GetFileExtension(imgPath);
    if (options.optimizeDecode && (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp")) {
        cv::Mat decoded = ReadImage(imgPath);
        cv::Mat resized = PillowResizeKeepRatio(decoded, options.resizeValue, options.interpolationValue);
        decoded.release();
        if (resized.channels() == RGB_CHANNELS) {
            cv::cvtColor(resized, rgbMat, cv::COLOR_BGR2RGB);
        } else if (resized.channels() == RGBA_CHANNELS) {
            cv::cvtColor(resized, rgbMat, cv::COLOR_BGRA2RGB);
        } else if (resized.channels() == 1) {
            cv::cvtColor(resized, rgbMat, cv::COLOR_GRAY2RGB);
        } else {
            return {};
        }
    } else
#endif
    {
        if (!ConvertImageToRgb(imgPath, rgbMat)) {
            LOG(ERROR) << "fail to convert image to rgb";
            return {};
        }
        rgbMat = PillowResizeKeepRatio(rgbMat, options.resizeValue, options.interpolationValue);
    }
    cv::Mat image = CenterCrop(rgbMat, options.centerCropValue);
    image.convertTo(image, SelectDtype(options.dtypeStr));
    if (options.chwFlag) {
        image = hwcToChw(image);
    }
    return image.clone();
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
    bool dirExists = false;
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
    struct stat dirStat {};
    dirExists = stat(saveTxtPath.c_str(), &dirStat) == 0 && S_ISDIR(dirStat.st_mode);
#endif
    if (!dirExists && !CreateDirectoryRecursive(saveTxtPath)) {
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
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
    std::ostringstream text;
    for (const auto& t : result) {
        text << t.second << "," << t.first << "\n";
    }
    const std::string content = text.str();
    fout.write(content.data(), static_cast<std::streamsize>(content.size()));
#else
    for (const auto& t : result) {
        fout << t.second << "," << t.first << "\n";
    }
#endif
    fout.close();
    return !fout.fail();
}

const float* ShuffleNetV2Process::GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc,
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

int32_t ShuffleNetV2Process::PreProcess(std::vector<std::string>& fileLists,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& descs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.empty() || outBufs.size() < fileLists.size() || descs.size() != fileLists.size()) {
        LOG(ERROR) << "Invalid file list, tensor buffer or descriptor count";
        return FAILED;
    }
    if (!param.has_value()) {
        LOG(ERROR) << "param has no value";
        return FAILED;
    }
    std::any &tmp = param->get();
    ShuffleNetV2Param *cfgParam;
    try {
        cfgParam = &std::any_cast<ShuffleNetV2Param&>(tmp);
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

    ShuffleNetV2Options options{cfgParam->resizeSize, cfgParam->centerCropSize,
        cfgParam->isChw != 0};
#ifdef HI3516CV610_LOW_MEMORY_PREPROCESS
    options.optimizeDecode = cfgParam->platformType == SVP_NNN;
#endif

    for (size_t i = 0; i < fileLists.size(); ++i) {
        cv::Mat image;
        try {
            image = ProcessSingleImage(fileLists[i], options);
        } catch (const std::exception& e) {
            LOG(ERROR) << "Failed to process image " << fileLists[i] << ": " << e.what();
            return FAILED;
        }
        if (image.empty()) {
            LOG(ERROR) << "Failed to process image: " << fileLists[i];
            return FAILED;
        }

        if (!ReadImgFileToBuf(image, descs[i], outBufs[i])) {
            LOG(ERROR) << "Failed to pad data to tensor buffer";
            return FAILED;
        }
    }
    return SUCCESS;
}

int32_t ShuffleNetV2Process::PostProcess(std::vector<std::string>& fileLists,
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
    ShuffleNetV2Param *cfgParam;
    try {
        cfgParam = &std::any_cast<ShuffleNetV2Param&>(param->get());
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

int32_t ShuffleNetV2Process::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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

int32_t ShuffleNetV2Process::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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
