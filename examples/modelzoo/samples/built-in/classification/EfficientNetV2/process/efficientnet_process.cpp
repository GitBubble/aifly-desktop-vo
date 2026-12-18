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

#include "efficientnet_process.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include "log.h"
#include "PillowResize/PillowResize.hpp"
#include "mdl_base.h"
#include "utils.h"

namespace Infer {
    constexpr int BYTE_BIT_NUM = 8;
    constexpr int COLOR = 3;
    constexpr double NORMALIZED = 255.0;
    constexpr int TOP_K = 5;

#ifdef EFFV2_HI3516CV610
    constexpr uint64_t MAX_JPEG_PIXELS = 2100000;
    constexpr int MIN_JPEG_SIDE = 288;
    constexpr int JPEG_SEGMENT_LENGTH_BYTES = 2;
    constexpr int JPEG_SOF_MIN_LENGTH = 8;
    constexpr int JPEG_READ_MODES[] = {
        cv::IMREAD_COLOR, cv::IMREAD_REDUCED_COLOR_2,
        cv::IMREAD_REDUCED_COLOR_4, cv::IMREAD_REDUCED_COLOR_8
    };

    static int ReadJpegWord(std::ifstream &file)
    {
        const int high = file.get();
        const int low = file.get();
        return high < 0 || low < 0 ? -1 : (high << BYTE_BIT_NUM) | low;
    }

    static cv::Size ReadJpegDimensions(std::ifstream &file)
    {
        int width = 0;
        int height = 0;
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
            const int length = ReadJpegWord(file);
            if (length < JPEG_SEGMENT_LENGTH_BYTES) {
                break;
            }
            const bool isSof = marker >= 0xc0 && marker <= 0xcf &&
                marker != 0xc4 && marker != 0xc8 && marker != 0xcc;
            if (isSof) {
                if (length < JPEG_SOF_MIN_LENGTH || file.get() < 0) {
                    break;
                }
                height = ReadJpegWord(file);
                width = ReadJpegWord(file);
                break;
            }
            file.seekg(length - JPEG_SEGMENT_LENGTH_BYTES, std::ios::cur);
        }
        return {width, height};
    }

    static Result ReadJpegSize(const std::string &imgPath, cv::Size &size)
    {
        size = {};
        std::ifstream file(imgPath, std::ios::binary);
        if (!file) {
            LOG(ERROR) << "Cannot open input image: " << imgPath;
            return FAILED;
        }
        const int signature = ReadJpegWord(file);
        if (signature < 0) {
            LOG(ERROR) << "Cannot read image signature: " << imgPath;
            return FAILED;
        }
        if (signature != 0xffd8) {
            return SUCCESS;
        }
        size = ReadJpegDimensions(file);
        if (size.empty()) {
            LOG(ERROR) << "Invalid or unsupported JPEG header: " << imgPath;
            return FAILED;
        }
        return SUCCESS;
    }

    static Result GetImageReadMode(const std::string &imgPath, int &readMode)
    {
        cv::Size size;
        if (ReadJpegSize(imgPath, size) != SUCCESS) {
            return FAILED;
        }
        readMode = cv::IMREAD_UNCHANGED;
        if (size.empty()) {
            return SUCCESS;
        }
        const uint64_t pixels = static_cast<uint64_t>(size.width) * size.height;
        for (size_t i = 0; i < std::size(JPEG_READ_MODES); ++i) {
            const int scale = 1U << i;
            const int outputWidth = (size.width + scale - 1) / scale;
            const int outputHeight = (size.height + scale - 1) / scale;
            const uint64_t outputPixels = static_cast<uint64_t>(outputWidth) * outputHeight;
            if (outputPixels == 0 || outputPixels > MAX_JPEG_PIXELS ||
                (pixels > MAX_JPEG_PIXELS &&
                std::min(outputWidth, outputHeight) < MIN_JPEG_SIDE)) {
                continue;
            }
            readMode = JPEG_READ_MODES[i] | cv::IMREAD_IGNORE_ORIENTATION;
            return SUCCESS;
        }
        LOG(ERROR) << "JPEG cannot meet the " << MAX_JPEG_PIXELS << "-pixel limit and minimum side " <<
            MIN_JPEG_SIDE << " with decoding scales 1, 1/2, 1/4 or 1/8: " << imgPath;
        return FAILED;
    }

    static Result ReadImage(const std::string &imgPath, cv::Mat &image)
    {
        int readMode = cv::IMREAD_UNCHANGED;
        if (GetImageReadMode(imgPath, readMode) != SUCCESS) {
            return FAILED;
        }
        image = cv::imread(imgPath, readMode);
        if (image.empty()) {
            LOG(ERROR) << "Image decoding failed: " << imgPath;
            return FAILED;
        }
        if (image.channels() != COLOR && image.channels() != COLOR + 1) {
            LOG(ERROR) << "Unsupported input image channels: " << image.channels();
            return FAILED;
        }
        if (readMode != cv::IMREAD_UNCHANGED &&
            (image.type() != CV_8UC3 || static_cast<uint64_t>(image.rows) * image.cols > MAX_JPEG_PIXELS)) {
            LOG(ERROR) << "JPEG decoder returned an unexpected image size or type: " << imgPath;
            return FAILED;
        }
        return SUCCESS;
    }

    static Result CopyFloatInput(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
    {
        const bool floatInput = desc.type == TENSOR_TYPE_FLOAT &&
            desc.typeSize == sizeof(float) * BYTE_BIT_NUM && chwImg.depth() == CV_32F;
        if (desc.dimCount == 0 || desc.dimCount > MAX_TENSOR_DIM || !floatInput ||
            chwImg.empty() || !chwImg.isContinuous() ||
            inBuf.GetRawPtr() == nullptr) {
            return FAILED;
        }
        const size_t limit = std::numeric_limits<size_t>::max();
        size_t rows = 1;
        for (size_t i = 0; i + 1 < desc.dimCount; ++i) {
            if (desc.dims[i] == 0 || rows > limit / desc.dims[i]) {
                return FAILED;
            }
            rows *= desc.dims[i];
        }
        const size_t width = desc.dims[desc.dimCount - 1];
        const size_t elementBytes = desc.typeSize / BYTE_BIT_NUM;
        if (width == 0 || width > limit / elementBytes) {
            return FAILED;
        }
        const size_t rowBytes = width * elementBytes;
        if (rows > limit / rowBytes || chwImg.total() > limit / static_cast<size_t>(chwImg.channels()) ||
            chwImg.total() * chwImg.channels() != rows * width) {
            return FAILED;
        }
        const size_t stride = inBuf.stride ? inBuf.stride :
            (desc.defaultStride ? desc.defaultStride : rowBytes);
        if (stride < rowBytes || stride % elementBytes != 0 ||
            (rows - 1) > (limit - rowBytes) / stride ||
            inBuf.size < (rows - 1) * stride + rowBytes) {
            return FAILED;
        }
        if (desc.defaultStride == 0) {
            desc.defaultStride = stride;
        }
        inBuf.stride = stride;
        const auto *src = chwImg.ptr<std::byte>();
        auto *dst = static_cast<std::byte *>(inBuf.GetRawPtr());
        for (size_t row = 0; row < rows; ++row) {
            std::copy_n(src + row * rowBytes, rowBytes, dst + row * stride);
        }
        return SUCCESS;
    }
#endif

    Result EfficientNetProcess::ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
    {
#ifdef EFFV2_HI3516CV610
        return CopyFloatInput(chwImg, desc, inBuf);
#else
        LOG(INFO) << "ReadImgFileToBuf: desc.dimCount " << desc.dimCount;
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
        const float *srcData = chwImg.ptr<float>();
        for (int64_t loop = 0; loop < loopTimes; loop++) {
            float *destPtr = static_cast<float *>(inBuf.GetRawPtr()) + loop * strideElemNum;
            const float *srcPtr = srcData + loop * width;
            if (destPtr == nullptr || srcPtr == nullptr) {
                LOG(ERROR) << "Null pointer detected";
                return FAILED;
            }
            std::copy_n(srcPtr, width * dataSize, destPtr);
        }
        return SUCCESS;
#endif
    }

    cv::Mat EfficientNetProcess::HwcToChw(const cv::Mat &hwcImg)
    {
#ifdef EFFV2_HI3516CV610
        if (hwcImg.empty() || hwcImg.channels() != COLOR ||
            hwcImg.rows > std::numeric_limits<int>::max() / hwcImg.cols) {
            LOG(ERROR) << "Invalid RGB image dimensions";
            return {};
        }
#else
        CV_Assert(!hwcImg.empty() && hwcImg.channels() == COLOR);
#endif
        std::vector<cv::Mat> channels;
        cv::split(hwcImg, channels);

        cv::Mat chwMat(COLOR, hwcImg.rows * hwcImg.cols, hwcImg.depth());
        chwMat = cv::Scalar(0);

        for (int channelIdx = 0; channelIdx < COLOR; ++channelIdx) {
            cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
            flatChannel.copyTo(chwMat.row(channelIdx));
        }
        return chwMat;
    }

    cv::Mat EfficientNetProcess::ResizeKeepRatio(const cv::Mat &img, int targetSize)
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

    cv::Mat EfficientNetProcess::CenterCrop(const cv::Mat &img, int cropSize)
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

    cv::Mat EfficientNetProcess::NormalizeCHW(const cv::Mat &chwImage, float scale,
        const std::vector<float> &mean, const std::vector<float> &std)
    {
        if (chwImage.channels() != COLOR) {
            LOG(ERROR) << "Expected 3 img channels, but got: " << chwImage.channels();
        }

        cv::Mat normalized;
        chwImage.copyTo(normalized);
        float *data = normalized.ptr<float>();

        int channelSize = normalized.total();

        for (int c = 0; c < COLOR; ++c) {
            float *channelData = data + c * channelSize;
            float channelMean = mean[c];
            float channelStd = std[c];
            for (int i = 0; i < channelSize; ++i) {
                channelData[i] = (channelData[i] - channelMean) / channelStd;
            }
        }

        return normalized;
    }

    cv::Mat EfficientNetProcess::NormalizeImage(const cv::Mat &img, float scale,
        const std::vector<float> &mean, const std::vector<float> &std,
        const std::string &order)
    {
        cv::Mat result;
        if (order == "chw") {
            result = NormalizeCHW(img, scale, mean, std);
        }
        return result;
    }

    static void SaveResultTxt(const std::vector<std::pair<float, size_t>> &result,
        const std::string &filePath, const EfficientNetParam &cfgParam)
    {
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

    void EfficientNetProcess::PrintTop5AndSaveResult(std::vector<TensorBuf>& tensorBufs,
        const std::string& filePath, const EfficientNetParam& cfgParam)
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

        SaveResultTxt(result, filePath, cfgParam);
    }

    cv::Mat EfficientNetProcess::ReadAndCropImage(const std::string &imgPath, const EfficientNetParam &cfgParam)
    {
#ifdef EFFV2_HI3516CV610
        if (cfgParam.platformType == SVP_NNN) {
            cv::Mat im0;
            if (ReadImage(imgPath, im0) != SUCCESS) {
                return {};
            }
            cv::Mat resizeImage = ResizeKeepRatio(im0, cfgParam.targetSize);
            im0.release();
            cv::Mat imgRgb;
            cv::cvtColor(resizeImage, imgRgb, cv::COLOR_BGR2RGB);
            return CenterCrop(imgRgb, cfgParam.targetSize);
        }
#endif
        cv::Mat im0 = cv::imread(imgPath, cv::IMREAD_UNCHANGED);
        cv::Mat imgRgb;
        cv::cvtColor(im0, imgRgb, cv::COLOR_BGR2RGB);
        cv::Mat resizeImage = ResizeKeepRatio(imgRgb, cfgParam.targetSize);
        return CenterCrop(resizeImage, cfgParam.targetSize);
    }

    int32_t EfficientNetProcess::PreProcess(std::vector<std::string>& fileList,
        std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        if (!param.has_value() || fileList.empty() || fileList.size() > inBufs.size() ||
            fileList.size() > inDescs.size()) {
            LOG(ERROR) << "Invalid EfficientNetV2 preprocessing inputs";
            return FAILED;
        }
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<EfficientNetParam&>(tmp);

        if (cfgParam.targetSize <= 0) {
            return FAILED;
        }
        for (size_t i = 0; i < fileList.size(); ++i) {
            std::string imgPath = fileList[i];

            cv::Mat cropImage = ReadAndCropImage(imgPath, cfgParam);
            cv::Mat chwImg = HwcToChw(cropImage);
#ifdef EFFV2_HI3516CV610
            if (chwImg.empty()) {
                return FAILED;
            }
#endif
            cv::Mat doubleTemp;
            chwImg.convertTo(doubleTemp, CV_64FC3);
            doubleTemp /= NORMALIZED;
            doubleTemp.convertTo(chwImg, CV_32FC3);

            cv::Mat chw = chwImg.reshape(COLOR, cfgParam.targetSize);
            cv::Mat normalized = NormalizeImage(chw);
#ifdef EFFV2_HI3516CV610
            if (ReadImgFileToBuf(normalized, inDescs[i], inBufs[i]) != SUCCESS) {
                LOG(ERROR) << "Failed to copy EfficientNetV2 FP32 input";
                return FAILED;
            }
#else
            ReadImgFileToBuf(normalized, inDescs[i], inBufs[i]);
#endif
        }

        return SUCCESS;
    }

    int32_t EfficientNetProcess::PostProcess(std::vector<std::string> &fileList,
        std::vector<TensorBuf> &tensorBufs, std::vector<TensorDesc> &tensorDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<EfficientNetParam&>(tmp);
        if (tensorBufs.size() != 1 || fileList.size() != 1) {
            LOG(ERROR) << "tensorBufs or fileList size mismatch";
            return FAILED;
        }

        PrintTop5AndSaveResult(tensorBufs, fileList[0], cfgParam);
        LOG(INFO) << "dump final data success " << fileList[0];
        return SUCCESS;
    }

    int32_t EfficientNetProcess::PreProcess(std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::vector<TensorBuf>& outBufs,
        std::vector<TensorDesc>& outDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t EfficientNetProcess::PostProcess(std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::vector<TensorBuf>& outBufs,
        std::vector<TensorDesc>& outDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

}
