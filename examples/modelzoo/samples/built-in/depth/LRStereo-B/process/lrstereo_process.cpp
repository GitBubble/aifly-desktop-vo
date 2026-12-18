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

#include "lrstereo_process.h"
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
constexpr int RGB_CHANNELS = 3;
constexpr int BBOX_SIZE = 4;
constexpr int XY_COORDS = 2;
constexpr int TENSOR_IDX_LINE = 1;
constexpr int TENSOR_IDX_DISTANCE = 2;
constexpr float MIN_VAL = 0.0f;
constexpr float MAX_VAL = 128.0f;
constexpr float MAX_DEPTH_VALUE = 255.0f;

}

cv::Mat LRStereoProcess::SafeImread(const std::string& imgPath)
{
    cv::Mat img = cv::imread(imgPath, cv::IMREAD_COLOR);
    if (img.empty()) {
        throw std::runtime_error("Image read failed: " + imgPath);
    }
    if (img.depth() != CV_8U) {
        img.convertTo(img, CV_8UC3);
    }
    if (img.channels() != RGB_CHANNELS) {
        cv::cvtColor(img, img, cv::COLOR_BGRA2BGR);
    }
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    return img;
}

cv::Mat LRStereoProcess::HwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == RGB_CHANNELS);
    const int plane = hwcImg.rows * hwcImg.cols;
    cv::Mat chwMat(RGB_CHANNELS, plane, hwcImg.depth());

    if (hwcImg.depth() != CV_8U || !hwcImg.isContinuous()) {
        // 非 8bit / 非连续时走通用路径
        std::vector<cv::Mat> channels;
        cv::split(hwcImg, channels);
        for (int channelIdx = 0; channelIdx < RGB_CHANNELS; ++channelIdx) {
            channels[channelIdx].reshape(1, 1).copyTo(chwMat.row(channelIdx));
        }
        return chwMat;
    }

    // 一次扫描直接写 planar，省掉 split + 3×(reshape/clone/copyTo) + 清零
    const uint8_t* src = hwcImg.ptr<uint8_t>(0);
    uint8_t* dst = chwMat.ptr<uint8_t>(0);
    for (int i = 0; i < plane; ++i) {
        const uint8_t* px = src + RGB_CHANNELS * i;
        for (int c = 0; c < RGB_CHANNELS; ++c) {
            dst[c * plane + i] = px[c];
        }
    }
    return chwMat;
}

cv::Mat LRStereoProcess::LoadImage(const std::string& imgPath, int targetW, int targetH)
{
    cv::Mat img = SafeImread(imgPath);
    int h = img.rows;
    int w = img.cols;

    int cropLeft = std::max(0, (w - targetW) / XY_COORDS);
    int cropTop = std::max(0, (h - targetH) / XY_COORDS);
    int cropRight = std::min(w, cropLeft + targetW);
    int cropBottom = std::min(h, cropTop + targetH);
    if (cropRight <= cropLeft || cropBottom <= cropTop) {
        throw std::runtime_error("Invalid crop ROI");
    }
    cv::Rect cropRoi(cropLeft, cropTop, cropRight - cropLeft, cropBottom - cropTop);
    cv::Mat imgCropped = img(cropRoi).clone();
    int cropH = imgCropped.rows;
    int cropW = imgCropped.cols;

    int bottom = targetH - cropH;
    int right = targetW - cropW;

    cv::Mat padded;
    cv::copyMakeBorder(imgCropped, padded, 0, bottom, 0, right, cv::BORDER_REPLICATE);
    cv::Mat chwMat = HwcToChw(padded);
    return chwMat;
}

bool LRStereoProcess::ReadImgFileToBuf(cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf)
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

    auto* srcData = static_cast<uint8_t*>(chwImg.data);
    size_t totalBytes = chwImg.total() * chwImg.elemSize();

    for (int64_t loop = 0; loop < loopTimes; loop++) {
        auto* destPtr = static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * strideElemNum;
        auto* srcPtr = srcData + loop * width;

        if (srcData + loop * width > srcData + totalBytes) {
            LOG(ERROR) << "Source buffer overflow at loop " << loop;
            return false;
        }
        if (static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * strideElemNum >
            static_cast<uint8_t*>(inBuf.GetRawPtr()) + inBuf.size) {
            LOG(ERROR) << "Source inbuf overflow at loop " << loop;
            return false;
        }
        if (destPtr == nullptr || srcPtr == nullptr) {
            LOG(ERROR) << "Null pointer detected";
            return false;
        }
        std::copy_n(srcPtr, width * dataSize, destPtr);
    }
    return true;
}

cv::Mat LRStereoProcess::PostprocessDepth(const cv::Mat& depth, const std::string& filePath)
{
    LOG(INFO) << "postprocess img_path:" << filePath;

    if (depth.empty()) {
        throw std::runtime_error("Input depth map is empty!");
    }
    if (depth.channels() != 1) {
        throw std::runtime_error("Input depth map must be single-channel!");
    }

    int h = depth.rows;
    int w = depth.cols;

    cv::Mat invalidMask = (depth >= std::numeric_limits<float>::infinity());
    if (depth.type() == CV_64F) {
        invalidMask = (depth >= std::numeric_limits<double>::infinity());
    }

    cv::Mat visNormalized;
    float scale = 1.0f / (MAX_VAL - MIN_VAL);
    depth.convertTo(visNormalized, CV_32F, scale, -MIN_VAL * scale);

    cv::threshold(visNormalized, visNormalized, 1.0f, 1.0f, cv::THRESH_TRUNC);
    cv::threshold(visNormalized, visNormalized, 0.0f, 0.0f, cv::THRESH_TOZERO);

    cv::Mat vis8u;
    visNormalized.convertTo(vis8u, CV_8UC1, MAX_DEPTH_VALUE);

    cv::Mat visColor;
    cv::applyColorMap(vis8u, visColor, cv::COLORMAP_JET);

    if (cv::countNonZero(invalidMask) > 0) {
        ApplyInvalidMask(visColor, invalidMask, h, w);
    }
    return visColor;
}

void LRStereoProcess::ApplyInvalidMask(cv::Mat& visColor, const cv::Mat& invalidMask, int h, int w)
{
    cv::Mat mask8u;
    invalidMask.convertTo(mask8u, CV_8UC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (mask8u.at<uchar>(y, x) != 0) {
                visColor.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 0);
            }
        }
    }
}

bool LRStereoProcess::SaveResultBin(TensorBuf& outBuf, TensorDesc& outDesc, const std::string& filePath,
                                    std::vector<float>& temp)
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
        std::vector<float> tempBuf(outData, outData + outSize);
        temp.assign(tempBuf.begin(), tempBuf.end());
    } else {
        std::vector<float> tempBuf(outData, outData + outSize);
        for (size_t i = 0; i < loopNum; ++i) {
            size_t offset = i * strideElemNum;
            for (int64_t index = 0; index < lastDim; index++) {
                temp.push_back(tempBuf[offset + index]);
            }
        }
    }

    if (temp.empty()) {
        LOG(ERROR) << "noStrideBuf malloc fail";
        return false;
    }
    return true;
}

int32_t LRStereoProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<LRStereoParam&>(tmp);

    LOG(INFO) << "xstereo Processing " << fileList.size();

    std::vector<std::string> imgPaths;
    if (cfgParam.type) {
        imgPaths = GetInputList(fileList[0]);
    } else {
        imgPaths = fileList;
    }

    for (size_t i = 0; i < imgPaths.size(); ++i) {
        std::string imgPath = imgPaths[i];
        LOG(INFO) << "imgPath-------: " << imgPath;
        cv::Mat chwImg = LoadImage(imgPath, cfgParam.imgWidth, cfgParam.imgHeight);
        if (!ReadImgFileToBuf(chwImg, inDescs[i], inBufs[i])) {
            LOG(ERROR) << "fail to memcpy";
            return FAILED;
        }
        LOG(INFO) << "read end: " << imgPath;
    }

    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t LRStereoProcess::StereoPostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<LRStereoParam&>(tmp);

    LOG(INFO) << "XStereoPostprocess";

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

    std::vector<std::string> imgPaths;
    if (cfgParam.type) {
        imgPaths = GetInputList(fileList[0]);
    } else {
        imgPaths = fileList;
    }

    for (size_t i = 0; i < tensorBufs.size(); i++) {
        ResultPath paths{imgPaths[0], binPath, jpgPath};
        if (!ProcessSingleResult(tensorBufs[i], tensorDescs[i], paths, cfgParam)) {
            return FAILED;
        }
        LOG(INFO) << "dump final data success " << fileList[0];
    }
    return SUCCESS;
}

void LRStereoProcess::WriteResultBinFile(const std::string& binPath, const std::string& imgPath,
                                         std::vector<float>& temp, bool saveFp16)
{
    size_t start = imgPath.find_last_of("/");
    size_t end = imgPath.find_last_of(".");
    std::string fileName = imgPath.substr(start, end - start);
    std::string binFile = binPath + fileName + "_0.bin";
    std::ofstream fout(binFile, std::ios::out | std::ios::binary);
    if (fout.good()) {
        if (saveFp16) {
            // FP16 落盘：体积减半，写盘耗时近乎减半
            cv::Mat f32(1, static_cast<int>(temp.size()), CV_32FC1, temp.data());
            cv::Mat f16;
            f32.convertTo(f16, CV_16F);
            fout.write(reinterpret_cast<const char*>(f16.data),
                       static_cast<std::streamsize>(f16.total() * sizeof(uint16_t)));
        } else {
            fout.write(reinterpret_cast<const char*>(temp.data()),
                       static_cast<std::streamsize>(temp.size() * sizeof(float)));
        }
        fout.close();
    } else {
        LOG(ERROR) << "create output file failed";
    }
}

void LRStereoProcess::WriteResultJpg(const std::string& jpgPath, const std::string& imgPath,
                                     std::vector<float>& temp, const LRStereoParam& cfgParam)
{
    cv::Mat inferenceResult(cfgParam.imgHeight, cfgParam.imgWidth, CV_32FC1, temp.data());
    cv::Mat depthColored = PostprocessDepth(inferenceResult, imgPath);
    cv::Mat img = SafeImread(imgPath);
    int h = img.rows;
    int w = img.cols;

    int cropLeft = std::max(0, (w - cfgParam.imgWidth) / XY_COORDS);
    int cropTop = std::max(0, (h - cfgParam.imgHeight) / XY_COORDS);
    int cropRight = std::min(w, cropLeft + cfgParam.imgWidth);
    int cropBottom = std::min(h, cropTop + cfgParam.imgHeight);
    cv::Rect cropRoi(0, 0, cropRight - cropLeft, cropBottom - cropTop);
    cv::Mat imgCropped = depthColored(cropRoi).clone();

    size_t start = imgPath.find_last_of("/");
    size_t end = imgPath.find_last_of(".");
    std::string fileName = imgPath.substr(start + 1, end - start - 1);
    std::string jpgName = jpgPath + "/" + fileName + ".jpg";
    cv::imwrite(jpgName, imgCropped);
    LOG(INFO) << "save jpg to " << jpgName;
}

bool LRStereoProcess::ProcessSingleResult(TensorBuf& buf, TensorDesc& desc,
                                          const ResultPath& paths,
                                          const LRStereoParam& cfgParam)
{
    const std::string& imgPath = paths.imgPath;
    if (desc.defaultStride == 0) {
        desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
        buf.stride = desc.defaultStride;
    }

    std::vector<float> temp;
    if (!SaveResultBin(buf, desc, imgPath, temp)) {
        return false;
    }

    if (!paths.binPath.empty()) {
        WriteResultBinFile(paths.binPath, imgPath, temp, cfgParam.saveResultBinFp16);
    }

    // jpg 未开启时（精度评估/性能测试等）不需要可视化，跳过 colormap 与 crop（约 44ms/帧）
    if (paths.jpgPath.empty()) {
        return true;
    }

    WriteResultJpg(paths.jpgPath, imgPath, temp, cfgParam);
    return true;
}

int32_t LRStereoProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    return StereoPostProcess(fileList, tensorBufs, tensorDescs, param);
}

int32_t LRStereoProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t LRStereoProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

bool LRStereoDisProcess::ReadTxtToBuf(float val, TensorDesc& desc, TensorBuf& inBuf)
{
    if (desc.defaultStride == 0) {
        desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
        inBuf.stride = desc.defaultStride;
    }
    float* destPtr = static_cast<float*>(inBuf.GetRawPtr());
    destPtr[0] = val;
    return true;
}

bool LRStereoDisProcess::ReadImgFileToBuf(cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf)
{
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

int32_t LRStereoDisProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<LRStereoParam&>(tmp);

    LOG(INFO) << "xstereo dis Processing ";
    if (inBufs.size() < BBOX_SIZE) {
        LOG(ERROR) << "error processing buf size " << inBufs.size();
        return FAILED;
    }
    cv::Mat inferenceResult(cfgParam.imgHeight, cfgParam.imgWidth, CV_32FC1,
                            static_cast<float*>(inBufs[BBOX_SIZE - 1].GetRawPtr()));
    if (!ReadImgFileToBuf(inferenceResult, inDescs[0], inBufs[0])) {
        return FAILED;
    }
    if (!ReadTxtToBuf(cfgParam.line, inDescs[TENSOR_IDX_LINE], inBufs[TENSOR_IDX_LINE])) {
        return FAILED;
    }
    if (!ReadTxtToBuf(cfgParam.distance, inDescs[TENSOR_IDX_DISTANCE], inBufs[TENSOR_IDX_DISTANCE])) {
        return FAILED;
    }

    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t LRStereoDisProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<LRStereoParam&>(tmp);

    if (cfgParam.saveResultBin.empty()) {
        return SUCCESS;
    }
    if (!CreateDirectoryRecursive(cfgParam.saveResultBin)) {
        LOG(ERROR) << "Create result bin directory failed: " << cfgParam.saveResultBin;
        return FAILED;
    }

    std::vector<std::string> imgPaths = GetInputList(fileList[0]);
    for (size_t i = 0; i < tensorBufs.size(); i++) {
        TensorDesc desc = tensorDescs[i];
        TensorBuf buf = tensorBufs[i];
        if (desc.defaultStride == 0) {
            desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
            buf.stride = desc.defaultStride;
        }
        std::vector<float> temp;
        if (!LRStereoProcess::SaveResultBin(buf, desc, imgPaths[0], temp)) {
            return FAILED;
        }
        size_t start = imgPaths[0].find_last_of("/");
        size_t end = imgPaths[0].find_last_of(".");
        std::string fileName = imgPaths[0].substr(start, end - start);
        std::string binFile = cfgParam.saveResultBin + fileName + "_depth_0.bin";
        std::ofstream fout(binFile, std::ios::out | std::ios::binary);
        if (fout.good()) {
            fout.write(reinterpret_cast<const char*>(temp.data()),
                       static_cast<std::streamsize>(temp.size() * sizeof(float)));
            fout.close();
            LOG(INFO) << "save depth bin to " << binFile;
        }
    }
    return SUCCESS;
}

int32_t LRStereoDisProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t LRStereoDisProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

}
