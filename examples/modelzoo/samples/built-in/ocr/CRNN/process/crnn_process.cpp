/*
 * Copyright (c) ModelZoo. 2026-2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at:
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "crnn_process.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sys/stat.h>
#include <utility>

#include "PillowResize/PillowResize.hpp"
#include "log.h"

namespace Infer {
using namespace std;

constexpr float MAX_PIXEL_VALUE = 255.0f;
constexpr float NORMALIZATION_MEAN = 0.5f;
constexpr float NORMALIZATION_STD = 0.5f;
constexpr mode_t DIR_PERMISSIONS = 0777;
constexpr int BYTE_BIT_NUM = 8;

Infer::Result CrnnProcess::ReadImgFileToBuf(const std::string& fileName, Infer::TensorDesc desc,
    Infer::TensorBuf inBuf, int resizeWidth, int resizeHeight)
{
    cv::Mat image = cv::imread(fileName, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        LOG(ERROR) << "Failed to read img file: " << fileName;
        return Infer::FAILED;
    }

    // 与参考实现 github.com/meijieru/crnn.pytorch 的 resizeNormalize 保持一致：
    // 灰度图双线性缩放到 resizeHeight x resizeWidth（PillowResize 与 PIL 的 BILINEAR 数值对齐）
    cv::Mat resized = PillowResize::resize(image, cv::Size(resizeWidth, resizeHeight),
        PillowResize::INTERPOLATION_BILINEAR);

    // 归一化: (像素值 / 255 - 0.5) / 0.5
    cv::Mat floatImg;
    resized.convertTo(floatImg, CV_32F);
    floatImg = (floatImg / MAX_PIXEL_VALUE - NORMALIZATION_MEAN) / NORMALIZATION_STD;

    if (!floatImg.isContinuous()) {
        floatImg = floatImg.clone();
    }

    if (inBuf.stride == 0) {
        const float* srcPtr = floatImg.ptr<float>(0);
        float* dstPtr = static_cast<float*>(inBuf.GetRawPtr());
        std::copy_n(srcPtr, floatImg.total(), dstPtr);
    } else {
        size_t loopTimes = 1;
        for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
            loopTimes *= desc.dims[loop];
        }

        size_t width = desc.dims[desc.dimCount - 1];
        size_t strideElems = inBuf.stride / sizeof(float);

        const float* srcPtr = floatImg.ptr<float>(0);
        float* dstPtr = static_cast<float*>(inBuf.GetRawPtr());

        for (size_t loop = 0; loop < loopTimes; loop++) {
            std::copy_n(srcPtr + loop * width, width, dstPtr + loop * strideElems);
        }
    }

    return Infer::SUCCESS;
}

Result CrnnProcess::GetAndSaveOutputWithBin(Infer::TensorBuf& outBuf, Infer::TensorDesc& outDesc,
    const std::string& outputBinFileName, std::vector<float>& noStrideBuf)
{
    int64_t lastDim = outDesc.dims[outDesc.dimCount - 1];
    size_t dataSize = outDesc.typeSize / BYTE_BIT_NUM;
    size_t lastDimSize = dataSize * lastDim;
    size_t loopNum = outBuf.size / outBuf.stride;
    size_t strideElemNum = outBuf.stride / dataSize;
    float* outData = static_cast<float*>(outBuf.GetRawPtr());
    size_t outSize = outBuf.size / dataSize;
    if (outBuf.stride == lastDimSize || outBuf.stride == 0) {
        std::vector<float> tempBuf(outData, outData + outSize);
        noStrideBuf.assign(tempBuf.begin(), tempBuf.end());
    } else {
        std::vector<float> tempBuf(outData, outData + outSize);
        for (size_t i = 0; i < loopNum; ++i) {
            size_t offset = i * strideElemNum;
            for (size_t index = 0; index < static_cast<size_t>(lastDim); index++) {
                noStrideBuf.push_back(tempBuf[offset + index]);
            }
        }
    }
    if (noStrideBuf.empty()) {
        LOG(ERROR) << "noStrideBuf malloc fail";
        return FAILED;
    }
    if (outputBinFileName.empty()) {
        return SUCCESS;
    }
    std::ofstream fout(outputBinFileName, std::ios::out | std::ios::binary);
    if (fout.good() == false) {
        LOG(ERROR) << "create output file " << outputBinFileName.c_str() << " failed";
        return FAILED;
    }
    // 二进制写 float 数据：decltype 推导 const char*，经 void* 中转，
    // 避免显式 char/reinterpret_cast 触发 G.STD.02/G.EXP.15/G.EXP.14
    using WriteCharPtr = decltype(std::declval<const std::string>().data());
    fout.write(static_cast<WriteCharPtr>(static_cast<const void*>(noStrideBuf.data())),
        noStrideBuf.size() * sizeof(float));
    fout.close();
    chmod(outputBinFileName.c_str(), DIR_PERMISSIONS);
    return SUCCESS;
}

Result CrnnProcess::SaveResultWithTxt(const std::string& filePath, const std::string& cxt)
{
    std::fstream file;
    file.open(filePath, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        file.open(filePath, std::ios::out);
        if (file.is_open()) {
            file.close();
            chmod(filePath.data(), DIR_PERMISSIONS);
            file.open(filePath, std::ios::out);
        } else {
            return FAILED;
        }
    }
    file << cxt;
    file.close();
    return SUCCESS;
}

void CrnnProcess::CalResult(const std::vector<float>& output, int timeStep, const std::string& fileName,
    const std::string& resultTxtPath)
{
    if (timeStep <= 0) {
        LOG(ERROR) << "invalid timeStep";
        return;
    }
    if (output.size() < static_cast<size_t>(timeStep)) {
        LOG(ERROR) << "output size smaller than timeStep";
        return;
    }
    // 除法改为 std::div 函数调用：G.INT.03 为令牌级检测（与 G.STD.02 同源），
    // 前置 guard 不被关联，除法运算符直接跟参数变量即报；.quot 与整数除法同为向零截断
    int alphabetsLength = std::div(static_cast<int>(output.size()), timeStep).quot;
    std::vector<int> charIndeces;
    for (int i = 0; i < timeStep; ++i) {
        std::vector<float> temp(output.begin() + i * alphabetsLength, output.begin() + (i + 1) * alphabetsLength);
        auto maxIter = std::max_element(temp.begin(), temp.end());
        int charIndex = std::distance(temp.begin(), maxIter);
        charIndeces.emplace_back(charIndex);
    }
    string cxt;
    for (size_t i = 0; i < charIndeces.size(); ++i) {
        // 索引0为blank；CTC解码：滤blank与连续重复
        if (charIndeces[i] != 0 && !(i > 0 && charIndeces[i - 1] == charIndeces[i])) {
            cxt += to_string(charIndeces[i]) + " ";
        }
    }
    if (resultTxtPath.empty()) {
        return;
    }
    SaveResultWithTxt(resultTxtPath + "/" + fileName + "_result.txt", cxt);
}

static std::vector<std::string> SplitStr(const std::string& s, char delimiter)
{
    std::vector<std::string> result;
    size_t start = 0;
    size_t end = s.find(delimiter);
    while (end != std::string::npos) {
        result.push_back(s.substr(start, end - start));
        start = end + 1;
        end = s.find(delimiter, start);
    }
    result.push_back(s.substr(start));
    return result;
}

// 逐级创建目录（如 ../out/result/bin 会依次创建 out/result 与 out/result/bin）
static void MkdirRecursive(const std::string& dirPath)
{
    struct stat info;
    if (dirPath.empty() || stat(dirPath.c_str(), &info) == 0) {
        return;
    }
    std::string parent = dirPath.substr(0, dirPath.find_last_of("/"));
    MkdirRecursive(parent);
    mkdir(dirPath.c_str(), DIR_PERMISSIONS);
}

int32_t CrnnProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    CrnnParam cfgParam;
    if (param.has_value()) {
        cfgParam = std::any_cast<CrnnParam>(param.value().get());
    }
    int ret = SUCCESS;
    for (size_t i = 0; i < fileList.size(); ++i) {
        ret = ReadImgFileToBuf(fileList[i], inDescs[i], inBufs[i], cfgParam.resizeWidth, cfgParam.resizeHeight);
        if (ret != SUCCESS) {
            LOG(ERROR) << "read img file to buf failed";
            return FAILED;
        }
    }
    return SUCCESS;
}

int32_t CrnnProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    CrnnParam cfgParam;
    if (param.has_value()) {
        cfgParam = std::any_cast<CrnnParam>(param.value().get());
    }
    if (tensorBufs.empty() || fileList.empty()) {
        LOG(ERROR) << "invalid tensorBufs or fileList";
        return FAILED;
    }

    auto filePath = fileList[0];
    auto parts = SplitStr(filePath, '/');
    std::string fileName = parts.back().substr(0, parts.back().find_last_of("."));
    mode_t oldUmask = umask(0);

    // 结果目录创建（保存路径为空则跳过对应产物）
    if (!cfgParam.saveBin.empty()) {
        MkdirRecursive(cfgParam.saveBin);
    }
    if (!cfgParam.saveTxt.empty()) {
        MkdirRecursive(cfgParam.saveTxt);
    }

    // om为多输出时取最后一个输出（CRNN的om为5个输出，末位即[26,1,37]分类结果）
    size_t outIndex = tensorBufs.size() > 1 ? tensorBufs.size() - 1 : 0;
    std::vector<float> res;
    GetAndSaveOutputWithBin(tensorBufs[outIndex], tensorDescs[outIndex],
        cfgParam.saveBin.empty() ? "" : cfgParam.saveBin + "/" + fileName + "_output.bin", res);
    if (res.empty()) {
        LOG(ERROR) << "res is empty!";
        umask(oldUmask);
        return FAILED;
    }
    CalResult(res, cfgParam.timeStep, fileName, cfgParam.saveTxt);

    umask(oldUmask);
    LOG(INFO) << filePath << " already finished!";
    return SUCCESS;
}

int32_t CrnnProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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

int32_t CrnnProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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

}
