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

#include "chinese_clip_process.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <codecvt>
#include <cstring>
#include <fstream>
#include <locale>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "TextTokenizer.h"
#include "PillowResize/PillowResize.hpp"
#include "log.h"
#include "utils.h"

namespace Infer {
namespace {

constexpr int BYTE_BIT_NUM = 8;
constexpr int COLOR_NUM = 3;
constexpr float MAX_PIXEL_VALUE = 255.0f;
constexpr int TONE_MARK_6 = 6;
constexpr int TONE_MARK_12 = 12;
constexpr int TONE_MARK_18 = 18;
constexpr int FP32_BIT_SIZE = 32;
constexpr int FP16_BIT_SIZE = 16;
constexpr int MIN_DIM_COUNT = 2;
constexpr int CHANNEL_R = 0;
constexpr int CHANNEL_G = 1;
constexpr int CHANNEL_B = 2;
constexpr float MEAN[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float STD[3] = {0.26862954f, 0.26130258f, 0.27577711f};
constexpr int IMAGE_SIZE = 224;
constexpr int CONTEXT_LENGTH = 512;

constexpr int FEATDIM = 512;
constexpr float EPS = 1e-8f;
constexpr float TEMPERATURE = 100.0f;

bool ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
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
    const float *srcData = chwImg.ptr<float>();
    for (int64_t loop = 0; loop < loopTimes; loop++) {
        float *destPtr = static_cast<float *>(inBuf.GetRawPtr()) + loop * strideElemNum;
        const float *srcPtr = srcData + loop * width;
        if (destPtr == nullptr || srcPtr == nullptr) {
            LOG(ERROR) << "Null pointer detected";
            return false;
        }
        std::copy_n(srcPtr, width, destPtr);
    }
    return true;
}

bool ReadImgToBufDlite(const cv::Mat &mat, const TensorDesc &desc, TensorBuf &inBuf)
{
    if (desc.typeSize == FP16_BIT_SIZE) {
        LOG(INFO) << "ReadImgToBufDlite FP16_BIT_NUM";
        size_t dataCount = mat.total();
        const float *srcData = mat.ptr<float>();
        std::vector<uint16_t> fp16Data(dataCount);
        for (size_t i = 0; i < dataCount; ++i) {
            fp16Data[i] = FloatToHalf(srcData[i]);
        }
        if (desc.defaultStride == 0) {
            std::copy_n(fp16Data.data(), dataCount, static_cast<uint16_t *>(inBuf.GetRawPtr()));
        } else {
            size_t loopTimes = 1;
            for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
                loopTimes *= desc.dims[loop];
            }
            size_t width = desc.dims[desc.dimCount - 1];
            size_t lineSize = width * desc.typeSize / BYTE_BIT_NUM;
            for (size_t loop = 0; loop < loopTimes; loop++) {
                auto *dst = static_cast<uint8_t *>(inBuf.GetRawPtr()) + loop * desc.defaultStride;
                std::copy_n(reinterpret_cast<const uint8_t *>(fp16Data.data()) + loop * lineSize, lineSize, dst);
            }
        }
    } else {
        LOG(INFO) << "ReadImgToBufDlite FP32_BIT_NUM";
        size_t matTotalBytes = mat.total() * mat.elemSize();
        if (desc.defaultStride == 0) {
            std::copy_n(mat.data, matTotalBytes, static_cast<uint8_t *>(inBuf.GetRawPtr()));
        } else {
            size_t loopTimes = 1;
            for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
                loopTimes *= desc.dims[loop];
            }
            size_t width = desc.dims[desc.dimCount - 1];
            size_t lineSize = width * desc.typeSize / BYTE_BIT_NUM;
            for (size_t loop = 0; loop < loopTimes; loop++) {
                auto *dst = static_cast<uint8_t *>(inBuf.GetRawPtr()) + loop * desc.defaultStride;
                std::copy_n(mat.data + loop * lineSize, lineSize, dst);
            }
        }
    }
    return true;
}

cv::Mat TensorAndNormalize(const cv::Mat &rgbImg)
{
    int h = rgbImg.rows;
    int w = rgbImg.cols;
    int totalPixels = h * w;
    cv::Mat chwTensor(COLOR_NUM, totalPixels, CV_32FC1);
    float *chwPtr = chwTensor.ptr<float>();
    std::fill(chwPtr, chwPtr + COLOR_NUM * totalPixels, 0.0f);
    for (int row = 0; row < h; row++) {
        const uchar *rgbRow = rgbImg.ptr<uchar>(row);
        for (int col = 0; col < w; col++) {
            uchar r = rgbRow[COLOR_NUM * col + 0];
            uchar g = rgbRow[COLOR_NUM * col + 1];
            uchar b = rgbRow[COLOR_NUM * col + 2];
            float rFloat = static_cast<float>(r) / MAX_PIXEL_VALUE;
            float gFloat = static_cast<float>(g) / MAX_PIXEL_VALUE;
            float bFloat = static_cast<float>(b) / MAX_PIXEL_VALUE;
            rFloat = (rFloat - MEAN[CHANNEL_R]) / STD[CHANNEL_R];
            gFloat = (gFloat - MEAN[CHANNEL_G]) / STD[CHANNEL_G];
            bFloat = (bFloat - MEAN[CHANNEL_B]) / STD[CHANNEL_B];
            int idx = row * w + col;
            chwPtr[CHANNEL_R * totalPixels + idx] = rFloat;
            chwPtr[CHANNEL_G * totalPixels + idx] = gFloat;
            chwPtr[CHANNEL_B * totalPixels + idx] = bFloat;
        }
    }
    return chwTensor;
}

} // namespace anonymous


bool ReadSingleToBuf(std::vector<int64_t> allTokens, TensorDesc &desc, TensorBuf &inBuf, bool isDpico)
{
    int64_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; loop++) loopTimes *= desc.dims[loop];
    size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
    int64_t width = desc.dims[desc.dimCount - 1];
    std::vector<float> floatTokens(allTokens.begin(), allTokens.end());
    if (desc.dimCount < MIN_DIM_COUNT) {
        LOG(ERROR) << "Error: TensorDesc dimCount must be >=2";
        return false;
    }
    if (desc.typeSize != FP32_BIT_SIZE && isDpico) {
        LOG(ERROR) << "Error: TensorDesc typeSize must be 32 (float32)";
        return false;
    }
    if (isDpico) {
        std::copy_n(reinterpret_cast<const uint8_t*>(floatTokens.data()),
                    width * sizeof(float), static_cast<uint8_t*>(inBuf.GetRawPtr()));
    } else {
        std::copy_n(reinterpret_cast<const uint8_t*>(allTokens.data()),
                    static_cast<size_t>(width) * dataSize, static_cast<uint8_t*>(inBuf.GetRawPtr()));
    }
    return true;
}


namespace Clip {

std::string GetFileName(const std::string &path)
{
    size_t sep = path.find_last_of("/\\");
    size_t start = (sep == std::string::npos) ? 0 : sep + 1;
    size_t end = path.find_last_of(".");
    return (end == std::string::npos || end <= start) ? path.substr(start) : path.substr(start, end - start);
}

void L2Normalize(std::vector<std::vector<float>> &feats)
{
    for (auto &row : feats) {
        double normSq = 0.0;
        for (float val : row) normSq += static_cast<double>(val) * static_cast<double>(val);
        double norm = std::sqrt(normSq);
        if (norm > EPS) {
            float normF = static_cast<float>(norm);
            for (float &val : row) val /= normF;
        }
    }
}

std::vector<float> MeanByCol(std::vector<std::vector<float>> &feats)
{
    std::vector<float> avgFeat(FEATDIM, 0.0f);
    int m = feats.size();
    if (m == 0) {
        LOG(ERROR) << "Warning: feats is empty, return zero vector";
        return avgFeat;
    }
    for (int d = 0; d < FEATDIM; ++d) {
        double sum = 0.0;
        for (const auto &row : feats) {
            if (row.size() != FEATDIM) {
                throw std::invalid_argument(
                    "All rows must have length " + std::to_string(FEATDIM));
            }
            sum += static_cast<double>(row[d]);
        }
        avgFeat[d] = static_cast<float>(sum / m);
    }
    return avgFeat;
}

void NormalizeSingleVec(std::vector<float> &vec)
{
    if (vec.size() != FEATDIM) {
        LOG(ERROR) << "Error: vector size=" << vec.size() << ", must=" << FEATDIM;
        return;
    }
    double normSq = 0.0;
    for (float val : vec) normSq += val * val;
    double norm = std::sqrt(normSq);
    if (norm > EPS) {
        float normF = static_cast<float>(norm);
        for (float &val : vec) val /= normF;
    }
}

std::vector<std::vector<float>> StackDim(std::vector<std::vector<float>> &vectors)
{
    int n = vectors.size();
    int c = vectors[0].size();
    std::vector<std::vector<float>> result(c, std::vector<float>(n));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < c; ++j)
            result[j][i] = vectors[i][j];
    return result;
}

std::vector<float> MatmulWithScale(const std::vector<float> &imageFeats,
    const std::vector<std::vector<float>> &classifier, int batchSize, int featDim, int numClasses)
{
    std::vector<float> logits(batchSize * numClasses, 0.0f);
    for (int bs = 0; bs < batchSize; ++bs) {
        int imgStartIdx = bs * featDim;
        for (int k = 0; k < featDim; ++k) {
            float aVal = imageFeats[imgStartIdx + k];
            if (fabs(aVal) < EPS) {
                continue;
            }
            for (int j = 0; j < numClasses; ++j) {
                float bVal = classifier[k][j];
                logits[bs * numClasses + j] += aVal * bVal;
            }
        }
        for (int j = 0; j < numClasses; ++j) logits[bs * numClasses + j] *= TEMPERATURE;
    }
    return logits;
}

std::vector<float> Softmax(const std::vector<float> &logits, int batchSize, int numClasses)
{
    std::vector<float> probs(logits.size(), 0.0f);
    for (int bs = 0; bs < batchSize; ++bs) {
        int startIdx = bs * numClasses;
        const float *logitPtr = &logits[startIdx];
        float *probPtr = &probs[startIdx];
        float maxVal = logitPtr[0];
        for (int j = 1; j < numClasses; ++j) {
            if (logitPtr[j] > maxVal) {
                maxVal = logitPtr[j];
            }
        }
        float sumExp = 0.0f;
        for (int j = 0; j < numClasses; ++j) {
            probPtr[j] = std::exp(logitPtr[j] - maxVal);
            sumExp += probPtr[j];
        }
        sumExp = (sumExp < EPS) ? EPS : sumExp;
        for (int j = 0; j < numClasses; ++j) {
            probPtr[j] /= sumExp;
        }
    }
    return probs;
}

}

int32_t ClipImgProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<ChineseClipParam&>(tmp);
    bool isDpico = (cfgParam.platformType == PlatformType::SVP_NNN);
    LOG(INFO) << "Detected " << (isDpico ? "dpico " : "dlite ");
    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        LOG(INFO) << "imgPath: " << imgPath;
        cv::Mat im0 = cv::imread(imgPath);
        cv::Mat processed = im0.clone();
        cv::Mat rgbImg;
        cv::cvtColor(processed, rgbImg, cv::COLOR_BGR2RGB);
        cv::Mat resizeImg = PillowResize::resize(rgbImg, cv::Size(IMAGE_SIZE, IMAGE_SIZE),
                                                 PillowResize::INTERPOLATION_BICUBIC);
        cv::Mat normalized = TensorAndNormalize(resizeImg);
        if (!normalized.isContinuous()) {
            normalized = normalized.clone();
        }
        if (isDpico) {
            ReadImgFileToBuf(normalized, inDescs[i], inBufs[i]);
        } else {
            ReadImgToBufDlite(normalized, inDescs[i], inBufs[i]);
        }
        LOG(INFO) << "read end: " << imgPath;
    }
    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t ClipImgProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<ChineseClipParam&>(tmp);

    std::string saveBin = cfgParam.imgResult;
    if (!saveBin.empty() && !CreateDirectoryRecursive(saveBin)) {
        LOG(ERROR) << "Create bin directory failed: " << saveBin;
        return FAILED;
    }
    for (size_t imgIdx = 0; imgIdx < fileList.size(); ++imgIdx) {
        std::string fileName = Clip::GetFileName(fileList[imgIdx]);
        if (!saveBin.empty()) {
            std::string binPath = saveBin + "/" + fileName + "_output_0.bin";
            std::ofstream binFile(binPath, std::ios::binary);
            binFile.write(
                static_cast<const char*>(static_cast<const void*>(tensorBufs[imgIdx].data.get())),
                tensorBufs[imgIdx].size);
            LOG(INFO) << "save bin to: " << binPath;
        }
    }
    return SUCCESS;
}

int32_t ClipImgProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t ClipImgProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t ClipTxtProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<ChineseClipParam&>(tmp);
    bool isDpico = (cfgParam.platformType == PlatformType::SVP_NNN);

    try {
        LOG(INFO) << "pre txt : " << fileList[0];
        static TextTokenizer tokenizer("../data/vocab.txt", true);
        std::vector<int64_t> tokens;
        std::vector<std::string> clsToken = {"[CLS]"};
        tokens.push_back(tokenizer.ConvertTokensToIds(clsToken)[0]);
        auto textTokens = tokenizer.tokenize(fileList[0]);
        auto textIds = tokenizer.ConvertTokensToIds(textTokens);
        size_t maxContentLen = CONTEXT_LENGTH - 2;
        if (textIds.size() > maxContentLen) {
            textIds.resize(maxContentLen);
        }
        tokens.insert(tokens.end(), textIds.begin(), textIds.end());
        std::vector<std::string> sepToken = {"[SEP]"};
        tokens.push_back(tokenizer.ConvertTokensToIds(sepToken)[0]);
        if (tokens.size() > CONTEXT_LENGTH) {
            throw std::runtime_error("Token length exceeds context length");
        }
        for (size_t i = tokens.size(); i < CONTEXT_LENGTH; i++) {
            tokens.push_back(0);
        }
        ReadSingleToBuf(tokens, inDescs[0], inBufs[0], isDpico);
    } catch (const std::exception &e) {
        LOG(ERROR) << "error: " << e.what();
        return FAILED;
    }
    return SUCCESS;
}

int32_t ClipTxtProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<ChineseClipParam&>(tmp);

    std::string saveBin = cfgParam.txtResult;
    if (!saveBin.empty() && !CreateDirectoryRecursive(saveBin)) {
        LOG(ERROR) << "Create bin directory failed: " << saveBin;
        return FAILED;
    }
    for (size_t imgIdx = 0; imgIdx < fileList.size(); ++imgIdx) {
        std::string fileName = Clip::GetFileName(fileList[imgIdx]);
        if (!saveBin.empty()) {
            std::string binPath = saveBin + "/" + fileName + "_output_0.bin";
            std::ofstream binFile(binPath, std::ios::binary);
            binFile.write(
                static_cast<const char*>(static_cast<const void*>(tensorBufs[imgIdx].data.get())),
                tensorBufs[imgIdx].size);
            LOG(INFO) << "save bin to: " << binPath;
        }
    }
    return SUCCESS;
}

int32_t ClipTxtProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t ClipTxtProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

}
