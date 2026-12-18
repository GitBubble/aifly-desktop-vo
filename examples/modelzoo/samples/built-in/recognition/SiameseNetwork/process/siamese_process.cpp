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

#include "siamese_process.h"
#include <algorithm>
#include <cmath>
#include <climits>
#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <unordered_map>
#include <sys/stat.h>
#include <opencv2/opencv.hpp>
#include "mdl_base.h"
#include "log.h"
#include "utils.h"

namespace Infer {
using namespace std;

constexpr size_t BYTE_BIT_NUM = 8;
constexpr int FP16_BIT_NUM = 16;
constexpr int FP32_BIT_NUM = 32;
constexpr int INPUT_SIZE = 100;
constexpr float NORMAL_VALUE = 255.0f;
constexpr float DISSIMILARITY_THRESHOLD = 0.9f;
constexpr mode_t DIR_PERMISSIONS = 0777;
constexpr size_t MIN_FILE_LIST_SIZE = 2;
constexpr size_t MIN_PATH_PARTS = 2;
constexpr size_t PARENT_DIR_INDEX_OFFSET = 2;

static Result CopyStridedData(const cv::Mat& processed, const TensorDesc& desc, TensorBuf& inBuf)
{
    size_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
        loopTimes *= desc.dims[loop];
    }
    size_t width = desc.dims[desc.dimCount - 1];
    size_t elemSize = processed.elemSize();
    size_t lineSize = width * elemSize;
    auto srcPtr = reinterpret_cast<const uint8_t*>(processed.data);
    auto dstPtr = static_cast<uint8_t*>(inBuf.GetRawPtr());
    for (size_t loop = 0; loop < loopTimes; loop++) {
        std::copy_n(srcPtr + loop * width * elemSize, lineSize, dstPtr + loop * inBuf.stride);
    }
    return Infer::SUCCESS;
}

static Result ReadImgFileToBuf(const std::string& fileName, Infer::TensorDesc desc, Infer::TensorBuf& inBuf,
    PlatformType platformType)
{
    try {
        cv::Mat img = cv::imread(fileName, cv::IMREAD_GRAYSCALE);
        if (img.empty()) {
            LOG(ERROR) << "Failed to read PGM file: " << fileName;
            return Infer::FAILED;
        }

        cv::Mat resized;
        cv::resize(img, resized, cv::Size(INPUT_SIZE, INPUT_SIZE), 0, 0, cv::INTER_LINEAR);

        cv::Mat processed;
        if (platformType == SVP_NNN) {
            resized.convertTo(processed, CV_32F, 1.0/NORMAL_VALUE);
        } else {
            resized.convertTo(processed, CV_32F, 1.0/NORMAL_VALUE);
        }

        if (!processed.isContinuous()) {
            processed = processed.clone();
        }

        if (inBuf.stride == 0) {
            size_t dataSize = processed.total() * processed.elemSize();
            std::copy_n(processed.data, dataSize, static_cast<uint8_t*>(inBuf.GetRawPtr()));
        } else {
            return CopyStridedData(processed, desc, inBuf);
        }

        return Infer::SUCCESS;
    }
    catch (const cv::Exception& e) {
        LOG(ERROR) << "OpenCV exception: " << e.what();
        return Infer::FAILED;
    }
    catch (const std::exception& e) {
        LOG(ERROR) << "Standard exception: " << e.what();
        return Infer::FAILED;
    }
}

static Result GetAndSaveOutputWithBin(Infer::TensorBuf& outBuf, Infer::TensorDesc& outDesc,
    std::string outputBinFileName, std::vector<float>& noStrideBuf)
{
    size_t lastDim = outDesc.dims[outDesc.dimCount - 1];
    size_t dataSize = outDesc.typeSize / BYTE_BIT_NUM;
    size_t lastDimSize = dataSize * lastDim;
    size_t outSize = outBuf.size / dataSize;

    std::vector<float> tempBuf;
    if (outDesc.typeSize == FP16_BIT_NUM) {
        const uint16_t* fp16Data = static_cast<const uint16_t*>(outBuf.GetRawPtr());
        if (fp16Data == nullptr) {
            LOG(ERROR) << "output buffer is null";
            return FAILED;
        }
        tempBuf.resize(outSize);
        for (size_t i = 0; i < outSize; ++i) {
            tempBuf[i] = HalfToFloat(fp16Data[i]);
        }
    } else {
        const float* fp32Data = static_cast<const float*>(outBuf.GetRawPtr());
        if (fp32Data == nullptr) {
            LOG(ERROR) << "output buffer is null";
            return FAILED;
        }
        tempBuf.assign(fp32Data, fp32Data + outSize);
    }

    if (outBuf.stride == lastDimSize || outBuf.stride == 0) {
        noStrideBuf.assign(tempBuf.begin(), tempBuf.end());
    } else {
        size_t loopNum = outBuf.size / outBuf.stride;
        size_t strideElemNum = outBuf.stride / dataSize;
        for (size_t i = 0; i < loopNum; ++i) {
            size_t offset = i * strideElemNum;
            for (size_t index = 0; index < lastDim; index++) {
                noStrideBuf.push_back(tempBuf[offset + index]);
            }
        }
    }
    if (noStrideBuf.empty()) {
        LOG(ERROR) << "noStrideBuf malloc fail";
        return FAILED;
    }
    if (!outputBinFileName.empty()) {
        std::ofstream fout(outputBinFileName, std::ios::out | std::ios::binary);
        if (fout.good() == false) {
            LOG(ERROR) << "create output file failed: " << outputBinFileName;
            return FAILED;
        }
        fout.write(reinterpret_cast<const char*>(noStrideBuf.data()), noStrideBuf.size() * sizeof(float));
        fout.close();
        chmod(outputBinFileName.c_str(), DIR_PERMISSIONS);
    }
    return SUCCESS;
}

static std::vector<std::pair<unsigned int, float>> SortResult(std::vector<float>& temp)
{
    std::vector<std::pair<unsigned int, float>> vec;
    for (size_t i = 0; i < temp.size(); i++) {
        vec.push_back({ static_cast<unsigned int>(i), temp[i] });
    }
    std::sort(vec.begin(), vec.end(), [](const std::pair<unsigned int, float>& a,
    const std::pair<unsigned int, float>& b) {
        return a.second > b.second;
    });
    return vec;
}

static Result SaveResult(const std::string& filePath, std::vector<float>& temp, const std::string& tempStr = "")
{
    struct stat fileStat;
    stat(filePath.data(), &fileStat);

    std::fstream file;
    file.open(filePath, std::ios::in | std::ios::out | std::ios::app);

    if (!file.is_open()) {
        file.open(filePath, std::ios::out);
        if (file.is_open()) {
            file.close();
            chmod(filePath.c_str(), DIR_PERMISSIONS);
            file.open(filePath, std::ios::in | std::ios::out | std::ios::app);
        }
    }
    if (!file.is_open()) {
        LOG(ERROR) << "failed to open result file: " << filePath;
        return FAILED;
    }

    if (!temp.empty()) {
        auto vec = SortResult(temp);
        std::string printContent;
        for (size_t i = 0; i < vec.size(); i++) {
            const auto& item = vec[i];
            unsigned int id = item.first;
            float value = item.second;
            printContent += to_string(id) + "," + to_string(value) + ";";
            file << id << "," << value << "\n";
        }
        LOG(INFO) << printContent << "result of " << filePath;
    } else if (tempStr.length() > 0) {
        file << tempStr << "\n";
    }
    file.close();

    return SUCCESS;
}

template <typename T>
T CalculateEuclideanDistance(const std::vector<T>& vec1, const std::vector<T>& vec2)
{
    if (vec1.size() != vec2.size()) {
        throw std::invalid_argument("two vectors must have same dimension");
    }

    T squaredDistanceSum = 0.0;
    for (size_t i = 0; i < vec1.size(); ++i) {
        T diff = vec1[i] - vec2[i];
        squaredDistanceSum += diff * diff;
    }

    return std::sqrt(squaredDistanceSum);
}

static std::vector<std::string> SplitString(const std::string& s, char delimiter)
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

const float* SiameseProcess::GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc,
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

int32_t SiameseProcess::PreProcess(std::vector<std::string>& fileLists,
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
    SiameseParam *cfgParam;
    try {
        cfgParam = &std::any_cast<SiameseParam&>(param->get());
    } catch (const std::bad_any_cast& e) {
        LOG(ERROR) << "any_cast failed: " << e.what();
        return FAILED;
    }

    for (size_t i = 0; i < fileLists.size(); ++i) {
        int ret = ReadImgFileToBuf(fileLists[i], descs[i], outBufs[i], cfgParam->platformType);
        if (ret != SUCCESS) {
            LOG(ERROR) << "read img file to buf failed";
            return FAILED;
        }
    }
    return SUCCESS;
}

struct SiameseFilePair {
    std::string filePath;
    std::string filePath2;
    std::string fileName1;
    std::string fileName2;
};

struct SiameseInferData {
    std::vector<TensorBuf>& inBufs;
    std::vector<TensorDesc>& descs;
    std::vector<float> res1;
    std::vector<float> res2;
};

static SiameseFilePair ParseSiameseFilePair(const std::string& filePath, const std::string& filePath2)
{
    SiameseFilePair pair;
    pair.filePath = filePath;
    pair.filePath2 = filePath2;
    auto parts = SplitString(filePath, '/');
    if (parts.size() >= MIN_PATH_PARTS) {
        auto parentDir = parts[parts.size() - PARENT_DIR_INDEX_OFFSET];
        auto fileName = parts.back().substr(0, parts.back().find_last_of("."));
        pair.fileName1 = parentDir + "_" + fileName;
    }
    parts = SplitString(filePath2, '/');
    if (parts.size() >= MIN_PATH_PARTS) {
        auto parentDir = parts[parts.size() - PARENT_DIR_INDEX_OFFSET];
        auto fileName = parts.back().substr(0, parts.back().find_last_of("."));
        pair.fileName2 = parentDir + "_" + fileName;
    }
    return pair;
}

static Result SaveSiameseResults(SiameseParam* cfgParam, const SiameseFilePair& filePair,
    SiameseInferData& inferData)
{
    if (!cfgParam->saveBin.empty() && !CreateDirectoryRecursive(cfgParam->saveBin)) {
        LOG(ERROR) << "Failed to create bin directory: " << cfgParam->saveBin;
        return FAILED;
    }
    if (!cfgParam->saveTxt.empty() && !CreateDirectoryRecursive(cfgParam->saveTxt)) {
        LOG(ERROR) << "Failed to create txt directory: " << cfgParam->saveTxt;
        return FAILED;
    }
    std::string binFile1 = cfgParam->saveBin.empty() ? "" : cfgParam->saveBin + "/" + filePair.fileName1 + "_0.bin";
    std::string binFile2 = cfgParam->saveBin.empty() ? "" : cfgParam->saveBin + "/" + filePair.fileName2 + "_0.bin";

    if (GetAndSaveOutputWithBin(inferData.inBufs[0], inferData.descs[0], binFile1, inferData.res1) != SUCCESS) {
        LOG(ERROR) << "GetAndSaveOutputWithBin failed for " << binFile1;
        return FAILED;
    }
    if (GetAndSaveOutputWithBin(inferData.inBufs[1], inferData.descs[1], binFile2, inferData.res2) != SUCCESS) {
        LOG(ERROR) << "GetAndSaveOutputWithBin failed for " << binFile2;
        return FAILED;
    }

    std::string txtFile = cfgParam->saveTxt + "/" + filePair.fileName1 + "_" + filePair.fileName2 + "_0.txt";
    std::vector<float> temp {};
    std::string sepLine1 = "[Separate line]------------------" + filePair.filePath + "----------------------";
    std::string sepLine2 = "[Separate line]------------------" + filePair.filePath2 + "----------------------";

    if (SaveResult(txtFile, temp, sepLine1) != SUCCESS) {
        LOG(ERROR) << "SaveResult failed for " << txtFile;
        return FAILED;
    }
    if (SaveResult(txtFile, inferData.res1, filePair.fileName1) != SUCCESS) {
        LOG(ERROR) << "SaveResult failed for " << txtFile;
        return FAILED;
    }
    if (SaveResult(txtFile, temp, sepLine2) != SUCCESS) {
        LOG(ERROR) << "SaveResult failed for " << txtFile;
        return FAILED;
    }
    if (SaveResult(txtFile, inferData.res2, filePair.fileName2) != SUCCESS) {
        LOG(ERROR) << "SaveResult failed for " << txtFile;
        return FAILED;
    }
    return SUCCESS;
}

static Result ComputeAndSaveDissimilarity(SiameseParam* cfgParam, const SiameseFilePair& filePair,
    SiameseInferData& inferData, int label)
{
    std::string txtFile = cfgParam->saveTxt + "/" + filePair.fileName1 + "_" + filePair.fileName2 + "_0.txt";
    std::vector<float> temp {};
    auto dis = CalculateEuclideanDistance(inferData.res1, inferData.res2);
    std::string resultLine = "[Result line]------------------Dissimilarity: " + to_string(dis) + " , label: " +
        to_string(label) + "----------------------";
    if (SaveResult(txtFile, temp, resultLine) != SUCCESS) {
        LOG(ERROR) << "SaveResult failed for " << txtFile;
        return FAILED;
    }
    LOG(INFO) << "dissimilarity: " << dis << " , label: " << label;
    return SUCCESS;
}

int32_t SiameseProcess::PostProcess(std::vector<std::string>& fileLists,
    std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& descs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (fileLists.size() < MIN_FILE_LIST_SIZE || inBufs.size() < MIN_FILE_LIST_SIZE) {
        LOG(ERROR) << "Invalid file list or tensor buffer size";
        return FAILED;
    }
    if (!param.has_value()) {
        LOG(ERROR) << "param has no value";
        return FAILED;
    }
    SiameseParam *cfgParam;
    try {
        cfgParam = &std::any_cast<SiameseParam&>(param->get());
    } catch (const std::bad_any_cast& e) {
        LOG(ERROR) << "any_cast failed: " << e.what();
        return FAILED;
    }

    auto filePath = fileLists[0];
    auto filePath2 = fileLists[1];
    auto class1 = SplitString(filePath, '/')[SplitString(filePath, '/').size() - 2];
    auto class2 = SplitString(filePath2, '/')[SplitString(filePath2, '/').size() - 2];
    int label = class1 == class2 ? 0 : 1;

    LOG(INFO) << filePath << " compared with " << filePath2;

    SiameseFilePair filePair = ParseSiameseFilePair(filePath, filePath2);
    SiameseInferData inferData{inBufs, descs, {}, {}};

    if (SaveSiameseResults(cfgParam, filePair, inferData) != SUCCESS) {
        return FAILED;
    }

    if (ComputeAndSaveDissimilarity(cfgParam, filePair, inferData, label) != SUCCESS) {
        return FAILED;
    }

    return SUCCESS;
}

int32_t SiameseProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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

int32_t SiameseProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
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
