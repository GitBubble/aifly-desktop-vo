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

#include "ocr_rec_process.h"
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>
#include <climits>
#include <cmath>
#include <sys/stat.h>
#include <sys/types.h>
#include <nlohmann/json.hpp>
#include "log.h"
#include "mdl_base.h"
#include "utils.h"

namespace Infer {
constexpr int BYTE_BIT_NUM = 8;
constexpr int CHANNEL_NUM = 3;
constexpr float PIXEL_SCALE = 255.0f;

using json = nlohmann::json;

    Result OcrRecProcess::ReadImgFileToBufDpico(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
    {
        LOG(INFO) << "ReadImgFileToBuf: desc.dimCount " << desc.dimCount;
        int64_t loopTimes = 1;
        for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
            loopTimes *= desc.dims[loop];
        }
        int64_t width = desc.dims[desc.dimCount - 1];
        size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
        size_t strideElemNum = inBuf.stride / dataSize;
        size_t lineSize = width;

        const float *srcData = chwImg.ptr<float>();

        LOG(INFO) << "ReadImgFileToBuf: loopTimes " << loopTimes << " linesize: " << lineSize
            << " sizeof(float): " << sizeof(float);

        for (int64_t loop = 0; loop < loopTimes; loop++) {
            float *destPtr = static_cast<float *>(inBuf.GetRawPtr()) + loop * strideElemNum;
            const float *srcPtr = srcData + loop * width;
            if (destPtr == nullptr || srcPtr == nullptr) {
                LOG(ERROR) << "Null pointer detected";
                return FAILED;
            }
            std::copy(srcPtr, srcPtr + width, destPtr);
        }
        return SUCCESS;
    }

    Result OcrRecProcess::ReadImgFileToBufDlite(const cv::Mat &mat, const TensorDesc &desc,
        TensorBuf &inBuf)
    {
        size_t matTotalBytes = mat.total() * mat.elemSize();
        std::copy(mat.data, mat.data + matTotalBytes, static_cast<uint8_t*>(inBuf.GetRawPtr()));
        return SUCCESS;
    }

    cv::Mat OcrRecProcess::HwcToChw(const cv::Mat &hwcImg)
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

    cv::Mat OcrRecProcess::ResizeNormlImgOptimized(const cv::Mat &img, PaddleOcrRecParam &cfgParam)
    {
        int imgC = CHANNEL_NUM;
        int imgH = cfgParam.targetHeight;
        int imgW = cfgParam.targetWidth;
        LOG(INFO) << "ResizeNormlImgOptimized " << imgH << "  " << imgW;
        if (img.empty()) {
            LOG(ERROR) << "img is empty ";
            cv::Mat output = cv::Mat::zeros(imgC, imgH * imgW, CV_32F);
            return output;
        }

        cv::Mat resized;
        int resizedWidth;

        float ratio = static_cast<float>(img.cols) / img.rows;
        resizedWidth = std::min(imgW, static_cast<int>(std::ceil(imgH * ratio)));
        cv::resize(img, resized, cv::Size(resizedWidth, imgH));
        cv::Mat chwMat = HwcToChw(resized);
        cv::Mat doubleTemp;
        chwMat.convertTo(doubleTemp, CV_64FC3);
        doubleTemp /= PIXEL_SCALE;
        doubleTemp.convertTo(chwMat, CV_32FC3);
        chwMat = (chwMat - 0.5f) / 0.5f;

        cv::Mat paddingImg = cv::Mat::zeros(imgC, imgH * imgW, CV_32F);

        for (int c = 0; c < imgC; c++) {
            cv::Mat srcChannel = chwMat.row(c);
            cv::Mat dstChannel = paddingImg.row(c);
            for (int h = 0; h < imgH; h++) {
                cv::Mat srcRow = srcChannel.colRange(h * resizedWidth, (h + 1) * resizedWidth);
                cv::Mat dstRow = dstChannel.colRange(h * imgW, h * imgW + resizedWidth);
                srcRow.copyTo(dstRow);
            }
        }
        return paddingImg;
    }

    Result OcrRecProcess::GetAndSaveOutputWithBin(TensorDesc &outDesc, TensorBuf &outBuf,
        std::string outputBinFileName, std::vector<float> &noStrideBuf)
    {
        int64_t lastDim = outDesc.dims[outDesc.dimCount - 1];
        size_t dataSize = outDesc.typeSize / BYTE_BIT_NUM;
        size_t lastDimSize = dataSize * lastDim;
        size_t loopNum = outBuf.size / outBuf.stride;
        size_t strideElemNum = outBuf.stride / dataSize;
        float *outData = static_cast<float *>(outBuf.GetRawPtr());
        size_t outSize = outBuf.size / dataSize;
        if (outBuf.stride == lastDimSize || outBuf.stride == 0) {
            std::vector<float> tempBuf(outData, outData + outSize);
            noStrideBuf.assign(tempBuf.begin(), tempBuf.end());
        } else {
            std::vector<float> tempBuf(outData, outData + outSize);
            for (size_t i = 0; i < loopNum; ++i) {
                size_t offset = i * strideElemNum;
                for (size_t index = 0; index < lastDim; index++) {
                    noStrideBuf.push_back(tempBuf[offset + index]);
                }
            }
        }
        if (noStrideBuf.empty()) {
            std::cout << "noStrideBuf malloc fail" << std::endl;
            return FAILED;
        }
        std::ofstream fout(outputBinFileName, std::ios::out | std::ios::binary);
        if (fout.good() == false) {
            std::cout << "create output file failed" << outputBinFileName.c_str() << std::endl;
            return FAILED;
        }
        fout.write(reinterpret_cast<const char *>(noStrideBuf.data()), noStrideBuf.size() * sizeof(float));
        fout.close();
        return SUCCESS;
    }

    void OcrRecProcess::SaveResult(TensorDesc &desc, TensorBuf &outBuf, const std::string &filePath,
        PaddleOcrRecParam &cfgParam)
    {
        std::string binPath = cfgParam.saveBin;

        if (!binPath.empty() && !CreateDirectoryRecursive(binPath)) {
            LOG(ERROR) << "Create result bin directory failed: " << binPath;
            return;
        }

        size_t start = filePath.find_last_of("/");
        size_t end = filePath.find_last_of(".");
        std::string outputName = filePath.substr(start, end - start);

        if (!binPath.empty()) {
            std::string outputFileName = binPath + outputName + "_" + std::to_string(0) + ".bin";
            LOG(INFO) << " outputFileName: " << outputFileName;
            std::vector<float> res;
            GetAndSaveOutputWithBin(desc, outBuf, outputFileName, res);
        }
    }

    Result OcrRecProcess::SaveTxt(const std::string &filePath, const std::string &prediction,
        PaddleOcrRecParam &cfgParam)
    {
        std::string txtPath = cfgParam.saveTxt;

        if (!txtPath.empty() && !CreateDirectoryRecursive(txtPath)) {
            LOG(ERROR) << "Create output txt directory failed: " << txtPath;
            return FAILED;
        }

        size_t start = filePath.find_last_of("/");
        size_t end = filePath.find_last_of(".");
        std::string outputName = filePath.substr(start, end - start);

        if (!txtPath.empty()) {
            std::string outputFileName = txtPath + outputName + "_" + std::to_string(0) + ".txt";
            LOG(INFO) << " saveTXT:  " << outputFileName;
            std::fstream file(outputFileName, std::ios::in | std::ios::out | std::ios::trunc);
            if (!file) {
                LOG(ERROR) << "Error opening file";
                return FAILED;
            }
            file << prediction << "\n";
            file.close();
        }
        return SUCCESS;
    }

    void OcrRecProcess::LoadKeyFile(const std::string &filePath, std::vector<std::string> &characters)
    {
        std::ifstream file(filePath);
        std::string line;
        characters.push_back("blank");
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\n') {
                line.pop_back();
            }
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }

            if (!line.empty()) {
                characters.push_back(line);
            }
        }

        characters.push_back(" ");
    }

    std::string OcrRecProcess::DecodeRec(const std::vector<int> &textIndex, const std::vector<float> &textProb,
        std::vector<std::string> &characters, bool ignoreSpace)
    {
        int ignoredTokens = 0;
        std::string text;
        for (size_t i = 0; i < textIndex.size(); i++) {
            int token = textIndex[i];
            if (token == ignoredTokens) {
                continue;
            }
            if (i > 0 && token == textIndex[i - 1]) {
                continue;
            }
            std::string charStr = characters[token];
            if (ignoreSpace && charStr == " ") {
                continue;
            }
            if (token >= 0 && token < (int)characters.size()) {
                text += characters[token];
            }
        }

        return text;
    }

    void OcrRecProcess::Predictions(TensorDesc &desc, TensorBuf &outBuf, const std::string &inputFile,
        PaddleOcrRecParam &cfgParam)
    {
        float *outData = static_cast<float *>(outBuf.GetRawPtr());
        size_t wStrideOffset = outBuf.stride / (desc.typeSize / BYTE_BIT_NUM);
        uint32_t outHeight = desc.dims[desc.dimCount - 2];
        uint32_t chnStep = wStrideOffset;
        uint32_t outWidth = desc.dims[desc.dimCount - 1];
        std::vector<std::vector<float>> noStrideBuf;
        float maxProp = 0;
        uint32_t maxIndex = 0;
        std::vector<int> textIndex;
        std::vector<float> textProb;
        for (uint32_t i = 0; i < outHeight; i++) {
            chnStep = wStrideOffset * i;
            for (uint32_t j = 0; j < outWidth; j++) {
                if (outData[chnStep + j] > maxProp) {
                    maxProp = outData[chnStep + j];
                    maxIndex = j;
                }
            }

            textIndex.push_back(maxIndex);
            textProb.push_back(maxProp);
            maxIndex = 0;
            maxProp = 0;

            std::vector<float> tempBuf(outData + chnStep, outData + chnStep + outWidth);
            noStrideBuf.push_back(tempBuf);
        }

        SaveResult(desc, outBuf, inputFile, cfgParam);
        std::vector<std::string> characters;
        LoadKeyFile("../data/ppocr_keys_v1.txt", characters);

        std::string result = DecodeRec(textIndex, textProb, characters);
        LOG(INFO) << " result: " << result;
        SaveTxt(inputFile, result, cfgParam);
    }

    int32_t OcrRecProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<PaddleOcrRecParam&>(tmp);
        bool isDpico = cfgParam.platformType == SVP_NNN;
        LOG(INFO) << "PreProcessing " << isDpico;
        for (size_t i = 0; i < fileList.size(); ++i) {
            std::string imgPath = fileList[i];
            LOG(INFO) << "imgPath: " << imgPath;
            cv::Mat im0 = cv::imread(imgPath, cv::IMREAD_UNCHANGED);
            cv::Mat processed = ResizeNormlImgOptimized(im0, cfgParam);
            if (isDpico) {
                ReadImgFileToBufDpico(processed, inDescs[i], inBufs[i]);
            } else {
                ReadImgFileToBufDlite(processed, inDescs[i], inBufs[i]);
            }
            LOG(INFO) << "read end: " << imgPath;
        }
        LOG(INFO) << "PreProcessing completed successfully!";
        return SUCCESS;
    }

    int32_t OcrRecProcess::PostProcess(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<PaddleOcrRecParam&>(tmp);
        for (size_t i = 0; i < tensorBufs.size(); i++) {
            TensorDesc desc = tensorDescs[i];
            TensorBuf buf = tensorBufs[i];
            if (desc.defaultStride == 0) {
                desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
                buf.stride = desc.defaultStride;
            }
            Predictions(desc, buf, fileList[0], cfgParam);
            LOG(INFO) << "dump final data success " << fileList[0];
        }
        return SUCCESS;
    }

    int32_t OcrRecProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t OcrRecProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }
}
