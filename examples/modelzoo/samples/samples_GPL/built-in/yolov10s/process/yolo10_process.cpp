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

#include "yolo10_process.h"
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>
#include <climits>
#include <cmath>
#include <map>
#include <numeric>
#include <iomanip>
#include <sys/stat.h>
#include <sys/types.h>
#include "log.h"
#include "mdl_base.h"
#include "utils.h"

namespace Infer {
    constexpr float CONF_THRES = 0.001f;
    constexpr float IOU_THRES = 0.45f;
    constexpr int BYTE_BIT_NUM = 8;
    constexpr uint8_t SCALE_SIZE = 3;
    constexpr uint8_t CLASS_NUM = 80;
    constexpr uint8_t OUT_PARM_NUM = 85;
    constexpr int BBOX_SIZE = 84;
    constexpr int BBOX_NUM = 8400;
    constexpr int BBOX_MAX_NUM = 300;
    constexpr int BBOX_COORD_NUM = 4;
    constexpr size_t SINGLE_OUTPUT_COUNT = 1;
    constexpr int OUTPUT_DIM_COUNT = 3;
    constexpr int OUTPUT_BATCH_SIZE = 1;
    constexpr int OUTPUT_BATCH_DIM_INDEX = 0;
    constexpr int OUTPUT_CHANNEL_DIM_INDEX = 1;
    constexpr int OUTPUT_LAST_DIM_INDEX = 2;
#ifdef YOLOV10S_CV610
    constexpr size_t SPLIT_OUTPUT_COUNT = 2;
    constexpr int TENSOR_BATCH_DIM = 1;
    constexpr int SPLIT_TENSOR_DIM_COUNT = 3;
    constexpr int TENSOR_BATCH_DIM_INDEX = 0;
    constexpr int TENSOR_CHANNEL_DIM_INDEX = 1;
    constexpr int TENSOR_BOX_COUNT_DIM_INDEX = 2;
#endif
    constexpr int BOX_X_IDX = 0;
    constexpr int BOX_Y_IDX = 1;
    constexpr int BOX_W_IDX = 2;
    constexpr int BOX_H_IDX = 3;
    constexpr float MIN_SCORE_INIT = -1000.0f;
    constexpr int CHANNEL_NUM = 3;
    constexpr int COORD_NUM = 4;
    constexpr int RECT_POINTS = 4;
    constexpr int ATTRIB_PER_BBOX = 6;
    constexpr float PIXEL_SCALE = 255.0f;
    constexpr int PAD_VALUE = 114;
    constexpr int PRECISION_DIGITS = 6;

    std::vector<int> cocoCategoryIdsChangeTo90 {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
        37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
        54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73,
        74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90 };

#ifdef YOLOV10S_CV610
    bool IsValidSplitReport(const TensorDesc &desc, const TensorBuf &buf)
    {
        const bool hasExpectedType = desc.type == TENSOR_TYPE_FLOAT;
        const bool hasExpectedRank = desc.dimCount == SPLIT_TENSOR_DIM_COUNT;
        if (!hasExpectedType || !hasExpectedRank) {
            LOG(ERROR) << "Unexpected split report dtype or shape";
            return false;
        }
        const bool hasExpectedBatch = desc.dims[TENSOR_BATCH_DIM_INDEX] == TENSOR_BATCH_DIM;
        const bool hasExpectedBoxCount = desc.dims[TENSOR_BOX_COUNT_DIM_INDEX] == BBOX_NUM;
        const bool hasExpectedChannels = desc.dims[TENSOR_CHANNEL_DIM_INDEX] == BBOX_COORD_NUM ||
            desc.dims[TENSOR_CHANNEL_DIM_INDEX] == CLASS_NUM;
        if (!hasExpectedBatch || !hasExpectedBoxCount || !hasExpectedChannels) {
            LOG(ERROR) << "Unexpected split report dtype or shape";
            return false;
        }
        const size_t rowBytes = BBOX_NUM * sizeof(float);
        const size_t strideBytes = buf.stride ? buf.stride : rowBytes;
        const size_t requiredBytes = (desc.dims[TENSOR_CHANNEL_DIM_INDEX] - 1) * strideBytes + rowBytes;
        if (strideBytes < rowBytes || buf.size < requiredBytes) {
            LOG(ERROR) << "Invalid split report stride or size";
            return false;
        }
        return true;
    }

    void CopySplitReport(const TensorDesc &desc, const TensorBuf &buf, bool isBoxes,
        std::vector<float> &assembled)
    {
        const size_t rowBytes = BBOX_NUM * sizeof(float);
        const size_t strideBytes = buf.stride ? buf.stride : rowBytes;
        const size_t offset = isBoxes ? 0 : BBOX_COORD_NUM * BBOX_NUM;
        const auto *base = static_cast<const uint8_t *>(buf.GetRawPtr());
        for (size_t channel = 0; channel < desc.dims[TENSOR_CHANNEL_DIM_INDEX]; ++channel) {
            const float *row = reinterpret_cast<const float *>(base + channel * strideBytes);
            std::copy(row, row + BBOX_NUM, assembled.data() + offset + channel * BBOX_NUM);
        }
    }
#endif

    Result Yolo10Process::ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
    {
        LOG(INFO) << "ReadImgFileToBuf: desc.dimCount " << desc.dimCount;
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
            if (width * dataSize > inBuf.size) {
                LOG(ERROR) << "out of size";
                return FAILED;
            }
            std::copy(srcPtr, srcPtr + width, destPtr);
        }
        return SUCCESS;
    }

    cv::Mat Yolo10Process::Letterbox(const cv::Mat &img, const cv::Size &targetSize, bool scaleup)
    {
        cv::Size shape = img.size();

        double r = std::min(static_cast<double>(targetSize.width) / shape.width,
                            static_cast<double>(targetSize.height) / shape.height);

        LOG(INFO) << "read r: " << r;
        cv::Size unpad(static_cast<int>(std::round(shape.width * r)),
                       static_cast<int>(std::round(shape.height * r)));

        LOG(INFO) << "unpad r: " << unpad.width << "  " << unpad.height;
        double w = (targetSize.width - unpad.width) / 2.0f;
        double h = (targetSize.height - unpad.height) / 2.0f;
        LOG(INFO) << "w r: " << w << "  " << h;
        cv::Mat resized;
        if (shape != unpad) {
            cv::resize(img, resized, unpad, 0, 0, cv::INTER_LINEAR);
        } else {
            resized = img.clone();
        }

        int top = static_cast<int>(std::round(h - 0.1));
        int bottom = static_cast<int>(std::round(h + 0.1));
        int left = static_cast<int>(std::round(w - 0.1));
        int right = static_cast<int>(std::round(w + 0.1));

        cv::Mat padded;
        cv::copyMakeBorder(resized, padded, top, bottom, left, right,
            cv::BORDER_CONSTANT, cv::Scalar(PAD_VALUE, PAD_VALUE, PAD_VALUE));

        return padded;
    }

    cv::Mat Yolo10Process::HwcToChw(const cv::Mat &hwcImg)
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

    Result Yolo10Process::ReadImgToBufDlite(const cv::Mat &mat, const TensorDesc &desc, TensorBuf &inBuf)
    {
        cv::Mat chwImgF32;
        if (mat.depth() != CV_32F) {
            mat.convertTo(chwImgF32, CV_32F);
        } else {
            chwImgF32 = mat;
        }
        size_t matTotalBytes = chwImgF32.total() * chwImgF32.elemSize();

        std::copy(chwImgF32.data, chwImgF32.data + matTotalBytes, static_cast<uint8_t*>(inBuf.GetRawPtr()));

        return SUCCESS;
    }

    void Yolo10Process::FindMaxScores(const std::vector<float> &scores, int numBoxes, int numClasses,
        std::vector<float> &maxScores, std::vector<int> &maxIndices)
    {
        for (int i = 0; i < numBoxes; ++i) {
            float maxScore = MIN_SCORE_INIT;
            int maxIdx = 0;
            for (int j = 0; j < numClasses; ++j) {
                if (scores[i * numClasses + j] > maxScore) {
                    maxScore = scores[i * numClasses + j];
                    maxIdx = j;
                }
            }
            maxScores[i] = maxScore;
            maxIndices[i] = maxIdx;
        }
    }

    void Yolo10Process::CollectDetections(const std::vector<std::pair<float, int>> &allScores,
        int finalCount, const std::vector<float> &boxes, int numClasses,
        std::vector<BBox> &detections)
    {
        if (numClasses == 0) {
            return;
        }
        detections.clear();
        for (int i = 0; i < finalCount; ++i) {
            float score = allScores[i].first;
            int flatIdx = allScores[i].second;
            int boxIdx = flatIdx / numClasses;
            int classIdx = flatIdx % numClasses;

            BBox det;
            det.x1 = boxes[boxIdx * BBOX_COORD_NUM + BOX_X_IDX];
            det.y1 = boxes[boxIdx * BBOX_COORD_NUM + BOX_Y_IDX];
            det.x2 = boxes[boxIdx * BBOX_COORD_NUM + BOX_W_IDX];
            det.y2 = boxes[boxIdx * BBOX_COORD_NUM + BOX_H_IDX];
            det.score = score;
            det.label = classIdx;

            detections.push_back(det);
        }
    }

    void Yolo10Process::ProcessPerDectectionInner(float *outData, int maxDet, int nc, std::vector<BBox> &detections)
    {
        int numBoxes = BBOX_NUM;
        int numClasses = CLASS_NUM;

        // 分割boxes和scores (更接近Python实现)
        std::vector<float> boxes(numBoxes * BBOX_COORD_NUM);
        std::vector<float> scores(numBoxes * numClasses);
        const float* xData = outData;
        const float* yData = xData + BBOX_NUM;
        const float* wData = yData + BBOX_NUM;
        const float* hData = wData + BBOX_NUM;
        const float* scoresBase = hData + BBOX_NUM;
        for (int i = 0; i < numBoxes; ++i) {
            boxes[i * BBOX_COORD_NUM + BOX_X_IDX] = xData[i];
            boxes[i * BBOX_COORD_NUM + BOX_Y_IDX] = yData[i];
            boxes[i * BBOX_COORD_NUM + BOX_W_IDX] = wData[i];
            boxes[i * BBOX_COORD_NUM + BOX_H_IDX] = hData[i];
            for (int j = 0; j < numClasses; ++j) {
                scores[i * numClasses + j] = scoresBase[j * numBoxes + i];
            }
        }

        // 第一步：找到每个框的最大分数
        std::vector<float> maxScores(numBoxes);
        std::vector<int> maxIndices(numBoxes);
        FindMaxScores(scores, numBoxes, numClasses, maxScores, maxIndices);

        // 第二步：第一次TopK选择maxDet个框
        std::vector<int> firstIndices(numBoxes);
        std::iota(firstIndices.begin(), firstIndices.end(), 0);
        std::stable_sort(firstIndices.begin(), firstIndices.end(),
                         [&](int a, int b) { return maxScores[a] > maxScores[b]; });

        // 第三步：第二次TopK在所有类别分数上
        std::vector<std::pair<float, int>> allScores;
        for (int i = 0; i < maxDet; ++i) {
            int boxIdx = firstIndices[i];
            for (int j = 0; j < numClasses; ++j) {
                allScores.emplace_back(scores[boxIdx * numClasses + j], boxIdx * numClasses + j);
            }
        }

        int finalCount = std::min(maxDet, static_cast<int>(allScores.size()));
        std::stable_sort(allScores.begin(), allScores.end(),
                         [](const auto &a, const auto &b) { return a.first > b.first; });

        // 收集最终结果
        CollectDetections(allScores, finalCount, boxes, numClasses, detections);
    }

    void Yolo10Process::ParseRowBasedOutput(float *outData, int numBoxes, int numClasses,
        std::vector<float> &boxes, std::vector<float> &scores)
    {
        // NNN平台模型输出布局: [1, 8400, 84]，每行 = [x, y, w, h, score_0, ..., score_79]
        const int rowSize = BBOX_COORD_NUM + numClasses;
        for (int i = 0; i < numBoxes; ++i) {
            const float* row = outData + i * rowSize;
            boxes[i * BBOX_COORD_NUM + BOX_X_IDX] = row[BOX_X_IDX];
            boxes[i * BBOX_COORD_NUM + BOX_Y_IDX] = row[BOX_Y_IDX];
            boxes[i * BBOX_COORD_NUM + BOX_W_IDX] = row[BOX_W_IDX];
            boxes[i * BBOX_COORD_NUM + BOX_H_IDX] = row[BOX_H_IDX];
            for (int j = 0; j < numClasses; ++j) {
                scores[i * numClasses + j] = row[BBOX_COORD_NUM + j];
            }
        }
    }

    void Yolo10Process::ProcessPerDectectionInnerNNN(float *outData, int maxDet, int nc, std::vector<BBox> &detections)
    {
        int numBoxes = BBOX_NUM;
        int numClasses = CLASS_NUM;

        std::vector<float> boxes(numBoxes * BBOX_COORD_NUM);
        std::vector<float> scores(numBoxes * numClasses);
        ParseRowBasedOutput(outData, numBoxes, numClasses, boxes, scores);

        // 第一步：找到每个框的最大分数
        std::vector<float> maxScores(numBoxes);

        for (int i = 0; i < numBoxes; ++i) {
            float maxScore = MIN_SCORE_INIT;
            for (int j = 0; j < numClasses; ++j) {
                if (scores[i * numClasses + j] > maxScore) {
                    maxScore = scores[i * numClasses + j];
                }
            }
            maxScores[i] = maxScore;
        }

        // 第二步：第一次TopK选择maxDet个框
        std::vector<int> firstIndices(numBoxes);
        std::iota(firstIndices.begin(), firstIndices.end(), 0);
        std::stable_sort(firstIndices.begin(), firstIndices.end(),
            [&](int a, int b) { return maxScores[a] > maxScores[b]; });

        // 第三步：第二次TopK在所有类别分数上
        std::vector<std::pair<float, int>> allScores;
        for (int i = 0; i < maxDet; ++i) {
            int boxIdx = firstIndices[i];
            for (int j = 0; j < numClasses; ++j) {
                allScores.emplace_back(scores[boxIdx * numClasses + j], boxIdx * numClasses + j);
            }
        }

        // 取前maxDet个
        int finalCount = std::min(maxDet, static_cast<int>(allScores.size()));
        std::stable_sort(allScores.begin(), allScores.end(),
            [](const auto &a, const auto &b) { return a.first > b.first; });

        // 收集最终结果
        detections.clear();
        for (int i = 0; i < finalCount; ++i) {
            float score = allScores[i].first;
            if (score < CONF_THRES) {
                continue;
            }
            int flatIdx = allScores[i].second;
            int boxIdx = flatIdx / numClasses;
            int classIdx = flatIdx % numClasses;

            BBox det;
            // 复制坐标信息(x, y, x, y),坐标数共为4个
            det.x1 = boxes[boxIdx * BBOX_COORD_NUM + BOX_X_IDX];
            det.y1 = boxes[boxIdx * BBOX_COORD_NUM + BOX_Y_IDX];
            det.x2 = boxes[boxIdx * BBOX_COORD_NUM + BOX_W_IDX];
            det.y2 = boxes[boxIdx * BBOX_COORD_NUM + BOX_H_IDX];
            det.score = score;
            det.label = classIdx;

            detections.push_back(det);
        }
    }

    void Yolo10Process::ClipBoxes(std::vector<BBox> &detections, int height, int width)
    {
        for (auto &box : detections) {
            box.x1 = std::max(0.0f, std::min(box.x1, static_cast<float>(width)));
            box.y1 = std::max(0.0f, std::min(box.y1, static_cast<float>(height)));
            box.x2 = std::max(0.0f, std::min(box.x2, static_cast<float>(width)));
            box.y2 = std::max(0.0f, std::min(box.y2, static_cast<float>(height)));
        }
    }

    void Yolo10Process::ScaleBoxes(std::vector<BBox> &detections, const std::string &filePath,
        const Yolov10Param &cfgParam)
    {
        int h1 = cfgParam.targetHeight;
        int w1 = cfgParam.targetWidth;

        int h0 = cfgParam.srcImgHeight;
        int w0 = cfgParam.srcImgWidth;

        double gain = std::min(static_cast<double>(h1) / h0,
                               static_cast<double>(w1) / w0);

        double padWidth = (w1 - w0 * gain) / 2.0f;
        double padHeight = (h1 - h0 * gain) / 2.0f;
        int padX = static_cast<int>(std::round(padWidth));
        int padY = static_cast<int>(std::round(padHeight));
        if (gain == 0) {
            return;
        }
        for (BBox &box : detections) {
            box.x1 -= padX;
            box.x2 -= padX;
            box.y1 -= padY;
            box.y2 -= padY;

            box.x1 /= gain;
            box.x2 /= gain;
            box.y1 /= gain;
            box.y2 /= gain;
        }
        ClipBoxes(detections, h0, w0);
        return;
    }

    void Yolo10Process::SaveResultBbox(std::vector<BBox> &bboxs, const std::string &filePath,
                                       const Yolov10Param &cfgParam)
    {
        std::string txtPath = cfgParam.saveTxt;

        if (!txtPath.empty() && !CreateDirectoryRecursive(txtPath)) {
            LOG(ERROR) << "Create output txt directory failed: " << txtPath;
            return;
        }

        size_t start = filePath.find_last_of("/");
        size_t end = filePath.find_last_of(".");

        std::string fileName = filePath.substr(start + 1, end - start - 1);

        if (!txtPath.empty()) {
            std::string txtFile = txtPath + "/" + fileName + "_result.txt";
            std::ofstream file(txtFile, std::ios::out);
            if (file.is_open()) {
                for (auto &box : bboxs) {
                    file << "Class " << cocoCategoryIdsChangeTo90[box.label]
                         << " | Score: " << box.score << " | Box: [" << std::fixed
                         << std::setprecision(PRECISION_DIGITS) << box.x1 << ", " << box.y1 << ", "
                         << box.x2 << ", " << box.y2 << "]\n";
                }
                file.close();
            } else {
                LOG(ERROR) << "Open " << txtFile << " result txt failed\n";
            }
        }
    }

    void Yolo10Process::SaveResultBin(std::vector<TensorBuf> &outBufs, const std::string &filePath,
                                      const Yolov10Param &cfgParam)
    {
        std::string binPath = cfgParam.saveBin;

        if (!binPath.empty() && !CreateDirectoryRecursive(binPath)) {
            LOG(ERROR) << "Create result bin directory failed: " << binPath;
            return;
        }

        size_t start = filePath.find_last_of("/");
        size_t end = filePath.find_last_of(".");

        std::string fileName = filePath.substr(start + 1, end - start - 1);

        if (!binPath.empty()) {
            for (size_t j = 0; j < outBufs.size(); j++) {
                std::string outputFileName = binPath + "/" + fileName + "_" + std::to_string(j) + ".bin";
                std::ofstream binfout(outputFileName, std::ios::out | std::ios::trunc);
                binfout.write(static_cast<const char *>(outBufs[j].GetRawPtr()), outBufs[j].size);
                binfout.close();
            }
        }
    }

    void Yolo10Process::Bbox2xywh(std::vector<BBox> &detections)
    {
        for (BBox &bbox : detections) {
            std::vector<float> xywhBox(COORD_NUM);
            xywhBox[0] = (bbox.x1 + bbox.x2) / 2.0f;
            xywhBox[1] = (bbox.y1 + bbox.y2) / 2.0f;
            xywhBox[BOX_W_IDX] = bbox.x2 - bbox.x1;
            xywhBox[BOX_H_IDX] = bbox.y2 - bbox.y1;

            xywhBox[BOX_X_IDX] -= xywhBox[BOX_W_IDX] / 2.0f;
            xywhBox[BOX_Y_IDX] -= xywhBox[BOX_H_IDX] / 2.0f;
            bbox.x1 = xywhBox[BOX_X_IDX];
            bbox.x2 = xywhBox[BOX_W_IDX];
            bbox.y1 = xywhBox[BOX_Y_IDX];
            bbox.y2 = xywhBox[BOX_H_IDX];
        }
    }

    int32_t Yolo10Process::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<Yolov10Param&>(tmp);

        LOG(INFO) << "Processing " << fileList.size();
        for (size_t i = 0; i < fileList.size(); ++i) {
            std::string imgPath = fileList[i];
            LOG(INFO) << "imgPath: " << imgPath;
            cv::Mat im0 = cv::imread(imgPath);

            cfgParam.srcImgHeight = im0.rows;
            cfgParam.srcImgWidth = im0.cols;
            cv::Mat processed = Letterbox(im0, cv::Size(cfgParam.targetWidth, cfgParam.targetHeight), false);

            cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);

            cv::Mat chwImg = HwcToChw(processed);
            if (!chwImg.isContinuous()) {
                chwImg = chwImg.clone();
            }
            cv::Mat doubleTemp;
            chwImg.convertTo(doubleTemp, CV_64FC3);
            doubleTemp /= PIXEL_SCALE;
            doubleTemp.convertTo(chwImg, CV_32FC3);
            if (cfgParam.platformType == SVP_NNN) {
                ReadImgFileToBuf(chwImg, tensorDescs[i], tensorBufs[i]);
            } else {
                ReadImgToBufDlite(chwImg, tensorDescs[i], tensorBufs[i]);
            }
            LOG(INFO) << "read end: " << imgPath;
        }

        LOG(INFO) << "PreProcessing completed successfully!";
        return SUCCESS;
    }

    Result Yolo10Process::DecodeSingleOutput(float *data, const TensorDesc &desc,
        std::vector<BBox> &detections)
    {
        if (desc.dimCount != OUTPUT_DIM_COUNT || desc.dims[OUTPUT_BATCH_DIM_INDEX] != OUTPUT_BATCH_SIZE) {
            LOG(ERROR) << "Unsupported single output descriptor";
            return FAILED;
        }
        const int lastDim = desc.dims[OUTPUT_LAST_DIM_INDEX];
        if (lastDim == BBOX_SIZE && desc.dims[OUTPUT_CHANNEL_DIM_INDEX] == BBOX_NUM) {
            LOG(INFO) << "Single output layout: row-based";
            ProcessPerDectectionInnerNNN(data, BBOX_MAX_NUM, CLASS_NUM, detections);
        } else if (lastDim == BBOX_NUM && desc.dims[OUTPUT_CHANNEL_DIM_INDEX] == BBOX_SIZE) {
            LOG(INFO) << "Single output layout: channel-first";
            ProcessPerDectectionInner(data, BBOX_MAX_NUM, CLASS_NUM, detections);
        } else {
            LOG(ERROR) << "Unsupported single output shape: [" << desc.dims[OUTPUT_BATCH_DIM_INDEX]
                       << "," << desc.dims[OUTPUT_CHANNEL_DIM_INDEX]
                       << "," << desc.dims[OUTPUT_LAST_DIM_INDEX] << "]";
            return FAILED;
        }
        return SUCCESS;
    }

    Result Yolo10Process::DecodeOutput(std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs,
        const Yolov10Param &cfgParam, std::vector<BBox> &detections)
    {
        if (tensorDescs.empty()) {
            LOG(ERROR) << "Output descriptor list is empty";
            return FAILED;
        }
        TensorDesc desc = tensorDescs[0];
        TensorBuf buf = tensorBufs[0];
        if (desc.defaultStride == 0) {
            desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
            buf.stride = desc.defaultStride;
        }
        float *data = static_cast<float *>(buf.GetRawPtr());
        std::vector<float> assembled;
#ifdef YOLOV10S_CV610
        if (tensorBufs.size() == SPLIT_OUTPUT_COUNT) {
            if (cfgParam.platformType != SVP_NNN || tensorDescs.size() != SPLIT_OUTPUT_COUNT) {
                LOG(ERROR) << "Split reports require SVP_NNN";
                return FAILED;
            }
            if (ReassembleSplitReports(tensorBufs, tensorDescs, assembled) != SUCCESS) {
                return FAILED;
            }
            data = assembled.data();
        } else if (tensorBufs.size() != SINGLE_OUTPUT_COUNT) {
            LOG(ERROR) << "Unsupported output count";
            return FAILED;
        }
#else
        if (tensorBufs.size() == SINGLE_OUTPUT_COUNT ||
            (tensorBufs.size() >= SINGLE_OUTPUT_COUNT &&
             tensorDescs[0].dimCount == OUTPUT_DIM_COUNT &&
             tensorDescs[0].dims[OUTPUT_BATCH_DIM_INDEX] == OUTPUT_BATCH_SIZE &&
             ((tensorDescs[0].dims[OUTPUT_CHANNEL_DIM_INDEX] == BBOX_SIZE &&
               tensorDescs[0].dims[OUTPUT_LAST_DIM_INDEX] == BBOX_NUM) ||
              (tensorDescs[0].dims[OUTPUT_CHANNEL_DIM_INDEX] == BBOX_NUM &&
               tensorDescs[0].dims[OUTPUT_LAST_DIM_INDEX] == BBOX_SIZE)))) {
            if (DecodeSingleOutput(data, tensorDescs[0], detections) != SUCCESS) {
                return FAILED;
            }
            return SUCCESS;
        }
        LOG(ERROR) << "Unsupported output count for this platform";
        return FAILED;
#endif

        if (tensorBufs.size() == SINGLE_OUTPUT_COUNT) {
            if (tensorDescs.size() != SINGLE_OUTPUT_COUNT) {
                LOG(ERROR) << "Single output descriptor count mismatch";
                return FAILED;
            }
            if (DecodeSingleOutput(data, tensorDescs[0], detections) != SUCCESS) {
                return FAILED;
            }
        } else if (cfgParam.platformType == SVP_NNN) {
            // Split SVP_NNN outputs are reassembled into channel-first layout.
            ProcessPerDectectionInner(data, BBOX_MAX_NUM, CLASS_NUM, detections);
        } else {
            return FAILED;
        }
        return SUCCESS;
    }

    int32_t Yolo10Process::PostProcess(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<Yolov10Param&>(tmp);
        if (tensorBufs.empty() || fileList.empty()) {
            LOG(INFO) << " modelOuput.size() == 0 || inputFileList.size() == 0  NO OUT";
            return FAILED;
        }
        std::vector<BBox> detections;
        if (DecodeOutput(tensorBufs, tensorDescs, cfgParam, detections) != SUCCESS) {
            return FAILED;
        }
        ScaleBoxes(detections, fileList[0], cfgParam);
        Bbox2xywh(detections);
        SaveResultBin(tensorBufs, fileList[0], cfgParam);
        SaveResultBbox(detections, fileList[0], cfgParam);
        LOG(INFO) << "dump final data success " << fileList[0];
        return SUCCESS;
    }

#ifdef YOLOV10S_CV610
    Result Yolo10Process::ReassembleSplitReports(const std::vector<TensorBuf> &tensorBufs,
        const std::vector<TensorDesc> &tensorDescs, std::vector<float> &assembled)
    {
        if (tensorBufs.size() != SPLIT_OUTPUT_COUNT || tensorDescs.size() != SPLIT_OUTPUT_COUNT) {
            LOG(ERROR) << "Split reports require exactly two tensors";
            return FAILED;
        }
        assembled.resize(BBOX_SIZE * BBOX_NUM);
        bool haveBoxes = false;
        bool haveScores = false;
        for (size_t index = 0; index < SPLIT_OUTPUT_COUNT; ++index) {
            const auto &splitDesc = tensorDescs[index];
            const auto &splitBuf = tensorBufs[index];
            if (!IsValidSplitReport(splitDesc, splitBuf)) {
                return FAILED;
            }
            const bool isBoxes = splitDesc.dims[TENSOR_CHANNEL_DIM_INDEX] == BBOX_COORD_NUM;
            if ((isBoxes && haveBoxes) || (!isBoxes && haveScores)) {
                LOG(ERROR) << "Duplicate split report";
                return FAILED;
            }
            CopySplitReport(splitDesc, splitBuf, isBoxes, assembled);
            haveBoxes = haveBoxes || isBoxes;
            haveScores = haveScores || !isBoxes;
        }
        if (!haveBoxes || !haveScores) {
            LOG(ERROR) << "Missing split box or score report";
            return FAILED;
        }
        return SUCCESS;
    }
#endif

    int32_t Yolo10Process::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t Yolo10Process::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

}
