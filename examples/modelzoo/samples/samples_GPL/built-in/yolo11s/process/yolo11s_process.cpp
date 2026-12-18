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

#include "yolo11s_process.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <climits>
#include <cmath>
#include <sys/stat.h>
#include <sys/types.h>
#include "log.h"
#include "mdl_base.h"
#include "utils.h"

namespace Infer {

constexpr int BYTE_BIT_NUM = 8;
constexpr int CHANNEL_COUNT = 3;
constexpr int LETTERBOX_PAD_VALUE = 114;
constexpr float LETTERBOX_SHIFT = 0.1f;
constexpr float HALF_VALUE = 2.0f;
constexpr int NUM_CLASSES = 80;
constexpr int BBOX_SIZE = 84;
constexpr int BBOX_NUM = 8400;
constexpr int YOLO_INPUT_SIZE = 640;

// ============ Preprocess ============

Result Yolo11sProcess::ReadImgToBufDpico(const cv::Mat &mat, const TensorDesc &desc, TensorBuf &inBuf)
{
    size_t matTotalBytes = mat.total() * mat.elemSize();
    size_t bufTotalBytes = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
    for (size_t i = 0; i < desc.dimCount - 1; i++) {
        bufTotalBytes *= desc.dims[i];
    }
    std::copy_n(mat.data, matTotalBytes, static_cast<uint8_t *>(inBuf.GetRawPtr()));
    return SUCCESS;
}

Result Yolo11sProcess::ReadImgToBufDlite(const cv::Mat &mat, const TensorDesc &desc, TensorBuf &inBuf)
{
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
            std::copy_n(mat.ptr(static_cast<int>(loop)), lineSize,
                static_cast<uint8_t *>(inBuf.GetRawPtr()) + loop * desc.defaultStride);
        }
    }
    return SUCCESS;
}

cv::Mat Yolo11sProcess::Letterbox(const cv::Mat &img, const cv::Size &targetSize, bool scaleup)
{
    cv::Size shape = img.size();
    double r = std::min(static_cast<double>(targetSize.width) / shape.width,
                        static_cast<double>(targetSize.height) / shape.height);
    if (!scaleup) {
        r = std::min(r, 1.0);
    }
    cv::Size unpad(static_cast<int>(std::round(shape.width * r)),
                   static_cast<int>(std::round(shape.height * r)));
    double w = (targetSize.width - unpad.width) / HALF_VALUE;
    double h = (targetSize.height - unpad.height) / HALF_VALUE;
    cv::Mat resized;
    if (shape != unpad) {
        cv::resize(img, resized, unpad, 0, 0, cv::INTER_LINEAR);
    } else {
        resized = img.clone();
    }
    int top = static_cast<int>(std::round(h - LETTERBOX_SHIFT));
    int bottom = static_cast<int>(std::round(h + LETTERBOX_SHIFT));
    int left = static_cast<int>(std::round(w - LETTERBOX_SHIFT));
    int right = static_cast<int>(std::round(w + LETTERBOX_SHIFT));
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE));
    return padded;
}

cv::Mat Yolo11sProcess::HwcToChw(const cv::Mat &hwcImg)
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

int32_t Yolo11sProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any &tmp = param->get();
    auto &cfgParam = std::any_cast<Yolo11sParam&>(tmp);
    LOG(INFO) << "Processing file num: " << fileList.size();
    std::vector<int> imgSize = { YOLO_INPUT_SIZE, YOLO_INPUT_SIZE };
    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        LOG(INFO) << "imgPath: " << imgPath;
        cv::Mat im0 = cv::imread(imgPath);
        if (im0.empty()) {
            LOG(ERROR) << "Failed to read image: " << imgPath;
            return FAILED;
        }
        cfgParam.srcImgWidth = im0.cols;
        cfgParam.srcImgHeight = im0.rows;
        cv::Mat processed = Letterbox(im0, cv::Size(imgSize[0], imgSize[1]), false);
        cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);
        cv::Mat chwImg = processed;
        if (cfgParam.platformType == SVP_NNN) {
            chwImg = HwcToChw(processed);
        }
        if (!chwImg.isContinuous()) {
            chwImg = chwImg.clone();
        }
        if (cfgParam.platformType == SVP_NNN) {
            ReadImgToBufDpico(chwImg, inDescs[i], inBufs[i]);
        } else {
            ReadImgToBufDlite(chwImg, inDescs[i], inBufs[i]);
        }
        LOG(INFO) << "read end: " << imgPath;
    }
    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t Yolo11sProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

// ============ Postprocess ============

std::vector<Yolo11sProcess::BBox> Yolo11sProcess::GetBBox(const float *data, const Yolo11sParam &cfgParam)
{
    const float *xData = data;
    const float *yData = xData + BBOX_NUM;
    const float *wData = yData + BBOX_NUM;
    const float *hData = wData + BBOX_NUM;
    const float *scoresBase = hData + BBOX_NUM;
    std::vector<BBox> bboxs;
    for (int i = 0; i < BBOX_NUM; ++i) {
        float halfW = wData[i] / HALF_VALUE;
        float halfH = hData[i] / HALF_VALUE;
        float x1 = xData[i] - halfW;
        float y1 = yData[i] - halfH;
        float x2 = xData[i] + halfW;
        float y2 = yData[i] + halfH;
        for (int c = 0; c < NUM_CLASSES; ++c) {
            float score = scoresBase[c * BBOX_NUM + i];
            if (score >= cfgParam.confThres) {
                bboxs.push_back({ x1, y1, x2, y2, score, c });
            }
        }
    }
    return bboxs;
}

float Yolo11sProcess::CalculateIoU(const BBox &box1, const BBox &box2)
{
    float interX1 = std::max(box1.x1, box2.x1);
    float interY1 = std::max(box1.y1, box2.y1);
    float interX2 = std::min(box1.x2, box2.x2);
    float interY2 = std::min(box1.y2, box2.y2);
    float interArea = std::max(0.0f, interX2 - interX1 + 1) * std::max(0.0f, interY2 - interY1 + 1);
    float area1 = (box1.x2 - box1.x1 + 1) * (box1.y2 - box1.y1 + 1);
    float area2 = (box2.x2 - box2.x1 + 1) * (box2.y2 - box2.y1 + 1);
    float unionArea = area1 + area2 - interArea;
    return interArea / unionArea;
}

std::vector<Yolo11sProcess::BBox> Yolo11sProcess::Nms(std::vector<BBox> &boxes, const Yolo11sParam &cfgParam)
{
    std::vector<BBox> result;
    std::sort(boxes.begin(), boxes.end(),
        [](const BBox &a, const BBox &b) { return a.score > b.score; });
    std::vector<bool> keep(boxes.size(), true);
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (!keep[i]) continue;
        result.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (!keep[j]) continue;
            if (CalculateIoU(boxes[i], boxes[j]) > cfgParam.nmsThres) {
                keep[j] = false;
            }
        }
    }
    return result;
}

std::vector<Yolo11sProcess::BBox> Yolo11sProcess::MulticlassNms(std::vector<BBox> &boxes, const Yolo11sParam &cfgParam)
{
    std::vector<BBox> result;
    std::sort(boxes.begin(), boxes.end(),
        [](const BBox &a, const BBox &b) { return a.classId < b.classId; });
    int currentClass = -1;
    std::vector<BBox> classBoxes;
    for (const auto &box : boxes) {
        if (box.classId != currentClass) {
            if (!classBoxes.empty()) {
                auto nmsResult = Nms(classBoxes, cfgParam);
                result.insert(result.end(), nmsResult.begin(), nmsResult.end());
                classBoxes.clear();
            }
            currentClass = box.classId;
        }
        classBoxes.push_back(box);
    }
    if (!classBoxes.empty()) {
        auto nmsResult = Nms(classBoxes, cfgParam);
        result.insert(result.end(), nmsResult.begin(), nmsResult.end());
    }
    return result;
}

Yolo11sProcess::BBox Yolo11sProcess::ScaleBboxToOriginal(const BBox &box, const Yolo11sParam &cfgParam)
{
    BBox boxNew = box;
    if (cfgParam.srcImgWidth > 0 && cfgParam.srcImgHeight > 0) {
        float scale = std::min(static_cast<float>(YOLO_INPUT_SIZE) / cfgParam.srcImgHeight,
                               static_cast<float>(YOLO_INPUT_SIZE) / cfgParam.srcImgWidth);
        scale = std::min(scale, 1.0f);
        if (scale > 0.0f) {
            float newW = cfgParam.srcImgWidth * scale;
            float newH = cfgParam.srcImgHeight * scale;
            float dx = (YOLO_INPUT_SIZE - newW) / HALF_VALUE;
            float dy = (YOLO_INPUT_SIZE - newH) / HALF_VALUE;
            boxNew.x1 = std::max(0.0f, std::min((box.x1 - dx) / scale, static_cast<float>(cfgParam.srcImgWidth)));
            boxNew.y1 = std::max(0.0f, std::min((box.y1 - dy) / scale, static_cast<float>(cfgParam.srcImgHeight)));
            boxNew.x2 = std::max(0.0f, std::min((box.x2 - dx) / scale, static_cast<float>(cfgParam.srcImgWidth)));
            boxNew.y2 = std::max(0.0f, std::min((box.y2 - dy) / scale, static_cast<float>(cfgParam.srcImgHeight)));
        }
    }
    return boxNew;
}

void Yolo11sProcess::SaveResultBin(std::vector<TensorBuf> &outBufs,
    const std::string &filePath, const Yolo11sParam &cfgParam)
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
        std::string binFile = binPath + "/" + fileName + "_result.bin";
        std::ofstream fout(binFile, std::ios::binary);
        if (fout.is_open()) {
            fout.write(static_cast<const char *>(outBufs[0].GetRawPtr()), outBufs[0].size);
            fout.close();
        } else {
            LOG(ERROR) << "open result bin failed: " << binFile;
        }
    }
}

void Yolo11sProcess::SaveResultBbox(std::vector<BBox> &bboxs, const std::string &filePath, const Yolo11sParam &cfgParam)
{
    std::string txtPath = cfgParam.saveTxt;
    if (!txtPath.empty() && !CreateDirectoryRecursive(txtPath)) {
        LOG(ERROR) << "Create result txt directory failed: " << txtPath;
        return;
    }
    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");
    std::string fileName = filePath.substr(start + 1, end - start - 1);
    // Scale boxes to original coordinates and save txt
    std::string txtFile = txtPath + "/" + fileName + "_result.txt";
    std::ofstream fout(txtFile, std::ios::out);
    if (fout.is_open()) {
        for (auto &box : bboxs) {
            auto boxScaled = ScaleBboxToOriginal(box, cfgParam);
            fout << "Class " << boxScaled.classId << " | Score: " << boxScaled.score
                 << " | Box: [" << boxScaled.x1 << ", " << boxScaled.y1 << ", "
                 << boxScaled.x2 << ", " << boxScaled.y2 << "]\n";
            std::cout << "Class " << boxScaled.classId << " | Score: " << boxScaled.score
                      << " | Box: [" << boxScaled.x1 << ", " << boxScaled.y1 << ", "
                      << boxScaled.x2 << ", " << boxScaled.y2 << "]" << std::endl;
        }
        fout.close();
    } else {
        LOG(ERROR) << "open result txt failed: " << txtFile;
    }
}

int32_t Yolo11sProcess::PostProcess(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
    std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any &tmp = param->get();
    auto &cfgParam = std::any_cast<Yolo11sParam&>(tmp);
    if (tensorBufs.size() == 0 || fileList.size() == 0) {
        LOG(INFO) << "modelOuput.size() == 0 || inputFileList.size() == 0, NO OUT";
        return FAILED;
    }
    const float *data = static_cast<const float *>(tensorBufs[0].GetRawPtr());
    std::vector<BBox> bboxs = GetBBox(data, cfgParam);
    std::vector<BBox> result = MulticlassNms(bboxs, cfgParam);
    // 对各类别 NMS 结果按置信度全局排序，并保留官方 max_det=300 个框。
    std::sort(result.begin(), result.end(),
        [](const BBox &a, const BBox &b) { return a.score > b.score; });
    constexpr size_t maxDetections = 300;
    if (result.size() > maxDetections) {
        result.resize(maxDetections);
    }
    SaveResultBin(tensorBufs, fileList[0], cfgParam);
    SaveResultBbox(result, fileList[0], cfgParam);
    LOG(INFO) << "dump final data success " << fileList[0];
    return SUCCESS;
}

int32_t Yolo11sProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

} // namespace Infer
