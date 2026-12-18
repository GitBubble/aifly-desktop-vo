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

#include "yolov8s_process.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>
#include "log.h"

namespace Infer {

namespace {

constexpr int NUM_CLASSES = 80;
constexpr int BBOX_SIZE = 84;  // 4 (x/y/w/h) + NUM_CLASSES
constexpr int BBOX_NUM = 8400;
constexpr int YOLO_INPUT_SIZE = 640;
constexpr int BYTE_BIT_NUM = 8;
constexpr int CHANNEL_COUNT = 3;
constexpr size_t INPUT_DIMENSION_COUNT = 4;
constexpr size_t BATCH_SIZE = 1;
constexpr float PIXEL_VALUE_MAX = 255.0f;
constexpr std::array<size_t, INPUT_DIMENSION_COUNT> CV610_INPUT_SHAPE = {
    BATCH_SIZE, CHANNEL_COUNT, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE
};
constexpr int LETTERBOX_PAD_VALUE = 114;
constexpr float LETTERBOX_SHIFT = 0.1f;
constexpr float HALF_VALUE = 2.0f;
constexpr float CONF_THRES = 0.001f;
constexpr float IOU_THRES = 0.7f;

struct BBox {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int classId;
};

// SVP_NNN：CHW 连续，整体拷贝
Result ReadImgToBufDpico(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
{
    size_t matTotalBytes = mat.total() * mat.elemSize();
    std::copy_n(mat.data, matTotalBytes, static_cast<uint8_t*>(inBuf.GetRawPtr()));
    return SUCCESS;
}

// NNN：HWC 带 stride，逐行拷贝
Result ReadImgToBufDlite(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
{
    size_t matTotalBytes = mat.total() * mat.elemSize();
    if (desc.defaultStride == 0) {
        std::copy_n(mat.data, matTotalBytes, static_cast<uint8_t*>(inBuf.GetRawPtr()));
    } else {
        size_t loopTimes = 1;
        for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
            loopTimes *= desc.dims[loop];
        }
        size_t width = desc.dims[desc.dimCount - 1];
        size_t lineSize = width * desc.typeSize / BYTE_BIT_NUM;
        for (size_t loop = 0; loop < loopTimes; loop++) {
            std::copy_n(mat.ptr(static_cast<int>(loop)), lineSize,
                static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * desc.defaultStride);
        }
    }
    return SUCCESS;
}

// Letterbox：保比例缩放（scaleup=false）+ 灰边填充
cv::Mat LetterBox(const cv::Mat& img, const cv::Size& targetSize, bool scaleup)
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

// HWC → CHW
cv::Mat HwcToChw(const cv::Mat& hwcImg)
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

// 坐标还原：letterbox 空间 → 原图尺寸
BBox ScaleBboxToOriginal(const BBox& box, int originWidth, int originHeight)
{
    BBox boxNew = box;
    if (originWidth > 0 && originHeight > 0) {
        float scale = std::min(static_cast<float>(YOLO_INPUT_SIZE) / originHeight,
            static_cast<float>(YOLO_INPUT_SIZE) / originWidth);
        scale = std::min(scale, 1.0f);
        if (scale > 0.0f) {
            float newW = originWidth * scale;
            float newH = originHeight * scale;
            float dx = (YOLO_INPUT_SIZE - newW) / HALF_VALUE;
            float dy = (YOLO_INPUT_SIZE - newH) / HALF_VALUE;
            boxNew.x1 = std::max(0.0f, std::min((box.x1 - dx) / scale, static_cast<float>(originWidth)));
            boxNew.y1 = std::max(0.0f, std::min((box.y1 - dy) / scale, static_cast<float>(originHeight)));
            boxNew.x2 = std::max(0.0f, std::min((box.x2 - dx) / scale, static_cast<float>(originWidth)));
            boxNew.y2 = std::max(0.0f, std::min((box.y2 - dy) / scale, static_cast<float>(originHeight)));
        }
    }
    return boxNew;
}

// 保存推理 raw 输出 bin + 检测框结果 txt（路径由 cfg 控制，空则不保存）
void SaveBboxResult(const std::vector<TensorBuf>& outBufs, const std::vector<BBox>& bboxs,
    const std::string& filePath, const Yolov8sParam& cfgParam)
{
    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");
    std::string fileName;
    if (start != std::string::npos && end != std::string::npos && end > start) {
        fileName = filePath.substr(start + 1, end - start - 1);
    } else {
        fileName = filePath;
    }

    if (!cfgParam.saveBin.empty()) {
        if (!CreateDirectoryRecursive(cfgParam.saveBin)) {
            LOG(ERROR) << "fail to create bin dir: " << cfgParam.saveBin;
        } else {
            std::string binFile = cfgParam.saveBin + "/" + fileName + "_result.bin";
            std::ofstream binStream(binFile, std::ios::binary);
            if (binStream.is_open()) {
                binStream.write(static_cast<const char*>(outBufs[0].GetRawPtr()),
                    static_cast<std::streamsize>(outBufs[0].size));
                binStream.close();
            } else {
                LOG(ERROR) << "open result bin failed, " << filePath;
            }
        }
    }

    if (!cfgParam.saveTxt.empty()) {
        if (!CreateDirectoryRecursive(cfgParam.saveTxt)) {
            LOG(ERROR) << "fail to create txt dir: " << cfgParam.saveTxt;
        } else {
            std::string txtFile = cfgParam.saveTxt + "/" + fileName + "_result.txt";
            std::ofstream txtStream(txtFile, std::ios::out);
            if (txtStream.is_open()) {
                for (const auto& boxSrc : bboxs) {
                    auto box = ScaleBboxToOriginal(boxSrc, cfgParam.srcImgWidth, cfgParam.srcImgHeight);
                    txtStream << "Class " << box.classId << " | Score: " << box.score
                              << " | Box: [" << box.x1 << ", " << box.y1 << ", "
                              << box.x2 << ", " << box.y2 << "]\n";
                }
                txtStream.close();
            } else {
                LOG(ERROR) << "open result txt failed, " << filePath;
            }
        }
    }
}

float CalculateIoU(const BBox& box1, const BBox& box2)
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

// 单类别 NMS
std::vector<BBox> NMS(std::vector<BBox>& boxes)
{
    std::vector<BBox> result;
    std::sort(boxes.begin(), boxes.end(),
        [](const BBox& a, const BBox& b) { return a.score > b.score; });

    std::vector<bool> keep(boxes.size(), true);
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (!keep[i]) {
            continue;
        }
        result.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (keep[j] && CalculateIoU(boxes[i], boxes[j]) > IOU_THRES) {
                keep[j] = false;
            }
        }
    }
    return result;
}

// 按类别分组 NMS
std::vector<BBox> MulticlassNms(std::vector<BBox>& boxes)
{
    std::vector<BBox> result;
    std::sort(boxes.begin(), boxes.end(),
        [](const BBox& a, const BBox& b) { return a.classId < b.classId; });

    int currentClass = -1;
    std::vector<BBox> classBoxes;
    for (const auto& box : boxes) {
        if (box.classId != currentClass) {
            if (!classBoxes.empty()) {
                auto nmsResult = NMS(classBoxes);
                result.insert(result.end(), nmsResult.begin(), nmsResult.end());
                classBoxes.clear();
            }
            currentClass = box.classId;
        }
        classBoxes.push_back(box);
    }
    if (!classBoxes.empty()) {
        auto nmsResult = NMS(classBoxes);
        result.insert(result.end(), nmsResult.begin(), nmsResult.end());
    }
    return result;
}

// 解码 84x8400 输出张量为检测框
std::vector<BBox> GetBBox(const std::vector<TensorBuf>& outBufs)
{
    const float* data = static_cast<const float*>(outBufs[0].GetRawPtr());
    const float* xData = data;
    const float* yData = xData + BBOX_NUM;
    const float* wData = yData + BBOX_NUM;
    const float* hData = wData + BBOX_NUM;
    const float* scoresBase = hData + BBOX_NUM;

    std::vector<BBox> bboxs;
    for (int i = 0; i < BBOX_NUM; ++i) {
        int classId = 0;
        float maxScore = scoresBase[i];
        for (int c = 1; c < NUM_CLASSES; ++c) {
            float score = scoresBase[c * BBOX_NUM + i];
            if (score > maxScore) {
                maxScore = score;
                classId = c;
            }
        }
        if (maxScore >= CONF_THRES) {
            float halfW = wData[i] / HALF_VALUE;
            float halfH = hData[i] / HALF_VALUE;
            float x1 = xData[i] - halfW;
            float y1 = yData[i] - halfH;
            float x2 = xData[i] + halfW;
            float y2 = yData[i] + halfH;
            bboxs.push_back({x1, y1, x2, y2, maxScore, classId});
        }
    }
    return bboxs;
}

std::vector<BBox> GetNmsBboxs(const std::vector<TensorBuf>& outBufs)
{
    std::vector<BBox> bboxs = GetBBox(outBufs);
    return MulticlassNms(bboxs);
}

}  // namespace

int32_t Yolov8sProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
    std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<Yolov8sParam&>(tmp);

    if (cfgParam.platformType == SVP_NNN) {
        LOG(INFO) << "Detected SVP_NNN ";
    } else {
        LOG(INFO) << "Detected NNN ";
    }
    LOG(INFO) << "Processing file num: " << fileList.size();

    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        cv::Mat im0 = cv::imread(imgPath);
        if (im0.empty()) {
            LOG(ERROR) << "fail to imread: " << imgPath;
            return FAILED;
        }
        cfgParam.srcImgWidth = im0.cols;
        cfgParam.srcImgHeight = im0.rows;

        cv::Mat processed = LetterBox(im0, cv::Size(YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), false);
        cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);

        cv::Mat chwImg = processed;  // dlite 格式为 hwc
        if (cfgParam.platformType == SVP_NNN) {
            chwImg = HwcToChw(processed);
#ifdef YOLOV8S_CV610_PREPROCESS
            const TensorDesc& desc = inDescs[i];
            if (desc.type != TENSOR_TYPE_FLOAT || desc.format != TENSOR_FORMAT_NCHW ||
                desc.dimCount != CV610_INPUT_SHAPE.size() ||
                !std::equal(CV610_INPUT_SHAPE.begin(), CV610_INPUT_SHAPE.end(), desc.dims)) {
                LOG(ERROR) << "CV610 input must match the configured FP32 NCHW input shape";
                return FAILED;
            }
            // CV610 OM has no AIPP: normalize the letterboxed RGB image.
            cv::Mat normalized;
            chwImg.convertTo(normalized, CV_32FC1, 1.0f / PIXEL_VALUE_MAX);
            chwImg = normalized;
#endif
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

int32_t Yolov8sProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any& tmp = param->get();
    auto& cfgParam = std::any_cast<Yolov8sParam&>(tmp);

    if (tensorBufs.size() != 1 || fileList.size() != 1) {
        LOG(ERROR) << "tensorBufs or fileList size mismatch";
        return FAILED;
    }

    std::vector<BBox> bboxs = GetNmsBboxs(tensorBufs);
    SaveBboxResult(tensorBufs, bboxs, fileList[0], cfgParam);
    LOG(INFO) << "Finished data postprocess successfully, " << fileList[0];
    return SUCCESS;
}

int32_t Yolov8sProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t Yolov8sProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

}  // namespace Infer
