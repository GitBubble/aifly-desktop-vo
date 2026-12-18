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

#include "yolov7_process.h"

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace Infer {

constexpr int NUM_CLASSES = 80;
constexpr float CONF_THRES = 0.001f;
constexpr float IOU_THRES = 0.65f;
constexpr int YOLO_INPUT_SIZE = 640;
constexpr int NUM_BOXES = 25200;
constexpr int DPICO_BOX_ATTRS = 88;
constexpr int BOX_ATTRS = 85;
constexpr int BYTE_BIT_NUM = 8;
constexpr int RGB_CHANNELS = 3;
constexpr int LETTERBOX_FILL_VALUE = 114;
constexpr mode_t DIR_PERMISSIONS = 0777;
constexpr int FLOAT_PRECISION = 6;

static const std::vector<int> COCO_CATEGORY_IDS = {
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
    37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};

struct BBox {
    float x1, y1, x2, y2;
    float score;
    int classId;
};

static int g_originWidth = 640;
static int g_originHeight = 640;
static int g_boxAttrs = BOX_ATTRS;

static Result ReadImgToBufDpico(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
{
    size_t matTotalBytes = mat.total() * mat.elemSize();
    auto bufPtr = static_cast<uint8_t*>(inBuf.GetRawPtr());
    if (bufPtr == nullptr) {
        LOG(ERROR) << "null buffer pointer";
        return FAILED;
    }
    std::copy_n(mat.data, matTotalBytes, bufPtr);
    return SUCCESS;
}

static Result ReadImgToBufDlite(const cv::Mat& mat, const TensorDesc& desc, TensorBuf& inBuf)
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
            auto dst = static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * desc.defaultStride;
            auto src = mat.ptr(static_cast<int>(loop));
            std::copy_n(src, lineSize, dst);
        }
    }
    return SUCCESS;
}

static cv::Mat LetterBox(const cv::Mat& img, const cv::Size& targetSize, bool scaleup)
{
    cv::Size shape = img.size();
    double r = std::min(static_cast<double>(targetSize.width) / shape.width,
        static_cast<double>(targetSize.height) / shape.height);
    r = std::min(r, 1.0);
    cv::Size unpad(static_cast<int>(std::round(shape.width * r)),
        static_cast<int>(std::round(shape.height * r)));
    double w = (targetSize.width - unpad.width) / 2.0f;
    double h = (targetSize.height - unpad.height) / 2.0f;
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
        cv::BORDER_CONSTANT, cv::Scalar(LETTERBOX_FILL_VALUE, LETTERBOX_FILL_VALUE, LETTERBOX_FILL_VALUE));
    return padded;
}

static cv::Mat HwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == RGB_CHANNELS);
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);
    cv::Mat chwMat(RGB_CHANNELS, hwcImg.rows * hwcImg.cols, hwcImg.depth());
    chwMat = cv::Scalar(0);
    for (int channelIdx = 0; channelIdx < RGB_CHANNELS; ++channelIdx) {
        cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
        flatChannel.copyTo(chwMat.row(channelIdx));
    }
    return chwMat;
}

static BBox ScaleBboxToOriginal(const BBox& box)
{
    BBox boxNew;
    if (g_originWidth <= 0 || g_originHeight <= 0) {
        return boxNew;
    }
    float scale = std::min(static_cast<float>(YOLO_INPUT_SIZE) / g_originHeight,
        static_cast<float>(YOLO_INPUT_SIZE) / g_originWidth);
    scale = std::min(scale, 1.0f);
    if (scale > 0.0f) {
        float newW = g_originWidth * scale;
        float newH = g_originHeight * scale;
        float dx = (YOLO_INPUT_SIZE - newW) / 2;
        float dy = (YOLO_INPUT_SIZE - newH) / 2;
        boxNew.x1 = std::max(0.0f, std::min((box.x1 - dx) / scale, static_cast<float>(g_originWidth)));
        boxNew.y1 = std::max(0.0f, std::min((box.y1 - dy) / scale, static_cast<float>(g_originHeight)));
        boxNew.x2 = std::max(0.0f, std::min((box.x2 - dx) / scale, static_cast<float>(g_originWidth)));
        boxNew.y2 = std::max(0.0f, std::min((box.y2 - dy) / scale, static_cast<float>(g_originHeight)));
        boxNew.score = box.score;
        boxNew.classId = box.classId;
    }
    return boxNew;
}

static float CalculateIoU(const BBox& box1, const BBox& box2)
{
    float interX1 = std::max(box1.x1, box2.x1);
    float interY1 = std::max(box1.y1, box2.y1);
    float interX2 = std::min(box1.x2, box2.x2);
    float interY2 = std::min(box1.y2, box2.y2);
    float interArea = std::max(0.0f, interX2 - interX1) * std::max(0.0f, interY2 - interY1);
    float area1 = (box1.x2 - box1.x1) * (box1.y2 - box1.y1);
    float area2 = (box2.x2 - box2.x1) * (box2.y2 - box2.y1);
    float unionArea = area1 + area2 - interArea;
    if (unionArea <= 0) {
        return 0.0f;
    }
    return interArea / unionArea;
}

static std::vector<BBox> NMS(std::vector<BBox>& boxes)
{
    std::vector<BBox> keep;
    if (boxes.empty()) {
        return keep;
    }
    std::sort(boxes.begin(), boxes.end(),
        [](const BBox& a, const BBox& b) { return a.score > b.score; });
    while (!boxes.empty()) {
        auto current = boxes.front();
        keep.push_back(ScaleBboxToOriginal(current));
        boxes.erase(boxes.begin());
        std::vector<int> toRemove;
        for (size_t i = 0; i < boxes.size(); i++) {
            if (boxes[i].classId == current.classId &&
                CalculateIoU(ScaleBboxToOriginal(boxes[i]), ScaleBboxToOriginal(current)) > IOU_THRES) {
                toRemove.push_back(static_cast<int>(i));
            }
        }
        for (int j = static_cast<int>(toRemove.size()) - 1; j >= 0; j--) {
            boxes.erase(boxes.begin() + toRemove[j]);
        }
    }
    return keep;
}

static std::vector<BBox> ProcessYOLOv7Output(const std::vector<TensorBuf>& outBufs)
{
    std::vector<BBox> allBboxs;
    if (outBufs.empty()) {
        LOG(ERROR) << "No output buffers";
        return allBboxs;
    }

    const float* data = static_cast<const float*>(outBufs[0].GetRawPtr());

    LOG(INFO) << "Processing  " << NUM_BOXES << " boxes with " << g_boxAttrs << " attributes each";

    int validBoxes = 0;
    for (int i = 0; i < NUM_BOXES; ++i) {
        const float* boxData = data + i * g_boxAttrs;

        float xCenter = boxData[0];
        float yCenter = boxData[1];
        float width = boxData[2];
        float height = boxData[3];
        float objConf = boxData[4];

        if (objConf < CONF_THRES) {
            continue;
        }

        float maxClassCrob = 0.000000f;
        int classId = -1;
        for (int j = 0; j < NUM_CLASSES; ++j) {
            float classProb = boxData[5 + j];
            if (classProb > maxClassCrob) {
                maxClassCrob = classProb;
                classId = j;
            }
        }

        float finalScore = objConf * maxClassCrob;
        if (finalScore >= CONF_THRES) {
            float x1 = xCenter - width / 2;
            float y1 = yCenter - height / 2;
            float x2 = xCenter + width / 2;
            float y2 = yCenter + height / 2;
            if (x1 >= 0 && y1 >= 0 && x2 > x1 && y2 > y1) {
                allBboxs.push_back({x1, y1, x2, y2, finalScore, classId});
                validBoxes++;
            }
        }
    }
    LOG(INFO) << "Found " << validBoxes << " valid boxes after confidence filtering";
    return allBboxs;
}

static Result SaveBboxResult(const std::vector<TensorBuf>& outBufs, const std::vector<BBox>& bboxs,
    const std::string& filePath)
{
    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");
    if (start == std::string::npos || end == std::string::npos || end <= start) {
        LOG(ERROR) << "invalid file path: " << filePath;
        return FAILED;
    }
    std::string fileName = filePath.substr(start + 1, end - start - 1);
    std::string resultPath = "../out/result";
    std::string binPath = resultPath + "/bin/";
    std::string txtPath = resultPath + "/txt/";
    for (auto& path : {resultPath, binPath, txtPath}) {
        struct stat info;
        if (stat(path.c_str(), &info) != 0) {
            if (mkdir(path.c_str(), DIR_PERMISSIONS) != 0) {
                LOG(ERROR) << "create directory failed: " << path;
                return FAILED;
            }
        }
    }

    for (size_t j = 0; j < outBufs.size(); j++) {
        std::string outputFileName = binPath + fileName + "_" + std::to_string(j) + ".bin";
        LOG(INFO) << " outputFileName: " << outputFileName;
        std::ofstream binfout(outputFileName, std::ios::out | std::ios::trunc | std::ios::binary);
        if (!binfout.is_open()) {
            LOG(ERROR) << "open result bin failed, " << filePath;
            return FAILED;
        }
        binfout.write(static_cast<const char*>(outBufs[j].GetRawPtr()), outBufs[j].size);
        binfout.close();
    }

    std::string txtFile = txtPath + fileName + "_result.txt";
    std::ofstream file(txtFile, std::ios::out);
    if (!file.is_open()) {
        LOG(ERROR) << "Open " << txtFile << " result txt failed";
        return FAILED;
    }
    for (const auto& box : bboxs) {
        file << "Class " << COCO_CATEGORY_IDS[box.classId]
             << " | Score: " << box.score << " | Box: [" << std::fixed
             << std::setprecision(FLOAT_PRECISION) << box.x1 << ", " << box.y1 << ", "
             << box.x2 - box.x1 << ", " << box.y2 - box.y1 << "]\n";
    }
    file.close();
    LOG(INFO) << "Saved " << bboxs.size() << " detection results to " << txtFile;
    return SUCCESS;
}

int32_t Yolov7Process::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any &tmp = param->get();
    auto &cfgParam = std::any_cast<Yolov7Param&>(tmp);
    if (cfgParam.platformType == SVP_NNN) {
        LOG(INFO) << "detected dpico ";
    } else {
        LOG(INFO) << "detected dlite ";
    }
    LOG(INFO) << "Processing file num: " << fileList.size();
    std::vector<int> imgSize = {YOLO_INPUT_SIZE, YOLO_INPUT_SIZE};
    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        LOG(INFO) << "imgPath: " << imgPath;
        cv::Mat im0 = cv::imread(imgPath);
        if (im0.empty()) {
            LOG(ERROR) << "read image failed: " << imgPath;
            return FAILED;
        }
        cfgParam.srcImgWidth = im0.cols;
        cfgParam.srcImgHeight = im0.rows;
        // ScaleBboxToOriginal依赖全局原始尺寸做letterbox坐标还原，必须同步更新
        g_originWidth = im0.cols;
        g_originHeight = im0.rows;

        cv::Mat processed = LetterBox(im0, cv::Size(imgSize[0], imgSize[1]), false);
        cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);
        cv::Mat chwImg = processed;
        if (cfgParam.platformType == SVP_NNN) {
            chwImg = HwcToChw(processed);
        }
        if (!chwImg.isContinuous()) {
            chwImg = chwImg.clone();
        }
        if (cfgParam.platformType == SVP_NNN) {
            // chwImg为单通道CHW布局(3, H*W)，转换时必须保持单通道类型，
            // 与SVP_NNN输入tensor(1*3*640*640 FP32)布局一致；
            // 误用CV_64FC3/CV_32FC3会导致matTotalBytes膨胀为3倍(14.7MB)，
            // 越界写4.9MB输入buffer并破坏模型输入数据
            cv::Mat doubleTemp;
            chwImg.convertTo(doubleTemp, CV_64FC1);
            float divide = 255.0f;
            doubleTemp /= divide;
            doubleTemp.convertTo(chwImg, CV_32FC1);
        }
        if (cfgParam.platformType == SVP_NNN) {
            ReadImgToBufDpico(chwImg, tensorDescs[i], tensorBufs[i]);
        } else {
            ReadImgToBufDlite(chwImg, tensorDescs[i], tensorBufs[i]);
        }
        LOG(INFO) << "read end: " << imgPath;
    }
    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t Yolov7Process::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    std::any &tmp = param->get();
    auto &cfgParam = std::any_cast<Yolov7Param&>(tmp);

    if (cfgParam.platformType == SVP_NNN) {
        g_boxAttrs = DPICO_BOX_ATTRS;
    }
    g_originWidth = cfgParam.srcImgWidth;
    g_originHeight = cfgParam.srcImgHeight;

    size_t expectedSize = static_cast<size_t>(NUM_BOXES) * g_boxAttrs * sizeof(float);
    if (tensorBufs[0].size != expectedSize) {
        LOG(ERROR) << "Output size mismatch: expected " << expectedSize << ", got " << tensorBufs[0].size;
        return FAILED;
    }

    LOG(INFO) << "Starting YOLOv7 postprocess for " << NUM_BOXES << " boxes...";
    std::vector<BBox> allBboxs = ProcessYOLOv7Output(tensorBufs);
    LOG(INFO) << "Before NMS: " << allBboxs.size() << " boxes";
    std::vector<BBox> finalBboxs = NMS(allBboxs);
    LOG(INFO) << "After NMS: " << finalBboxs.size() << " boxes";

    Result ret = SaveBboxResult(tensorBufs, finalBboxs, fileList[0]);
    if (ret != SUCCESS) {
        LOG(ERROR) << "postprocess failed, " << fileList[0];
        return FAILED;
    }
    LOG(INFO) << "Finished data postprocess successfully, " << fileList[0];
    return SUCCESS;
}

int32_t Yolov7Process::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t Yolov7Process::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}
}
