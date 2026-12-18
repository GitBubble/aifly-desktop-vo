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

#include "yolov8s_world_process.h"
#include <sys/stat.h>
#include <sys/types.h>
#include <algorithm>
#include <fstream>
#include <string>
#include <vector>
#include "log.h"

namespace Infer {

constexpr int RGB_CHANNELS = 3;
constexpr int LETTERBOX_FILL_VALUE = 114;
constexpr mode_t DIR_PERMISSIONS = 0777;

// ===================== preprocess helpers =====================

Result Yolov8sWorldProcess::ReadImgToBufDpico(const cv::Mat& mat, const TensorDesc& desc,
    TensorBuf& inBuf)
{
    size_t matTotalBytes = mat.total() * mat.elemSize();
    size_t bufTotalBytes = desc.dims[desc.dimCount - 1] * desc.typeSize / byteBitNum;
    for (size_t i = 0; i < desc.dimCount - 1; i++) {
        bufTotalBytes *= desc.dims[i];
    }

    auto bufPtr = static_cast<uint8_t*>(inBuf.GetRawPtr());
    std::copy_n(mat.data, matTotalBytes, bufPtr);
    return SUCCESS;
}

Result Yolov8sWorldProcess::ReadBinToBufDpico(const std::string& fileName,
    const TensorDesc& desc, TensorBuf& inBuf)
{
    if (!binLoaded_) {
        std::ifstream binFile(fileName, std::ifstream::binary);
        if (!binFile.is_open()) {
            LOG(ERROR) << "open file failed, " << fileName;
            return FAILED;
        }

        binData_.assign(std::istreambuf_iterator<char>(binFile),
                        std::istreambuf_iterator<char>());

        binLoaded_ = true;
        LOG(INFO) << "bin loaded once, size=" << binData_.size();
    }

    size_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
        loopTimes *= desc.dims[loop];
    }

    size_t width = desc.dims[desc.dimCount - 1];
    size_t lineSize = width * desc.typeSize / byteBitNum;

    auto srcPtr = binData_.data();

    for (size_t loop = 0; loop < loopTimes; loop++) {
        std::copy_n(srcPtr + loop * lineSize, lineSize,
            static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * inBuf.stride);
    }

    return SUCCESS;
}

Result Yolov8sWorldProcess::ReadImgToBufDlite(const cv::Mat& mat, const TensorDesc& desc,
    TensorBuf& inBuf)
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
        size_t lineSize = width * desc.typeSize / byteBitNum;

        for (size_t loop = 0; loop < loopTimes; loop++) {
            auto dst = static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * desc.defaultStride;
            auto src = mat.ptr(static_cast<int>(loop));
            std::copy_n(src, lineSize, dst);
        }
    }

    return SUCCESS;
}

cv::Mat Yolov8sWorldProcess::LetterBox(const cv::Mat& img, const cv::Size& targetSize,
    bool scaleup)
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
        cv::BORDER_CONSTANT, cv::Scalar(LETTERBOX_FILL_VALUE, LETTERBOX_FILL_VALUE, LETTERBOX_FILL_VALUE));

    return padded;
}

cv::Mat Yolov8sWorldProcess::HwcToChw(const cv::Mat& hwcImg)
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

// ===================== postprocess helpers =====================

Yolov8sWorldProcess::BBox Yolov8sWorldProcess::ScaleBboxToOriginal(const BBox& box,
    int originWidth, int originHeight)
{
    BBox boxNew;
    if (originWidth > 0 && originHeight > 0) {
        float scale = std::min(static_cast<float>(yoloInputSize) / originHeight,
            static_cast<float>(yoloInputSize) / originWidth);
        if (scale > 0.0f) {
            float newW = originWidth * scale;
            float newH = originHeight * scale;
            float dx = (yoloInputSize - newW) / 2;
            float dy = (yoloInputSize - newH) / 2;
            boxNew.x1 = std::max(0.0f, std::min((box.x1 - dx) / scale, static_cast<float>(originWidth)));
            boxNew.y1 = std::max(0.0f, std::min((box.y1 - dy) / scale, static_cast<float>(originHeight)));
            boxNew.x2 = std::max(0.0f, std::min((box.x2 - dx) / scale, static_cast<float>(originWidth)));
            boxNew.y2 = std::max(0.0f, std::min((box.y2 - dy) / scale, static_cast<float>(originHeight)));
            boxNew.score = box.score;
            boxNew.classId = box.classId;
        }
    }
    return boxNew;
}

Result Yolov8sWorldProcess::SaveBboxResult(const std::vector<BBox>& bboxs,
    const std::string& filePath)
{
    mode_t oldUmask = umask(0);
    size_t start = filePath.find_last_of("/");
    size_t end = filePath.find_last_of(".");

    std::string fileName = filePath.substr(start + 1, end - start - 1);
    std::string resultPath = "../out/result";
    std::string txtPath = resultPath + "/txt/";
    for (auto& path : { resultPath, txtPath }) {
        struct stat info;
        if (stat(path.c_str(), &info) != 0) {
            mkdir(path.c_str(), DIR_PERMISSIONS);
        }
    }
    umask(oldUmask);

    std::string txtFile = txtPath + fileName + "_result.txt";
    std::ofstream file1(txtFile, std::ios::out);
    if (!file1.is_open()) {
        LOG(ERROR) << "Save result failed, " << filePath.c_str();
        return FAILED;
    }
    for (const auto& box : bboxs) {
        file1 << "Class " << box.classId << " | Score: " << box.score
              << " | Box: [" << box.x1 << ", " << box.y1 << ", "
              << box.x2 << ", " << box.y2 << "]\n";
    }
    file1.close();

    umask(0);
    return SUCCESS;
}

float Yolov8sWorldProcess::CalculateIoU(const BBox& box1, const BBox& box2)
{
    float interX1 = std::max(box1.x1, box2.x1);
    float interY1 = std::max(box1.y1, box2.y1);
    float interX2 = std::min(box1.x2, box2.x2);
    float interY2 = std::min(box1.y2, box2.y2);

    float interW = std::max(0.0f, interX2 - interX1);
    float interH = std::max(0.0f, interY2 - interY1);
    float interArea = interW * interH;

    float area1 = (box1.x2 - box1.x1) * (box1.y2 - box1.y1);
    float area2 = (box2.x2 - box2.x1) * (box2.y2 - box2.y1);
    float unionArea = area1 + area2 - interArea;

    return interArea / unionArea;
}

std::vector<Yolov8sWorldProcess::BBox> Yolov8sWorldProcess::NMS(std::vector<BBox>& boxes)
{
    std::vector<BBox> result;
    std::sort(boxes.begin(), boxes.end(),
        [](const BBox& a, const BBox& b) { return a.score > b.score; });
    std::vector<bool> keep(boxes.size(), true);
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (!keep[i])
            continue;
        result.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (!keep[j])
                continue;
            if (CalculateIoU(boxes[i], boxes[j]) > iouThres) {
                keep[j] = false;
            }
        }
    }
    return result;
}

std::vector<Yolov8sWorldProcess::BBox> Yolov8sWorldProcess::MulticlassNms(std::vector<BBox>& boxes)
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

std::vector<Yolov8sWorldProcess::BBox> Yolov8sWorldProcess::GetBBox(
    const std::vector<TensorBuf>& outBufs)
{
    const float* data = static_cast<const float*>(outBufs[0].GetRawPtr());
    const float* xData = data;
    const float* yData = xData + bboxNum;
    const float* wData = yData + bboxNum;
    const float* hData = wData + bboxNum;
    const float* scoresBase = hData + bboxNum;
    std::vector<BBox> bboxs;

    for (int i = 0; i < bboxNum; ++i) {
        int classId = 0;
        float maxScore = scoresBase[i];
        for (int c = 1; c < numClasses; ++c) {
            float score = scoresBase[c * bboxNum + i];
            if (score > maxScore) {
                maxScore = score;
                classId = c;
            }
        }
        if (maxScore >= confThres) {
            float halfW = wData[i] * 0.5f;
            float halfH = hData[i] * 0.5f;
            float x1 = xData[i] - halfW;
            float y1 = yData[i] - halfH;
            float x2 = xData[i] + halfW;
            float y2 = yData[i] + halfH;
            bboxs.push_back({ x1, y1, x2, y2, maxScore, classId });
        }
    }
    return bboxs;
}

std::vector<Yolov8sWorldProcess::BBox> Yolov8sWorldProcess::GetNmsBboxs(
    const std::vector<TensorBuf>& outBufs)
{
    std::vector<BBox> bboxs = std::move(GetBBox(outBufs));
    std::vector<BBox> result = MulticlassNms(bboxs);
    return result;
}

// ===================== virtual overrides =====================

int32_t Yolov8sWorldProcess::PreProcess(std::vector<std::string>& fileList,
    std::vector<TensorBuf>& tensorBufs, std::vector<TensorDesc>& tensorDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    std::any &tmp = param->get();
    auto &cfgParam = std::any_cast<Yolov8sWorldParam&>(tmp);
    if (cfgParam.platformType == SVP_NNN) {
        LOG(INFO) << "Detected SVP_NNN ";
    } else {
        LOG(INFO) << "Detected NNN ";
    }
    LOG(INFO) << "Processing file num: " << fileList.size();

    std::vector<int> imgSize = { yoloInputSize, yoloInputSize };
    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        LOG(INFO) << "imgPath: " << imgPath;
        cv::Mat im0 = cv::imread(imgPath);
        if (im0.empty()) {
            LOG(ERROR) << "Read image failed: " << imgPath;
            return FAILED;
        }
        cfgParam.srcImgWidth = im0.cols;
        cfgParam.srcImgHeight = im0.rows;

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
            Result ret = ReadImgToBufDpico(chwImg, tensorDescs[0], tensorBufs[0]);
            if (ret != SUCCESS) {
                LOG(ERROR) << "ReadImgToBufDpico failed: " << imgPath;
                return FAILED;
            }
            std::string txtBinPath = "../data/text_feature.bin";
            ret = ReadBinToBufDpico(txtBinPath, tensorDescs[1], tensorBufs[1]);
            if (ret != SUCCESS) {
                LOG(ERROR) << "ReadBinToBufDpico failed: " << txtBinPath;
                return FAILED;
            }
        } else {
            Result ret = ReadImgToBufDlite(chwImg, tensorDescs[0], tensorBufs[0]);
            if (ret != SUCCESS) {
                LOG(ERROR) << "ReadImgToBufDlite failed: " << imgPath;
                return FAILED;
            }
        }
    }

    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

int32_t Yolov8sWorldProcess::PostProcess(std::vector<std::string>& fileLists,
    std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& descs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    std::any &tmp = param->get();
    auto &cfgParam = std::any_cast<Yolov8sWorldParam&>(tmp);

    std::vector<BBox> bboxs = std::move(GetNmsBboxs(inBufs));

    std::vector<BBox> scaledBboxs;
    scaledBboxs.reserve(bboxs.size());
    for (const auto& box : bboxs) {
        scaledBboxs.push_back(ScaleBboxToOriginal(box, cfgParam.srcImgWidth, cfgParam.srcImgHeight));
    }

    Result ret = SaveBboxResult(scaledBboxs, fileLists[0]);
    if (ret != SUCCESS) {
        LOG(ERROR) << "SaveBboxResult failed, " << fileLists[0];
        return FAILED;
    }

    LOG(INFO) << "Finished data postprocess successfully, " << fileLists[0];
    return SUCCESS;
}

int32_t Yolov8sWorldProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t Yolov8sWorldProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

} // namespace Infer
