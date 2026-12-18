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

#include "yolo5_process.h"
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>
#include <climits>
#include <cmath>
#include <map>
#include <sys/stat.h>
#include <sys/types.h>
#include "log.h"
#include "mdl_base.h"
#include "utils.h"

namespace Infer {
    namespace {
        constexpr float CONF_THRES = 0.001f;
        constexpr float IOU_THRES = 0.6f;
        constexpr float NORMALIZED = 255.0f;
        constexpr int BYTE_BIT_NUM = 8;
        constexpr uint8_t SCALE_SIZE = 3;
        constexpr uint8_t CLASS_NUM = 80;
        constexpr uint8_t OUT_PARM_NUM = 85;
        constexpr int IMG_SIZE = 640;
        constexpr int BBOX_COORD_NUM = 4;
        constexpr int OBJ_SCORE_OFFSET = 4;
        constexpr int MIN_BOX_SIZE = 4;
        constexpr int CHANNEL_NUM = 3;
        constexpr int PAD_VALUE = 114;
        constexpr float GRID_OFFSET = 0.5f;
        constexpr float SIGMOD_SCALE = 2.0f;
        constexpr float HALF_DIVISOR = 2.0f;
        const std::vector<uint32_t> SVP_EXPANDED_STRIDES = {32, 16, 8};
        const std::vector<uint32_t> SVP_H_SIZES = {20, 40, 80};
        const std::vector<uint32_t> SVP_W_SIZES = {20, 40, 80};
        const std::vector<std::vector<uint32_t>> SVP_ANCHOR_GRIDS = {
            {116, 90, 156, 198, 373, 326},
            {30, 61, 62, 45, 59, 119},
            {10, 13, 16, 30, 33, 23}};

        const std::vector<uint32_t> NNN_EXPANDED_STRIDES = {8, 16, 32};
        const std::vector<uint32_t> NNN_H_SIZES = {80, 40, 20};
        const std::vector<uint32_t> NNN_W_SIZES = {80, 40, 20};
        const std::vector<std::vector<uint32_t>> NNN_ANCHOR_GRIDS = {
            {10, 13, 16, 30, 33, 23},
            {30, 61, 62, 45, 59, 119},
            {116, 90, 156, 198, 373, 326}};

        struct DetectionInnerParam {
            float *outData{nullptr};
            size_t detectIdx{0};
            size_t wStrideOffset{0};
            float scoreThr{0.0f};
            uint32_t outWidth{0};
            uint32_t chnStep{0};
            uint32_t outHeightIdx{0};
            uint32_t objScoreOffset{0};
            PlatformType platformType{NNN};
        };

        enum class VaildBoxId : size_t {
            SCORE_IDX = 0,
            XCENTER_IDX = 1,
            YCENTER_IDX = 2,
            W_IDX = 3,
            H_IDX = 4,
            CLASS_ID_IDX = 5
        };

        enum class BoxValue : size_t {
            TOP_LEFT_X = 0,
            TOP_LEFT_Y = 1,
            BOTTOM_RIGHT_X = 2,
            BOTTOM_RIGHT_Y = 3,
            SCORE = 4,
            CLASS_ID = 5,
            BBOX_SIZE = 6
        };

        inline float& At(std::vector<float>& v, BoxValue idx) { return v[static_cast<size_t>(idx)]; }
        inline const float& At(const std::vector<float>& v, BoxValue idx) { return v[static_cast<size_t>(idx)]; }
        inline float& At(std::vector<float>& v, VaildBoxId idx) { return v[static_cast<size_t>(idx)]; }
        inline const float& At(const std::vector<float>& v, VaildBoxId idx) { return v[static_cast<size_t>(idx)]; }

        std::vector<int> cocoCategoryIdsChange {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
            18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
            37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
            54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73,
            74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90 };

        struct BoxIndices {
            uint32_t xCenterIdx;
            uint32_t yCenterIdx;
            uint32_t boxWidthIdx;
            uint32_t boxHeightIdx;
        };

        struct AnchorData {
            size_t detectIdx;
            const std::vector<uint32_t> &expandedStrides;
            const std::vector<std::vector<uint32_t>> &anchorGrids;
        };

        struct CalcBoxCtx {
            float *outData;
            uint32_t k;
            uint32_t j;
            uint32_t outHeightIdx;
            const std::vector<float> &gridsX;
            const std::vector<float> &gridsY;
            float objScoreVal;
            float bestClassScoreVal;
            uint32_t bestClassIdx;
        };

        inline float Sigmod(float a)
        {
            return 1.0f / (1.0f + exp(-a));
        }

        void FindBestClass(const float *outData, uint32_t classScoreIdx, uint32_t chnStep,
            uint32_t &bestClassIdx, float &bestClassScoreVal)
        {
            bestClassIdx = 0;
            bestClassScoreVal = outData[classScoreIdx];
            classScoreIdx += chnStep;
            for (uint32_t c = 1; c < CLASS_NUM; c++) {
                float classScoreVal = outData[classScoreIdx];
                if (classScoreVal > bestClassScoreVal) {
                    bestClassScoreVal = classScoreVal;
                    bestClassIdx = c;
                }
                classScoreIdx += chnStep;
            }
        }

        void CalcBoxInfo(const CalcBoxCtx &ctx, const BoxIndices &indices,
            const AnchorData &anchor, std::vector<std::vector<float>> &vaildBox)
        {
            float confidenceScore = Sigmod(ctx.bestClassScoreVal) * ctx.objScoreVal;

            float xCenter = (Sigmod(ctx.outData[indices.xCenterIdx]) * SIGMOD_SCALE + ctx.gridsX[ctx.j]) *
                anchor.expandedStrides[anchor.detectIdx];
            float yCenter = (Sigmod(ctx.outData[indices.yCenterIdx]) * SIGMOD_SCALE + ctx.gridsY[ctx.outHeightIdx]) *
                anchor.expandedStrides[anchor.detectIdx];

            float tmpValue = Sigmod(ctx.outData[indices.boxWidthIdx]) * SIGMOD_SCALE;
            float boxWidth = tmpValue * tmpValue * anchor.anchorGrids[anchor.detectIdx][(ctx.k << 1)];

            tmpValue = Sigmod(ctx.outData[indices.boxHeightIdx]) * SIGMOD_SCALE;
            float boxHeight = tmpValue * tmpValue * anchor.anchorGrids[anchor.detectIdx][(ctx.k << 1) + 1];

            vaildBox.push_back({confidenceScore, xCenter, yCenter, boxWidth,
                boxHeight, static_cast<float>(ctx.bestClassIdx)});
        }

        void ProcessPerDectectionInner(const DetectionInnerParam &innerParam,
            const std::vector<float> &gridsX, const std::vector<float> &gridsY,
            std::vector<std::vector<float>> &vaildBox)
        {
            float *outData = innerParam.outData;
            size_t wStrideOffset = innerParam.wStrideOffset;
            float scoreThr = 1.0 / innerParam.scoreThr;
            uint32_t chnStep = innerParam.chnStep;
            uint32_t outHeightIdx = innerParam.outHeightIdx;
            uint32_t objScoreOffset = innerParam.objScoreOffset;

            const auto &expandedStrides = (innerParam.platformType == SVP_NNN) ?
                SVP_EXPANDED_STRIDES : NNN_EXPANDED_STRIDES;
            const auto &anchorGrids = (innerParam.platformType == SVP_NNN) ?
                SVP_ANCHOR_GRIDS : NNN_ANCHOR_GRIDS;

            uint32_t offset = outHeightIdx * innerParam.wStrideOffset;
            for (uint32_t k = 0; k < SCALE_SIZE; k++) {
                for (uint32_t j = 0; j < innerParam.outWidth; j++) {
                    offset = j + outHeightIdx * wStrideOffset + k * chnStep * OUT_PARM_NUM;
                    uint32_t xCenterIdx = offset;
                    uint32_t yCenterIdx = xCenterIdx + chnStep;
                    uint32_t boxWidthIdx = yCenterIdx + chnStep;
                    uint32_t boxHeightIdx = boxWidthIdx + chnStep;
                    uint32_t objScoreIdx = offset + objScoreOffset;
                    float objScoreVal = Sigmod(outData[objScoreIdx]);
                    float threshold = -log(objScoreVal * scoreThr - 1);

                    uint32_t classScoreIdx = objScoreIdx + chnStep;
                    uint32_t bestClassIdx = 0;
                    float bestClassScoreVal = 0.0f;
                    FindBestClass(outData, classScoreIdx, chnStep, bestClassIdx, bestClassScoreVal);

                    if (bestClassScoreVal > threshold) {
                        BoxIndices indices{xCenterIdx, yCenterIdx, boxWidthIdx, boxHeightIdx};
                        AnchorData anchor{innerParam.detectIdx, expandedStrides, anchorGrids};
                        CalcBoxCtx ctx{outData, k, j, outHeightIdx, gridsX, gridsY,
                            objScoreVal, bestClassScoreVal, bestClassIdx};
                        CalcBoxInfo(ctx, indices, anchor, vaildBox);
                    }
                }
            }
        }

        struct ScaleParam {
            double padX;
            double padY;
            double gain;
            int srcWidth;
            int srcHeight;
        };

        bool ScaleSingleBox(std::vector<float> &box, const ScaleParam &param)
        {
            if (box.size() < MIN_BOX_SIZE) {
                LOG(ERROR) << "Box has insufficient elements: " << box.size();
                return false;
            }
            if (param.gain == 0) {
                LOG(ERROR) << "gain is 0, skip scaling";
                return false;
            }
            At(box, BoxValue::TOP_LEFT_X) -= param.padX;
            At(box, BoxValue::BOTTOM_RIGHT_X) -= param.padX;
            At(box, BoxValue::TOP_LEFT_Y) -= param.padY;
            At(box, BoxValue::BOTTOM_RIGHT_Y) -= param.padY;

            At(box, BoxValue::TOP_LEFT_X) /= param.gain;
            At(box, BoxValue::BOTTOM_RIGHT_X) /= param.gain;
            At(box, BoxValue::TOP_LEFT_Y) /= param.gain;
            At(box, BoxValue::BOTTOM_RIGHT_Y) /= param.gain;

            At(box, BoxValue::TOP_LEFT_X) = std::max(0.0f,
                std::min(At(box, BoxValue::TOP_LEFT_X), static_cast<float>(param.srcWidth)));
            At(box, BoxValue::TOP_LEFT_Y) = std::max(0.0f,
                std::min(At(box, BoxValue::TOP_LEFT_Y), static_cast<float>(param.srcHeight)));
            At(box, BoxValue::BOTTOM_RIGHT_X) = std::max(0.0f,
                std::min(At(box, BoxValue::BOTTOM_RIGHT_X), static_cast<float>(param.srcWidth)));
            At(box, BoxValue::BOTTOM_RIGHT_Y) = std::max(0.0f,
                std::min(At(box, BoxValue::BOTTOM_RIGHT_Y), static_cast<float>(param.srcHeight)));

            At(box, BoxValue::TOP_LEFT_X) = std::round(At(box, BoxValue::TOP_LEFT_X));
            At(box, BoxValue::BOTTOM_RIGHT_X) = std::round(At(box, BoxValue::BOTTOM_RIGHT_X));
            At(box, BoxValue::TOP_LEFT_Y) = std::round(At(box, BoxValue::TOP_LEFT_Y));
            At(box, BoxValue::BOTTOM_RIGHT_Y) = std::round(At(box, BoxValue::BOTTOM_RIGHT_Y));

            std::vector<float> xywh_box(BBOX_COORD_NUM);
            float tlx = At(box, BoxValue::TOP_LEFT_X);
            float tly = At(box, BoxValue::TOP_LEFT_Y);
            float brx = At(box, BoxValue::BOTTOM_RIGHT_X);
            float bry = At(box, BoxValue::BOTTOM_RIGHT_Y);
            At(xywh_box, BoxValue::TOP_LEFT_X) = (tlx + brx) / HALF_DIVISOR;
            At(xywh_box, BoxValue::TOP_LEFT_Y) = (tly + bry) / HALF_DIVISOR;
            At(xywh_box, BoxValue::BOTTOM_RIGHT_X) = brx - tlx;
            At(xywh_box, BoxValue::BOTTOM_RIGHT_Y) = bry - tly;

            At(xywh_box, BoxValue::TOP_LEFT_X) -= At(xywh_box, BoxValue::BOTTOM_RIGHT_X) / HALF_DIVISOR;
            At(xywh_box, BoxValue::TOP_LEFT_Y) -= At(xywh_box, BoxValue::BOTTOM_RIGHT_Y) / HALF_DIVISOR;
            At(box, BoxValue::TOP_LEFT_X) = At(xywh_box, BoxValue::TOP_LEFT_X);
            At(box, BoxValue::BOTTOM_RIGHT_X) = At(xywh_box, BoxValue::BOTTOM_RIGHT_X);
            At(box, BoxValue::TOP_LEFT_Y) = At(xywh_box, BoxValue::TOP_LEFT_Y);
            At(box, BoxValue::BOTTOM_RIGHT_Y) = At(xywh_box, BoxValue::BOTTOM_RIGHT_Y);
            return true;
        }
    }

    Result Yolo5Process::ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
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

    cv::Mat Yolo5Process::Letterbox(const cv::Mat &img, const cv::Size &targetSize, bool scaleup)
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

    cv::Mat Yolo5Process::HwcToChw(const cv::Mat &hwcImg)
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

    Result Yolo5Process::ReadImgToBufDlite(const cv::Mat &mat, const TensorDesc &desc, TensorBuf &inBuf)
    {
        if (desc.type == TENSOR_TYPE_UINT8) {
            cv::Mat chwImgU8;
            if (mat.type() == CV_8U) {
                chwImgU8 = mat;
            } else {
                mat.convertTo(chwImgU8, CV_8U);
            }
            size_t matTotalBytes = chwImgU8.total() * chwImgU8.elemSize();
            if (matTotalBytes > inBuf.size) {
                LOG(ERROR) << "input data size " << matTotalBytes << " > buf size " << inBuf.size;
                return FAILED;
            }
            std::copy(chwImgU8.data, chwImgU8.data + matTotalBytes, static_cast<uint8_t*>(inBuf.GetRawPtr()));
        } else {
            cv::Mat chwImgF16;
            if (mat.type() == CV_32F) {
                mat.convertTo(chwImgF16, CV_16F);
            } else {
                cv::Mat temp;
                mat.convertTo(temp, CV_32F);
                temp.convertTo(chwImgF16, CV_16F);
            }
            size_t matTotalBytes = chwImgF16.total() * chwImgF16.elemSize();
            if (matTotalBytes > inBuf.size) {
                LOG(ERROR) << "input data size " << matTotalBytes << " > buf size " << inBuf.size;
                return FAILED;
            }
            std::copy(chwImgF16.data, chwImgF16.data + matTotalBytes, static_cast<uint8_t*>(inBuf.GetRawPtr()));
        }

        return SUCCESS;
    }

    int Yolo5Process::ProcessPerDectection(size_t detectIdx, const TensorDesc &desc, TensorBuf &outBuf,
        std::vector<std::vector<float>> &vaildBox, PlatformType platformType)
    {
        const auto &hSizes = (platformType == SVP_NNN) ? SVP_H_SIZES : NNN_H_SIZES;
        const auto &wSizes = (platformType == SVP_NNN) ? SVP_W_SIZES : NNN_W_SIZES;

        DetectionInnerParam innerParam;
        innerParam.scoreThr = CONF_THRES;
        innerParam.detectIdx = detectIdx;
        innerParam.outData = static_cast<float *>(outBuf.GetRawPtr());
        innerParam.wStrideOffset = outBuf.stride / (desc.typeSize / BYTE_BIT_NUM);
        uint32_t outHeight = desc.dims[desc.dimCount - 2];
        innerParam.outWidth = desc.dims[desc.dimCount - 1];
        innerParam.chnStep = outHeight * innerParam.wStrideOffset;
        innerParam.platformType = platformType;
        LOG(INFO) << "platformType r: " << (platformType == SVP_NNN);

        std::vector<float> gridsX(wSizes[detectIdx]);
        std::vector<float> gridsY(hSizes[detectIdx]);

        for (uint32_t i = 0; i < hSizes[detectIdx]; i++) {
            gridsY[i] = i - GRID_OFFSET;
        }

        for (uint32_t i = 0; i < wSizes[detectIdx]; i++) {
            gridsX[i] = i - GRID_OFFSET;
        }

        innerParam.objScoreOffset = OBJ_SCORE_OFFSET * innerParam.chnStep;

        for (uint32_t i = 0; i < outHeight; i++) {
            innerParam.outHeightIdx = i;
            ProcessPerDectectionInner(innerParam, gridsX, gridsY, vaildBox);
        }
        return SUCCESS;
    }

    float Yolo5Process::CalcIou(const std::vector<float> &box1, const std::vector<float> &box2)
    {
        float area1 = box1[6];
        float area2 = box2[6];

        float xx1 = std::max(box1[0], box2[0]);
        float yy1 = std::max(box1[1], box2[1]);
        float xx2 = std::min(box1[2], box2[2]);
        float yy2 = std::min(box1[3], box2[3]);

        float w = std::max(0.0f, xx2 - xx1 + 0.00001f);
        float h = std::max(0.0f, yy2 - yy1 + 0.00001f);

        float inter = w * h;
        float ovr = inter / (area1 + area2 - inter);
        return ovr;
    }

        void NmsForClass(std::vector<std::vector<float>> &clsBoxes,
            std::vector<std::vector<float>> &bboxes, float nmsThr)
        {
            std::sort(clsBoxes.begin(), clsBoxes.end(), [](const std::vector<float> &veci,
                const std::vector<float> &vecj) {
                if (At(veci, VaildBoxId::SCORE_IDX) > At(vecj, VaildBoxId::SCORE_IDX)) {
                    return true;
                }
                return false;
            });
            std::vector<bool> keep(clsBoxes.size(), true);
            for (size_t i = 0; i < clsBoxes.size(); ++i) {
                if (!keep[i]) continue;
                std::vector<float> item = clsBoxes[i];
                float boxXCenter = At(item, VaildBoxId::XCENTER_IDX);
                float boxYCenter = At(item, VaildBoxId::YCENTER_IDX);
                float boxWidth = At(item, VaildBoxId::W_IDX);
                float boxHeight = At(item, VaildBoxId::H_IDX);

                float x1 = (boxXCenter - boxWidth / HALF_DIVISOR);
                float y1 = (boxYCenter - boxHeight / HALF_DIVISOR);
                float x2 = (boxXCenter + boxWidth / HALF_DIVISOR);
                float y2 = (boxYCenter + boxHeight / HALF_DIVISOR);

                float area = (x2 - x1) * (y2 - y1);

                float score = At(item, VaildBoxId::SCORE_IDX);
                float classId = At(item, VaildBoxId::CLASS_ID_IDX);
                std::vector<float> bbox{x1, y1, x2, y2, score, classId, area};
                bboxes.push_back(bbox);
                for (size_t j = i + 1; j < clsBoxes.size(); j++) {
                    if (!keep[j]) continue;
                    std::vector<float> tmp = clsBoxes[j];
                    float xc2 = At(tmp, VaildBoxId::XCENTER_IDX);
                    float yc2 = At(tmp, VaildBoxId::YCENTER_IDX);
                    float w2 = At(tmp, VaildBoxId::W_IDX);
                    float h2 = At(tmp, VaildBoxId::H_IDX);
                    float x1Other = xc2 - w2 / HALF_DIVISOR;
                    float y1Other = yc2 - h2 / HALF_DIVISOR;
                    float x2Other = xc2 + w2 / HALF_DIVISOR;
                    float y2Other = yc2 + h2 / HALF_DIVISOR;
                    float area2 = (x2Other - x1Other) * (y2Other - y1Other);
                    if (Yolo5Process::CalcIou(bbox, {x1Other, y1Other, x2Other, y2Other, 0, 0, area2}) > nmsThr) {
                        keep[j] = false;
                    }
                }
            }
        }

    void Yolo5Process::MulticlassNms(std::vector<std::vector<float>> &bboxes,
        const std::vector<std::vector<float>> &vaildBox, float nmsThr)
    {
        std::map<int, std::vector<std::vector<float>>> classBoxes;
        for (const auto& box : vaildBox) {
            classBoxes[At(box, VaildBoxId::CLASS_ID_IDX)].push_back(box);
        }

        for (auto it = classBoxes.begin(); it != classBoxes.end(); ++it) {
            std::vector<std::vector<float>>& clsBoxes = it->second;
            NmsForClass(clsBoxes, bboxes, nmsThr);
        }
    }

    bool Yolo5Process::Cmp(const std::vector<float> &veci, const std::vector<float> &vecj)
    {
        if (At(veci, BoxValue::CLASS_ID) < At(vecj, BoxValue::CLASS_ID)) {
            return true;
        } else if (At(veci, BoxValue::CLASS_ID) == At(vecj, BoxValue::CLASS_ID)) {
            return At(veci, BoxValue::SCORE) > At(vecj, BoxValue::SCORE);
        }
        return false;
    }

    void Yolo5Process::ScaleBoxes(std::vector<std::vector<float>> &bboxes, const std::string &filePath,
        const Yolov5Param &cfgParam)
    {
        int h1 = cfgParam.targetHeight;
        int w1 = cfgParam.targetWidth;
        LOG(INFO) << "filePath: " << filePath;
        int h0 = cfgParam.srcImgHeight;
        int w0 = cfgParam.srcImgWidth;

        double gain = std::min(static_cast<double>(h1) / h0, static_cast<double>(w1) / w0);

        LOG(INFO) << "gain: " << gain;
        if (gain == 0) {
            LOG(ERROR) << "gain is 0, skip scaling";
            return;
        }
        double padX = (w1 - w0 * gain) / HALF_DIVISOR;
        double padY = (h1 - h0 * gain) / HALF_DIVISOR;
        LOG(INFO) << "bboxes: " << bboxes.size();
        LOG(INFO) << "padX: " << padX << " padY:  " << padY;
        ScaleParam scaleParam{padX, padY, gain, w0, h0};
        for (std::vector<float> &box : bboxes) {
            if (!ScaleSingleBox(box, scaleParam)) {
                return;
            }
        }
    }

    void Yolo5Process::SaveResult(const std::vector<std::vector<float>> &bboxes,
        std::vector<TensorBuf> &tensorBufs, std::vector<TensorDesc> &tensorDescs,
        const std::string &filePath, const Yolov5Param &cfgParam)
    {
        std::string binPath = cfgParam.saveBin;
        std::string txtPath = cfgParam.saveTxt;

        if (!binPath.empty() && !CreateDirectoryRecursive(binPath)) {
            LOG(ERROR) << "Create result bin directory failed: " << binPath;
            return;
        }

        if (!txtPath.empty() && !CreateDirectoryRecursive(txtPath)) {
            LOG(ERROR) << "Create output txt directory failed: " << txtPath;
            return;
        }

        size_t start = filePath.find_last_of("/");
        size_t end = filePath.find_last_of(".");
        std::string outputName = filePath.substr(start, end - start);

        if (!binPath.empty()) {
            for (size_t j = 0; j < tensorBufs.size(); j++) {
                std::string binIdx = (cfgParam.platformType == SVP_NNN) ?
                    std::to_string(2 - j) : std::to_string(j);
                std::string outputFileName = binPath + outputName + "_" + binIdx + ".bin";
                LOG(INFO) << " outputFileName: " << outputFileName;
                std::ofstream binfout(outputFileName, std::ios::out | std::ios::trunc);
                binfout.write(static_cast<const char *>(tensorBufs[j].GetRawPtr()), tensorBufs[j].size);
                binfout.close();
            }
        }

        if (!txtPath.empty()) {
            std::string txtFile = txtPath + outputName + ".txt";
            std::ofstream txtfout(txtFile, std::ios::out);
            for (auto &box : bboxes) {
                txtfout << "Class " << cocoCategoryIdsChange[static_cast<int>(At(box, BoxValue::CLASS_ID))]
                        << " | Score: " << At(box, BoxValue::SCORE)
                        << " | Box: [" << At(box, BoxValue::TOP_LEFT_X) << ", " << At(box, BoxValue::TOP_LEFT_Y) << ", "
                        << At(box, BoxValue::BOTTOM_RIGHT_X) << ", " << At(box, BoxValue::BOTTOM_RIGHT_Y) << "]\n";
            }
            txtfout.close();
        }
    }

    int Yolo5Process::ReadImgFileToBuf(const std::string& fileName, const TensorDesc& desc, TensorBuf& inBuf)
    {
    std::ifstream binFile(fileName, std::ifstream::binary);
    if (binFile.is_open() == false) {
        LOG(ERROR) << "open file " << fileName << " failed";
        return -1;
    }
    if (desc.defaultStride == 0) {
        std::string buffer(desc.defaultSize, '\0');
        binFile.read(&buffer[0], desc.defaultSize);
        std::memcpy(inBuf.GetRawPtr(), buffer.data(), desc.defaultSize);
        return 0;
    }
    size_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
        loopTimes *= desc.dims[loop];
    }

    size_t width = desc.dims[desc.dimCount - 1]; /* dims last dim is width */
    size_t lineSize = width * desc.typeSize / BYTE_BIT_NUM;

    std::string buffer(lineSize, '\0');
    for (size_t loop = 0; loop < loopTimes; loop++) {
        binFile.read(&buffer[0], lineSize);
        std::memcpy(static_cast<uint8_t*>(inBuf.GetRawPtr()) + loop * desc.defaultStride, buffer.data(), lineSize);
    }

    return 0;
}
    
    int32_t Yolo5Process::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<Yolov5Param&>(tmp);

        for (size_t i = 0; i < fileList.size(); ++i) {
            std::string imgPath = fileList[i];
            LOG(INFO) << "imgPath: " << imgPath;
            cv::Mat im0 = cv::imread(imgPath);

            cfgParam.srcImgHeight = im0.rows;
            cfgParam.srcImgWidth = im0.cols;
            cv::Mat processed = Letterbox(im0, cv::Size(cfgParam.targetWidth, cfgParam.targetHeight), false);

            cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);

            if (tensorDescs[i].type == TENSOR_TYPE_UINT8) {
                cv::Mat nhwcImg = processed.isContinuous() ? processed : processed.clone();
                ReadImgToBufDlite(nhwcImg, tensorDescs[i], tensorBufs[i]);
            } else {
                cv::Mat chwImg = HwcToChw(processed);
                if (!chwImg.isContinuous()) {
                    chwImg = chwImg.clone();
                }
                cv::Mat doubleTemp;
                chwImg.convertTo(doubleTemp, CV_64FC3);
                doubleTemp /= NORMALIZED;
                doubleTemp.convertTo(chwImg, CV_32FC3);
                if (cfgParam.platformType == SVP_NNN) {
                    ReadImgFileToBuf(chwImg, tensorDescs[i], tensorBufs[i]);
                } else {
                    ReadImgToBufDlite(chwImg, tensorDescs[i], tensorBufs[i]);
                }
            }
            LOG(INFO) << "read end: " << imgPath;
        }

        LOG(INFO) << "PreProcessing completed successfully!";
        return SUCCESS;
    }

    int32_t Yolo5Process::PostProcess(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<Yolov5Param&>(tmp);
        if (tensorBufs.size() == 0 || fileList.size() == 0) {
            LOG(INFO) << " modelOuput.size() == 0 || inputFileList.size() == 0  NO OUT";
            return FAILED;
        }
        std::vector<std::vector<float>> bboxes;
        std::vector<std::vector<float>> vaildBox;

        for (size_t i = 0; i < tensorBufs.size(); i++) {
            size_t idx = i;
            TensorDesc desc = tensorDescs[i];
            TensorBuf buf = tensorBufs[i];
            if (desc.defaultStride == 0) {
                desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
                buf.stride = desc.defaultStride;
            }
            ProcessPerDectection(idx, desc, buf, vaildBox, cfgParam.platformType);
        }
        MulticlassNms(bboxes, vaildBox, IOU_THRES);

        std::sort(bboxes.begin(), bboxes.end(), [this](const std::vector<float> &a, const std::vector<float> &b) {
            return Cmp(a, b);
        });

        ScaleBoxes(bboxes, fileList[0], cfgParam);

        bboxes.erase(std::remove_if(bboxes.begin(), bboxes.end(),
            [](const std::vector<float>& box) {
                return At(box, BoxValue::BOTTOM_RIGHT_X) <= 0 || At(box, BoxValue::BOTTOM_RIGHT_Y) <= 0;
            }), bboxes.end());

        SaveResult(bboxes, tensorBufs, tensorDescs, fileList[0], cfgParam);
        LOG(INFO) << "dump final data success " << fileList[0];
        return SUCCESS;
    }

    int32_t Yolo5Process::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t Yolo5Process::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

}
