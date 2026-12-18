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

#include "yolov6s_process.h"
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <sys/stat.h>
#include <sys/types.h>
#include <nlohmann/json.hpp>
#include "log.h"
#include "mdl_base.h"
#include "utils.h"
#include "param.h"

using json = nlohmann::json;

namespace Infer {
    // 新增像素值归一化系数常量，替代魔鬼数字255.0
    constexpr float PIXEL_NORMALIZE_FACTOR = 255.0f;
    constexpr int CHANNEL_COUNT = 3;
    constexpr int BYTE_BIT_NUM = 8;
    constexpr int FP16_BIT_NUM = 16;
    constexpr int FP32_BIT_NUM = 32;
    // 常量定义
    const float MIN_VALUE = 0.0f;
    const int YOLO80_CLASS_COUNT = 80;
    const int COCO90_CLASS_COUNT = 90;
    const int NUM_BOXES = 8400;
    const int BOX_DIM_85 = 85;
    const int BOX_DIM_88 = 88;
    const int BOX_CX_IDX = 0;
    const int BOX_CY_IDX = 1;
    const int BOX_W_IDX = 2;
    const int BOX_H_IDX = 3;
    const int BOX_OBJ_CONF_IDX = 4;
    const int BOX_CLS_START_IDX = 5;
    const float HALF_VALUE = 2.0f;
    // 计算padding时使用的除数（居中填充需除以2）
    constexpr int PAD_HALF_DIVISOR = 2;
    // 保存TXT结果时的浮点精度
    constexpr int TXT_PRECISION = 6;

    // YOLO80到COCO90的官方ID映射表
    const vector<int> yolo80ToCoco90 = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
        43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
        62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
        85, 86, 87, 88, 89, 90
    };

    Result Yolov6sProcess::ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
    {
        LOG(INFO) << "ReadImgFileToBuf: desc.dimCount " << desc.dimCount;
        const float *srcData = chwImg.ptr<float>();
        // for dlite
        if (desc.defaultStride == 0) {
            if (desc.typeSize == FP32_BIT_NUM) {
                const float *srcFloat = srcData;
                std::copy_n(srcFloat, desc.defaultSize / sizeof(float),
                            static_cast<float *>(inBuf.GetRawPtr()));
                return SUCCESS;
            } else if (desc.typeSize == FP16_BIT_NUM) {
                // 计算数据量
                size_t dataCount = chwImg.total();

                // 转换为FP16
                std::vector<uint16_t> fp16Data(dataCount);
                for (size_t i = 0; i < dataCount; ++i) {
                    fp16Data[i] = FloatToHalf(srcData[i]);
                }

                std::copy_n(fp16Data.data(), desc.defaultSize / sizeof(uint16_t),
                            static_cast<uint16_t *>(inBuf.GetRawPtr()));
                return SUCCESS;
            } else {
                LOG(ERROR) << "dlite core unsupported desc.typeSize: " << desc.typeSize;
                return FAILED;
            }
        }

        // dpico核，需要处理字节对齐
        int64_t loopTimes = 1;
        for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
            loopTimes *= desc.dims[loop];
        }

        int64_t width = desc.dims[desc.dimCount - 1]; /* dims last dim is width */
        size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
        size_t strideElemNum = inBuf.stride / dataSize;

        for (int64_t loop = 0; loop < loopTimes; loop++) {
            float *destPtr = static_cast<float *>(inBuf.GetRawPtr()) + loop * strideElemNum;
            const float *srcPtr = srcData + loop * width;

            if (destPtr == nullptr || srcPtr == nullptr) {
                LOG(ERROR) << "Null pointer detected";
                return FAILED;
            }

            std::copy_n(srcPtr, width, destPtr);
        }
        return SUCCESS;
    }

    // Letterbox函数实现
    cv::Mat Yolov6sProcess::Letterbox(const cv::Mat &img, const cv::Size &targetSize, bool scaleup)
    {
        cv::Size shape = img.size();
        const float minValue = 0.1f;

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

        int top = static_cast<int>(std::round(h - minValue));
        int bottom = static_cast<int>(std::round(h + minValue));
        int left = static_cast<int>(std::round(w - minValue));
        int right = static_cast<int>(std::round(w + minValue));
        const int padValue = 114;

        cv::Mat padded;
        cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                           cv::BORDER_CONSTANT, cv::Scalar(padValue, padValue, padValue));

        return padded;
    }

    cv::Mat Yolov6sProcess::HwcToChw(const cv::Mat &hwcImg)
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

    int32_t Yolov6sProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(INFO) << "Processing " << fileList.size() << " images...";
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<Yolov6sParam&>(tmp);

        // 处理每个图像
        std::vector<int> imgSize = {cfgParam.targetWidth, cfgParam.targetHeight};
        for (size_t i = 0; i < fileList.size(); ++i) {
            std::string imgPath = fileList[i];
            LOG(INFO) << "imgPath: " << imgPath;
            // 读取图片文件
            cv::Mat im0 = cv::imread(imgPath);
            if (im0.empty()) {
                LOG(ERROR) << "Read image failed: " << imgPath;
                return FAILED;
            }
            cfgParam.srcImgWidth = im0.cols;
            cfgParam.srcImgHeight = im0.rows;

            // 应用letterbox
            cv::Mat processed = Letterbox(im0, cv::Size(imgSize[0], imgSize[1]), false);

            // BGR到RGB
            cv::cvtColor(processed, processed, cv::COLOR_BGR2RGB);

            cv::Mat chwImg = HwcToChw(processed);
            if (!chwImg.isContinuous()) {
                chwImg = chwImg.clone();
            }

            // 转换为浮点数并归一化
            cv::Mat doubleTemp;
            chwImg.convertTo(doubleTemp, CV_64FC3);
            doubleTemp /= PIXEL_NORMALIZE_FACTOR;
            doubleTemp.convertTo(chwImg, CV_32FC3);

            ReadImgFileToBuf(chwImg, tensorDescs[i], tensorBufs[i]);
            LOG(INFO) << "read end: " << imgPath;
        }

        LOG(INFO) << "PreProcessing completed successfully!";
        return SUCCESS;
    }

    int32_t Yolov6sProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }


    // 提取文件名（不含路径和扩展名）
    string Yolov6sProcess::GetFileName(const string& path)
    {
        size_t sep = path.find_last_of("/\\");
        size_t start = (sep == string::npos) ? 0 : sep + 1;
        size_t end = path.find_last_of(".");
        return (end == string::npos || end <= start) ? path.substr(start) : path.substr(start, end - start);
    }

    // 计算两个边界框的交并比（IOU）
    float Yolov6sProcess::CalcIou(const BBox& boxI, const BBox& boxJ)
    {
        float interLeft = max(boxI.x1, boxJ.x1);
        float interTop = max(boxI.y1, boxJ.y1);
        float interRight = min(boxI.x2, boxJ.x2);
        float interBottom = min(boxI.y2, boxJ.y2);
        float interArea = max(MIN_VALUE, interRight - interLeft) * max(MIN_VALUE, interBottom - interTop);

        float areaI = (boxI.x2 - boxI.x1) * (boxI.y2 - boxI.y1);
        float areaJ = (boxJ.x2 - boxJ.x1) * (boxJ.y2 - boxJ.y1);
        float unionArea = areaI + areaJ - interArea;
        return unionArea > MIN_VALUE ? interArea / unionArea : MIN_VALUE;
    }

    // 对单个类别内的边界框执行NMS，结果追加到nmsResult
    void Yolov6sProcess::NmsPerClass(vector<BBox>& clsBoxes, float iouThres, vector<BBox>& nmsResult)
    {
        // 按置信度降序排序
        sort(clsBoxes.begin(), clsBoxes.end(), [](const BBox& a, const BBox& b) {
            return a.score > b.score;
        });

        vector<bool> keep(clsBoxes.size(), true);
        for (size_t i = 0; i < clsBoxes.size(); ++i) {
            if (!keep[i]) {
                continue;
            }
            nmsResult.push_back(clsBoxes[i]);
            SuppressOverlapped(clsBoxes, keep, i, iouThres);
        }
    }

    // 抑制与第keepIdx个框IOU超阈值的后续框
    void Yolov6sProcess::SuppressOverlapped(const vector<BBox>& clsBoxes, vector<bool>& keep,
                                            size_t keepIdx, float iouThres)
    {
        const BBox& boxI = clsBoxes[keepIdx];
        for (size_t j = keepIdx + 1; j < clsBoxes.size(); ++j) {
            if (!keep[j]) {
                continue;
            }
            if (CalcIou(boxI, clsBoxes[j]) > iouThres) {
                keep[j] = false;
            }
        }
    }

    // 按类别分组执行NMS（与PyTorch batched_nms完全对齐）
    vector<Yolov6sProcess::BBox> Yolov6sProcess::BatchedNMS(vector<BBox>& boxes, float iouThres)
    {
        // 按类别分组
        map<int, vector<BBox>> classBoxes;
        for (const auto& box : boxes) {
            classBoxes[box.classId].push_back(box);
        }

        vector<BBox> nmsResult;
        for (map<int, vector<BBox>>::iterator it = classBoxes.begin(); it != classBoxes.end(); ++it) {
            NmsPerClass(it->second, iouThres, nmsResult);
        }
        return nmsResult;
    }

    // 计算缩放比例和填充量
    void Yolov6sProcess::CalculateScaleAndPad(int originalHeight, int originalWidth, int targetWidth, int targetHeight,
        PostProcParam &tmpParam)
    {
        if (originalWidth == 0 || originalHeight == 0 ||
            originalWidth < 0 || originalHeight < 0) {
            LOG(ERROR) << "invalid original image size: " << originalWidth << "x" << originalHeight;
            tmpParam.scale = 1.0f;
            tmpParam.padWidth = 0;
            tmpParam.padHeight = 0;
            return;
        }

        tmpParam.scale = min(static_cast<float>(targetWidth) / originalWidth,
            static_cast<float>(targetHeight) / originalHeight);

        float newWidth = originalWidth * tmpParam.scale;
        float newHeight = originalHeight * tmpParam.scale;

        int deltaWidth = targetWidth - static_cast<int>(newWidth);
        int deltaHeight = targetHeight - static_cast<int>(newHeight);
        tmpParam.padWidth = deltaWidth / PAD_HALF_DIVISOR;
        tmpParam.padHeight = deltaHeight / PAD_HALF_DIVISOR;
    }

    // 缩放边界框到原始图像尺寸
    void Yolov6sProcess::ScaleBoxes(vector<BBox>& boxes, int originalWidth, int originalHeight, PostProcParam &tmpParam)
    {
        for (auto& box : boxes) {
            box.x1 = (box.x1 - tmpParam.padWidth) / tmpParam.scale;
            box.y1 = (box.y1 - tmpParam.padHeight) / tmpParam.scale;
            box.x2 = (box.x2 - tmpParam.padWidth) / tmpParam.scale;
            box.y2 = (box.y2 - tmpParam.padHeight) / tmpParam.scale;

            box.x1 = max(MIN_VALUE, min(box.x1, static_cast<float>(originalWidth)));
            box.y1 = max(MIN_VALUE, min(box.y1, static_cast<float>(originalHeight)));
            box.x2 = max(MIN_VALUE, min(box.x2, static_cast<float>(originalWidth)));
            box.y2 = max(MIN_VALUE, min(box.y2, static_cast<float>(originalHeight)));
        }
    }

    // 按COCO类别和置信度排序
    void Yolov6sProcess::SortResults(vector<BBox>& results)
    {
        sort(results.begin(), results.end(), [](const BBox& a, const BBox& b) {
            if (a.cocoClassId != b.cocoClassId) {
                return a.cocoClassId < b.cocoClassId;
            } else {
                if (a.score == b.score) {
                    return a.x1 < b.x1;
                }
                return a.score > b.score;
            }
        });
    }

    // 保存TXT结果
    void Yolov6sProcess::SaveTxtResults(const vector<BBox>& sortedResult, const string& saveTxt,
        const string& fileName)
    {
        string txtPath = saveTxt + "/" + fileName + ".txt";
        ofstream txtFile(txtPath);
        if (!txtFile.is_open()) { // 增加文件打开失败的判断
            LOG(ERROR) << "无法打开TXT文件: " << txtPath;
            return;
        }
        txtFile.precision(TXT_PRECISION);
        txtFile << fixed;
        for (const auto& box : sortedResult) {
            if (box.cocoClassId == -1) continue;
            float width = box.x2 - box.x1;
            float height = box.y2 - box.y1;
            txtFile << box.cocoClassId << " "
                    << box.score << " "
                    << box.x1 << " "
                    << box.y1 << " "
                    << width << " "
                    << height << "\n";
        }
        // 显式关闭文件，释放文件句柄
        txtFile.close();
    }

    void Yolov6sProcess::SaveResult(std::vector<TensorBuf>& outBufs, const vector<BBox>& nmsResult,
        const std::string& fileName, const std::string& saveBin, const std::string& saveTxt)
    {
        if (!saveBin.empty() && !CreateDirectoryRecursive(saveBin)) {
            LOG(ERROR) << "Failed to create bin directory: " << saveBin;
            return;
        }
        if (!saveBin.empty()) {
            string binPath = saveBin + "/" + fileName + "_output_0.bin";
            ofstream binFile(binPath, ios::binary);
            if (binFile.is_open()) {
                const char* binData = static_cast<const char*>(outBufs[0].data.get());
                binFile.write(binData, outBufs[0].size);
                binFile.close(); // 显式关闭，释放文件句柄
            } else {
                LOG(WARNING) << "无法打开bin文件: " << binPath;
            }
        }
        if (!saveTxt.empty() && !CreateDirectoryRecursive(saveTxt)) {
            LOG(ERROR) << "Failed to create txt directory: " << saveTxt;
            return;
        }
        if (!saveTxt.empty()) {
            SaveTxtResults(nmsResult, saveTxt, fileName);
        }
    }

    const float* Yolov6sProcess::GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc,
        std::vector<float>& preds)
    {
        // 清空输出容器（确保数据干净）
        preds.clear();

        // 获取Tensor基础信息
        size_t typeSize = desc.typeSize;
        size_t floatCount = buf.size / (typeSize / BYTE_BIT_NUM);

        // 根据数据类型处理
        if (typeSize == FP16_BIT_NUM) {
            // FP16转FP32
            const uint16_t* fp16Preds = reinterpret_cast<const uint16_t*>(buf.data.get());
            preds.resize(floatCount);
            for (size_t i = 0; i < floatCount; ++i) {
                preds[i] = HalfToFloat(fp16Preds[i]);
            }
            return preds.data();
        } else if (typeSize == FP32_BIT_NUM) {
            // 直接返回FP32数据
            return reinterpret_cast<const float*>(buf.data.get());
        } else {
            LOG(ERROR) << "output unsupported desc.typeSize: " << typeSize;
            return nullptr;
        }
    }

    std::vector<Yolov6sProcess::BBox> Yolov6sProcess::GetBBox(const float* data, float confThres_, int actualBoxDim)
    {
        vector<BBox> boxes;
        for (int j = 0; j < NUM_BOXES; ++j) {
            int baseIdx = j * actualBoxDim;
            float cx = data[baseIdx + BOX_CX_IDX];
            float cy = data[baseIdx + BOX_CY_IDX];
            float w = data[baseIdx + BOX_W_IDX];
            float h = data[baseIdx + BOX_H_IDX];
            float objConf = data[baseIdx + BOX_OBJ_CONF_IDX];
            if (objConf < confThres_) {
                continue;
            }
            int classId = 0;
            float maxClsScore = MIN_VALUE;
            for (int c = 0; c < YOLO80_CLASS_COUNT; ++c) {
                int clsIdx = baseIdx + BOX_CLS_START_IDX + c;
                if (clsIdx >= (j + 1) * actualBoxDim) {
                    break;
                }
                float clsScore = data[clsIdx];
                if (clsScore > maxClsScore) {
                    maxClsScore = clsScore;
                    classId = c;
                }
            }
            float finalScore = objConf * maxClsScore;
            if (finalScore < confThres_) {
                continue;
            }
            BBox box;
            box.x1 = cx - w / HALF_VALUE;
            box.y1 = cy - h / HALF_VALUE;
            box.x2 = cx + w / HALF_VALUE;
            box.y2 = cy + h / HALF_VALUE;
            box.score = finalScore;
            box.classId = classId;
            box.cocoClassId = -1;
            boxes.push_back(box);
        }
        return boxes;
    }

    int32_t Yolov6sProcess::PostProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<Yolov6sParam&>(tmp);

        if (fileLists.size() != inBufs.size()) {
            LOG(ERROR) << "文件列表与输出缓冲区数量不匹配";
            return FAILED;
        }
        size_t imgIdx = 0;
        const string& imgPath = fileLists[imgIdx];
        string fileName = GetFileName(imgPath);
        PostProcParam tmpParam;

        // 解析模型输出
        std::vector<float> detectionsPreds;
        const float* data = GetOutDataAsFP32(inBufs[imgIdx], descs[imgIdx], detectionsPreds);
        if (data == nullptr) {
            LOG(WARNING) << "模型输出缓冲区为空: " << fileName;
            return FAILED;
        }
        int64_t bufSize = inBufs[imgIdx].size;
        const int floatSize = sizeof(float);
        int totalElements = bufSize / floatSize;
        int actualBoxDim = totalElements / NUM_BOXES;
        if (actualBoxDim != BOX_DIM_85 && actualBoxDim != BOX_DIM_88) {
            LOG(ERROR) << "步长异常: " << actualBoxDim;
            return FAILED;
        }
        vector<BBox> boxes = GetBBox(data, cfgParam.confThres, actualBoxDim);
        vector<BBox> nmsResult = BatchedNMS(boxes, cfgParam.nmsThres);
        CalculateScaleAndPad(cfgParam.srcImgHeight, cfgParam.srcImgWidth, cfgParam.targetWidth, cfgParam.targetHeight,
            tmpParam);
        ScaleBoxes(nmsResult, cfgParam.srcImgWidth, cfgParam.srcImgHeight, tmpParam);
        // 映射COCO类别ID
        const size_t cocoSize = yolo80ToCoco90.size();
        for (auto& box : nmsResult) {
            if (box.classId >= 0 && static_cast<size_t>(box.classId) < cocoSize) {
                box.cocoClassId = yolo80ToCoco90[box.classId];
            } else {
                box.cocoClassId = -1;
            }
        }
        SortResults(nmsResult);
        SaveResult(inBufs, nmsResult, fileName, cfgParam.saveBin, cfgParam.saveTxt);
        LOG(INFO) << "====== 图像后处理完成 ======";
        return SUCCESS;
    }

    int32_t Yolov6sProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }
}

