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

#include "yolov8s_seg_process.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <sys/stat.h>
#include <sys/types.h>
#include "mdl_base.h"
#include "log.h"
#include "utils.h"

using json = nlohmann::json;

namespace Infer {
constexpr int BYTE_BIT_NUM = 8;
constexpr int FP16_BIT_NUM = 16;
constexpr int FP32_BIT_NUM = 32;

namespace {
/**
 * @brief 将字节缓冲区转换为std::string，便于以流方式写入二进制文件
 * @tparam T 缓冲区元素类型
 * @param data 数据首地址
 * @param size 字节长度
 * @return 包含原始字节的std::string
 */
template <typename T>
std::string ToByteString(const T* data, size_t size)
{
    std::string buffer(size, '\0');
    const uint8_t* bytes = static_cast<const uint8_t*>(static_cast<const void*>(data));
    std::copy(bytes, bytes + size, buffer.begin());
    return buffer;
}
}  // namespace

namespace PreprocessImpl {
    // 新增像素值归一化系数常量，替代魔鬼数字255.0
    constexpr float PIXEL_NORMALIZE_FACTOR = 255.0f;
    constexpr int CHANNEL_COUNT = 3;

    static Result ReadImgFileToBuf(cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf)
    {
        LOG(INFO) << "ReadImgFileToBuf: desc.dimCount " << desc.dimCount;
        const float* srcData = chwImg.ptr<float>();
        // for dlite
        if (desc.defaultStride == 0) {
            if (desc.typeSize == FP32_BIT_NUM) {
                std::copy_n(srcData, desc.defaultSize / sizeof(float),
                    static_cast<float*>(inBuf.GetRawPtr()));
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
                    static_cast<uint16_t*>(inBuf.GetRawPtr()));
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
            float* destPtr = static_cast<float*>(inBuf.GetRawPtr()) + loop * strideElemNum;
            const float* srcPtr = srcData + loop * width;

            if (destPtr == nullptr || srcPtr == nullptr) {
                LOG(ERROR) << "Null pointer detected";
                return FAILED;
            }

            std::copy_n(srcPtr, width * dataSize / sizeof(float), destPtr);
        }
        return SUCCESS;
    }

    // Letterbox函数实现
    static cv::Mat Letterbox(const cv::Mat& img, const cv::Size& targetSize, bool scaleup)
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

    static cv::Mat HwcToChw(const cv::Mat& hwcImg)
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
}  // namespace PreprocessImpl

int32_t Yolov8sSegProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PreprocessImpl;
    // 获取配置参数
    std::any &tmp = param->get();
    auto &cfgParam = std::any_cast<Yolov8sSegParam&>(tmp);

    LOG(INFO) << "Processing " << fileList.size() << " images...";

    // 处理每个图像
    std::vector<int> imgSize = { cfgParam.targetWidth, cfgParam.targetHeight };
    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        LOG(INFO) << "imgPath: " << imgPath;
        // 读取图片文件
        cv::Mat im0 = cv::imread(imgPath);
        cfgParam.srcImgWidth = im0.cols;
        cfgParam.srcImgHeight = im0.rows;

        if (im0.empty()) {
            LOG(ERROR) << "Read image failed: " << imgPath;
            return FAILED;
        }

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

namespace PostprocessImpl {
    using namespace std;

    constexpr int BYTE_BIT_NUM = 8;
    constexpr int FP16_BIT_NUM = 16;
    constexpr int FP32_BIT_NUM = 32;
    constexpr int HALF_DIVISOR = 2;
    constexpr int PAD_SIDE_NUM = 2;
    constexpr float ROUND_EPSILON = 0.1f;
    constexpr int JSON_INDENT = 2;
    constexpr int OUT_BUF_NUM_PER_IMG = 2;
    const float MIN_VALUE = 0.0f;
    const int YOLO80_CLASS_COUNT = 80;
    const int NUM_BOXES = 8400;
    const int BOX_DIM = 116;
    const int MASK_COEFF_START_IDX = 84;
    const int PROTO_CHANNELS = 32;
    const int PROTO_HEIGHT = 160;
    const int PROTO_WIDTH = 160;
    const float HALF_VALUE = 0.5f;
    const int MIN_CONTOUR_POINTS = 3;
    const int CONTOUR_POINT_STEP = 2;
    const float MASK_THRESHOLD = 0.0f; // 掩码阈值，与Python保持一致

    struct BBox {
        // 给所有POD成员设置默认值，vector会自动初始化
        float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f, score = 0.0f;
        int classId = -1;
        int cocoClassId = -1;
        vector<float> maskCoeffs; // 非POD类型，自动初始化
        float inputX1 = 0.0f, inputY1 = 0.0f, inputX2 = 0.0f, inputY2 = 0.0f;
    };

    struct PostProcParam {
        const float* detectionsData = nullptr;
        const float* protosData = nullptr;
        int detBufIdx = 0;
        int protoBufIdx = 1;
        float scale = 0.0f;
        int padWidth = 0;
        int padHeight = 0;
    };

    const vector<int> Yolo80ToCoco90 = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
        43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
        62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
        85, 86, 87, 88, 89, 90
    };

    string GetFileName(const string& path)
    {
        size_t sep = path.find_last_of("/\\");
        size_t start = (sep == string::npos) ? 0 : sep + 1;
        size_t end = path.find_last_of(".");
        return (end == string::npos || end <= start) ? path.substr(start) : path.substr(start, end - start);
    }

    vector<BBox> BatchedNMS(vector<BBox>& boxes, float iouThres)
    {
        map<int, vector<BBox>> classBoxes;
        for (const auto& box : boxes) {
            classBoxes[box.classId].push_back(box);
        }

        vector<BBox> nmsResult;
        for (auto& entry : classBoxes) {
            vector<BBox>& clsBoxes = entry.second;
            sort(clsBoxes.begin(), clsBoxes.end(), [](const BBox& a, const BBox& b) {
                return a.score > b.score;
            });

            vector<bool> keep(clsBoxes.size(), true);
            for (size_t i = 0; i < clsBoxes.size(); ++i) {
                if (!keep[i])
                    continue;
                nmsResult.push_back(clsBoxes[i]);

                const BBox& boxI = clsBoxes[i];
                for (size_t j = i + 1; j < clsBoxes.size(); ++j) {
                    if (!keep[j])
                        continue;
                    const BBox& boxJ = clsBoxes[j];

                    float interLeft = max(boxI.x1, boxJ.x1);
                    float interTop = max(boxI.y1, boxJ.y1);
                    float interRight = min(boxI.x2, boxJ.x2);
                    float interBottom = min(boxI.y2, boxJ.y2);
                    float interArea = max(0.0f, interRight - interLeft) * max(0.0f, interBottom - interTop);

                    float areaI = (boxI.x2 - boxI.x1) * (boxI.y2 - boxI.y1);
                    float areaJ = (boxJ.x2 - boxJ.x1) * (boxJ.y2 - boxJ.y1);
                    float unionArea = areaI + areaJ - interArea;
                    float iou = unionArea > 0.0f ? interArea / unionArea : 0.0f;

                    if (iou > iouThres) {
                        keep[j] = false;
                    }
                }
            }
        }
        return nmsResult;
    }

    void CalculateScaleAndPad(int originalHeight, int originalWidth, int targetWidth, int targetHeight,
        PostProcParam &tmpParam)
    {
        if (originalWidth == 0 || originalHeight == 0) {
            LOG(ERROR) << "Invalid original image size: " << originalWidth << " x " << originalHeight;
            return;
        }

        tmpParam.scale = min(static_cast<float>(targetWidth) / originalWidth,
            static_cast<float>(targetHeight) / originalHeight);

        float newWidth = originalWidth * tmpParam.scale;
        float newHeight = originalHeight * tmpParam.scale;

        int deltaWidth = targetWidth - static_cast<int>(round(newWidth));
        int deltaHeight = targetHeight - static_cast<int>(round(newHeight));
        tmpParam.padWidth = deltaWidth / HALF_DIVISOR;
        tmpParam.padHeight = deltaHeight / HALF_DIVISOR;

        tmpParam.padWidth = static_cast<int>(round(tmpParam.padWidth - ROUND_EPSILON));
        tmpParam.padHeight = static_cast<int>(round(tmpParam.padHeight - ROUND_EPSILON));
    }

    void ScaleBoxes(vector<BBox>& boxes, int originalWidth, int originalHeight, const PostProcParam &tmpParam)
    {
        for (auto& box : boxes) {
            box.inputX1 = box.x1;
            box.inputY1 = box.y1;
            box.inputX2 = box.x2;
            box.inputY2 = box.y2;

            box.x1 = (box.x1 - tmpParam.padWidth) / tmpParam.scale;
            box.y1 = (box.y1 - tmpParam.padHeight) / tmpParam.scale;
            box.x2 = (box.x2 - tmpParam.padWidth) / tmpParam.scale;
            box.y2 = (box.y2 - tmpParam.padHeight) / tmpParam.scale;

            box.x1 = max(0.0f, min(box.x1, static_cast<float>(originalWidth)));
            box.y1 = max(0.0f, min(box.y1, static_cast<float>(originalHeight)));
            box.x2 = max(0.0f, min(box.x2, static_cast<float>(originalWidth)));
            box.y2 = max(0.0f, min(box.y2, static_cast<float>(originalHeight)));
        }
    }

    cv::Mat CropMask(const cv::Mat& mask, const BBox& box, int maskHeight, int maskWidth)
    {
        float x1 = box.x1;
        float y1 = box.y1;
        float x2 = box.x2;
        float y2 = box.y2;

        cv::Mat maskRegion = cv::Mat::zeros(mask.size(), CV_32FC1);
        for (int y = 0; y < maskHeight; y++) {
            for (int x = 0; x < maskWidth; x++) {
                if (x >= x1 && x < x2 && y >= y1 && y < y2) {
                    maskRegion.at<float>(y, x) = 1.0f;
                }
            }
        }

        cv::Mat croppedMask = mask.mul(maskRegion);
        return croppedMask;
    }

    cv::Mat ProcessMask(const float* protos, const vector<float>& maskCoeffs, const BBox& box,
        int targetWidth, int targetHeight)
    {
        if (targetWidth == 0 || targetHeight == 0) {
            LOG(ERROR) << "Invalid target size for mask processing";
            return cv::Mat();
        }

        cv::Mat protosMat(PROTO_CHANNELS, PROTO_HEIGHT * PROTO_WIDTH, CV_32FC1, const_cast<float*>(protos));
        cv::Mat coeffsMat(1, PROTO_CHANNELS, CV_32FC1, const_cast<float*>(maskCoeffs.data()));

        cv::Mat maskMat;
        cv::gemm(coeffsMat, protosMat, 1.0, cv::noArray(), 0.0, maskMat);
        maskMat = maskMat.reshape(1, PROTO_HEIGHT);

        float widthRatio = static_cast<float>(PROTO_WIDTH) / targetWidth;
        float heightRatio = static_cast<float>(PROTO_HEIGHT) / targetHeight;

        BBox downsampledBox;
        downsampledBox.x1 = box.inputX1 * widthRatio;
        downsampledBox.y1 = box.inputY1 * heightRatio;
        downsampledBox.x2 = box.inputX2 * widthRatio;
        downsampledBox.y2 = box.inputY2 * heightRatio;

        cv::Mat croppedMask = CropMask(maskMat, downsampledBox, PROTO_HEIGHT, PROTO_WIDTH);
        if (croppedMask.empty()) {
            LOG(WARNING) << "ProcessMask - croppedMask is empty";
            return cv::Mat();
        }

        cv::Mat resizedMask;
        cv::resize(croppedMask, resizedMask, cv::Size(targetWidth, targetHeight), 0, 0, cv::INTER_LINEAR);
        return resizedMask;
    }

    vector<vector<float>> MaskToCocoSegment(const BBox& box, const cv::Mat& maskBinary)
    {
        vector<vector<cv::Point>> contours;
        vector<cv::Vec4i> hierarchy;
        cv::findContours(maskBinary, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        vector<vector<float>> validSegments;
        for (const auto& contour : contours) {
            if (contour.size() < MIN_CONTOUR_POINTS) {
                continue;
            }

            vector<float> seg;
            for (const auto& point : contour) {
                float x = max(box.x1, min(static_cast<float>(point.x), box.x2));
                float y = max(box.y1, min(static_cast<float>(point.y), box.y2));
                seg.push_back(x);
                seg.push_back(y);
            }

            if (seg.size() % CONTOUR_POINT_STEP != 0) {
                seg.pop_back();
            }

            if (seg.size() >= MIN_CONTOUR_POINTS * CONTOUR_POINT_STEP) {
                validSegments.push_back(seg);
            }
        }

        if (validSegments.empty()) {
            validSegments.push_back({});
        }
        return validSegments;
    }

    bool BuildSegmentation(const BBox& box, const PostProcParam& tmpParam, const Yolov8sSegParam& cfgParam,
        vector<vector<float>>& segmentation)
    {
        cv::Mat mask = ProcessMask(tmpParam.protosData, box.maskCoeffs, box,
            cfgParam.targetWidth, cfgParam.targetHeight);
        if (mask.empty()) {
            return false;
        }

        cv::Rect roi(tmpParam.padWidth, tmpParam.padHeight,
            cfgParam.targetWidth - PAD_SIDE_NUM * tmpParam.padWidth,
            cfgParam.targetHeight - PAD_SIDE_NUM * tmpParam.padHeight);
        if (roi.width <= 0 || roi.height <= 0 || roi.x + roi.width > mask.cols || roi.y + roi.height > mask.rows) {
            LOG(WARNING) << "Invalid ROI for mask cropping";
            return false;
        }

        cv::Mat croppedMask = mask(roi);
        if (croppedMask.empty()) {
            return false;
        }

        cv::Mat resizedMask;
        cv::resize(croppedMask, resizedMask, cv::Size(cfgParam.srcImgWidth, cfgParam.srcImgHeight), 0,
            0, cv::INTER_LINEAR);

        cv::Mat maskBinary;
        cv::threshold(resizedMask, maskBinary, MASK_THRESHOLD, 1.0f, cv::THRESH_BINARY);
        maskBinary.convertTo(maskBinary, CV_8UC1);

        segmentation = MaskToCocoSegment(box, maskBinary);
        return segmentation != vector<vector<float>> { {} };
    }

    void SaveJsonResults(const vector<BBox>& results, const string& savePath, const string& fileName,
        const Yolov8sSegParam& cfgParam, const PostProcParam& tmpParam)
    {
        json jsonResults = json::array();

        for (size_t i = 0; i < results.size(); ++i) {
            const auto& box = results[i];

            if (box.cocoClassId == -1) {
                continue;
            }

            float bboxWidth = box.x2 - box.x1;
            float bboxHeight = box.y2 - box.y1;
            if (bboxWidth <= 0 || bboxHeight <= 0) {
                continue;
            }

            vector<vector<float>> segmentation;
            if (!BuildSegmentation(box, tmpParam, cfgParam, segmentation)) {
                continue;
            }

            json result;
            result["image_id"] = stoi(fileName);
            result["category_id"] = box.cocoClassId;
            result["bbox"] = { box.x1, box.y1, bboxWidth, bboxHeight };
            result["score"] = box.score;
            result["segmentation"] = segmentation;
            jsonResults.push_back(result);
        }

        string jsonPath = savePath + "/" + fileName + ".json";
        ofstream jsonFile(jsonPath);
        if (jsonFile.is_open()) {
            jsonFile << jsonResults.dump(JSON_INDENT);
            jsonFile.close();
            LOG(INFO) << "Saved " << jsonResults.size() << " valid results to: " << jsonPath;
        } else {
            LOG(WARNING) << "Failed to open json file: " << jsonPath;
        }
    }

    template <typename T>
    bool SaveBinFile(const string& savePath, const T* data, size_t dataSize)
    {
        ofstream binFile(savePath, ios::binary);
        if (!binFile.is_open()) {
            LOG(WARNING) << "无法打开bin文件: " << savePath;
            return false;
        }
        binFile << ToByteString(data, dataSize);
        binFile.close();
        return true;
    }

    const float* GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc, std::vector<float>& preds)
    {
        // 清空输出容器（确保数据干净）
        preds.clear();

        // 获取Tensor基础信息
        size_t typeSize = desc.typeSize;
        size_t floatCount = buf.size / (typeSize / BYTE_BIT_NUM);

        // 根据数据类型处理
        if (typeSize == FP16_BIT_NUM) {
            // FP16转FP32
            const uint16_t* fp16Preds = static_cast<const uint16_t*>(buf.data.get());
            preds.resize(floatCount);
            for (size_t i = 0; i < floatCount; ++i) {
                preds[i] = HalfToFloat(fp16Preds[i]);
            }
            return preds.data();
        } else if (typeSize == FP32_BIT_NUM) {
            // 直接返回FP32数据
            return static_cast<const float*>(buf.data.get());
        } else {
            LOG(ERROR) << "output unsupported desc.typeSize: " << typeSize;
            return nullptr;
        }
    }

    static void SaveResult(std::vector<TensorBuf>& outBufs, const vector<BBox>& nmsResult,
        const Yolov8sSegParam& cfgParam, const PostProcParam &tmpParam, const std::string& fileName)
    {
        if (!cfgParam.saveBin.empty() && !CreateDirectoryRecursive(cfgParam.saveBin)) {
            LOG(ERROR) << "Failed to create bin directory: " << cfgParam.saveBin;
            return;
        }
        if (!cfgParam.saveBin.empty()) {
            string binPath = cfgParam.saveBin + "/" + fileName + "_output_0.bin";
            SaveBinFile(binPath, tmpParam.detectionsData, outBufs[tmpParam.detBufIdx].size);
            binPath = cfgParam.saveBin + "/" + fileName + "_output_1.bin";
            SaveBinFile(binPath, tmpParam.protosData, outBufs[tmpParam.protoBufIdx].size);
        }
        if (!cfgParam.saveJson.empty() && !CreateDirectoryRecursive(cfgParam.saveJson)) {
            LOG(ERROR) << "Failed to create json directory: " << cfgParam.saveJson;
            return;
        }
        if (!cfgParam.saveJson.empty()) {
            SaveJsonResults(nmsResult, cfgParam.saveJson, fileName, cfgParam, tmpParam);
        }
    }

    static std::vector<BBox> GetBBox(const float* detectionsData, float confThres)
    {
        const float* dataX = detectionsData;
        const float* dataY = dataX + NUM_BOXES;
        const float* dataW = dataY + NUM_BOXES;
        const float* dataH = dataW + NUM_BOXES;
        const float* dataScore = dataH + NUM_BOXES;
        vector<BBox> boxes;
        for (int j = 0; j < NUM_BOXES; ++j) {
            int classId = 0;
            float maxClsScore = dataScore[j];
            for (int c = 1; c < YOLO80_CLASS_COUNT; ++c) {
                float score = dataScore[c * NUM_BOXES + j];
                if (score > maxClsScore) {
                    maxClsScore = score;
                    classId = c;
                }
            }

            if (maxClsScore < confThres) {
                continue;
            }

            BBox box;
            float halfW = dataW[j] * HALF_VALUE;
            float halfH = dataH[j] * HALF_VALUE;
            box.x1 = dataX[j] - halfW;
            box.y1 = dataY[j] - halfH;
            box.x2 = dataX[j] + halfW;
            box.y2 = dataY[j] + halfH;
            box.score = maxClsScore;
            box.classId = classId;
            box.cocoClassId = -1;

            for (int k = MASK_COEFF_START_IDX; k < BOX_DIM; ++k) {
                box.maskCoeffs.push_back(detectionsData[k * NUM_BOXES + j]);
            }

            boxes.push_back(box);
        }
        return boxes;
    }
}  // namespace PostprocessImpl

int32_t Yolov8sSegProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& outBufs,
    std::vector<TensorDesc>& outDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PostprocessImpl;
    LOG(INFO) << "====== Start Postprocessing ======";

    if (fileList.size() * OUT_BUF_NUM_PER_IMG != outBufs.size()) {
        LOG(ERROR) << "Mismatch between file count and output buffers";
        return FAILED;
    }

    std::any &tmp = param->get();
    auto &cfgParam = std::any_cast<Yolov8sSegParam&>(tmp);

    const string& imgPath = fileList[0];
    string fileName = GetFileName(imgPath);

    PostProcParam tmpParam;
    // SVP_NNN核的输出顺序和NNN核不一样
    if (outDescs[tmpParam.detBufIdx].defaultStride != 0) {
        tmpParam.detBufIdx = 1;
        tmpParam.protoBufIdx = 0;
    }

    std::vector<float> detectionsPreds;
    std::vector<float> protosPreds;
    tmpParam.detectionsData = GetOutDataAsFP32(outBufs[tmpParam.detBufIdx],
        outDescs[tmpParam.detBufIdx], detectionsPreds);
    tmpParam.protosData = GetOutDataAsFP32(outBufs[tmpParam.protoBufIdx],
        outDescs[tmpParam.protoBufIdx], protosPreds);

    if (!tmpParam.detectionsData || !tmpParam.protosData) {
        LOG(WARNING) << "Null output buffer";
        return FAILED;
    }

    std::vector<BBox> boxes = std::move(GetBBox(tmpParam.detectionsData, cfgParam.confThres));

    LOG(INFO) << "Boxes before NMS: " << boxes.size();
    vector<BBox> nmsResult = BatchedNMS(boxes, cfgParam.nmsThres);

    LOG(INFO) << "Boxes after NMS: " << nmsResult.size();

    CalculateScaleAndPad(cfgParam.srcImgHeight, cfgParam.srcImgWidth, cfgParam.targetWidth, cfgParam.targetHeight,
        tmpParam);

    ScaleBoxes(nmsResult, cfgParam.srcImgWidth, cfgParam.srcImgHeight, tmpParam);

    LOG(INFO) << "nmsResult size is: " << nmsResult.size();
    const size_t cocoSize = Yolo80ToCoco90.size();
    for (auto& box : nmsResult) {
        if (box.classId >= 0 && static_cast<size_t>(box.classId) < cocoSize) {
            box.cocoClassId = Yolo80ToCoco90[box.classId];
        } else {
            box.cocoClassId = -1;
        }
    }

    SaveResult(outBufs, nmsResult, cfgParam, tmpParam, fileName);
    LOG(INFO) << "====== Postprocessing Completed ======";
    return SUCCESS;
}

int32_t Yolov8sSegProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t Yolov8sSegProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}
}  // namespace Infer

