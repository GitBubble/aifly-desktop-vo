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

#include "ocr_det_process.h"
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

#if defined(PADDLEOCR_DET_HI3516CV610)
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <limits>
#include <memory>
#include <unistd.h>
#endif

using json = nlohmann::json;

namespace Infer {
    using namespace std;
    constexpr float CONF_THRES = 0.3f;
    constexpr float BOX_THRES = 0.6f;
    constexpr int BYTE_BIT_NUM = 8;
    constexpr int MAX_CANDIDATES = 1000;
    constexpr float UNCLIP_RATIO = 1.5;
    constexpr int MIN_SIZE = 3;
    constexpr int DOUBLE = 2;
    constexpr float MAX_PIXEL_VALUE = 255.0f;
    constexpr int PAIR_SIZE = 2;
    constexpr int TRIPLET_SIZE = 3;
    constexpr int CHANNEL_NUM = 3;
    constexpr double ALIGN_SIZE = 32.0;
    constexpr double HALF_DIVISOR = 2.0;
    constexpr int RECT_POINTS = 4;
    constexpr int MIN_DIM_COUNT_2D = 2;
    constexpr int JSON_INDENT = 4;
    constexpr int ROUND_SEGMENTS = 10;
    constexpr int MIN_SIZE_OFFSET = 2;
    constexpr int RECT_CORNER_TL = 0;
    constexpr int RECT_CORNER_TR = 1;
    constexpr int RECT_CORNER_BR = 2;
    constexpr int RECT_CORNER_BL = 3;
    constexpr int POINT_LEFT = 0;
    constexpr int POINT_RIGHT = 1;
    constexpr int POINT_TOP_RIGHT = 2;
    constexpr int POINT_BOTTOM_LEFT = 3;
    constexpr int SHAPE_WIDTH_IDX = 0;
    constexpr int SHAPE_HEIGHT_IDX = 1;
    constexpr int SHAPE_PAD_W_IDX = 2;
    constexpr int SHAPE_PAD_H_IDX = 3;

    Result OcrDetProcess::ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
    {
        LOG(INFO) << "ReadImgFileToBuf: desc.dimCount " << desc.dimCount;
        if (desc.defaultStride == 0) {
            desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
            inBuf.stride = desc.defaultStride;
        }
        int64_t loopTimes = 1;
        for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
            loopTimes *= desc.dims[loop];
        }

        int64_t width = desc.dims[desc.dimCount - 1]; /* dims last dim is width */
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
            // copy_n counts float elements (not bytes); width already gives the element count.
            // Previously non-Hi3516CV610 passed (width * dataSize), overflowing inBuf by 4x
            // and corrupting aclrtMalloc heap metadata on DLite (NNN) teardown.
            std::copy_n(srcPtr, width, destPtr);
        }
        return SUCCESS;
    }

    cv::Mat OcrDetProcess::ResizeAndPadding(const cv::Mat &img, const cv::Size &targetSize,
        bool scaleup, PaddleOcrDetParam &cfgParam)
    {
        LOG(INFO) << "targetSize w h : " << targetSize.height << " " << targetSize.height << "  ";
        cv::Size shape = img.size();
        double r = std::min(static_cast<double>(targetSize.width) / shape.width,
                            static_cast<double>(targetSize.height) / shape.height);
        size_t resizeW = static_cast<int>(std::round(shape.width * r));
        size_t resizeH = static_cast<int>(std::round(shape.height * r));
        int alignVal = static_cast<int>(ALIGN_SIZE);
        resizeW = std::max(static_cast<int>(std::round(resizeW / ALIGN_SIZE)) * alignVal, alignVal);
        resizeH = std::max(static_cast<int>(std::round(resizeH / ALIGN_SIZE)) * alignVal, alignVal);
        cfgParam.srcImgWidth = shape.width;
        cfgParam.srcImgHeight = shape.height;
        cfgParam.resizeW = resizeW;
        cfgParam.resizeH = resizeH;
        cv::Size unpad(resizeW, resizeH);
        cv::Mat resized;
        cv::resize(img, resized, unpad, 0, 0, cv::INTER_LINEAR);
        int top = 0;
        int bottom = targetSize.height - resizeH;
        int left = 0;
        int right = targetSize.width - resizeW;
        LOG(INFO) << "copyMakeBorder w h : " << bottom << " " << right << "  " <<  resized.type();
        cv::Mat padded;
        if (resized.empty()) {
            LOG(INFO) << "RESIZE EMPTY : ";
            return resized;
        }
        cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT, 0);
        return padded;
    }

    cv::Mat OcrDetProcess::HwcToChw(const cv::Mat &hwcImg)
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

        return chwMat; // 返回 3 × (高度*宽度) 的CHW矩阵
    }

    cv::Mat OcrDetProcess::NormalizeHWC(const cv::Mat& img, float scale, cv::Mat meanMat, cv::Mat stdMat)
    {
        // 校验输入图像类型
        if (img.type() != CV_32FC3) {
            LOG(INFO) << "img CV_32FC3类型（3通道32位浮点）";
        }
        // 校验mean/std类型和形状
        if (meanMat.type() != CV_32FC3 || stdMat.type() != CV_32FC3) {
            LOG(INFO) << "meanMat and stdMat ";
        }
        if (meanMat.size() != cv::Size(1, 1) || meanMat.channels() != CHANNEL_NUM) {
            LOG(INFO) << "meanMat必须是(1,1,3)的3通道矩阵";
        }
           
        // 确保所有矩阵都是相同的类型
        cv::Mat normalized;
        cv::Mat imgFloat;
        
        // 确保输入图像是浮点类型
        if (img.type() != CV_32FC3) {
            img.convertTo(imgFloat, CV_32FC3);
        } else {
            imgFloat = img.clone();
        }
        
        // 确保meanMat和stdMat是正确类型和尺寸
        cv::Mat meanFloat;
        cv::Mat stdFloat;
        meanMat.convertTo(meanFloat, CV_32FC3);
        stdMat.convertTo(stdFloat, CV_32FC3);
        
        // 先乘以 scale
        cv::multiply(imgFloat, scale, normalized);
        
        // 使用更安全的方式减去均值
        // 确保meanMat可以正确广播到图像尺寸
        if (meanFloat.size() == cv::Size(1, 1)) {
            // 对于1x1的均值矩阵，使用标量方式
            cv::Scalar meanVal = meanFloat.at<cv::Vec3f>(0, 0);
            normalized -= meanVal;
        } else {
            // 对于其他尺寸，使用矩阵运算
            cv::subtract(normalized, meanFloat, normalized);
        }
        
        // 除以标准差
        if (stdFloat.size() == cv::Size(1, 1)) {
            cv::Scalar stdVal = stdFloat.at<cv::Vec3f>(0, 0);
            normalized /= stdVal;
        } else {
            cv::divide(normalized, stdFloat, normalized);
        }
        
        return normalized;
    }
    
    cv::Mat OcrDetProcess::NormalizeCHW(const cv::Mat& img, float scale, const std::vector<float>& mean,
        const std::vector<float>& std)
    {
        // 将 HWC 转换为 CHW
        std::vector<cv::Mat> channels;
        cv::split(img, channels);
        
        // 对每个通道分别归一化
        for (int i = 0; i < CHANNEL_NUM; ++i) {
            channels[i].convertTo(channels[i], CV_32F);
            channels[i] = (channels[i] * scale - mean[i]) / std[i];
        }
        
        // 合并通道
        cv::Mat result;
        cv::merge(channels, result);
        
        return result;
    }

    cv::Mat OcrDetProcess::NormalizeImage(const cv::Mat& img, float scale,
        const std::vector<float>& mean,
        const std::vector<float>& std,
        const std::string& order)
    {
        cv::Mat meanMat;
        cv::Mat stdMat;
        LOG(INFO) << "normalizeImage";
        if (order == "chw") {
            meanMat = cv::Mat(CHANNEL_NUM, 1, CV_32FC1, const_cast<float*>(mean.data())).clone();
            stdMat = cv::Mat(CHANNEL_NUM, 1, CV_32FC1, const_cast<float*>(std.data())).clone();
        } else {
            LOG(INFO) << "normalizeImage hwc: ";
            cv::Mat meanHwc(1, CHANNEL_NUM, CV_32FC1, const_cast<float*>(mean.data()));
            cv::Mat stdHwc(1, CHANNEL_NUM, CV_32FC1, const_cast<float*>(std.data()));
            meanMat = meanHwc.reshape(CHANNEL_NUM, 1).clone();
            stdMat = stdHwc.reshape(CHANNEL_NUM, 1).clone();
        }
        cv::Mat result;
         // 应用归一化: (img * scale - mean) / std
        cv::Mat imgFloat;
        img.convertTo(imgFloat, CV_32FC3);
        meanMat.convertTo(meanMat, CV_32FC3);
        stdMat.convertTo(stdMat, CV_32FC3);
        if (order == "chw") {
            // CHW 格式需要特殊处理
            result = NormalizeCHW(imgFloat, scale, mean, std);
        } else {
            // HWC 格式可以直接广播
            LOG(INFO) << "NormalizeHWC ";
            result = NormalizeHWC(imgFloat, scale, meanMat, stdMat);
        }
        
        return result;
    }

   json OcrDetProcess::PointsToJson(const std::vector<cv::Point> &points)
    {
        json points_array = json::array();
        for (const auto &point : points) {
            json point_array = json::array();
            point_array.push_back(point.x);
            point_array.push_back(point.y);
            points_array.push_back(point_array);
        }
        return points_array;
    }


    json OcrDetProcess::ConvertToJson(const std::vector<std::vector<cv::Point>> &dtBoxes,
                                      const std::string &imageFile)
    {
        json resultArray = json::array();
        json singleResult;

        // 设置图像名称
        singleResult["img_name"] = imageFile;

        // 创建检测信息列表
        json detList = json::array();
        for (const auto &box : dtBoxes) {
            json detInfo;
            detInfo["points"] = PointsToJson(box);
            detInfo["text"] = "";
            detList.push_back(detInfo);
        }

        singleResult["pre"] = detList;
        resultArray.push_back(singleResult);

        return resultArray;
    }

    // 计算多边形面积
   double OcrDetProcess::PolygonArea(const std::vector<cv::Point> &contour)
    {
        double area = 0.0;
        int n = contour.size();
        if (n == 0) {
            return 0.0;
        }
        for (int i = 0; i < n; ++i) {
            int j = (i + 1) % n;
            area += (double)contour[i].x * contour[j].y - (double)contour[j].x * contour[i].y;
        }
        return std::abs(area) / HALF_DIVISOR;
    }

    // 计算多边形周长
   double OcrDetProcess::PolygonLength(const std::vector<cv::Point> &contour)
    {
        double length = 0.0;
        int n = contour.size();
        if (n == 0) {
            return 0.0;
        }
        for (int i = 0; i < n; ++i) {
            int j = (i + 1) % n;
            double dx = (double)contour[j].x - contour[i].x;
            double dy = (double)contour[j].y - contour[i].y;
            length += std::sqrt(dx * dx + dy * dy);
        }
        return length;
    }

    // 获取最小外接矩形框
    std::pair<std::vector<cv::Point>, double> OcrDetProcess::GetMiniBoxes(const std::vector<cv::Point> &contour)
    {
        cv::RotatedRect rotated_rect = cv::minAreaRect(contour);
        cv::Point2f vertices[RECT_POINTS];
        rotated_rect.points(vertices);

        std::vector<cv::Point> points;
        for (int i = 0; i < RECT_POINTS; ++i) {
            points.push_back(cv::Point(round(vertices[i].x), round(vertices[i].y)));
        }

        std::sort(points.begin(), points.end(), [](const cv::Point &a, const cv::Point &b) {
            return a.x < b.x;
        });

        std::vector<cv::Point> box(RECT_POINTS);
        if (points[POINT_RIGHT].y > points[POINT_LEFT].y) {
            box[RECT_CORNER_TL] = points[POINT_LEFT];
            box[RECT_CORNER_BL] = points[POINT_RIGHT];
        } else {
            box[RECT_CORNER_TL] = points[POINT_RIGHT];
            box[RECT_CORNER_BL] = points[POINT_LEFT];
        }

        if (points[POINT_BOTTOM_LEFT].y > points[POINT_TOP_RIGHT].y) {
            box[RECT_CORNER_TR] = points[POINT_TOP_RIGHT];
            box[RECT_CORNER_BR] = points[POINT_BOTTOM_LEFT];
        } else {
            box[RECT_CORNER_TR] = points[POINT_BOTTOM_LEFT];
            box[RECT_CORNER_BR] = points[POINT_TOP_RIGHT];
        }

        double sside = std::min(rotated_rect.size.width, rotated_rect.size.height);
        return {box, sside};
    }

    // 计算两点间距离
    double OcrDetProcess::PointDistance(const cv::Point &p1, const cv::Point &p2)
    {
        double dx = p2.x - p1.x;
        double dy = p2.y - p1.y;
        return std::sqrt(dx * dx + dy * dy);
    }

    // 计算单位法向量
    cv::Point2f OcrDetProcess::GetUnitNormal(const cv::Point &a, const cv::Point &b)
    {
        double dx = b.x - a.x;
        double dy = b.y - a.y;
        double length = std::sqrt(dx * dx + dy * dy);
        if (length == 0) {
            return cv::Point2f(0, 0);
        }
        return cv::Point2f(-dy / length, dx / length);
    }

    // 判断多边形方向（顺时针为true）
    bool OcrDetProcess::IsClockwise(const std::vector<cv::Point> &polygon)
    {
        double sum = 0.0;
        int n = polygon.size();
        if (n == 0) {
            return false;
        }
        for (int i = 0; i < n; i++) {
            int j = (i + 1) % n;
            sum += (polygon[j].x - polygon[i].x) * (polygon[j].y + polygon[i].y);
        }
        return sum > 0;
    }

    void ProcessRoundCorners(const std::vector<cv::Point> &polygon, const std::vector<cv::Point> &offsets,
        double distance, int n, std::vector<cv::Point> &result)
    {
        if (n == 0) {
            return;
        }
        for (int i = 0; i < n; i++) {
            int idx1 = i * DOUBLE;
            int idx2 = (i * DOUBLE + 1) % (DOUBLE * n);
            int idx3 = (i * DOUBLE + DOUBLE) % (DOUBLE * n);

            cv::Point p1 = offsets[idx1];
            cv::Point p2 = offsets[idx2];
            cv::Point p3 = offsets[idx3];

            result.push_back(p1);

            int segments = ROUND_SEGMENTS;
            cv::Point center = polygon[(i + 1) % n];

            for (int j = 1; j <= segments; j++) {
                double t = static_cast<double>(j) / segments;
                double angle1 = atan2(p2.y - center.y, p2.x - center.x);
                double angle2 = atan2(p3.y - center.y, p3.x - center.x);

                if (angle1 < 0) {
                    angle1 += DOUBLE * M_PI;
                }
                if (angle2 < 0) {
                    angle2 += DOUBLE * M_PI;
                }

                double angleDiff = angle2 - angle1;
                if (angleDiff < 0) {
                    angleDiff += DOUBLE * M_PI;
                }
                if (angleDiff > M_PI) {
                    angleDiff -= DOUBLE * M_PI;
                }

                double currentAngle = angle1 + angleDiff * t;
                cv::Point roundedPoint;
                roundedPoint.x = static_cast<int>(center.x + distance * cos(currentAngle));
                roundedPoint.y = static_cast<int>(center.y + distance * sin(currentAngle));

                result.push_back(roundedPoint);
            }
        }
    }

    double OcrDetProcess::GetUnclipDistance(const std::vector<cv::Point> &box, float unclipRatio)
    {
        double area = PolygonArea(box);
        double length = PolygonLength(box);
        double distance = 0.0;
        if (length > 0) {
            distance = area * unclipRatio / length;
        }
        LOG(INFO) << "Area: " << area << ", Length: " << length << ", Distance: " << distance;
        return distance;
    }

    // 实现多边形偏移
    std::vector<std::vector<cv::Point>> OcrDetProcess::Unclip(const std::vector<cv::Point> &box, float unclip_ratio)
    {
        if (box.size() < TRIPLET_SIZE) {
            return {box};
        }

        // 1. 计算偏移距离（与Python完全一致）
        double distance = GetUnclipDistance(box, unclip_ratio);

        // 2. 确定多边形方向并反转（pyclipper要求顺时针）
        std::vector<cv::Point> polygon = box;
        bool clockwise = IsClockwise(polygon);
        if (!clockwise) {
            std::reverse(polygon.begin(), polygon.end());
        }

        // 3. 创建偏移后的点集
        std::vector<cv::Point> result;
        int n = polygon.size();
        if (n == 0) {
            return {};
        }
        std::vector<cv::Point> offsets;
        for (int i = 0; i < n; i++) {
            cv::Point p1 = polygon[i];
            cv::Point p2 = polygon[(i + 1) % n];

            cv::Point2f normal = GetUnitNormal(p1, p2);

            cv::Point offset1;
            cv::Point offset2;
            offset1.x = static_cast<int>(p1.x + normal.x * distance);
            offset1.y = static_cast<int>(p1.y + normal.y * distance);
            offset2.x = static_cast<int>(p2.x + normal.x * distance);
            offset2.y = static_cast<int>(p2.y + normal.y * distance);

            offsets.push_back(offset1);
            offsets.push_back(offset2);
        }

        // 4. 处理圆角连接（JT_ROUND）
        ProcessRoundCorners(polygon, offsets, distance, n, result);

        // 5. 移除距离太近的点（简化多边形）
        std::vector<cv::Point> simplified;
        for (size_t i = 0; i < result.size(); i++) {
            if (simplified.empty() ||
                PointDistance(result[i], simplified.back()) > 1.0) {
                simplified.push_back(result[i]);
            }
        }

        // 移除首尾重复点
        if (!simplified.empty() &&
            PointDistance(simplified.front(), simplified.back()) < 1.0) {
            simplified.pop_back();
        }

        // 如果方向被反转过，再反转回来
        if (!clockwise) {
            std::reverse(simplified.begin(), simplified.end());
        }
        return {simplified};
    }

    // 快速框评分
    float OcrDetProcess::BoxScoreFast(const cv::Mat &bitmap, const std::vector<cv::Point> &box)
    {
        LOG(INFO) << "BoxScoreFast";
    
        int h = bitmap.rows;
        int w = bitmap.cols;

        int xmin = w - 1;
        int xmax = 0;
        int ymin = h - 1;
        int ymax = 0;
        for (const auto &point : box) {
            xmin = std::min(xmin, point.x);
            xmax = std::max(xmax, point.x);
            ymin = std::min(ymin, point.y);
            ymax = std::max(ymax, point.y);
        }

        xmin = std::max(0, std::min(xmin, w - 1));
        xmax = std::max(0, std::min(xmax, w - 1));
        ymin = std::max(0, std::min(ymin, h - 1));
        ymax = std::max(0, std::min(ymax, h - 1));

        cv::Mat mask = cv::Mat::zeros(ymax - ymin + 1, xmax - xmin + 1, CV_8UC1);
        std::vector<cv::Point> adjusted_box;
        for (const auto &point : box) {
            adjusted_box.push_back(cv::Point2f(point.x - xmin, point.y - ymin));
        }

        std::vector<std::vector<cv::Point>> contours = {adjusted_box};
        cv::fillPoly(mask, contours, cv::Scalar(1));

        cv::Mat roi = bitmap(cv::Range(ymin, ymax + 1), cv::Range(xmin, xmax + 1));
        cv::Scalar mean_val = cv::mean(roi, mask);
        return static_cast<float>(mean_val[0]);
    }

    DetectionResult OcrDetProcess::BoxesFromBitmap(const cv::Mat &pred, const cv::Mat &bitmap,
        vector<int> &shapeList)
    {
        DetectionResult result;
        LOG(INFO) << " BoxesFromBitmap ";
        cv::Mat bitmapUint8;
        bitmap.convertTo(bitmapUint8, CV_8UC1, MAX_PIXEL_VALUE);

        std::vector<std::vector<cv::Point>> contours;
        cv::Mat hierarchy;

        cv::findContours(bitmapUint8, contours, hierarchy, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

        int numContours = std::min(static_cast<int>(contours.size()), MAX_CANDIDATES);

        for (int index = 0; index < numContours; ++index) {
            auto boxResult = GetMiniBoxes(contours[index]);
            auto points = std::get<0>(boxResult);
            auto sside = std::get<1>(boxResult);
            if (sside < MIN_SIZE) {
                continue;
            }

            float score = BoxScoreFast(pred, points);
            if (score < BOX_THRES) {
                continue;
            }

            auto expanded_boxes = Unclip(points, UNCLIP_RATIO);
            if (expanded_boxes.empty()) {
                continue;
            }
            auto expandedResult = GetMiniBoxes(expanded_boxes[0]);
            auto box = std::get<0>(expandedResult);
            auto newSside = std::get<1>(expandedResult);
            if (newSside < MIN_SIZE + MIN_SIZE_OFFSET) {
                continue;
            }

            // 坐标映射回原图
            double bitmapWidth = bitmap.cols;
            double bitmapHeight = bitmap.rows;
            int destWidth = shapeList[SHAPE_WIDTH_IDX];
            int destHeight = shapeList[SHAPE_HEIGHT_IDX];

            for (auto &point : box) {
                point.x = std::max(0, std::min(destWidth, static_cast<int>(std::round(point.x /
                    (bitmapWidth - shapeList[SHAPE_PAD_W_IDX]) * destWidth))));
                point.y = std::max(0, std::min(destHeight, static_cast<int>(std::round(point.y /
                    (bitmapHeight - shapeList[SHAPE_PAD_H_IDX]) * destHeight))));
            }
            result.boxes.push_back(box);
            result.scores.push_back(score);
        }
        return result;
    }

    bool OcrDetProcess::SaveResult(std::vector<std::vector<cv::Point>> bboxs, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, const string &filePath, PaddleOcrDetParam &cfgParam)
    {
        std::string binPath = cfgParam.saveBin;
        std::string txtPath = cfgParam.saveTxt;

        // 创建输出目录
        if (!txtPath.empty() && !CreateDirectoryRecursive(txtPath)) {
            LOG(ERROR) << "Create output txt directory failed: " << txtPath;
            return false;
        }

        if (!binPath.empty() && !CreateDirectoryRecursive(binPath)) {
            LOG(ERROR) << "Create result bin directory failed: " << binPath;
            return false;
        }

        size_t start = filePath.find_last_of("/");
        size_t end = filePath.find_last_of(".");
        string outputName = filePath.substr(start, end - start);
        // 保存原始输出bin
        if (!binPath.empty()) {
            for (size_t j = 0; j < tensorBufs.size(); j++) {
                string outputFileName = binPath + outputName + "_" + to_string(j) + ".bin";
                LOG(INFO) << " outputFileName: " << outputFileName;
                ofstream binfout(outputFileName, ios::out | ios::trunc);
                binfout.write(static_cast<const char *>(tensorBufs[j].GetRawPtr()), tensorBufs[j].size);
                binfout.close();
            }
        }

        if (!txtPath.empty()) {
            string jsonFileNmae = txtPath + outputName + ".json";
            json jsonResult = ConvertToJson(bboxs, outputName.substr(1) + ".jpg");
            ofstream jsonFile(jsonFileNmae);

            jsonFile << jsonResult.dump(JSON_INDENT);
            jsonFile.close();
        }
        return true;
    }

    // 缩放边界框
    void OcrDetProcess::GetShapeInfo(vector<int> &shapeList, const string &filePath, PaddleOcrDetParam &cfgParam)
    {
        LOG(INFO) << "GetShapeInfo: cfgParam.targetWidth " << cfgParam.targetWidth;
        shapeList.push_back(cfgParam.srcImgWidth);
        shapeList.push_back(cfgParam.srcImgHeight);
        shapeList.push_back(cfgParam.targetWidth - cfgParam.resizeW);
        shapeList.push_back(cfgParam.targetHeight - cfgParam.resizeH);
    }

    cv::Mat OcrDetProcess::GetPreMat(TensorDesc desc, TensorBuf buf)
    {
        cv::Mat pre;
        LOG(INFO) << "GetPreMat: desc.dimCount " << desc.dimCount;
        if (desc.dimCount < MIN_DIM_COUNT_2D) {
            return pre;
        }
        int64_t loopTimes = 1;
        for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
            loopTimes *= desc.dims[loop];
        }
        int64_t height = desc.dims[desc.dimCount - 2]; /* dims last dim is width */
        int64_t width = desc.dims[desc.dimCount - 1];  /* dims last dim is width */
        size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
        size_t strideElemNum = buf.stride / dataSize;
        LOG(INFO) << "dataSize:  " << buf.size;
        if (width == strideElemNum) {
            LOG(INFO) << "no stride ";
            float *dataPtr = static_cast<float *>(buf.GetRawPtr());
            if (dataPtr == nullptr) {
                LOG(INFO) << "no dataPtr ";
            }
            cv::Mat mat(height, width, CV_32FC1, dataPtr);
            return mat;
        } else {
            float *temp = new float[loopTimes * width];
            for (int64_t loop = 0; loop < loopTimes; loop++) {
                float *srcPtr = static_cast<float *>(buf.GetRawPtr()) + loop * strideElemNum;
                float *destPtr = temp + loop * width;
                // 检查指针有效性
                if (destPtr == nullptr || srcPtr == nullptr) {
                    LOG(ERROR) << "Null pointer detected";
                    return pre;
                }
                // 拷贝数据
            std::copy(srcPtr, srcPtr + width, destPtr);
            }
            cv::Mat mat(height, width, CV_32FC1, temp);
            return mat;
        }
    }

    std::vector<cv::Point> OcrDetProcess::OrderPointsClockwise(const std::vector<cv::Point> &pts)
    {
        if (pts.size() != RECT_POINTS) {
            throw std::invalid_argument("Input must contain exactly 4 points");
        }

        std::vector<cv::Point> rect(RECT_POINTS);
        std::vector<float> sums;
        std::vector<float> diffs;

        // 步骤1: 计算每个点的x+y和
        for (const auto &pt : pts) {
            sums.push_back(pt.x + pt.y);
        }

        // 找到和最小和最大的索引
        auto minSumIter = std::min_element(sums.begin(), sums.end());
        auto maxSumIter = std::max_element(sums.begin(), sums.end());
        int minIdx = std::distance(sums.begin(), minSumIter);
        int maxIdx = std::distance(sums.begin(), maxSumIter);

        rect[RECT_CORNER_TL] = pts[minIdx]; // 左上角
        rect[RECT_CORNER_BR] = pts[maxIdx]; // 右下角

        // 步骤2: 找到剩余的两个点
        std::vector<cv::Point> tmp;
        for (int i = 0; i < RECT_POINTS; ++i) {
            if (i != minIdx && i != maxIdx) {
                tmp.push_back(pts[i]);
            }
        }

        // 步骤3: 计算剩余两个点的y-x差
        for (const auto &pt : tmp) {
            diffs.push_back(pt.y - pt.x);
        }

        // 找到差最小和最大的索引
        auto minDiffIter = std::min_element(diffs.begin(), diffs.end());
        auto maxDiffIter = std::max_element(diffs.begin(), diffs.end());
        int minDiffIdx = std::distance(diffs.begin(), minDiffIter);
        int maxDiffIdx = std::distance(diffs.begin(), maxDiffIter);

        rect[RECT_CORNER_TR] = tmp[minDiffIdx]; // 右上角
        rect[RECT_CORNER_BL] = tmp[maxDiffIdx]; // 左下角

        return rect;
    }

    std::vector<cv::Point> OcrDetProcess::ClipDetRes(const std::vector<cv::Point> &points,
        int imgHeight, int imgWidth)
    {
        std::vector<cv::Point> clippedPoints = points;

        for (auto &point : clippedPoints) {
            point.x = std::max(0, std::min(point.x, imgWidth - 1));
            point.y = std::max(0, std::min(point.y, imgHeight - 1));
        }

        return clippedPoints;
    }

    // 过滤函数
    std::vector<std::vector<cv::Point>> OcrDetProcess::FilterTagDetRes(
        const std::vector<std::vector<cv::Point>> &dtBoxes,
        const float imgWidth,         const float imgHeight)
    {
        std::vector<std::vector<cv::Point>> dtBoxesNew;

        for (const auto &box : dtBoxes) {
            std::vector<cv::Point> processedBox = box;

            // 如果box是列表形式，在C++中我们假设已经是vector格式
            // 所以不需要类型转换步骤

            // 按顺时针排序点
            processedBox = OrderPointsClockwise(processedBox);

            // 裁剪到图像边界
            processedBox = ClipDetRes(processedBox, imgHeight, imgWidth);

            // 计算矩形宽度和高度
            double rectWidth = cv::norm(processedBox[0] - processedBox[1]);
            double rectHeight = cv::norm(processedBox[0] - processedBox[3]);
            // 过滤太小的框
            if (rectWidth <= MIN_SIZE || rectHeight <= MIN_SIZE) {
                continue;
            }

            dtBoxesNew.push_back(processedBox);
        }

        return dtBoxesNew;
    }

    int32_t OcrDetProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<PaddleOcrDetParam&>(tmp);
        for (size_t i = 0; i < fileList.size(); ++i) {
            std::string imgPath = fileList[i];
            LOG(INFO) << "imgPath: " << imgPath;
            cv::Mat im0 = cv::imread(imgPath);

            cv::Mat processed = ResizeAndPadding(im0,
                cv::Size(cfgParam.targetWidth, cfgParam.targetHeight), false, cfgParam);
            cv::Mat normalized = NormalizeImage(processed);
            cv::Mat chwImg = HwcToChw(normalized);
            if (!chwImg.isContinuous()) {
                chwImg = chwImg.clone();
            }
            ReadImgFileToBuf(chwImg, inDescs[i], inBufs[i]);
            LOG(INFO) << "read end: " << imgPath;
        }

        LOG(INFO) << "PreProcessing completed successfully!";
        return SUCCESS;
    }

    int32_t OcrDetProcess::PostProcess(std::vector<std::string> &fileList, std::vector<TensorBuf> &tensorBufs,
        std::vector<TensorDesc> &tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
#if defined(PADDLEOCR_DET_HI3516CV610)
        return PostProcessCv610(fileList, tensorBufs, tensorDescs, param, CONF_THRES);
#else
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<PaddleOcrDetParam&>(tmp);
        for (size_t i = 0; i < tensorBufs.size(); i++) {
            std::vector<std::vector<cv::Point>> bbox;
            TensorDesc desc = tensorDescs[i];
            TensorBuf buf = tensorBufs[i];
            if (desc.defaultStride == 0) {
                desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
                buf.stride = desc.defaultStride;
            }
            // 假设pred是4D张量 [batch, channel, height, width]
            // 这里简化处理，实际可能需要根据具体数据结构调整
            vector<int> shapeList;
            GetShapeInfo(shapeList, fileList[0], cfgParam);
            cv::Mat pred = GetPreMat(desc, buf);
            cv::Mat segmentationMask;
            cv::threshold(pred, segmentationMask, CONF_THRES, 1, cv::THRESH_BINARY);
            segmentationMask.convertTo(segmentationMask, CV_8UC1); // 转为uchar类型
            cv::Mat binaryMap;
            binaryMap.push_back(segmentationMask);

            cv::Mat mask = binaryMap.clone();
            DetectionResult detResult = BoxesFromBitmap(pred, mask, shapeList);
            bbox = FilterTagDetRes(detResult.boxes, shapeList[0], shapeList[1]);

            SaveResult(bbox, tensorBufs, tensorDescs, fileList[0], cfgParam);
            LOG(INFO) << "dump final data success " << fileList[0];
        }
        return SUCCESS;
#endif
    }

    int32_t OcrDetProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t OcrDetProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }
}

#if defined(PADDLEOCR_DET_HI3516CV610)
namespace Infer {
    namespace {
        constexpr size_t NCHW_DIMENSION_COUNT = 4;
        constexpr size_t BATCH_DIMENSION_INDEX = 0;
        constexpr size_t CHANNEL_DIMENSION_INDEX = 1;
        constexpr size_t HEIGHT_DIMENSION_INDEX = 2;
        constexpr size_t WIDTH_DIMENSION_INDEX = 3;
        constexpr size_t FLOAT32_BIT_WIDTH = 32;
        constexpr int JSON_INDENT_WIDTH = 4;

        bool EnsureOutputDirectoryCv610(const std::string &path)
        {
            if (path.empty()) {
                return true;
            }
            struct stat info {};
            if (stat(path.c_str(), &info) == 0) {
                return S_ISDIR(info.st_mode);
            }
            return CreateDirectoryRecursive(path);
        }

        bool WriteProbabilitySpanCv610(int fd, const unsigned char *bytes, size_t &spanStart, size_t spanEnd)
        {
            while (spanStart < spanEnd) {
                const ssize_t count = pwrite(fd, bytes + spanStart, spanEnd - spanStart,
                    static_cast<off_t>(spanStart));
                if (count < 0 && errno == EINTR) {
                    continue;
                }
                if (count <= 0) {
                    return false;
                }
                spanStart += static_cast<size_t>(count);
            }
            return true;
        }

        bool WriteProbabilityBlocksCv610(int fd, const unsigned char *bytes, size_t size)
        {
            bool ok = ftruncate(fd, static_cast<off_t>(size)) == 0;
            constexpr size_t BLOCK_BYTES = 4096;
            size_t spanStart = 0;
            size_t spanEnd = 0;
            for (size_t offset = 0; ok && offset < size; offset += BLOCK_BYTES) {
                const size_t end = std::min(size, offset + BLOCK_BYTES);
                bool allZero = true;
                // Compare raw bytes, preserving negative zero and every FP32 bit pattern.
                for (size_t k = offset; k < end; ++k) {
                    if (bytes[k] != 0) {
                        allZero = false;
                        break;
                    }
                }
                if (!allZero) {
                    if (spanStart == spanEnd) {
                        spanStart = offset;
                    }
                    spanEnd = end;
                } else if (spanStart != spanEnd) {
                    ok = WriteProbabilitySpanCv610(fd, bytes, spanStart, spanEnd);
                }
            }
            return ok && WriteProbabilitySpanCv610(fd, bytes, spanStart, spanEnd);
        }

        // Zero blocks remain holes: their logical bytes are still exactly zero.
        // This avoids sending empty probability-map regions over the board's 100-Mbit NFS link.
        // No compression, quantization, or output format change is used.
        // The postprocessor waits for the writer to finish, including close().
        bool WriteProbabilityCv610(const std::string &path, const void *data, size_t size)
        {
            if (size > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
                return false;
            }
            const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
            if (fd < 0) {
                LOG(ERROR) << "Open probability output failed: " << path;
                return false;
            }
            bool ok = WriteProbabilityBlocksCv610(fd, static_cast<const unsigned char*>(data), size);
            if (close(fd) != 0) {
                ok = false;
            }
            if (!ok) {
                LOG(ERROR) << "Write probability output failed: " << path;
            }
            return ok;
        }

        bool IsProbabilityLayoutValidCv610(const TensorDesc &desc, const TensorBuf &buf)
        {
            if (desc.dimCount != NCHW_DIMENSION_COUNT || desc.dims[BATCH_DIMENSION_INDEX] != 1 ||
                desc.dims[CHANNEL_DIMENSION_INDEX] != 1 || desc.typeSize != FLOAT32_BIT_WIDTH ||
                buf.GetRawPtr() == nullptr) {
                return false;
            }
            const size_t width = desc.dims[WIDTH_DIMENSION_INDEX];
            const size_t height = desc.dims[HEIGHT_DIMENSION_INDEX];
            const size_t maxSize = std::numeric_limits<size_t>::max();
            const size_t maxCvDimension = static_cast<size_t>(std::numeric_limits<int>::max());
            if (width == 0 || height == 0 || width > maxCvDimension || height > maxCvDimension ||
                width > maxSize / sizeof(float)) {
                return false;
            }
            const size_t rowBytes = width * sizeof(float);
            const size_t stride = desc.defaultStride == 0 ? rowBytes : buf.stride;
            if (stride < rowBytes || height > maxSize / stride) {
                return false;
            }
            return buf.size >= height * stride;
        }

        bool CopyProbabilityToHostCv610(TensorDesc &desc, TensorBuf &buf)
        {
            if (!IsProbabilityLayoutValidCv610(desc, buf)) {
                return false;
            }
            if (desc.defaultStride == 0) {
                desc.defaultStride = desc.dims[WIDTH_DIMENSION_INDEX] * sizeof(float);
                buf.stride = desc.defaultStride;
            }
            // Read device output once, then reuse CPU memory for geometry and I/O.
            auto storage = std::make_shared<std::vector<unsigned char>>(buf.size);
            std::memcpy(storage->data(), buf.GetRawPtr(), buf.size);
            buf.data = std::shared_ptr<void>(storage, storage->data());
            return true;
        }

        std::string GetOutputNameCv610(const std::string &filePath)
        {
            const size_t slash = filePath.find_last_of("/\\");
            const size_t start = slash == std::string::npos ? 0 : slash + 1;
            const size_t dot = filePath.find_last_of('.');
            const size_t end = dot == std::string::npos || dot < start ? filePath.size() : dot;
            if (start >= end) {
                return {};
            }
            return "/" + filePath.substr(start, end - start);
        }

        std::future<bool> StartProbabilityWriteCv610(const std::string &directory, const std::string &name,
            const TensorBuf &buf)
        {
            if (directory.empty()) {
                return {};
            }
            const auto output = directory + name + "_0.bin";
            return std::async(std::launch::async, [buf, output]() {
                return WriteProbabilityCv610(output, buf.GetRawPtr(), buf.size);
            });
        }

        void LogPostProcessTimingCv610(std::chrono::steady_clock::time_point start,
            std::chrono::steady_clock::time_point copied, std::chrono::steady_clock::time_point computed,
            std::chrono::steady_clock::time_point written)
        {
            const auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            LOG(INFO) << "CV610 postprocess detail: copy=" << ms(start, copied)
                << " ms, geometry_overlap=" << ms(copied, computed)
                << " ms, write_join_and_json=" << ms(computed, written) << " ms";
        }
    }

    std::vector<std::vector<cv::Point>> OcrDetProcess::GetDetectionsCv610(const TensorDesc &desc,
        const TensorBuf &buf, const std::string &filePath, PaddleOcrDetParam &cfg, float confidenceThreshold)
    {
        std::vector<int> shapeList;
        GetShapeInfo(shapeList, filePath, cfg);
        cv::Mat pred(static_cast<int>(desc.dims[HEIGHT_DIMENSION_INDEX]),
            static_cast<int>(desc.dims[WIDTH_DIMENSION_INDEX]),
            CV_32FC1, buf.GetRawPtr(), buf.stride);
        cv::Mat mask;
        cv::threshold(pred, mask, confidenceThreshold, 1, cv::THRESH_BINARY);
        mask.convertTo(mask, CV_8UC1);
        // Reuse the original scoring, unclip, sorting and coordinate filtering without changes.
        DetectionResult detected = BoxesFromBitmap(pred, mask, shapeList);
        return FilterTagDetRes(detected.boxes, shapeList[0], shapeList[1]);
    }

    bool OcrDetProcess::WriteDetectionJsonCv610(const std::vector<std::vector<cv::Point>> &boxes,
        const std::string &name, const PaddleOcrDetParam &cfg)
    {
        if (cfg.saveTxt.empty()) {
            return true;
        }
        const auto result = ConvertToJson(boxes, name.substr(1) + ".jpg");
        std::ofstream output(cfg.saveTxt + name + ".json");
        output << result.dump(JSON_INDENT_WIDTH);
        output.close();
        if (output.fail()) {
            LOG(ERROR) << "Write detection JSON failed";
            return false;
        }
        return true;
    }

    int32_t OcrDetProcess::PostProcessCv610(std::vector<std::string> &fileList,
        std::vector<TensorBuf> &tensorBufs, std::vector<TensorDesc> &tensorDescs,
        std::optional<std::reference_wrapper<std::any>> param, float confidenceThreshold)
    {
        if (!param || fileList.empty() || tensorBufs.size() != 1 || tensorDescs.size() != 1) {
            LOG(ERROR) << "Invalid CV610 OCR detector output";
            return FAILED;
        }
        const std::string name = GetOutputNameCv610(fileList[0]);
        if (name.empty()) {
            LOG(ERROR) << "Invalid CV610 OCR detector image path";
            return FAILED;
        }
        auto &cfg = std::any_cast<PaddleOcrDetParam&>(param->get());
        const auto start = std::chrono::steady_clock::now();
        TensorDesc desc = tensorDescs[0];
        TensorBuf buf = tensorBufs[0];
        if (!CopyProbabilityToHostCv610(desc, buf)) {
            return FAILED;
        }
        const auto copied = std::chrono::steady_clock::now();
        // I/O and geometry may run concurrently, but this function joins the writer
        // before returning. All writes and close remain inside LogInferTiming.
        if (!EnsureOutputDirectoryCv610(cfg.saveBin) || !EnsureOutputDirectoryCv610(cfg.saveTxt)) {
            return FAILED;
        }
        auto probabilityWrite = StartProbabilityWriteCv610(cfg.saveBin, name, buf);
        auto boxes = GetDetectionsCv610(desc, buf, fileList[0], cfg, confidenceThreshold);
        const auto computed = std::chrono::steady_clock::now();
        if (probabilityWrite.valid() && !probabilityWrite.get()) {
            return FAILED;
        }
        if (!WriteDetectionJsonCv610(boxes, name, cfg)) {
            return FAILED;
        }
        const auto written = std::chrono::steady_clock::now();
        LogPostProcessTimingCv610(start, copied, computed, written);
        LOG(INFO) << "dump final data success " << fileList[0];
        return SUCCESS;
    }
}
#endif
