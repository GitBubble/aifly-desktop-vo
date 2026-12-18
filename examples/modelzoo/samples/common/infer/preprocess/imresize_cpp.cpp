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

#include "imresize_cpp.h"

#include <algorithm>
#include <fstream>
#include <regex>
#include <string>
#include <unordered_map>

#include <opencv2/opencv.hpp>

#include "PillowResize/PillowResize.hpp"

#include "mdl_base.h"
#include "image_process.h"
#include "log.h"
#include "utils.h"

using namespace std;

namespace Infer {
using Image = std::vector<std::vector<std::vector<double>>>; // [c][h][w]
using Image2D = std::vector<std::vector<double>>; // [h][w]
constexpr double ZERO_TOLERANCE = 1e-12;
// 半像素中心偏移（half-pixel centers），用于输出到输入空间的坐标映射
constexpr double COORDINATE_CENTER_OFFSET = 0.5;
// 核宽度折半系数
constexpr double KERNEL_WIDTH_HALF = 2.0;
// kernel 覆盖范围两端额外像素数
constexpr int KERNEL_WIDTH_EXTRA = 2;

double Cubic(double x)
{
    // 定义常量
    const double smoothRangeEnd = 1.0; // 第一段平滑区间的终点
    const double rampRangeEnd = 2.0; // 第二段斜坡区间的终点

    // 第一段多项式系数 (|x| <= 1.0)
    const double coeffA1 = 1.5; // x³项系数
    const double coeffB1 = -2.5; // x²项系数
    const double coeffC1 = 1.0; // 常数项

    // 第二段多项式系数 (1.0 < |x| <= 2.0)
    const double coeffA2 = -0.5; // x³项系数
    const double coeffB2 = 2.5; // x²项系数
    const double coeffC2 = -4.0; // x项系数
    const double coeffD2 = 2.0; // 常数项

    double absx = std::abs(x);
    double absx2 = absx * absx;
    double absx3 = absx2 * absx;

    if (absx <= smoothRangeEnd) {
        return coeffA1 * absx3 + coeffB1 * absx2 + coeffC1;
    } else if (absx <= rampRangeEnd) {
        return coeffA2 * absx3 + coeffB2 * absx2 + coeffC2 * absx + coeffD2;
    } else {
        return 0.0;
    }
}

// 计算权重和索引的核心函数
struct WeightsIndicesResult {
    std::vector<std::vector<double>> weights;
    std::vector<std::vector<int>> indices;
    int symLenS;
    int symLenE;
};

// 插值坐标参数（输出空间/输入空间坐标、左边界与像素数）
struct InterpCoords {
    std::vector<double> x;
    std::vector<double> u;
    std::vector<double> left;
    int p;
};

// 生成插值坐标与 kernel 参数
static InterpCoords CalcInterpCoords(int outLength, double scale, double adjustedKernelWidth)
{
    InterpCoords coords;
    // 防除零：钳位缩放系数并预计算倒数（消除除法运算符）
    const double invSafeScale = 1.0 / std::max(scale, ZERO_TOLERANCE);
    // 生成输出空间坐标
    coords.x.resize(outLength);
    for (int i = 0; i < outLength; ++i) {
        coords.x[i] = static_cast<double>(i + 1); // 从1开始，与Matlab一致
    }
    // 计算输入空间坐标（乘法替代除法：u = x/s + 0.5*(1-1/s) 等价于 x*inv + 0.5*(1-inv)）
    coords.u.resize(outLength);
    for (int i = 0; i < outLength; ++i) {
        coords.u[i] = coords.x[i] * invSafeScale
            + COORDINATE_CENTER_OFFSET * (1.0 - invSafeScale);
    }
    // 计算左边界
    coords.left.resize(outLength);
    for (int i = 0; i < outLength; ++i) {
        coords.left[i] = std::floor(coords.u[i] - adjustedKernelWidth / KERNEL_WIDTH_HALF);
    }
    // 计算参与计算的像素数
    coords.p = static_cast<int>(std::ceil(adjustedKernelWidth)) + KERNEL_WIDTH_EXTRA;
    return coords;
}

// 对称填充长度（首/尾两侧）
struct SymPad {
    int start;
    int end;
};

// kernel 工作矩阵（outLength × p 布局的索引/距离/权重，供流水线各阶段共享）
struct KernelMatrix {
    int outLength = 0;
    int p = 0;
    std::vector<std::vector<int>> indices;
    std::vector<std::vector<double>> distanceToCenter;
    std::vector<std::vector<double>> weights;
};

// 构建索引矩阵与到中心的距离矩阵
static void BuildIndicesAndDistance(const InterpCoords& coords, KernelMatrix& m)
{
    m.outLength = static_cast<int>(coords.u.size());
    m.p = coords.p;
    m.indices.assign(m.outLength, std::vector<int>(m.p));
    for (int i = 0; i < m.outLength; ++i) {
        for (int j = 0; j < m.p; ++j) {
            m.indices[i][j] = static_cast<int>(coords.left[i] + static_cast<double>(j));
        }
    }

    m.distanceToCenter.assign(m.outLength, std::vector<double>(m.p));
    for (int i = 0; i < m.outLength; ++i) {
        for (int j = 0; j < m.p; ++j) {
            m.distanceToCenter[i][j] = coords.u[i] - static_cast<double>(m.indices[i][j]);
        }
    }
}

// 应用三次卷积核计算权重并做归一化
static void ComputeAndNormalizeWeights(KernelMatrix& m, double scale, bool antialiasing)
{
    m.weights.assign(m.outLength, std::vector<double>(m.p));
    if (scale < 1.0 && antialiasing) {
        for (int i = 0; i < m.outLength; ++i) {
            for (int j = 0; j < m.p; ++j) {
                m.weights[i][j] = scale * Cubic(m.distanceToCenter[i][j] * scale);
            }
        }
    } else {
        for (int i = 0; i < m.outLength; ++i) {
            for (int j = 0; j < m.p; ++j) {
                m.weights[i][j] = Cubic(m.distanceToCenter[i][j]);
            }
        }
    }

    for (int i = 0; i < m.outLength; ++i) {
        double weightsSum = 0.0;
        for (int j = 0; j < m.p; ++j) {
            weightsSum += m.weights[i][j];
        }
        // 避免除零错误
        if (std::abs(weightsSum) > ZERO_TOLERANCE) {
            for (int j = 0; j < m.p; ++j) {
                m.weights[i][j] /= weightsSum;
            }
        }
    }
}

// 移除全零的首列与末列（裁剪结果写入 trimmed，其 p 为裁剪后的列数）
static void TrimZeroColumns(const KernelMatrix& src, KernelMatrix& trimmed)
{
    bool removeFirst = false;
    bool removeLast = false;

    // 检查第一列
    double firstColSum = 0.0;
    for (int i = 0; i < src.outLength; ++i) {
        firstColSum += std::abs(src.weights[i][0]);
    }
    if (std::abs(firstColSum) < ZERO_TOLERANCE) {
        removeFirst = true;
    }

    // 检查最后一列
    double lastColSum = 0.0;
    for (int i = 0; i < src.outLength; ++i) {
        lastColSum += std::abs(src.weights[i][src.p - 1]);
    }
    if (std::abs(lastColSum) < ZERO_TOLERANCE) {
        removeLast = true;
    }

    // 调整权重和索引矩阵
    trimmed.outLength = src.outLength;
    trimmed.p = src.p;
    if (removeFirst) {
        trimmed.p--;
    }
    if (removeLast) {
        trimmed.p--;
    }

    trimmed.weights.assign(trimmed.outLength, std::vector<double>(trimmed.p));
    trimmed.indices.assign(trimmed.outLength, std::vector<int>(trimmed.p));
    for (int i = 0; i < trimmed.outLength; ++i) {
        int newJ = 0;
        for (int j = 0; j < src.p; ++j) {
            if ((removeFirst && j == 0) || (removeLast && j == src.p - 1)) {
                continue;
            }
            trimmed.weights[i][newJ] = src.weights[i][j];
            trimmed.indices[i][newJ] = src.indices[i][j];
            newJ++;
        }
    }
}

// 计算对称填充长度并偏移索引
static void ComputeSymPadding(KernelMatrix& trimmed, int inLength, SymPad& pad)
{
    int minIndex = trimmed.indices[0][0];
    int maxIndex = trimmed.indices[0][0];
    for (int i = 0; i < trimmed.outLength; ++i) {
        for (int j = 0; j < trimmed.p; ++j) {
            if (trimmed.indices[i][j] < minIndex) {
                minIndex = trimmed.indices[i][j];
            }
            if (trimmed.indices[i][j] > maxIndex) {
                maxIndex = trimmed.indices[i][j];
            }
        }
    }

    pad.start = -minIndex + 1;
    pad.end = maxIndex - inLength;

    // 调整索引
    for (int i = 0; i < trimmed.outLength; ++i) {
        for (int j = 0; j < trimmed.p; ++j) {
            trimmed.indices[i][j] += pad.start - 1;
        }
    }
}

WeightsIndicesResult CalculateWeightsIndices(
    int inLength, int outLength, double scale, int kernelWidth, bool antialiasing)
{
    double adjustedKernelWidth = static_cast<double>(kernelWidth);
    // 如果下采样且启用抗锯齿，调整核宽度
    if (scale < 1.0 && antialiasing) {
        adjustedKernelWidth = adjustedKernelWidth / scale;
    }

    const InterpCoords coords = CalcInterpCoords(outLength, scale, adjustedKernelWidth);

    KernelMatrix kernel;
    BuildIndicesAndDistance(coords, kernel);
    ComputeAndNormalizeWeights(kernel, scale, antialiasing);

    KernelMatrix trimmed;
    TrimZeroColumns(kernel, trimmed);

    SymPad pad = { 0, 0 };
    ComputeSymPadding(trimmed, inLength, pad);

    return { std::move(trimmed.weights), std::move(trimmed.indices), pad.start, pad.end };
}

// 辅助函数：安全的向量访问
template <typename T>
T SafeGet(const std::vector<T>& vec, size_t index, const T& defaultVal = T())
{
    return (index < vec.size()) ? vec[index] : defaultVal;
}

template <typename T>
T SafeGet2d(const std::vector<std::vector<T>>& vec, size_t i, size_t j, const T& defaultVal = T())
{
    if (i < vec.size() && j < vec[i].size()) {
        return vec[i][j];
    }
    return defaultVal;
}

// 向量点积
double DotProduct(const std::vector<double>& a, const std::vector<double>& b)
{
    double result = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        result += a[i] * b[i];
    }
    return result;
}

// 安全的图像创建函数
Image CreateImage(int channels, int height, int width, double initVal = 0.0)
{
    Image img;
    img.reserve(channels);
    for (int c = 0; c < channels; ++c) {
        Image2D channel;
        channel.reserve(height);
        for (int h = 0; h < height; ++h) {
            std::vector<double> row(width, initVal);
            channel.push_back(std::move(row));
        }
        img.push_back(std::move(channel));
    }
    return img;
}

// 维度插值参数（收敛单点插值的上下文）
struct DimInterpParam {
    const Image* src;                   // 源图像
    int c;                              // 通道下标
    int j;                              // 正交维度下标
    int idx;                            // kernel 起点
    int kernelWidth;                    // kernel 宽度
    const std::vector<double>* weights; // 插值权重
    int augmentedSize;                  // 增广维度大小（越界判定）
};

// 图像三围（通道/高/宽）
struct ImageDims {
    int c;
    int h;
    int w;
};

// 单维插值计划（索引/权重矩阵与增广尺寸）
struct DimInterpPlan {
    const std::vector<std::vector<int>>* indices;    // 索引矩阵（每行 kernel 起点）
    const std::vector<std::vector<double>>* weights; // 权重矩阵（每行 kernel 权重）
    int augmentedSize;                               // 增广维度大小（越界判定）
};

// 辅助函数：H 维单点插值（提取 kernel 行像素的加权和）
static double InterpolatePixelH(const DimInterpParam& p)
{
    std::vector<double> pixels(p.kernelWidth, 0.0);
    for (int k = 0; k < p.kernelWidth; ++k) {
        int rowIdx = p.idx + k;
        if (rowIdx >= 0 && rowIdx < p.augmentedSize) {
            pixels[k] = SafeGet2d((*p.src)[p.c], rowIdx, p.j);
        }
        // 如果越界，保持为0（已初始化）
    }
    return DotProduct(pixels, *p.weights);
}

// 辅助函数：W 维单点插值（提取 kernel 列像素的加权和）
static double InterpolatePixelW(const DimInterpParam& p)
{
    std::vector<double> pixels(p.kernelWidth, 0.0);
    for (int k = 0; k < p.kernelWidth; ++k) {
        int colIdx = p.idx + k;
        if (colIdx >= 0 && colIdx < p.augmentedSize) {
            pixels[k] = SafeGet2d((*p.src)[p.c], p.j, colIdx);
        }
        // 如果越界，保持为0（已初始化）
    }
    return DotProduct(pixels, *p.weights);
}

// H 维对称填充（含复制中间、上边界、下边界；dims 为源图三围）
static Image SymmetricPadH(const Image& image, const ImageDims& dims, const SymPad& pad)
{
    int augmentedH = dims.h + pad.start + pad.end;
    auto imgAug = CreateImage(dims.c, augmentedH, dims.w, 0.0);

    // 复制原始图像到中间位置
    for (int c = 0; c < dims.c; ++c) {
        for (int i = 0; i < dims.h; ++i) {
            for (int j = 0; j < dims.w; ++j) {
                imgAug[c][i + pad.start][j] = SafeGet2d(image[c], i, j);
            }
        }
    }

    // 上边界对称填充
    for (int c = 0; c < dims.c; ++c) {
        for (int i = 0; i < pad.start; ++i) {
            int srcRow = pad.start - 1 - i;
            if (srcRow < 0) {
                srcRow = 0;
            }
            if (srcRow >= dims.h) {
                srcRow = dims.h - 1;
            }
            for (int j = 0; j < dims.w; ++j) {
                imgAug[c][i][j] = SafeGet2d(image[c], srcRow, j);
            }
        }
    }

    // 下边界对称填充
    for (int c = 0; c < dims.c; ++c) {
        for (int i = 0; i < pad.end; ++i) {
            int srcRow = dims.h - 1 - i;
            if (srcRow < 0) {
                srcRow = 0;
            }
            if (srcRow >= dims.h) {
                srcRow = dims.h - 1;
            }
            for (int j = 0; j < dims.w; ++j) {
                imgAug[c][pad.start + dims.h + i][j] = SafeGet2d(image[c], srcRow, j);
            }
        }
    }
    return imgAug;
}

// H 维插值（dstDims 为输出三围：通道 × outH × inW）
static Image InterpolateDimH(const Image& imgAug, const DimInterpPlan& plan, const ImageDims& dstDims)
{
    auto out1 = CreateImage(dstDims.c, dstDims.h, dstDims.w, 0.0);
    for (int c = 0; c < dstDims.c; ++c) {
        for (int i = 0; i < dstDims.h; ++i) {
            if (static_cast<size_t>(i) >= plan.indices->size()) {
                continue;
            }
            int idx = SafeGet((*plan.indices)[i], 0, 0);
            const auto& currentWeights = (*plan.weights)[i];
            int kernelWidthH = currentWeights.size();
            for (int j = 0; j < dstDims.w; ++j) {
                DimInterpParam param = {&imgAug, c, j, idx, kernelWidthH, &currentWeights, plan.augmentedSize};
                out1[c][i][j] = InterpolatePixelH(param);
            }
        }
    }
    return out1;
}

// W 维对称填充（含复制中间、左边界、右边界；dims 为源图三围）
static Image SymmetricPadW(const Image& out1, const ImageDims& dims, const SymPad& pad)
{
    int augmentedW = dims.w + pad.start + pad.end;
    auto out1Aug = CreateImage(dims.c, dims.h, augmentedW, 0.0);

    // 复制中间结果
    for (int c = 0; c < dims.c; ++c) {
        for (int i = 0; i < dims.h; ++i) {
            for (int j = 0; j < dims.w; ++j) {
                out1Aug[c][i][j + pad.start] = SafeGet2d(out1[c], i, j);
            }
        }
    }

    // 左边界对称填充
    for (int c = 0; c < dims.c; ++c) {
        for (int i = 0; i < dims.h; ++i) {
            for (int j = 0; j < pad.start; ++j) {
                int srcCol = std::min(std::max(pad.start - 1 - j, 0), dims.w - 1);
                out1Aug[c][i][j] = SafeGet2d(out1[c], i, srcCol);
            }
        }
    }

    // 右边界对称填充
    for (int c = 0; c < dims.c; ++c) {
        for (int i = 0; i < dims.h; ++i) {
            for (int j = 0; j < pad.end; ++j) {
                int srcCol = std::min(std::max(dims.w - 1 - j, 0), dims.w - 1);
                out1Aug[c][i][pad.start + dims.w + j] = SafeGet2d(out1[c], i, srcCol);
            }
        }
    }
    return out1Aug;
}

// W 维插值（dstDims 为输出三围：通道 × outH × outW）
static Image InterpolateDimW(const Image& out1Aug, const DimInterpPlan& plan, const ImageDims& dstDims)
{
    auto out2 = CreateImage(dstDims.c, dstDims.h, dstDims.w, 0.0);
    for (int c = 0; c < dstDims.c; ++c) {
        for (int i = 0; i < dstDims.w; ++i) {
            if (static_cast<size_t>(i) >= plan.indices->size()) {
                continue;
            }
            int idx = SafeGet((*plan.indices)[i], 0, 0);
            const auto& currentWeights = (*plan.weights)[i];
            int kernelWidthW = currentWeights.size();
            for (int j = 0; j < dstDims.h; ++j) {
                DimInterpParam param = {&out1Aug, c, j, idx, kernelWidthW, &currentWeights, plan.augmentedSize};
                out2[c][j][i] = InterpolatePixelW(param);
            }
        }
    }
    return out2;
}

// 图像缩放函数
Image Imresize(const Image& image, double scaleFactor, bool antialiasing = true)
{
    int inC = image.size();
    int inH = image[0].size();
    int inW = image[0][0].size();

    // 计算输出尺寸
    int outH = static_cast<int>(std::ceil(inH * scaleFactor));
    int outW = static_cast<int>(std::ceil(inW * scaleFactor));

    int kernelWidth = 4;

    // 获取权重和索引
    auto weightsIndicesH = CalculateWeightsIndices(inH, outH, scaleFactor, kernelWidth, antialiasing);
    auto weightsIndicesW = CalculateWeightsIndices(inW, outW, scaleFactor, kernelWidth, antialiasing);

    const auto& weightsH = weightsIndicesH.weights;
    const auto& indicesH = weightsIndicesH.indices;
    int symLenHs = weightsIndicesH.symLenS;
    int symLenHe = weightsIndicesH.symLenE;

    const auto& weightsW = weightsIndicesW.weights;
    const auto& indicesW = weightsIndicesW.indices;
    int symLenWs = weightsIndicesW.symLenS;
    int symLenWe = weightsIndicesW.symLenE;

    // 验证权重和索引的尺寸
    const size_t outHSize = static_cast<size_t>(outH);
    const size_t outWSize = static_cast<size_t>(outW);
    if (weightsH.size() != outHSize || indicesH.size() != outHSize ||
        weightsW.size() != outWSize || indicesW.size() != outWSize) {
        throw std::runtime_error("Weights and indices size mismatch");
    }

    // 处理H维度 - 对称填充
    int augmentedH = inH + symLenHs + symLenHe;
    if (augmentedH <= 0) {
        throw std::runtime_error("Invalid augmented height");
    }
    const ImageDims inDims = { inC, inH, inW };
    const ImageDims hStageDims = { inC, outH, inW };
    const SymPad padH = { symLenHs, symLenHe };
    auto imgAug = SymmetricPadH(image, inDims, padH);
    const DimInterpPlan planH = { &indicesH, &weightsH, augmentedH };
    auto out1 = InterpolateDimH(imgAug, planH, hStageDims);

    // 处理W维度 - 对称填充
    int augmentedW = inW + symLenWs + symLenWe;
    if (augmentedW <= 0) {
        throw std::runtime_error("Invalid augmented width");
    }
    const ImageDims wStageDims = { inC, outH, outW };
    const SymPad padW = { symLenWs, symLenWe };
    auto out1Aug = SymmetricPadW(out1, hStageDims, padW);
    const DimInterpPlan planW = { &indicesW, &weightsW, augmentedW };
    auto out2 = InterpolateDimW(out1Aug, planW, wStageDims);

    return out2;
}

// 辅助函数：按类型将 Mat 像素数据拷贝到三维 Image
template <typename T>
void CopyMatToImage(const cv::Mat& mat, Image& result, int channels, int height, int width)
{
    for (int c = 0; c < channels; ++c) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                result[c][h][w] = static_cast<double>(mat.ptr<T>(h)[w][c]);
            }
        }
    }
}

Image MatToVector(const cv::Mat& mat)
{
    // 检查输入矩阵是否有效
    if (mat.empty()) {
        return Image();
    }

    // 确保矩阵是连续的内存块
    cv::Mat continuousMat = mat.isContinuous() ? mat : mat.clone();

    // 获取矩阵尺寸
    int channels = continuousMat.channels();
    int height = continuousMat.rows;
    int width = continuousMat.cols;

    // 创建结果向量
    Image result(channels,
        std::vector<std::vector<double>>(height,
            std::vector<double>(width)));

    // 根据数据类型进行转换
    switch (continuousMat.depth()) {
        case CV_8U: {
            CopyMatToImage<cv::Vec3b>(continuousMat, result, channels, height, width);
            break;
        }
        case CV_32F: {
            CopyMatToImage<cv::Vec3f>(continuousMat, result, channels, height, width);
            break;
        }
        case CV_64F: {
            CopyMatToImage<cv::Vec3d>(continuousMat, result, channels, height, width);
            break;
        }
        default: {
            // 对于其他数据类型，先转换为CV_64F
            cv::Mat doubleMat;
            continuousMat.convertTo(doubleMat, CV_64F);
            return MatToVector(doubleMat);
        }
    }

    return result;
}

// Mat 像素写入位置（收敛通道/行/列下标）
struct MatPixelPos {
    int c;
    int h;
    int w;
};

// 辅助函数：按通道数写入 Mat 像素
static void WriteMatPixel(cv::Mat& mat, int channels, const MatPixelPos& pos, double value)
{
    if (channels == 1) {
        mat.at<double>(pos.h, pos.w) = value;
    } else {
        mat.at<cv::Vec3d>(pos.h, pos.w)[pos.c] = value;
    }
}

cv::Mat VectorToMat(const Image& image)
{
    if (image.empty() || image[0].empty() || image[0][0].empty()) {
        return cv::Mat();
    }

    int channels = image.size();
    int height = image[0].size();
    int width = image[0][0].size();

    cv::Mat result(height, width, CV_64FC(channels));

    for (int c = 0; c < channels; ++c) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                WriteMatPixel(result, channels, {c, h, w}, image[c][h][w]);
            }
        }
    }

    return result;
}

cv::Mat MatlabImresize(const cv::Mat& mat, const int& r)
{
    Image testImage3d = MatToVector(mat);
    Image resultUpscale = Imresize(testImage3d, r, true);
    return VectorToMat(resultUpscale);
}
}
