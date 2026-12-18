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

#include <algorithm>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <numeric>
#include <opencv2/opencv.hpp>
#include "superpoint_utils.h"

namespace Infer {
// 数据维度（batch/channels/height/width）
struct Dims4 {
    int batch;
    int channels;
    int height;
    int width;
};

// 三维坐标（batch/y/x）
struct Pos3 {
    int b;
    int y;
    int x;
};

// 描述符维度（channels/height/width）
struct Dim3 {
    int c;
    int h;
    int w;
};

constexpr float K_NUMERICAL_STABILITY_EPS = 1e-6f;
constexpr int K_NMS_DIST = 4;
constexpr float K_CONF_THRESH = 0.015f;
constexpr int K_BORDER_REMOVE = 4;
constexpr int K_CELL_SIZE = 8;
constexpr int K_PATCH_SIZE = 5;
constexpr int K_BATCH_SIZE = 1;
constexpr int K_SEMI_CHANNELS = 65;
constexpr int K_SEMI_HEIGHT = 30;
constexpr int K_SEMI_WIDTH = 40;
constexpr int K_DESC_CHANNELS = 256;
constexpr int K_DESC_HEIGHT = 30;
constexpr int K_DESC_WIDTH = 40;
constexpr double K_TARGET_HEIGHT = 240;
constexpr double K_TARGET_WIDTH = 320;
constexpr double K_PIXEL_MAX_VALUE = 255.0;

std::string ExtractFilename(const std::string &filePath)
{
    // 找到最后一个路径分隔符（处理'/'和'\'）
    size_t sepPos = filePath.find_last_of("/\\");
    std::string filenameWithExt;

    if (sepPos != std::string::npos) {
        filenameWithExt = filePath.substr(sepPos + 1);
    } else {
        filenameWithExt = filePath; // 没有路径分隔符，整个字符串就是文件名
    }

    // 分离扩展名
    size_t dotPos = filenameWithExt.find_last_of('.');
    std::string filename = (dotPos != std::string::npos)
        ? filenameWithExt.substr(0, dotPos)
        : filenameWithExt;
    return filename;
}

// 对单个像素位置在通道维度执行 softmax
static void SoftmaxAtPixel(std::vector<float>& data, int idxBase, int channels, int planeStride)
{
    std::vector<float> channelValues(channels);
    constexpr float kNegInfSentinel = -1e9f; // 负无穷哨兵值（softmax 初始化用）
    float maxVal = kNegInfSentinel;
    // 求出65个值中的最大值
    for (int c = 0; c < channels; ++c) {
        channelValues[c] = data[idxBase + c * planeStride];
        maxVal = std::max(maxVal, channelValues[c]);
    }
    // 求出exp
    float sumExp = 0.0f;
    for (int c = 0; c < channels; ++c) {
        channelValues[c] = std::exp(channelValues[c] - maxVal);
        sumExp += channelValues[c];
    }
    // 使得所有exp 累加和为 1， 即总概率为1
    for (int c = 0; c < channels; ++c) {
        data[idxBase + c * planeStride] = channelValues[c] / sumExp;
    }
}

static void Softmax2dInplace(std::vector<float>& data, int batch, int channels, int height, int width)
{
    int planeStride = height * width;
    for (int b = 0; b < batch; ++b) {
        int batchBase = b * channels * planeStride;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                SoftmaxAtPixel(data, batchBase + y * width + x, channels, planeStride);
            }
        }
    }
}

// 将一个空间位置的 blockSq 个输入通道分散到输出
static void ScatterBlockPixel(const std::vector<float>& input, std::vector<float>& output,
    const Dims4& dims, const Pos3& pos, int blockSize)
{
    if (blockSize > 0) {
        int blockSq = blockSize * blockSize;
        int outC = dims.channels / blockSq;
        int outH = dims.height * blockSize;
        int outW = dims.width * blockSize;
        for (int c = 0; c < dims.channels; ++c) {
            int blockNum = c % blockSq;
            int blockRow = blockNum / blockSize;
            int blockCol = blockNum % blockSize;
            int outChannel = c / blockSq;
            int inIdx = pos.b * dims.channels * dims.height * dims.width +
                c * dims.height * dims.width + pos.y * dims.width + pos.x;
            int outIdx = pos.b * outC * outH * outW + outChannel * outH * outW +
                (pos.y * blockSize + blockRow) * outW + (pos.x * blockSize + blockCol);
            output[outIdx] = input[inIdx];
        }
    }
}

// Depth-to-Space操作
static std::vector<float> DepthToSpace(const std::vector<float>& input, const Dims4& dims, int blockSize)
{
    if (blockSize <= 0 || dims.channels % (blockSize * blockSize) != 0) {
        return std::vector<float>();
    }
    int blockSq = blockSize * blockSize;
    int outC = dims.channels / blockSq;
    int outH = dims.height * blockSize;
    int outW = dims.width * blockSize;
    std::vector<float> output(dims.batch * outC * outH * outW, 0.0f);

    for (int b = 0; b < dims.batch; ++b) {
        for (int y = 0; y < dims.height; ++y) {
            for (int x = 0; x < dims.width; ++x) {
                ScatterBlockPixel(input, output, dims, Pos3{b, y, x}, blockSize);
            }
        }
    }
    return output;
}

// 清除关键点邻域
static void ClearNeighborhood(std::vector<std::vector<int>>& paddedGrid, int py, int px, int pad)
{
    for (int dy = -pad; dy <= pad; ++dy) {
        for (int dx = -pad; dx <= pad; ++dx) {
            int ny = py + dy;
            int nx = px + dx;
            if (ny >= 0 && ny < static_cast<int>(paddedGrid.size()) &&
                nx >= 0 && nx < static_cast<int>(paddedGrid[0].size())) {
                paddedGrid[ny][nx] = 0;
            }
        }
    }
}

// NMS (非极大值抑制)
static std::vector<KeyPoint> NmsFast(const std::vector<KeyPoint>& corners, int H, int W, int nmsDist)
{
    std::vector<KeyPoint> keepPoints;
    if (corners.empty()) return keepPoints;

    std::vector<KeyPoint> sortedCorners = corners;
    std::sort(sortedCorners.begin(), sortedCorners.end(),
              [](const KeyPoint& a, const KeyPoint& b) {
                  return a.score > b.score;
              });

    std::vector<std::vector<int>> grid(H, std::vector<int>(W, 0));
    std::vector<std::vector<int>> inds(H, std::vector<int>(W, -1));

    for (size_t i = 0; i < sortedCorners.size(); ++i) {
        int x = static_cast<int>(std::round(sortedCorners[i].x));
        int y = static_cast<int>(std::round(sortedCorners[i].y));
        if (x >= 0 && x < W && y >= 0 && y < H) {
            grid[y][x] = 1;
            inds[y][x] = static_cast<int>(i);
        }
    }

    constexpr int kPadSideCount = 2;
    int pad = nmsDist;
    std::vector<std::vector<int>> paddedGrid(H + kPadSideCount * pad,
        std::vector<int>(W + kPadSideCount * pad, 0));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            paddedGrid[y + pad][x + pad] = grid[y][x];
        }
    }

    for (size_t i = 0; i < sortedCorners.size(); ++i) {
        int x = static_cast<int>(std::round(sortedCorners[i].x));
        int y = static_cast<int>(std::round(sortedCorners[i].y));
        if (x < 0 || x >= W || y < 0 || y >= H) continue;

        int px = x + pad;
        int py = y + pad;
        if (paddedGrid[py][px] != 1) {
            continue;
        }
        ClearNeighborhood(paddedGrid, py, px, pad);
        paddedGrid[py][px] = -1;
    }

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (paddedGrid[y + pad][x + pad] != -1) {
                continue;
            }
            int idx = inds[y][x];
            if (idx != -1) {
                keepPoints.push_back(sortedCorners[idx]);
            }
        }
    }
    return keepPoints;
}

// 提取初始关键点
static std::vector<KeyPoint> ExtractInitialKeypoints(const std::vector<float>& heatmap, int H, int W,
    float confThresh, int borderRemove)
{
    std::vector<KeyPoint> pts;
    int startX = std::max(0, borderRemove);
    int endX = std::min(W, W - borderRemove);
    int startY = std::max(0, borderRemove);
    int endY = std::min(H, H - borderRemove);

    for (int y = startY; y < endY; ++y) {
        for (int x = startX; x < endX; ++x) {
            float score = heatmap[y * W + x];
            if (score >= confThresh) {
                pts.push_back({static_cast<float>(x), static_cast<float>(y), score, {}});
            }
        }
    }
    return pts;
}

// 双线性插值
static float BilinearInterpolate(const std::vector<float>& img, int h, int w, float y, float x)
{
    int x0 = static_cast<int>(std::floor(x));
    int y0 = static_cast<int>(std::floor(y));
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    if (x0 < 0 || x1 >= w || y0 < 0 || y1 >= h) {
        return 0.0f;
    }

    float dx = x - x0;
    float dy = y - y0;

    float v00 = img[y0 * w + x0];
    float v10 = img[y0 * w + x1];
    float v01 = img[y1 * w + x0];
    float v11 = img[y1 * w + x1];

    return (1 - dx) * (1 - dy) * v00 + dx * (1 - dy) * v10 +
           (1 - dx) * dy * v01 + dx * dy * v11;
}

// 提取点周围的补丁
static std::vector<std::vector<float>> ExtractPatches(const std::vector<float>& heatmap, int H, int W,
    const std::vector<KeyPoint>& pts, int patchSize)
{
    int padSize = patchSize / 2;
    std::vector<std::vector<float>> patches;
    patches.reserve(pts.size());

    for (const auto& p : pts) {
        std::vector<float> patch(patchSize * patchSize, 0.0f);
        for (int dy = -padSize; dy <= padSize; ++dy) {
            for (int dx = -padSize; dx <= padSize; ++dx) {
                float x = p.x + dx;
                float y = p.y + dy;
                patch[(dy + padSize) * patchSize + (dx + padSize)] = BilinearInterpolate(heatmap, H, W, y, x);
            }
        }
        patches.push_back(patch);
    }
    return patches;
}

// 归一化补丁
static void NormalizePatches(std::vector<std::vector<float>>& patches)
{
    for (auto& patch : patches) {
        float sum = std::accumulate(patch.begin(), patch.end(), 0.0f) + K_NUMERICAL_STABILITY_EPS;
        for (float& val : patch) {
            val /= sum;
        }
    }
}

// 亚像素级精确化
static std::vector<KeyPoint> SubpixelRefinement(const std::vector<float>& heatmap, int H, int W,
    const std::vector<KeyPoint>& pts, int patchSize)
{
    std::vector<KeyPoint> refinedPts = pts;
    auto patches = ExtractPatches(heatmap, H, W, pts, patchSize);
    NormalizePatches(patches);

    int halfPatch = patchSize / 2;
    for (size_t i = 0; i < patches.size(); ++i) {
        const auto& patch = patches[i];
        float sumExp = 0.0f;
        std::vector<float> expVals(patch.size());

        for (size_t j = 0; j < patch.size(); ++j) {
            expVals[j] = std::exp(patch[j] + K_NUMERICAL_STABILITY_EPS);
            sumExp += expVals[j];
        }

        float dx = 0.0f;
        float dy = 0.0f;
        for (int y = 0; y < patchSize; ++y) {
            for (int x = 0; x < patchSize; ++x) {
                float weight = expVals[y * patchSize + x] / sumExp;
                dx += static_cast<float>(x) * weight;
                dy += static_cast<float>(y) * weight;
            }
        }

        refinedPts[i].x += (dx - static_cast<float>(halfPatch));
        refinedPts[i].y += (dy - static_cast<float>(halfPatch));
    }
    return refinedPts;
}

// 提取描述子
static std::vector<KeyPoint> ExtractDescriptors(const std::vector<float>& coarseDesc, const Dim3& descDim,
    const std::vector<KeyPoint>& pts, int cellSize)
{
    std::vector<KeyPoint> ptsWithDesc = pts;

    float imgHeight = static_cast<float>(descDim.h * cellSize);
    float imgWidth = static_cast<float>(descDim.w * cellSize);

    for (size_t i = 0; i < pts.size(); ++i) {
        float xNorm = (pts[i].x / (imgWidth - 1.0f)) * 2.0f - 1.0f;
        float yNorm = (pts[i].y / (imgHeight - 1.0f)) * 2.0f - 1.0f;

        float xSamp = 0.5f * (xNorm + 1.0f) * static_cast<float>(descDim.w - 1);
        float ySamp = 0.5f * (yNorm + 1.0f) * static_cast<float>(descDim.h - 1);

        int x0 = static_cast<int>(std::floor(xSamp));
        int y0 = static_cast<int>(std::floor(ySamp));
        int x1 = x0 + 1;
        int y1 = y0 + 1;

        std::vector<float> desc(descDim.c, 0.0f);
        if (!(x0 < 0 || x1 >= descDim.w || y0 < 0 || y1 >= descDim.h)) {
            float dx = xSamp - static_cast<float>(x0);
            float dy = ySamp - static_cast<float>(y0);

            for (int c = 0; c < descDim.c; ++c) {
                int idx00 = c * descDim.h * descDim.w + y0 * descDim.w + x0;
                int idx10 = c * descDim.h * descDim.w + y0 * descDim.w + x1;
                int idx01 = c * descDim.h * descDim.w + y1 * descDim.w + x0;
                int idx11 = c * descDim.h * descDim.w + y1 * descDim.w + x1;

                float v00 = coarseDesc[idx00];
                float v10 = coarseDesc[idx10];
                float v01 = coarseDesc[idx01];
                float v11 = coarseDesc[idx11];

                desc[c] = (1 - dx) * (1 - dy) * v00 + dx * (1 - dy) * v10 +
                          (1 - dx) * dy * v01 + dx * dy * v11;
            }

            float norm = std::sqrt(
                std::inner_product(desc.begin(), desc.end(), desc.begin(), 0.0f) +
                K_NUMERICAL_STABILITY_EPS);
            if (norm > 0.0f) {
                for (float& v : desc) {
                    v /= norm;
                }
            }
        }

        ptsWithDesc[i].descriptor = desc;
    }
    return ptsWithDesc;
}

// 移除 dust channel
static void RemoveDustChannel(const std::vector<float>& semiData, std::vector<float>& nodustData,
    const Dims4& dims)
{
    int channels = dims.channels - 1;
    int planeStride = dims.height * dims.width;
    for (int i = 0; i < dims.batch; ++i) {
        for (int c = 0; c < channels; ++c) {
            for (int yx = 0; yx < planeStride; ++yx) {
                int srcIdx = i * dims.channels * planeStride + c * planeStride + yx;
                int dstIdx = i * channels * planeStride + c * planeStride + yx;
                nodustData[dstIdx] = semiData[srcIdx];
            }
        }
    }
}

// 处理关键点和描述子的函数
std::vector<KeyPoint> ProcessKeypoints(const std::vector<float> &inputSemiData, const std::vector<float> &inputDescData)
{
    const int nmsDist = K_NMS_DIST;
    const float confThresh = K_CONF_THRESH;
    const int borderRemove = K_BORDER_REMOVE;
    const int cellSize = K_CELL_SIZE;
    const int patchSize = K_PATCH_SIZE;

    // 生成热力图
    const int b = K_BATCH_SIZE;
    const int semiC = K_SEMI_CHANNELS;
    const int semiH = K_SEMI_HEIGHT;
    const int semiW = K_SEMI_WIDTH;

    // 解决const引用冲突：创建semiData的非const副本
    std::vector<float> semiData = inputSemiData;
    std::vector<float> descData = inputDescData;
    Softmax2dInplace(semiData, b, semiC, semiH, semiW);

    // 移除dust channel
    std::vector<float> nodustData(b * (semiC - 1) * semiH * semiW);
    RemoveDustChannel(semiData, nodustData, Dims4{b, semiC, semiH, semiW});

    // 执行depth to space操作
    auto heatmap = DepthToSpace(nodustData, Dims4{b, semiC - 1, semiH, semiW}, cellSize);
    const int heatH = semiH * cellSize;
    const int heatW = semiW * cellSize;

    // 提取单通道热力图数据
    std::vector<float> heatmapSingle(heatH * heatW);
    for (int i = 0; i < heatH * heatW; ++i) {
        heatmapSingle[i] = heatmap[i];
    }

    // 检测关键点
    auto initialPts = ExtractInitialKeypoints(heatmapSingle, heatH, heatW, confThresh, borderRemove);
    std::cout << "Initial keypoints detected: " << initialPts.size() << std::endl;

    if (initialPts.empty()) {
        throw std::runtime_error("No keypoints detected");
    }

    // 应用NMS
    auto nmsPts = NmsFast(initialPts, heatH, heatW, nmsDist);
    std::cout << "Keypoints after NMS: " << nmsPts.size() << std::endl;

    if (nmsPts.empty()) {
        throw std::runtime_error("No keypoints remaining after NMS");
    }

    // 亚像素级精确化
    auto refinedPts = SubpixelRefinement(heatmapSingle, heatH, heatW, nmsPts, patchSize);
    std::cout << "Keypoints after subpixel refinement: " << refinedPts.size() << std::endl;

    // 提取描述符
    const int descC = K_DESC_CHANNELS;
    const int descH = K_DESC_HEIGHT;
    const int descW = K_DESC_WIDTH;
    auto ptsWithDescriptors = ExtractDescriptors(descData, Dim3{descC, descH, descW}, refinedPts, cellSize);
    std::cout << "Extracted " << ptsWithDescriptors.size() << " descriptors" << std::endl;

    return ptsWithDescriptors;
}

// 可视化关键点的函数
void VisualizeKeypoints(const std::vector<KeyPoint>& keypoints, const std::string& imagePath,
    const std::string& outputPath)
{
    cv::Mat img = cv::imread(imagePath, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + imagePath);
    }
    const double targetH = K_TARGET_HEIGHT;
    const double targetW = K_TARGET_WIDTH;
    double scaleW = static_cast<double>(targetW) / img.cols;
    double scaleH = static_cast<double>(targetH) / img.rows;
    double scale = std::max(scaleW, scaleH);
    int cropHeight = 0;
    int cropWidth = 0;
    if (scale > 0.0) {
        cropHeight = std::min(static_cast<int>(targetH / scale), img.rows);
        cropWidth = std::min(static_cast<int>(targetW / scale), img.cols);
    } else {
        throw std::runtime_error("Invalid image size: " + imagePath);
    }
    cv::Rect cropRect(0, 0, cropWidth, cropHeight);
    cv::Mat resized;
    cv::resize(img(cropRect), resized, cv::Size(targetW, targetH), 0, 0, cv::INTER_AREA);
    img.release();
    cv::Mat processedImage;
    cv::cvtColor(resized, processedImage, cv::COLOR_GRAY2BGR);

    constexpr int kCircleRadius = 2;
    constexpr int kMaxChannelValue = static_cast<int>(K_PIXEL_MAX_VALUE);
    for (const auto& p : keypoints) {
        cv::Point center(static_cast<int>(std::round(p.x)), static_cast<int>(std::round(p.y)));
        cv::circle(processedImage, center, kCircleRadius, cv::Scalar(0, kMaxChannelValue, 0), -1);
    }

    cv::imwrite(outputPath, processedImage);
    std::cout << "Result saved to: " << outputPath << std::endl;
}
} // namespace Infer
