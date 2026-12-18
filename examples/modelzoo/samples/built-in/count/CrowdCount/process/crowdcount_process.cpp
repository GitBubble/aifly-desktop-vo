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

#include "crowdcount_process.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <sys/stat.h>
#include "log.h"
#include "utils.h"

using json = nlohmann::json;

namespace Infer {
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
// 常量定义
constexpr int DEFAULT_TARGET_WIDTH = 224;
constexpr int DEFAULT_TARGET_HEIGHT = 224;
constexpr int BYTE_BIT_NUM = 8;
constexpr float PIXEL_MAX_VALUE = 255.0f;
constexpr int CHANNEL_NUM = 3;
constexpr int BATCH_SIZE = 1;
constexpr int FILE_PERMISSION = 0755;

/**
 * @brief 图像预处理（缩放+归一化）
 * @param img 输入图像
 * @param targetWidth 目标宽度
 * @param targetHeight 目标高度
 * @return 预处理后的图像
 */
static cv::Mat PreprocessImage(const cv::Mat& img, int targetWidth, int targetHeight)
{
    // 调整尺寸
    cv::Mat imgResized;
    cv::resize(img, imgResized, cv::Size(targetWidth, targetHeight), 0, 0, cv::INTER_LINEAR);

    // 归一化到[0, 1]
    cv::Mat imgNorm;
    imgResized.convertTo(imgNorm, CV_32FC3, 1.0f / PIXEL_MAX_VALUE);

    return imgNorm;
}

/**
 * @brief 转换通道格式（HWC->CHW）
 * @param hwcImg HWC格式图像
 * @return CHW格式图像
 */
static cv::Mat HwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == CHANNEL_NUM);
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);

    cv::Mat chwMat(CHANNEL_NUM, hwcImg.rows * hwcImg.cols, CV_32F);
    chwMat = cv::Scalar(0);

    for (int channelIdx = 0; channelIdx < CHANNEL_NUM; ++channelIdx) {
        cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
        flatChannel.convertTo(flatChannel, CV_32F);
        flatChannel.copyTo(chwMat.row(channelIdx));
    }

    return chwMat;
}

/**
 * @brief 将图像数据写入张量缓冲区（兼容dlite核与dpico核的字节对齐差异）
 * @param chwImg CHW格式图像
 * @param desc 张量描述符
 * @param inBuf 输入张量缓冲区
 * @return 成功返回SUCCESS，失败返回FAILED
 */
static Result ReadImageToTensorBuf(const cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf)
{
    LOG(INFO) << "ReadImgFileToBuf: desc.dimCount " << desc.dimCount;
    const float *srcData = chwImg.ptr<float>();
    // dlite核，不需要处理字节对齐，直接读取数据
    if (desc.defaultStride == 0) {
        std::copy_n(srcData, desc.defaultSize / sizeof(float), static_cast<float *>(inBuf.GetRawPtr()));
        return SUCCESS;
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

        std::copy_n(srcPtr, width * dataSize / sizeof(float), destPtr);
    }
    return SUCCESS;
}

/**
 * @brief 保存预处理bin文件并设置访问权限
 * @param chwImg CHW格式图像
 * @param saveBin 保存目录
 * @param outputName 输出文件名（不含扩展名）
 */
static void SavePreprocessBin(const cv::Mat& chwImg, const std::string& saveBin, const std::string& outputName)
{
    std::string binPath = saveBin + "/" + outputName + ".bin";
    std::ofstream binFile(binPath, std::ios::binary);
    if (!binFile.is_open()) {
        LOG(WARNING) << "Failed to open bin file: " << binPath;
        return;
    }
    size_t dataSize = DEFAULT_TARGET_WIDTH * DEFAULT_TARGET_HEIGHT * CHANNEL_NUM * sizeof(float);
    binFile << ToByteString(chwImg.data, dataSize);
    binFile.close();
    if (chmod(binPath.c_str(), FILE_PERMISSION) != 0) {
        LOG(WARNING) << "Failed to set permissions for: " << binPath;
    }
    LOG(INFO) << "Saved preprocess bin: " << binPath;
}
}  // namespace PreprocessImpl

int32_t CrowdCountProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PreprocessImpl;
    auto cfg = ReadCfgFile("../data/cfg.txt");
    std::string saveBin = cfg["save_preprocess_bin"];

    if (!saveBin.empty() && !CreateDirectoryRecursive(saveBin)) {
        LOG(ERROR) << "Create preprocess bin dir failed: " << saveBin;
        return FAILED;
    }

    LOG(INFO) << "Processing " << fileList.size() << " images...";

    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        LOG(INFO) << "Processing image: " << imgPath;

        // 提取文件名（不含扩展名）
        size_t start = imgPath.find_last_of("/");
        size_t end = imgPath.find_last_of(".");
        std::string outputName = imgPath.substr(start + 1, end - start - 1);

        // 读取图像并转换为RGB
        cv::Mat img = cv::imread(imgPath);
        if (img.empty()) {
            LOG(ERROR) << "Read image failed: " << imgPath;
            continue;
        }

        // 预处理图像
        cv::Mat processedImg = PreprocessImage(img, DEFAULT_TARGET_WIDTH, DEFAULT_TARGET_HEIGHT);

        // 转换为CHW格式
        cv::Mat chwImg = HwcToChw(processedImg);
        if (!chwImg.isContinuous()) {
            chwImg = chwImg.clone();
        }

        // 填充tensor缓冲区
        if (ReadImageToTensorBuf(chwImg, tensorDescs[i], tensorBufs[i]) != SUCCESS) {
            LOG(ERROR) << "Failed to fill tensor buffer for: " << imgPath;
            continue;
        }

        // 保存预处理结果
        if (!saveBin.empty()) {
            SavePreprocessBin(chwImg, saveBin, outputName);
        }
    }

    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

namespace PostprocessImpl {
// 常量定义
constexpr int CHANNEL_NUM = 1;
constexpr int TARGET_HEIGHT = 56;
constexpr int TARGET_WIDTH = 56;
constexpr float NORMALIZE_SCALE = 255.0f;

/**
 * @brief 从文件路径提取文件名（不含扩展名）
 * @param path 文件路径
 * @return 文件名
 */
std::string GetFileName(const std::string& path)
{
    size_t sep = path.find_last_of("/\\");
    size_t start = (sep == std::string::npos) ? 0 : sep + 1;
    size_t end = path.find_last_of(".");
    return (end == std::string::npos || end <= start) ?
           path.substr(start) : path.substr(start, end - start);
}

/**
 * @brief 统计密度图上的原始人数
 * @param rawDensityMap 模型原始尺寸的密度图
 * @return 人数
 */
int CalculateRawCount(const cv::Mat& rawDensityMap)
{
    float sum = 0.0f;
    for (int i = 0; i < rawDensityMap.rows; ++i) {
        const float* rowPtr = rawDensityMap.ptr<float>(i);
        for (int j = 0; j < rawDensityMap.cols; ++j) {
            sum += rowPtr[j];
        }
    }
    return static_cast<int>(sum);
}

/**
 * @brief 密度图后处理（阈值过滤+计数+可视化缩放）
 * @param preds 推理输出数据
 * @param originalHeight 原图高
 * @param originalWidth 原图宽
 * @param threshold 密度图阈值
 * @return 可视化密度图与人数
 */
std::pair<cv::Mat, int> PostprocessDensityMap(const float* preds, int originalHeight, int originalWidth,
    float threshold)
{
    // 转换为单通道密度图 (H, W) - 模型原始输出尺寸
    cv::Mat rawDensityMap(TARGET_HEIGHT, TARGET_WIDTH, CV_32F);
    std::copy_n(preds, TARGET_HEIGHT * TARGET_WIDTH, rawDensityMap.ptr<float>());

    // 应用阈值过滤
    rawDensityMap.setTo(0.0f, rawDensityMap < threshold);

    // 计算人数（在原始尺寸密度图上，与Python一致）
    int count = CalculateRawCount(rawDensityMap);

    // 为可视化准备缩放后的密度图
    cv::Mat visDensityMap = rawDensityMap.clone();
    if (originalHeight > 0 && originalWidth > 0 &&
        (originalHeight != TARGET_HEIGHT || originalWidth != TARGET_WIDTH)) {
        cv::resize(visDensityMap, visDensityMap, cv::Size(originalWidth, originalHeight),
                  0, 0, cv::INTER_LINEAR);
    }

    return {visDensityMap, count};  // 返回可视化用图和计数结果
}

/**
 * @brief 密度图可视化（归一化+颜色映射）
 * @param densityMap 密度图
 * @return 可视化后的彩色图
 */
cv::Mat VisualizeDensityMap(const cv::Mat& densityMap)
{
    // 归一化到0-255
    cv::Mat densityNorm;
    double maxVal;
    cv::minMaxLoc(densityMap, nullptr, &maxVal);

    if (maxVal > 0.0f) {
        densityMap.convertTo(densityNorm, CV_8UC1, NORMALIZE_SCALE / maxVal);
    } else {
        densityNorm = cv::Mat::zeros(densityMap.size(), CV_8UC1);
    }

    // 应用颜色映射
    cv::Mat coloredMap;
    cv::applyColorMap(densityNorm, coloredMap, cv::COLORMAP_JET);
    return coloredMap;
}

/**
 * @brief 后处理输出配置
 */
struct PostCfg {
    std::string saveBin;
    std::string txtDir;
    std::string densityMapDir;
    float threshold = 0.0f;
};

/**
 * @brief 保存模型原始输出bin
 * @param saveBin 保存目录
 * @param fileName 文件名（不含扩展名）
 * @param outBuf 输出张量缓冲区
 */
static void SaveRawOutputBin(const std::string& saveBin, const std::string& fileName, TensorBuf& outBuf)
{
    std::string binPath = saveBin + "/" + fileName + "_output_0.bin";
    std::ofstream binFile(binPath, std::ios::binary);
    if (!binFile.is_open()) {
        LOG(WARNING) << "无法保存原始输出bin至: " << binPath;
        return;
    }
    binFile << ToByteString(outBuf.data.get(), outBuf.size);
    binFile.close();
    LOG(INFO) << "保存原始输出bin至: " << binPath;
}

/**
 * @brief 保存人数计数到TXT文件
 * @param txtDir 保存目录
 * @param fileName 文件名（不含扩展名）
 * @param count 人数
 */
static void SaveCountTxt(const std::string& txtDir, const std::string& fileName, int count)
{
    std::string txtPath = txtDir + "/" + fileName + ".txt";
    std::ofstream txtFile(txtPath);
    if (!txtFile.is_open()) {
        LOG(WARNING) << "无法保存计数结果至: " << txtPath;
        return;
    }
    txtFile << count;
    txtFile.close();
    LOG(INFO) << "已保存计数结果至: " << txtPath;
}

/**
 * @brief 保存密度图可视化结果
 * @param densityMapDir 保存目录
 * @param fileName 文件名（不含扩展名）
 * @param visDensityMap 可视化密度图
 */
static void SaveDensityMap(const std::string& densityMapDir, const std::string& fileName,
    const cv::Mat& visDensityMap)
{
    cv::Mat densityMapVis = VisualizeDensityMap(visDensityMap);
    std::string imgSavePath = densityMapDir + "/" + fileName + "_density.jpg";
    if (!cv::imwrite(imgSavePath, densityMapVis)) {
        LOG(WARNING) << "保存密度图失败: " << imgSavePath;
        return;
    }
    LOG(INFO) << "已保存密度图至: " << imgSavePath;
}

/**
 * @brief 处理单张图像的后处理结果（含bin、计数与密度图保存）
 * @param imgPath 原图路径
 * @param outBuf 该图对应的输出张量缓冲区
 * @param cfg 后处理输出配置
 * @return 成功返回true，尺寸异常返回false
 */
static bool ProcessSingleResult(const std::string& imgPath, TensorBuf& outBuf, const PostCfg& cfg)
{
    std::string fileName = GetFileName(imgPath);
    LOG(INFO) << "处理文件: " << fileName;

    if (!cfg.saveBin.empty()) {
        SaveRawOutputBin(cfg.saveBin, fileName, outBuf);
    }

    const float* preds = static_cast<const float*>(outBuf.data.get());
    size_t expectedSize = CHANNEL_NUM * TARGET_HEIGHT * TARGET_WIDTH * sizeof(float);
    if (outBuf.size != expectedSize) {
        LOG(ERROR) << "输出尺寸不匹配，预期: " << expectedSize << "，实际: " << outBuf.size;
        return false;
    }

    // 获取原始图像尺寸（即使读取失败也继续，使用模型输出尺寸可视化）
    int originalHeight = TARGET_HEIGHT;
    int originalWidth = TARGET_WIDTH;
    cv::Mat originalImg = cv::imread(imgPath);
    if (!originalImg.empty()) {
        originalHeight = originalImg.rows;
        originalWidth = originalImg.cols;
    } else {
        LOG(WARNING) << "无法读取原始图像: " << imgPath << "，使用模型输出尺寸可视化";
    }

    std::pair<cv::Mat, int> postResult = PostprocessDensityMap(preds, originalHeight, originalWidth, cfg.threshold);
    LOG(INFO) << "人数计数: " << postResult.second;
    SaveCountTxt(cfg.txtDir, fileName, postResult.second);
    if (!cfg.densityMapDir.empty()) {
        SaveDensityMap(cfg.densityMapDir, fileName, postResult.first);
    }
    return true;
}
}  // namespace PostprocessImpl

int32_t CrowdCountProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& outBufs,
    std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PostprocessImpl;
    LOG(INFO) << "====== 开始人群计数后处理 ======";
    auto cfg = ReadCfgFile("../data/cfg.txt");
    std::string outputDir = cfg["save_result_dir"];

    PostCfg postCfg;
    postCfg.threshold = std::stof(cfg["threshold"]);
    postCfg.saveBin = cfg["save_result_bin"];
    postCfg.densityMapDir = cfg["save_density_maps_dir"];
    postCfg.txtDir = outputDir + "/txt";

    // 创建输出目录结构
    if (!outputDir.empty()) {
        if (!CreateDirectoryRecursive(outputDir)) {
            LOG(ERROR) << "创建输出目录失败: " << outputDir;
            return FAILED;
        }
        if (!postCfg.saveBin.empty() && !CreateDirectoryRecursive(postCfg.saveBin)) {
            LOG(ERROR) << "创建原始输出bin目录失败: " << postCfg.saveBin;
            return FAILED;
        }
        if (!postCfg.densityMapDir.empty() && !CreateDirectoryRecursive(postCfg.densityMapDir)) {
            LOG(ERROR) << "创建密度图目录失败: " << postCfg.densityMapDir;
            return FAILED;
        }
        if (!CreateDirectoryRecursive(postCfg.txtDir)) {
            LOG(ERROR) << "创建TXT计数目录失败: " << postCfg.txtDir;
            return FAILED;
        }
    }

    // 处理每个图像
    for (size_t imgIdx = 0; imgIdx < fileList.size(); ++imgIdx) {
        ProcessSingleResult(fileList[imgIdx], outBufs[imgIdx], postCfg);
    }

    LOG(INFO) << "所有后处理结果已保存至: " << outputDir;
    LOG(INFO) << "计数TXT文件已保存至: " << postCfg.txtDir;
    LOG(INFO) << "====== 人群计数后处理完成 ======";
    return SUCCESS;
}

int32_t CrowdCountProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t CrowdCountProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

}  // namespace Infer

