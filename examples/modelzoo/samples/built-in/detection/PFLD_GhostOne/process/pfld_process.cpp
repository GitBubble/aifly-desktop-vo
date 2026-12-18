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

#include "pfld_process.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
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
constexpr int DEFAULT_TARGET_WIDTH = 112;
constexpr int DEFAULT_TARGET_HEIGHT = 112;
constexpr int BATCH_SIZE = 1;
constexpr int CHANNEL_NUM = 3;
constexpr float PIXEL_MAX_VALUE = 255.0f;
// PFLD_GhostOne 训练/推理时使用 Normalize(mean=0.5, std=0.5)，
// 即先把像素缩放到 [0,1]，再按 (x - 0.5) / 0.5 映射到 [-1,1]。
// 注意：这一点与原始 PFLD（仅缩放到 [0,1]）不同，务必保持一致，否则精度会下降。
constexpr float NORM_MEAN = 0.5f;
constexpr float NORM_STD = 0.5f;
constexpr int BYTE_BIT_NUM = 8;
constexpr int FILE_PERMISSION = 0755;

/**
 * @brief 图像预处理（缩放+归一化到 [-1,1]）
 * @param img 输入图像
 * @param targetWidth 目标宽度
 * @param targetHeight 目标高度
 * @return 预处理后的图像（CV_32FC3）
 */
static cv::Mat PreprocessImage(const cv::Mat& img, int targetWidth, int targetHeight)
{
    // 调整尺寸
    cv::Mat imgResized;
    cv::resize(img, imgResized, cv::Size(targetWidth, targetHeight), 0, 0, cv::INTER_LINEAR);

    // 归一化到 [0, 1]
    cv::Mat imgNorm;
    imgResized.convertTo(imgNorm, CV_32FC3, 1.0f / PIXEL_MAX_VALUE);

    // 映射到 [-1, 1]：(x - mean) / std
    imgNorm = (imgNorm - cv::Scalar(NORM_MEAN, NORM_MEAN, NORM_MEAN)) / NORM_STD;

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
 * @brief 添加批次维度（CHW->NCHW）
 * @param chwImg CHW格式图像
 * @return NCHW格式图像（批次大小为1）
 */
static cv::Mat AddBatchDimension(const cv::Mat& chwImg)
{
    CV_Assert(!chwImg.empty() && chwImg.rows == CHANNEL_NUM);
    int height = chwImg.cols / DEFAULT_TARGET_WIDTH;
    int width = DEFAULT_TARGET_WIDTH;

    cv::Mat nchwMat(BATCH_SIZE, CHANNEL_NUM * height * width, CV_32F);
    std::copy_n(chwImg.data, CHANNEL_NUM * height * width * sizeof(float), nchwMat.data);
    return nchwMat;
}

/**
 * @brief 将图像数据写入张量缓冲区
 * @param nchwImg NCHW格式图像
 * @param desc 张量描述符
 * @param inBuf 输入张量缓冲区
 * @return 处理结果
 */
static Result WriteImageToTensorBuf(const cv::Mat& nchwImg, TensorDesc& desc, TensorBuf& inBuf)
{
    LOG(INFO) << "WriteImageToTensorBuf: desc.dimCount " << desc.dimCount;
    const float* srcData = nchwImg.ptr<float>();

    // for dlite
    if (desc.defaultStride == 0) {
        // 计算数据量
        size_t dataCount = nchwImg.total();

        // 转换为FP16
        std::vector<uint16_t> fp16Data(dataCount);
        for (size_t i = 0; i < dataCount; ++i) {
            fp16Data[i] = FloatToHalf(srcData[i]);
        }

        std::copy_n(fp16Data.data(), desc.defaultSize / sizeof(uint16_t),
            static_cast<uint16_t*>(inBuf.GetRawPtr()));
        return SUCCESS;
    }

    // for dpico
    int64_t loopTimes = 1;
    for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
        loopTimes *= desc.dims[loop];
    }

    int64_t width = desc.dims[desc.dimCount - 1];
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

/**
 * @brief 保存预处理bin文件并设置访问权限
 * @param nchwImg NCHW格式图像
 * @param saveBin 保存目录
 * @param fileName 文件名（不含扩展名）
 */
static void SavePreprocessBin(const cv::Mat& nchwImg, const std::string& saveBin, const std::string& fileName)
{
    std::string binPath = saveBin + "/" + fileName + ".bin";
    std::ofstream binFile(binPath, std::ios::binary);
    if (!binFile.is_open()) {
        LOG(WARNING) << "Failed to open bin file: " << binPath;
        return;
    }
    size_t dataSize = BATCH_SIZE * CHANNEL_NUM * DEFAULT_TARGET_HEIGHT * DEFAULT_TARGET_WIDTH * sizeof(float);
    binFile << ToByteString(nchwImg.data, dataSize);
    binFile.close();

    if (chmod(binPath.c_str(), FILE_PERMISSION) != 0) {
        LOG(WARNING) << "Failed to set permissions for: " << binPath;
    }
    LOG(INFO) << "Saved preprocess bin: " << binPath;
}

}  // namespace PreprocessImpl

int32_t PFLDProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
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
        std::string fileName = imgPath.substr(start + 1, end - start - 1);

        // 读取图像
        cv::Mat img = cv::imread(imgPath);
        if (img.empty()) {
            LOG(ERROR) << "Read image failed: " << imgPath;
            continue;
        }

        // 预处理图像（缩放 + 归一化到 [-1,1]）
        cv::Mat processedImg = PreprocessImage(img, DEFAULT_TARGET_WIDTH, DEFAULT_TARGET_HEIGHT);

        // 转换通道格式
        cv::Mat chwImg = HwcToChw(processedImg);

        // 添加批次维度
        cv::Mat nchwImg = AddBatchDimension(chwImg);
        if (!nchwImg.isContinuous()) {
            nchwImg = nchwImg.clone();
        }

        // 填充张量缓冲区
        if (WriteImageToTensorBuf(nchwImg, tensorDescs[i], tensorBufs[i]) != SUCCESS) {
            LOG(ERROR) << "Failed to fill tensor buffer for: " << imgPath;
            continue;
        }

        // 保存预处理结果
        if (!saveBin.empty()) {
            SavePreprocessBin(nchwImg, saveBin, fileName);
        }
    }

    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

namespace PostprocessImpl {
// 常量定义
constexpr int DEFAULT_TARGET_WIDTH = 112;
constexpr int DEFAULT_TARGET_HEIGHT = 112;
constexpr int COORDINATE_DIMENSION = 2;
constexpr int FLOAT_PRECISION = 6;
constexpr int BYTE_BIT_NUM = 8;
constexpr int FP16_BIT_NUM = 16;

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
 * @brief 解码 landmarks 并缩放到目标尺寸
 * @param preds 推理输出数据
 * @param pointCount 关键点个数
 * @param targetWidth 目标宽度
 * @param targetHeight 目标高度
 * @return 解码后的关键点坐标
 */
std::vector<std::pair<float, float>> DecodeLandmarks(const float* preds,
    size_t pointCount,
    int targetWidth,
    int targetHeight)
{
    std::vector<std::pair<float, float>> landmarks;

    for (size_t i = 0; i < pointCount; ++i) {
        float x = preds[COORDINATE_DIMENSION * i] * targetWidth;
        float y = preds[COORDINATE_DIMENSION * i + 1] * targetHeight;
        landmarks.emplace_back(x, y);
    }

    return landmarks;
}

/**
 * @brief 保存关键点坐标到TXT文件
 * @param landmarks 关键点坐标
 * @param txtPath 保存路径
 * @return 是否保存成功
 */
bool SaveLandmarksToTxt(const std::vector<std::pair<float, float>>& landmarks,
    const std::string& txtPath)
{
    std::ofstream txtFile(txtPath);
    if (!txtFile.is_open()) {
        LOG(ERROR) << "Open txt file failed: " << txtPath;
        return false;
    }

    for (const auto& point : landmarks) {
        txtFile.precision(FLOAT_PRECISION);
        txtFile << std::fixed << point.first << " " << point.second << "\n";
    }

    txtFile.close();
    return true;
}

/**
 * @brief PFLD后处理输出配置
 */
struct PostCfg {
    std::string saveBin;
    std::string outputTxtDir;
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
 * @brief 将输出缓冲区数据转换为FP32
 * @param outBuf 输出张量缓冲区
 * @param outDesc 输出张量描述符
 * @param preds 转换后的FP32数据
 * @return 成功返回true，数据非法返回false
 */
static bool ConvertToFp32(TensorBuf& outBuf, TensorDesc& outDesc, std::vector<float>& preds)
{
    size_t dataSize = outBuf.size;
    size_t typeSize = outDesc.typeSize; // 16 or 32 bit
    if (dataSize == 0 || outBuf.data.get() == nullptr) {
        LOG(ERROR) << "Invalid output data, size: " << dataSize;
        return false;
    }
    if (typeSize == 0 || typeSize % BYTE_BIT_NUM != 0) {
        LOG(ERROR) << "Invalid output typeSize: " << typeSize;
        return false;
    }
    size_t floatCount = dataSize / (typeSize / BYTE_BIT_NUM); // 98 points, 196 num
    LOG(INFO) << "输出数据: dataSize=" << dataSize << " typeSize=" << typeSize
              << " floatCount=" << floatCount;

    preds.resize(floatCount);
    if (typeSize == FP16_BIT_NUM) {
        const uint16_t* fp16Preds = static_cast<const uint16_t*>(outBuf.data.get());
        for (size_t i = 0; i < floatCount; ++i) {
            preds[i] = HalfToFloat(fp16Preds[i]);
        }
        return true;
    }

    const float* fp32Preds = static_cast<const float*>(outBuf.data.get());
    for (size_t i = 0; i < floatCount; ++i) {
        preds[i] = fp32Preds[i];
    }
    return true;
}

/**
 * @brief 处理单张图像的后处理结果（保存bin并输出关键点）
 * @param imgPath 原图路径
 * @param outBuf 该图对应的输出张量缓冲区
 * @param outDesc 该图对应的输出张量描述符
 * @param cfg 后处理输出配置
 * @return 成功返回true，数据异常返回false
 */
static bool ProcessSingleResult(const std::string& imgPath, TensorBuf& outBuf, TensorDesc& outDesc,
    const PostCfg& cfg)
{
    std::string fileName = GetFileName(imgPath);
    LOG(INFO) << "Processing file: " << fileName;

    if (!cfg.saveBin.empty()) {
        SaveRawOutputBin(cfg.saveBin, fileName, outBuf);
    }

    // 获取推理结果数据并转换为FP32
    std::vector<float> preds;
    if (!ConvertToFp32(outBuf, outDesc, preds)) {
        LOG(ERROR) << "Invalid output data for: " << fileName;
        return false;
    }

    // 解码关键点时使用FP32数据
    size_t pointCount = preds.size() / COORDINATE_DIMENSION;
    auto landmarks = DecodeLandmarks(preds.data(), pointCount, DEFAULT_TARGET_WIDTH, DEFAULT_TARGET_HEIGHT);
    if (landmarks.empty()) {
        LOG(WARNING) << "No landmarks detected for: " << fileName;
        return false;
    }

    std::string txtPath = cfg.outputTxtDir + "/" + fileName + ".txt";
    if (SaveLandmarksToTxt(landmarks, txtPath)) {
        LOG(INFO) << "Saved landmarks to: " << txtPath;
    } else {
        LOG(WARNING) << "Failed to save landmarks to: " << txtPath;
    }
    return true;
}
}  // namespace PostprocessImpl

int32_t PFLDProcess::PostProcess(std::vector<std::string>& fileList,
    std::vector<TensorBuf>& outBufs,
    std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PostprocessImpl;
    LOG(INFO) << "====== Start PFLD_GhostOne postprocessing ======";
    auto cfg = ReadCfgFile("../data/cfg.txt");

    PostCfg postCfg;
    postCfg.outputTxtDir = cfg["save_result_txt"];
    postCfg.saveBin = cfg["save_result_bin"];

    // 创建输出目录
    if (!postCfg.outputTxtDir.empty() && !CreateDirectoryRecursive(postCfg.outputTxtDir)) {
        LOG(ERROR) << "Create output txt directory failed: " << postCfg.outputTxtDir;
        return FAILED;
    }
    if (!postCfg.saveBin.empty() && !CreateDirectoryRecursive(postCfg.saveBin)) {
        LOG(ERROR) << "创建原始输出bin目录失败: " << postCfg.saveBin;
        return FAILED;
    }

    // 处理每个图像结果。
    // 注意：Model::Infer 传入的 outBufs 仅包含模型输出（不含输入占位），
    //       其大小等于 mdl_->GetOutTensorNum()。
    // PFLD_GhostOne 为【单输出】模型（输出 1x196），故每张图的结果取 outBufs[0]。
    if (outBufs.empty() || outDescs.empty()) {
        LOG(ERROR) << "输出张量为空，无法进行后处理";
        return FAILED;
    }
    LOG(INFO) << "模型输出张量个数: " << outBufs.size();
    for (size_t imgIdx = 0; imgIdx < fileList.size(); ++imgIdx) {
        ProcessSingleResult(fileList[imgIdx], outBufs[0], outDescs[0], postCfg);
    }

    LOG(INFO) << "====== PFLD_GhostOne postprocessing completed ======";
    return SUCCESS;
}

int32_t PFLDProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t PFLDProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}
}  // namespace Infer
