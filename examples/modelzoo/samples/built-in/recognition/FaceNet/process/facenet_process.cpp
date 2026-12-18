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

#include "facenet_process.h"
#include <algorithm>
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
    constexpr int TARGET_WIDTH = 160;
    constexpr int TARGET_HEIGHT = 160;
    constexpr int CHANNEL_NUM = 3;
    constexpr int BYTE_BIT_NUM = 8;
    constexpr float PIXEL_MAX_VALUE = 255.0f;
    constexpr float STANDARDIZATION_MEAN = 127.5f;
    constexpr float STANDARDIZATION_SCALE = 128.0f;
    constexpr int FILE_PERMISSION = 0755;

    /**
     * 预处理图像： resize和标准化
     */
    static cv::Mat PreprocessImage(const cv::Mat& img)
    {
        // 调整尺寸
        cv::Mat imgResized;
        cv::resize(img, imgResized, cv::Size(TARGET_WIDTH, TARGET_HEIGHT), 0, 0, cv::INTER_LINEAR);

        // 转换为浮点型并标准化 (x - 127.5) / 128.0
        cv::Mat imgNorm;
        imgResized.convertTo(imgNorm, CV_32FC3);
        imgNorm = (imgNorm - STANDARDIZATION_MEAN) / STANDARDIZATION_SCALE;

        return imgNorm;
    }

    /**
     * 将HWC格式转换为CHW格式
     */
    static cv::Mat HwcToChw(const cv::Mat& hwcImg)
    {
        CV_Assert(!hwcImg.empty() && hwcImg.channels() == CHANNEL_NUM);
        std::vector<cv::Mat> channels;
        cv::split(hwcImg, channels);

        cv::Mat chwMat(CHANNEL_NUM, hwcImg.rows * hwcImg.cols, CV_32F);

        for (int channelIdx = 0; channelIdx < CHANNEL_NUM; ++channelIdx) {
            cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
            flatChannel.convertTo(flatChannel, CV_32F);
            flatChannel.copyTo(chwMat.row(channelIdx));
        }

        return chwMat;
    }

    /**
     * 将处理后的图像数据写入Tensor缓冲区
     */
    static Result ReadImageToTensorBuf(const cv::Mat& chwImg, TensorDesc& desc, TensorBuf& inBuf)
    {
        LOG(INFO) << "Read image to tensor buffer, dim count: " << desc.dimCount;
        const float* srcData = chwImg.ptr<float>();

        // for dlite
        if (desc.defaultStride == 0) {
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
        }

        // for dpico, 对齐存储处理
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
                LOG(ERROR) << "Null pointer detected in tensor buffer copy";
                return FAILED;
            }

            std::copy_n(srcPtr, width * dataSize / sizeof(float), destPtr);
        }
        return SUCCESS;
    }

    /**
     * 保存预处理bin文件并设置访问权限
     * @param chwImg CHW格式图像
     * @param saveBinDir 保存目录
     * @param fileName 文件名（不含扩展名）
     */
    static void SavePreprocessBin(const cv::Mat& chwImg, const std::string& saveBinDir,
        const std::string& fileName)
    {
        std::string binPath = saveBinDir + "/" + fileName + ".bin";
        std::ofstream binFile(binPath, std::ios::binary);
        if (!binFile.is_open()) {
            LOG(WARNING) << "Open bin file failed: " << binPath;
            return;
        }
        size_t dataSize = TARGET_WIDTH * TARGET_HEIGHT * CHANNEL_NUM * sizeof(float);
        binFile << ToByteString(chwImg.data, dataSize);
        binFile.close();

        if (chmod(binPath.c_str(), FILE_PERMISSION) != 0) {
            LOG(WARNING) << "Set permissions failed for: " << binPath;
        }
        LOG(INFO) << "Saved preprocess bin: " << binPath;
    }

    /**
     * 人脸网络预处理主函数
     */
}  // namespace PreprocessImpl

int32_t FaceNetProcess::PreProcess(std::vector<std::string>& fileList,
    std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PreprocessImpl;
    LOG(INFO) << "====== Start FaceNet preprocessing ======";

    auto cfg = ReadCfgFile("../data/cfg.txt");
    std::string saveBinDir = cfg["save_preprocess_bin"];

    // 创建保存目录
    if (!saveBinDir.empty() && !CreateDirectoryRecursive(saveBinDir)) {
        LOG(ERROR) << "Create preprocess bin directory failed: " << saveBinDir;
        return FAILED;
    }

    LOG(INFO) << "Start processing " << fileList.size() << " images";

    for (size_t i = 0; i < fileList.size(); ++i) {
        std::string imgPath = fileList[i];
        LOG(INFO) << "Processing image: " << imgPath;

        // 提取文件名（不含扩展名）
        size_t lastSep = imgPath.find_last_of("/");
        size_t lastDot = imgPath.find_last_of(".");
        std::string fileName = imgPath.substr(lastSep + 1, lastDot - lastSep - 1);

        // 读取图像（假设为RGB格式）
        cv::Mat img = cv::imread(imgPath);
        if (img.empty()) {
            LOG(ERROR) << "Read image failed: " << imgPath;
            continue;
        }

        // 转换为RGB格式（OpenCV默认读取为BGR）
        cv::Mat imgRgb;
        cv::cvtColor(img, imgRgb, cv::COLOR_BGR2RGB);

        // 预处理图像
        cv::Mat processedImg = PreprocessImage(imgRgb);

        // 转换为CHW格式
        cv::Mat chwImg = HwcToChw(processedImg);
        if (!chwImg.isContinuous()) {
            chwImg = chwImg.clone();
        }

        // 填充tensor缓冲区
        if (ReadImageToTensorBuf(chwImg, tensorDescs[i], tensorBufs[i]) != SUCCESS) {
            LOG(ERROR) << "Fill tensor buffer failed for: " << imgPath;
            continue;
        }

        // 保存预处理结果
        if (!saveBinDir.empty()) {
            SavePreprocessBin(chwImg, saveBinDir, fileName);
        }
    }

    LOG(INFO) << "FaceNet preprocessing completed successfully";
    return SUCCESS;
}

namespace PostprocessImpl {
    // 常量定义
    constexpr int FEATURE_DIMENSION = 512;
    constexpr size_t FLOAT_SIZE = sizeof(float);
    constexpr int BYTE_BIT_NUM = 8;
    constexpr int FP16_BIT_NUM = 16;

    std::string GetFileName(const std::string& path)
    {
        size_t sep = path.find_last_of("/\\");
        size_t start = (sep == std::string::npos) ? 0 : sep + 1;
        size_t end = path.find_last_of(".");
        return (end == std::string::npos || end <= start) ? path.substr(start) : path.substr(start, end - start);
    }

    /**
     * 直接从特征数据保存txt文件
     */
    bool FeaturesToTxt(const float* features, const std::string& txtPath)
    {
        try {
            std::ofstream txtFile(txtPath);
            if (!txtFile.is_open()) {
                LOG(ERROR) << "Open txt file failed: " << txtPath;
                return false;
            }

            for (size_t i = 0; i < FEATURE_DIMENSION; ++i) {
                if (i > 0) {
                    txtFile << " ";
                }
                txtFile << features[i];
            }

            return true;
        } catch (const std::exception& e) {
            LOG(ERROR) << "Save txt file failed: " << txtPath << ", error: " << e.what();
            return false;
        }
    }

    /**
     * 人脸网络后处理输出配置
     */
    struct PostCfg {
        std::string saveBinDir;
        std::string outputTxtDir;
    };

    /**
     * 保存模型原始输出bin
     * @param saveBinDir 保存目录
     * @param fileName 文件名（不含扩展名）
     * @param outBuf 输出张量缓冲区
     */
    static void SaveRawOutputBin(const std::string& saveBinDir, const std::string& fileName, TensorBuf& outBuf)
    {
        std::string binPath = saveBinDir + "/" + fileName + "_output.bin";
        std::ofstream binFile(binPath, std::ios::binary);
        if (!binFile.is_open()) {
            LOG(WARNING) << "Save raw output bin failed: " << binPath;
            return;
        }
        binFile << ToByteString(outBuf.data.get(), outBuf.size);
        binFile.close();
        LOG(INFO) << "Saved raw output bin to: " << binPath;
    }

    /**
     * 获取FP32格式的特征数据
     * @param outBuf 输出张量缓冲区
     * @param outDesc 输出张量描述符
     * @param preds FP16转换时的临时缓存
     * @param featureData 输出的特征数据地址
     * @return 成功返回true，数据非法返回false
     */
    static bool GetFeatureData(TensorBuf& outBuf, TensorDesc& outDesc, std::vector<float>& preds,
        const float** featureData)
    {
        size_t dataSize = outBuf.size;
        size_t typeSize = outDesc.typeSize; // 16 or 32 bit
        if (dataSize == 0 || outBuf.data.get() == nullptr) {
            LOG(ERROR) << "Invalid output data, size: " << dataSize;
            return false;
        }

        if (typeSize == FP16_BIT_NUM) {
            size_t floatCount = dataSize / (typeSize / BYTE_BIT_NUM);
            const uint16_t* fp16Preds = static_cast<const uint16_t*>(outBuf.data.get());
            preds.resize(floatCount);
            for (size_t i = 0; i < floatCount; ++i) {
                preds[i] = HalfToFloat(fp16Preds[i]);
            }
            *featureData = preds.data();
            return true;
        }

        *featureData = static_cast<const float*>(outBuf.data.get());
        return true;
    }

    /**
     * 处理单张图像的后处理结果（保存bin与特征txt）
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

        // 保存原始输出bin（保持原有配置支持：配置为空则不保存）
        if (!cfg.saveBinDir.empty()) {
            SaveRawOutputBin(cfg.saveBinDir, fileName, outBuf);
        }

        std::vector<float> preds;
        const float* featureData = nullptr;
        if (!GetFeatureData(outBuf, outDesc, preds, &featureData)) {
            LOG(ERROR) << "Invalid output data for: " << fileName;
            return false;
        }

        std::string txtPath = cfg.outputTxtDir + "/" + fileName + ".txt";
        if (FeaturesToTxt(featureData, txtPath)) {
            LOG(INFO) << "Saved feature vector to txt: " << txtPath;
        } else {
            LOG(WARNING) << "Save feature vector to txt failed: " << txtPath;
        }
        return true;
    }

    /**
     * 人脸网络后处理主函数
     */
}  // namespace PostprocessImpl

int32_t FaceNetProcess::PostProcess(std::vector<std::string>& fileList,
    std::vector<TensorBuf>& outBufs,
    std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PostprocessImpl;
    LOG(INFO) << "====== Start FaceNet postprocessing ======";
    if (outBufs.size() != 1 || fileList.size() != 1) {
        LOG(ERROR) << "size error: outBufs.size()=" << outBufs.size() << ", fileList.size()=" << fileList.size();
        return FAILED;
    }

    auto cfg = ReadCfgFile("../data/cfg.txt");

    PostCfg postCfg;
    postCfg.outputTxtDir = cfg["save_result_txt"];
    postCfg.saveBinDir = cfg["save_result_bin"];

    // 创建输出目录
    if (!CreateDirectoryRecursive(postCfg.outputTxtDir)) {
        LOG(ERROR) << "Create output txt directory failed: " << postCfg.outputTxtDir;
        return FAILED;
    }

    if (!postCfg.saveBinDir.empty() && !CreateDirectoryRecursive(postCfg.saveBinDir)) {
        LOG(ERROR) << "Create result bin directory failed: " << postCfg.saveBinDir;
        return FAILED;
    }

    size_t idx = 0;
    if (!ProcessSingleResult(fileList[idx], outBufs[idx], outDescs[idx], postCfg)) {
        return FAILED;
    }

    LOG(INFO) << "====== FaceNet postprocessing completed ======";
    return SUCCESS;
}

int32_t FaceNetProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t FaceNetProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}
}  // namespace Infer

