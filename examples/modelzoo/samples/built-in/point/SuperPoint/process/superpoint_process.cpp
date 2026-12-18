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

#include <fstream>
#include <algorithm>
#include <cstring>
#include <sys/stat.h>
#include <sys/types.h>
#include "superpoint_utils.h"
#include "log.h"
#include "superpoint_process.h"

namespace Infer {

constexpr int BYTE_BIT_NUM = 8;
constexpr int K_SIZE_OUTPUT0 = 1 * 65 * 30 * 40;
constexpr int K_SIZE_OUTPUT1 = 1 * 256 * 30 * 40;
constexpr int K_OUTPUT_NUM = 2;
constexpr double K_PIXEL_MAX_VALUE = 255.0;
constexpr mode_t K_DIR_MODE = S_IRWXU | S_IRWXG | S_IRWXO;
constexpr size_t K_PRINT_COUNT = 5;
constexpr size_t K_DESC_PRINT_NUM = 3;

    cv::Mat SuperPointProcess::HwcToChw(const cv::Mat &grayImg)
    {
        // 输入为单通道灰度图，展平为 1xHxW 的 CHW 格式
        int height = grayImg.rows;
        int width = grayImg.cols;
        cv::Mat output(1, height * width, grayImg.type());
        grayImg.reshape(1, 1).copyTo(output);
        return output.reshape(1, 1);
    }

    cv::Mat SuperPointProcess::PreprocessSingleImage(const std::string& imgPath, int targetH, int targetW)
    {
        // 直接按灰度解码，避免先分配 6240x4160 的 BGR 整图。
        // 裁剪仍用原来的 max scale 左上角区域，再缩放到 240x320 并归一化。
        cv::Mat img = cv::imread(imgPath, cv::IMREAD_GRAYSCALE);
        if (img.empty()) {
            LOG(ERROR) << "Failed to load image: " << imgPath;
            return cv::Mat();
        }
        double scaleW = static_cast<double>(targetW) / img.cols;
        double scaleH = static_cast<double>(targetH) / img.rows;
        double scale = std::max(scaleW, scaleH);
        int cropHeight = 0;
        int cropWidth = 0;
        if (scale > 0.0) {
            cropHeight = static_cast<int>(targetH / scale);
            cropWidth = static_cast<int>(targetW / scale);
        } else {
            LOG(ERROR) << "Invalid image size: " << imgPath;
            return cv::Mat();
        }
        cropWidth = std::min(cropWidth, img.cols);
        cropHeight = std::min(cropHeight, img.rows);
        cv::Rect cropRect(0, 0, cropWidth, cropHeight);
        cv::Mat resized;
        cv::resize(img(cropRect), resized, cv::Size(targetW, targetH), 0, 0, cv::INTER_AREA);
        img.release();
        resized.convertTo(resized, CV_32FC1, 1.0 / static_cast<double>(K_PIXEL_MAX_VALUE));
        return HwcToChw(resized);
    }

    bool SuperPointProcess::CopyMatToTensorBuf(const cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf)
    {
        if (desc.defaultStride == 0) {
            desc.defaultStride = desc.dims[desc.dimCount - 1] * desc.typeSize / BYTE_BIT_NUM;
            inBuf.stride = desc.defaultStride;
        }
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
                return false;
            }
            std::copy_n(srcPtr, width, destPtr);
        }
        return true;
    }

    int32_t SuperPointProcess::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<SuperPointParam&>(tmp);

        for (size_t i = 0; i < fileList.size(); ++i) {
            cv::Mat image = PreprocessSingleImage(fileList[i], cfgParam.inputHeight, cfgParam.inputWidth);
            if (image.empty()) {
                LOG(ERROR) << "fail to preprocess " << fileList[i];
                return FAILED;
            }
            if (!CopyMatToTensorBuf(image, inDescs[i], inBufs[i])) {
                LOG(ERROR) << "fail to copy data to tensor buf";
                return FAILED;
            }
        }
        LOG(INFO) << "PreProcessing completed successfully!";
        return SUCCESS;
    }

    static bool EnsureDir(const std::string& path)
    {
        struct stat info;
        if (stat(path.c_str(), &info) != 0) {
            if (mkdir(path.c_str(), K_DIR_MODE) != 0 && errno != EEXIST) {
                return false;
            }
        }
        return true;
    }

    static bool CreateDirRecursive(const std::string& path)
    {
        size_t pos = 0;
        std::string cur;
        while ((pos = path.find('/', pos)) != std::string::npos) {
            cur = path.substr(0, pos++);
            if (!cur.empty() && !EnsureDir(cur)) {
                return false;
            }
        }
        return EnsureDir(path);
    }

    bool SuperPointProcess::SaveOutBufs(std::vector<TensorBuf>& outBufs, const std::string& dir,
        const std::string& outputName)
    {
        if (!CreateDirRecursive(dir)) {
            LOG(ERROR) << "fail to create dir: " << dir;
            return false;
        }
        for (size_t i = 0; i < outBufs.size(); i++) {
            std::string outputPath = dir + "/" + outputName + "_" + std::to_string(i) + ".bin";
            std::ofstream file(outputPath, std::ios::out | std::ios::binary);
            if (!file.is_open()) {
                LOG(ERROR) << "fail to open file for write: " << outputPath;
                return false;
            }
            float *data = static_cast<float *>(outBufs[i].GetRawPtr());
            file.write(reinterpret_cast<const char *>(data), outBufs[i].size);
            file.close();
            LOG(INFO) << "save outBufs[" << i << "] success " << outputPath;
        }
        return true;
    }

    int32_t SuperPointProcess::PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
    {
        std::any &tmp = param->get();
        auto &cfgParam = std::any_cast<SuperPointParam&>(tmp);

        size_t sizeOut0 = K_SIZE_OUTPUT0 * sizeof(float);
        size_t sizeOut1 = K_SIZE_OUTPUT1 * sizeof(float);
        if (tensorBufs.size() != K_OUTPUT_NUM || tensorBufs[0].size != sizeOut0 || tensorBufs[1].size != sizeOut1) {
            LOG(ERROR) << "model output is invalid";
            return FAILED;
        }

        float *data0 = static_cast<float *>(tensorBufs[0].GetRawPtr());
        std::vector<float> out0(data0, data0 + tensorBufs[0].size / sizeof(float));
        float *data1 = static_cast<float *>(tensorBufs[1].GetRawPtr());
        std::vector<float> out1(data1, data1 + tensorBufs[1].size / sizeof(float));

        // 输出文件名：子目录_文件名（与 Python 精度评估的 result_path 对应）
        std::string gtPath = fileList[0];
        size_t start = gtPath.find_last_of("/");
        size_t end = gtPath.find_last_of(".");
        std::string tmpName = gtPath.substr(0, start);
        size_t tmpStart = tmpName.find_last_of("/");
        std::string subName = tmpName.substr(tmpStart + 1);
        std::string outputName = subName + "_" + ExtractFilename(fileList[0]);
        LOG(INFO) << "execute outputName path ==========  " << outputName << " success";

        if (!cfgParam.saveBin.empty()) {
            if (!SaveOutBufs(tensorBufs, cfgParam.saveBin, outputName)) {
                return FAILED;
            }
        }

        std::vector<KeyPoint> keypoints = ProcessKeypoints(out0, out1);
        LOG(INFO) << "解析完成，共检测到 " << keypoints.size() << " 个关键点";
        for (size_t i = 0; i < std::min<size_t>(K_PRINT_COUNT, keypoints.size()); ++i) {
            const auto &kp = keypoints[i];
            LOG(INFO) << "关键点 " << (i + 1) << ":";
            LOG(INFO) << "  位置: (" << kp.x << ", " << kp.y << ")";
            LOG(INFO) << "  置信度: " << kp.score;
            std::string descStr;
            for (size_t d = 0; d < std::min(K_DESC_PRINT_NUM, kp.descriptor.size()); ++d) {
                descStr += std::to_string(kp.descriptor[d]) + ",";
            }
            LOG(INFO) << "  特征向量前" << K_DESC_PRINT_NUM << "个值: " << descStr
                << "特征向量长度：" << kp.descriptor.size();
        }

        if (!cfgParam.saveJpg.empty()) {
            if (!CreateDirRecursive(cfgParam.saveJpg)) {
                LOG(ERROR) << "fail to create dir: " << cfgParam.saveJpg;
                return FAILED;
            }
            std::string jpgOutputPath = cfgParam.saveJpg + "/" + outputName + "_draw_keypoints.jpg";
            VisualizeKeypoints(keypoints, fileList[0], jpgOutputPath);
            LOG(INFO) << "execute jpg path ==========  " << jpgOutputPath << " success";
        }

        LOG(INFO) << "dump final data success " << fileList[0];
        return SUCCESS;
    }

    int32_t SuperPointProcess::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

    int32_t SuperPointProcess::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param)
    {
        LOG(ERROR) << "NOT Implemented!";
        return FAILED;
    }

}
