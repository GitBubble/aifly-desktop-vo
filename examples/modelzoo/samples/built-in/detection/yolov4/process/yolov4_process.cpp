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

#include "yolov4_process.h"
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
    constexpr int BYTE_BIT_NUM = 8;
    constexpr int FP16_BIT_NUM = 16;
    constexpr int FP32_BIT_NUM = 32;
    constexpr int CHANNEL_NUM = 3;
    constexpr int BORDER_FILL_VALUE = 114;
    constexpr int FILE_PERMISSION = 0755;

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
    static cv::Mat Letterbox(const cv::Mat& img, const cv::Size& target_size, bool scaleup)
    {
        cv::Size shape = img.size();

        double r = std::min(static_cast<double>(target_size.width) / shape.width,
            static_cast<double>(target_size.height) / shape.height);

        LOG(INFO) << "read r: " << r;
        cv::Size unpad(static_cast<int>(std::round(shape.width * r)),
            static_cast<int>(std::round(shape.height * r)));

        LOG(INFO) << "unpad r: " << unpad.width << "  " << unpad.height;
        double w = (target_size.width - unpad.width) / 2.0f;
        double h = (target_size.height - unpad.height) / 2.0f;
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
            cv::BORDER_CONSTANT, cv::Scalar(BORDER_FILL_VALUE, BORDER_FILL_VALUE, BORDER_FILL_VALUE));

        return padded;
    }

    static cv::Mat HwcToChw(const cv::Mat& hwcImg)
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

    /**
     * @brief 前处理配置
     */
    struct PreCfg {
        int imgWidth = 0;
        int imgHeight = 0;
        std::string saveBin;
    };

    /**
     * @brief 保存预处理bin文件并设置访问权限
     * @param chwImg CHW格式图像
     * @param saveBin 保存目录
     * @param outputName 输出文件名
     */
    static void SavePreprocessBin(const cv::Mat& chwImg, const std::string& saveBin, const std::string& outputName)
    {
        std::string binPath = saveBin + "/" + outputName + ".bin";
        std::ofstream binFile(binPath, std::ios::binary);
        if (!binFile.is_open()) {
            LOG(WARNING) << "Failed to open bin file: " << binPath;
            return;
        }
        size_t dataSize = chwImg.total() * sizeof(float);
        binFile << ToByteString(static_cast<const uint8_t*>(chwImg.data), dataSize);
        binFile.close();
        // 设置文件权限
        if (chmod(binPath.c_str(), FILE_PERMISSION) != 0) {
            LOG(WARNING) << "Failed to set permissions for bin file: " << binPath;
        }
        LOG(INFO) << "Saved preprocess bin: " << binPath;
    }

    /**
     * @brief 完成单张图像的前处理与结果保存
     * @param imgPath 图像路径
     * @param cfg 前处理配置
     * @param desc 张量描述符
     * @param inBuf 输入张量缓冲区
     * @return 成功返回true，失败返回false
     */
    static bool ProcessSingleImage(const std::string& imgPath, const PreCfg& cfg, TensorDesc& desc, TensorBuf& inBuf)
    {
        LOG(INFO) << "imgPath: " << imgPath;
        // 提取文件名（不含路径和后缀）
        size_t start = imgPath.find_last_of("/");
        size_t end = imgPath.find_last_of(".");
        std::string outputName = imgPath.substr(start, end - start);

        // 读取图片文件
        cv::Mat im0 = cv::imread(imgPath);
        if (im0.empty()) {
            LOG(ERROR) << "Read image failed: " << imgPath;
            return false;
        }

        // 应用letterbox
        cv::Mat processed = Letterbox(im0, cv::Size(cfg.imgWidth, cfg.imgHeight), false);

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

        ReadImgFileToBuf(chwImg, desc, inBuf);
        LOG(INFO) << "read end: " << imgPath;

        // 保存预处理结果
        if (!cfg.saveBin.empty()) {
            SavePreprocessBin(chwImg, cfg.saveBin, outputName);
        }
        return true;
    }
}  // namespace PreprocessImpl

int32_t Yolov4Process::PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PreprocessImpl;
    // 读取配置文件
    auto cfg = ReadCfgFile("../data/cfg.txt");
    PreCfg preCfg;
    preCfg.imgHeight = std::stoi(cfg["img_height"]);
    preCfg.imgWidth = std::stoi(cfg["img_width"]);
    preCfg.saveBin = cfg["save_preprocess_bin"];
    std::string saveTxt = cfg["save_preprocess_txt"];

    // 创建保存目录
    if (!preCfg.saveBin.empty() && !CreateDirectoryRecursive(preCfg.saveBin)) {
        LOG(ERROR) << "Create preprocess bin dir failed";
        return FAILED;
    }
    if (!saveTxt.empty() && !CreateDirectoryRecursive(saveTxt)) {
        LOG(ERROR) << "Create preprocess txt dir failed";
        return FAILED;
    }

    LOG(INFO) << "Processing " << fileList.size() << " images...";

    // 处理每个图像
    for (size_t i = 0; i < fileList.size(); ++i) {
        if (!ProcessSingleImage(fileList[i], preCfg, tensorDescs[i], tensorBufs[i])) {
            return FAILED;
        }
    }

    LOG(INFO) << "PreProcessing completed successfully!";
    return SUCCESS;
}

namespace PostprocessImpl {
struct BBox {
    float x1, y1, x2, y2, score;
    int classId;
    int cocoClassId;
};

    using namespace std;

    // -------------------------- 模型核心参数 --------------------------
    const vector<int> STRIDES = { 8, 16, 32 };
    const vector<int> ANCHORS = { 12, 16, 19, 36, 40, 28, 36, 75, 76, 55, 72, 146, 142, 110, 192, 243, 459, 401 };
    const vector<vector<int>> MASK_GROUPS = { { 0, 1, 2 }, { 3, 4, 5 }, { 6, 7, 8 } };
    const int CLASS_NUM = 80;
    const int SCALE_SIZE = 3; // 每个输出层锚点数量
    const int OUT_PARM_NUM = 85; // 每个锚点的参数数（4+1+80）
    const int TOTAL_CHANNELS = SCALE_SIZE * OUT_PARM_NUM; // 每个输出层总通道数（3*85=255）
    constexpr int BYTE_BIT_NUM = 8;
    constexpr int FP16_BIT_NUM = 16;
    constexpr int FP32_BIT_NUM = 32;
    constexpr int HALF_DIVISOR = 2;
    constexpr int FLOAT_PRECISION = 6;
    constexpr int OUTPUT_LAYER_NUM = 3;
    constexpr int ANCHOR_COORD_NUM = 2; // 每个锚点的坐标分量数（宽、高）

    // YOLO80到COCO90类别ID映射表
    const vector<int> yolo80_to_coco90 = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
        43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
        62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
        85, 86, 87, 88, 89, 90
    };

    // -------------------------- 工具函数 --------------------------
    string GetFileName(const string& path)
    {
        size_t sep = path.find_last_of("/\\");
        size_t start = (sep == string::npos) ? 0 : sep + 1;
        size_t end = path.find_last_of(".");
        return (end == string::npos || end <= start) ? path.substr(start) : path.substr(start, end - start);
    }

    inline float Sigmod(float a)
    {
        return 1.0f / (1.0f + exp(-a));
    }

    // -------------------------- 核心功能函数 --------------------------
    vector<BBox> BatchedNMS(vector<BBox>& boxes, float iouThres)
    {
        LOG(INFO) << "NMS处理：输入框数量=" << boxes.size() << ", IOU阈值=" << iouThres;
        map<int, vector<BBox>> classBoxes;
        for (const auto& box : boxes) {
            classBoxes[box.classId].push_back(box);
        }

        vector<BBox> nmsResult;
        for (auto& pair : classBoxes) {
            auto& clsBoxes = pair.second;
            // 按置信度降序排序
            sort(clsBoxes.begin(), clsBoxes.end(), [](const BBox& a, const BBox& b) {
                return a.score > b.score;
            });

            // 执行NMS
            vector<bool> keep(clsBoxes.size(), true);
            for (size_t i = 0; i < clsBoxes.size(); ++i) {
                if (!keep[i])
                    continue;
                const auto& box_i = clsBoxes[i];
                for (size_t j = i + 1; j < clsBoxes.size(); ++j) {
                    if (!keep[j])
                        continue;
                    const auto& box_j = clsBoxes[j];

                    // 计算IOU
                    float inter_left = max(box_i.x1, box_j.x1);
                    float inter_top = max(box_i.y1, box_j.y1);
                    float inter_right = min(box_i.x2, box_j.x2);
                    float inter_bottom = min(box_i.y2, box_j.y2);
                    float inter_area = max(0.0f, inter_right - inter_left) * max(0.0f, inter_bottom - inter_top);
                    float area_i = (box_i.x2 - box_i.x1) * (box_i.y2 - box_i.y1);
                    float area_j = (box_j.x2 - box_j.x1) * (box_j.y2 - box_j.y1);
                    float iou = (area_i + area_j - inter_area) > 0 ? inter_area / (area_i + area_j - inter_area) : 0.0f;

                    if (iou > iouThres)
                        keep[j] = false;
                }
            }

            // 保留有效框
            for (size_t i = 0; i < clsBoxes.size(); ++i) {
                if (keep[i])
                    nmsResult.push_back(clsBoxes[i]);
            }
        }
        LOG(INFO) << "NMS处理完成：保留框数量=" << nmsResult.size();
        return nmsResult;
    }

    /**
     * @brief 图像缩放与填充参数
     */
    struct ScalePadParam {
        float scale = 0.0f;
        int padW = 0;
        int padH = 0;
    };

    void CalculateScaleAndPad(int originalH, int originalW, int targetW, int targetH, ScalePadParam& param)
    {
        if (originalW == 0 || originalH == 0) {
            LOG(ERROR) << "Invalid original image size: " << originalW << " x " << originalH;
            return;
        }

        param.scale = min(static_cast<float>(targetW) / originalW, static_cast<float>(targetH) / originalH);
        float newW = originalW * param.scale;
        float newH = originalH * param.scale;
        param.padW = (targetW - static_cast<int>(newW)) / HALF_DIVISOR;
        param.padH = (targetH - static_cast<int>(newH)) / HALF_DIVISOR;
        LOG(INFO) << "图像缩放配置：原始尺寸(" << originalW << "," << originalH
                  << "), 目标尺寸(" << targetW << "," << targetH
                  << "), 缩放=" << param.scale << ", padW=" << param.padW << ", padH=" << param.padH;
    }

    void ScaleBoxes(vector<BBox>& boxes, int originalW, int originalH, const ScalePadParam& param)
    {
        if (param.scale == 0.0f) {
            LOG(ERROR) << "Invalid scale value, skip box scaling";
            return;
        }

        for (auto& box : boxes) {
            // 反向抵消填充和缩放
            box.x1 = (box.x1 - param.padW) / param.scale;
            box.y1 = (box.y1 - param.padH) / param.scale;
            box.x2 = (box.x2 - param.padW) / param.scale;
            box.y2 = (box.y2 - param.padH) / param.scale;

            // 确保坐标在图像范围内
            box.x1 = max(0.0f, min(box.x1, static_cast<float>(originalW - 1)));
            box.y1 = max(0.0f, min(box.y1, static_cast<float>(originalH - 1)));
            box.x2 = max(0.0f, min(box.x2, static_cast<float>(originalW - 1)));
            box.y2 = max(0.0f, min(box.y2, static_cast<float>(originalH - 1)));
        }
        LOG(INFO) << "框坐标缩放完成：共" << boxes.size() << "个框";
    }

    void SortResults(vector<BBox>& results)
    {
        sort(results.begin(), results.end(), [](const BBox& a, const BBox& b) {
            if (a.cocoClassId != b.cocoClassId)
                return a.cocoClassId < b.cocoClassId;
            return a.score > b.score;
        });
    }

    void SaveTxtResults(const vector<BBox>& results, const string& saveDir, const string& fileName)
    {
        string txtPath = saveDir + "/" + fileName + ".txt";
        ofstream txtFile(txtPath);
        if (!txtFile.is_open()) { // 增加文件打开失败的判断
            LOG(ERROR) << "无法打开TXT文件: " << txtPath;
            return;
        }
        txtFile.precision(FLOAT_PRECISION);
        txtFile << fixed;

        for (const auto& box : results) {
            if (box.cocoClassId == -1)
                continue;
            float w = box.x2 - box.x1;
            float h = box.y2 - box.y1;
            txtFile << box.cocoClassId << " " << box.score << " "
                    << box.x1 << " " << box.y1 << " " << w << " " << h << "\n";
        }
        // 显式关闭文件，释放文件句柄
        txtFile.close();
        LOG(INFO) << "结果保存完成：" << txtPath << "（" << results.size() << "个检测框）";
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

    // -------------------------- 内部辅助函数：直接解码原始NCHW数据 --------------------------
    /**
     * @brief 后处理配置
     */
    struct PostCfg {
        string saveBin;
        string saveTxt;
        int imgWidth;
        int imgHeight;
        float confThres;
        float nmsThres;

        PostCfg() noexcept : saveBin(), saveTxt(), imgWidth(0), imgHeight(0), confThres(0.0f), nmsThres(0.0f) {}
    };

    /**
     * @brief 解码上下文：描述当前输出层与锚点的原始数据布局
     */
    struct DecodeCtx {
        const float* rawData = nullptr;
        int gridSize = 0;
        int actualWidth = 0;
        int stride = 0;
        int anchorChannelOffset = 0;
        int anchorW = 0;
        int anchorH = 0;
        float confThres = 0.0f;
    };

    /**
     * @brief 读取原始NCHW数据中指定参数的数值
     * @param ctx 解码上下文
     * @param paramIdx 参数索引（0=tx,1=ty,2=tw,3=th,4=objConf,5~84=类别置信度）
     * @param y 网格行
     * @param x 网格列
     * @return 参数数值
     */
    static float GetRawData(const DecodeCtx& ctx, int paramIdx, int y, int x)
    {
        // 地址 = 通道偏移 + 高度偏移 + 宽度偏移
        int channel = ctx.anchorChannelOffset + paramIdx;
        size_t dataIdx = channel * ctx.gridSize * ctx.actualWidth + y * ctx.actualWidth + x;
        return ctx.rawData[dataIdx];
    }

    /**
     * @brief 解码单个网格单元的候选框
     * @param ctx 解码上下文
     * @param y 网格行
     * @param x 网格列
     * @param boxes 候选框输出集合
     */
    static void DecodeGridCell(const DecodeCtx& ctx, int y, int x, vector<BBox>& boxes)
    {
        // 1. 解码坐标和置信度（直接读取原始数据，无复制）
        float tx = GetRawData(ctx, 0, y, x);
        float ty = GetRawData(ctx, 1, y, x);
        float tw = GetRawData(ctx, 2, y, x);
        float th = GetRawData(ctx, 3, y, x);
        float objConf = Sigmod(GetRawData(ctx, 4, y, x));

        // 2. 计算最高类别置信度
        float maxClsConf = 0.0f;
        int maxClsIdx = 0;
        for (int c = 0; c < CLASS_NUM; ++c) {
            float clsConf = Sigmod(GetRawData(ctx, (OUT_PARM_NUM - CLASS_NUM) + c, y, x));
            if (clsConf > maxClsConf) {
                maxClsConf = clsConf;
                maxClsIdx = c;
            }
        }

        // 3. 过滤低置信度框
        float finalConf = objConf * maxClsConf;
        if (finalConf < ctx.confThres) {
            return;
        }

        // 4. 计算最终坐标（相对于模型输入尺寸）
        float cx = (Sigmod(tx) + x) * ctx.stride;
        float cy = (Sigmod(ty) + y) * ctx.stride;
        float w = exp(tw) * ctx.anchorW;
        float h = exp(th) * ctx.anchorH;

        // 5. 添加候选框
        BBox box;
        box.x1 = cx - w / HALF_DIVISOR;
        box.y1 = cy - h / HALF_DIVISOR;
        box.x2 = cx + w / HALF_DIVISOR;
        box.y2 = cy + h / HALF_DIVISOR;
        box.score = finalConf;
        box.classId = maxClsIdx;
        box.cocoClassId = -1;
        boxes.push_back(box);
    }

    /**
     * @brief 校验输出层数据并填充解码布局（原始数据指针与实际宽度）
     * @param ctx 解码上下文（调用前需填入gridSize）
     * @param buf 输出张量缓冲区
     * @param desc 输出张量描述符
     * @param layerIdx 输出层索引
     * @return 数据合法返回true
     */
    static bool PrepareDecodeCtx(DecodeCtx& ctx, TensorBuf& buf, TensorDesc& desc, int layerIdx)
    {
        size_t totalElements = buf.size / sizeof(float);
        std::vector<float> detectionsPreds;
        ctx.rawData = GetOutDataAsFP32(buf, desc, detectionsPreds);
        if (ctx.rawData == nullptr) {
            LOG(ERROR) << "输出层" << layerIdx << "数据为空";
            return false;
        }

        // 计算原始NCHW数据的实际宽度（可能存在字节对齐的冗余填充）
        // 公式：总元素数 = 通道数（255） * 高度（gridSize） * 实际宽度（actualWidth）
        ctx.actualWidth = static_cast<int>(totalElements / (TOTAL_CHANNELS * ctx.gridSize));
        if (ctx.actualWidth < ctx.gridSize) {
            LOG(ERROR) << "输出层" << layerIdx << "尺寸异常：实际宽度=" << ctx.actualWidth
                       << " < 期望=" << ctx.gridSize;
            return false;
        }
        LOG(INFO) << "输出层" << layerIdx << "配置：网格尺寸=" << ctx.gridSize << "x" << ctx.gridSize
                  << ", 实际宽度=" << ctx.actualWidth << ", 总元素数=" << totalElements;
        return true;
    }

    /**
     * @brief 解码单个输出层的原始NCHW数据为候选框
     * @param buf 输出张量缓冲区
     * @param desc 输出张量描述符
     * @param layerIdx 输出层索引
     * @param cfg 后处理配置
     * @param boxes 候选框输出集合
     * @return 解码成功返回true
     */
    static bool DecodeRawOutputLayer(TensorBuf& buf, TensorDesc& desc, int layerIdx,
        const PostCfg& cfg, vector<BBox>& boxes)
    {
        DecodeCtx ctx;
        ctx.gridSize = cfg.imgWidth / STRIDES[layerIdx];
        ctx.stride = STRIDES[layerIdx];
        ctx.confThres = cfg.confThres;
        if (!PrepareDecodeCtx(ctx, buf, desc, layerIdx)) {
            return false;
        }

        // 获取当前输出层的锚点（根据MASK_GROUPS）
        auto& mask = MASK_GROUPS[layerIdx];
        vector<int> anchors = {
            ANCHORS[mask[0] * ANCHOR_COORD_NUM], ANCHORS[mask[0] * ANCHOR_COORD_NUM + 1],
            ANCHORS[mask[1] * ANCHOR_COORD_NUM], ANCHORS[mask[1] * ANCHOR_COORD_NUM + 1],
            ANCHORS[mask[2] * ANCHOR_COORD_NUM], ANCHORS[mask[2] * ANCHOR_COORD_NUM + 1]
        };

        size_t initialBoxCount = boxes.size();
        // 遍历每个锚点、每个网格，直接读取原始数据解码
        for (int anchorIdx = 0; anchorIdx < SCALE_SIZE; ++anchorIdx) {
            ctx.anchorW = anchors[anchorIdx * ANCHOR_COORD_NUM];
            ctx.anchorH = anchors[anchorIdx * ANCHOR_COORD_NUM + 1];
            // 每个锚点对应的通道起始偏移（锚点0→0~84，锚点1→85~169，锚点2→170~254）
            ctx.anchorChannelOffset = anchorIdx * OUT_PARM_NUM;

            for (int y = 0; y < ctx.gridSize; ++y) { // 遍历网格高度（y轴）
                for (int x = 0; x < ctx.gridSize; ++x) { // 遍历网格宽度（x轴，仅取前gridSize列）
                    DecodeGridCell(ctx, y, x, boxes);
                }
            }
        }

        LOG(INFO) << "输出层" << layerIdx << "解码完成：新增候选框=" << boxes.size() - initialBoxCount;
        return true;
    }

    /**
     * @brief 保存各输出层的原始推理结果
     * @param saveBin 保存目录
     * @param fileName 文件名（不含扩展名）
     * @param outBufs 输出张量缓冲区列表
     */
    static void SaveRawOutputBin(const string& saveBin, const string& fileName, vector<TensorBuf>& outBufs)
    {
        for (size_t i = 0; i < outBufs.size(); ++i) {
            string binPath = saveBin + "/" + fileName + "_output_" + to_string(i) + ".bin";
            std::string buffer = ToByteString(outBufs[i].GetRawPtr(), outBufs[i].size);
            ofstream binFile(binPath, ios::binary);
            if (!binFile.is_open()) {
                LOG(WARNING) << "无法保存原始输出bin至: " << binPath;
                continue;
            }
            binFile << buffer;
            binFile.close();
        }
        LOG(INFO) << "推理结果保存：" << saveBin << "（" << outBufs.size() << "个输出层）";
    }

    /**
     * @brief 处理单张图像的后处理流程（解码、NMS、坐标还原与结果保存）
     * @param imgPath 原图路径
     * @param outBufs 输出张量缓冲区列表
     * @param outDescs 输出张量描述符列表
     * @param cfg 后处理配置
     * @return 成功返回true，异常返回false
     */
    static bool ProcessSingleResult(const string& imgPath, vector<TensorBuf>& outBufs,
        vector<TensorDesc>& outDescs, const PostCfg& cfg)
    {
        string fileName = GetFileName(imgPath);

        // 保存原始推理结果（可选）
        if (!cfg.saveBin.empty()) {
            SaveRawOutputBin(cfg.saveBin, fileName, outBufs);
        }

        // 1. 直接解码原始数据生成候选框
        vector<BBox> boxes;
        for (int i = 0; i < OUTPUT_LAYER_NUM; ++i) {
            if (!DecodeRawOutputLayer(outBufs[i], outDescs[i], i, cfg, boxes)) {
                LOG(WARNING) << "跳过异常图像：" << imgPath;
                return false;
            }
        }
        LOG(INFO) << "所有输出层处理完成：候选框总数=" << boxes.size();

        // 2. 执行NMS
        if (boxes.empty()) {
            LOG(WARNING) << "无候选框，跳过NMS：" << imgPath;
            return false;
        }
        vector<BBox> nmsResult = BatchedNMS(boxes, cfg.nmsThres);

        // 3. 读取原始图像，计算缩放参数
        cv::Mat img = cv::imread(imgPath);
        if (img.empty()) {
            LOG(WARNING) << "读取图像失败：" << imgPath;
            return false;
        }
        int originalW = img.cols;
        int originalH = img.rows;
        ScalePadParam scalePad;
        CalculateScaleAndPad(originalH, originalW, cfg.imgWidth, cfg.imgHeight, scalePad);

        // 4. 框坐标缩放回原始图像尺寸
        ScaleBoxes(nmsResult, originalW, originalH, scalePad);

        // 5. 类别ID映射（YOLO80 -> COCO90）
        for (auto& box : nmsResult) {
            if (box.classId >= 0 && box.classId < static_cast<int>(yolo80_to_coco90.size())) {
                box.cocoClassId = yolo80_to_coco90[box.classId];
            } else {
                box.cocoClassId = -1;
                LOG(WARNING) << "无效类别ID：" << box.classId;
            }
        }

        // 6. 排序并保存结果
        SortResults(nmsResult);
        if (!cfg.saveTxt.empty()) {
            SaveTxtResults(nmsResult, cfg.saveTxt, fileName);
        }
        return true;
    }

    // -------------------------- 对外接口函数 --------------------------
}  // namespace PostprocessImpl

int32_t Yolov4Process::PostProcess(std::vector<std::string>& fileList,
    std::vector<TensorBuf>& outBufs,
    std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    using namespace std;
    using namespace PostprocessImpl;
    LOG(INFO) << "\n====== YOLO4后处理启动 ======";

    // 读取配置参数
    auto cfg = ReadCfgFile("../data/cfg.txt");
    PostCfg g_postCfg;
    g_postCfg.confThres = stof(cfg["conf_threshold"]);
    g_postCfg.nmsThres = stof(cfg["nms_threshold"]);
    g_postCfg.saveBin = cfg["save_result_bin"];
    g_postCfg.saveTxt = cfg["save_result_txt"];
    // 从cfg读取图像宽高（与preprocess.cpp保持一致）
    g_postCfg.imgWidth = stoi(cfg["img_width"]);
    g_postCfg.imgHeight = stoi(cfg["img_height"]);

    // 创建输出目录
    if (!g_postCfg.saveBin.empty() && !CreateDirectoryRecursive(g_postCfg.saveBin)) {
        LOG(ERROR) << "创建BIN目录失败：" << g_postCfg.saveBin;
        return FAILED;
    }
    if (!g_postCfg.saveTxt.empty() && !CreateDirectoryRecursive(g_postCfg.saveTxt)) {
        LOG(ERROR) << "创建TXT目录失败：" << g_postCfg.saveTxt;
        return FAILED;
    }

    // 校验输入合法性
    if (fileList.empty() || outBufs.size() != OUTPUT_LAYER_NUM) {
        LOG(ERROR) << "输入异常：文件列表空或输出层数量有误（实际=" << outBufs.size() << "）";
        return FAILED;
    }

    if (!ProcessSingleResult(fileList.front(), outBufs, outDescs, g_postCfg)) {
        return FAILED;
    }

    LOG(INFO) << "\n====== YOLO4后处理完成 ======";
    return SUCCESS;
}

int32_t Yolov4Process::PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}

int32_t Yolov4Process::PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
    std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(ERROR) << "NOT Implemented!";
    return FAILED;
}
}  // namespace Infer

