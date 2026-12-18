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

#include "SAMBoxPredictor.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "PillowResize/PillowResize.hpp"
#include "log.h"
#include "model.h"

using namespace cv;
using namespace std;
using namespace Infer;

namespace TinySam {

constexpr int MASK_H = 448;
constexpr int MASK_W = 448;
constexpr int IMAGE_CHANNELS = 3;
constexpr int BOX_SIZE = 4;
constexpr int BOX_X1_INDEX = 0;
constexpr int BOX_Y1_INDEX = 1;
constexpr int BOX_X2_INDEX = 2;
constexpr int BOX_Y2_INDEX = 3;
constexpr int MODEL_PATH_COUNT = 3;
constexpr int MASK_DECODER_PATH_INDEX = 2;
constexpr int MASK_INPUTS_SIZE = 2;
constexpr int IMAGE_OUTPUTS_SIZE = 1;
constexpr int PROMPT_OUTPUTS_SIZE = 1;
constexpr int PROMPT_INPUT_XY1_INDEX = 0;
constexpr int PROMPT_INPUT_XY2_INDEX = 1;
constexpr int PROMPT_OFFSET_ONE = 1;
constexpr float THRESHOLD_MAX_VALUE = 255.0f;

// 原有函数：HWC格式Mat转CHW格式Mat（3 × HW）
static cv::Mat HwcToChw(const cv::Mat& hwcImg)
{
    CV_Assert(!hwcImg.empty() && hwcImg.channels() == IMAGE_CHANNELS);
    std::vector<cv::Mat> channels;
    cv::split(hwcImg, channels);

    // 创建CHW格式Mat（3行，HW列，与输入同深度）
    cv::Mat chwMat(IMAGE_CHANNELS, hwcImg.rows * hwcImg.cols, hwcImg.depth());
    chwMat.setTo(cv::Scalar(0));

    for (int channelIdx = 0; channelIdx < IMAGE_CHANNELS; ++channelIdx) {
        // 将单通道H×W展平为1×HW，复制到CHW Mat的对应行
        cv::Mat flatChannel = channels[channelIdx].reshape(1, 1).clone();
        flatChannel.copyTo(chwMat.row(channelIdx));
    }

    return chwMat; // 返回 3 × (H*W) 的CHW矩阵
}

static tuple<Mat, float, pair<int, int>, pair<int, int>> preprocess(const Mat& imgIn, const pair<int, int>& imageSize)
{
    // 1. 获取原始图像尺寸 (H, W)
    int oriH = imgIn.rows;
    int oriW = imgIn.cols;
    pair<int, int> oriImgShape = {oriH, oriW};

    // 2. 计算等比例缩放因子
    float scaleH = static_cast<float>(imageSize.first) / oriH;
    float scaleW = static_cast<float>(imageSize.second) / oriW;
    float scale = min(scaleH, scaleW);

    // 3. 计算目标尺寸（四舍五入）
    int targetH = static_cast<int>(scale * oriH + 0.5f);
    int targetW = static_cast<int>(scale * oriW + 0.5f);
    pair<int, int> targetImgShape = {targetH, targetW};

    // 4. 双线性插值缩放图像
    Mat imgResized = PillowResize::resize(imgIn, Size(targetW, targetH), PillowResize::INTERPOLATION_BILINEAR);

    // 5. 转换为float32并归一化 (img - mean) / std
    Mat imgF32;
    imgResized.convertTo(imgF32, CV_32FC3);
    const Scalar mean(123.675f, 116.28f, 103.53f);  // RGB均值
    const Scalar std(58.395f, 57.12f, 57.375f);     // RGB标准差
    subtract(imgF32, mean, imgF32);
    divide(imgF32, std, imgF32);

    // 6. 创建padding画布（全零矩阵）
    Mat canvas = Mat::zeros(Size(imageSize.second, imageSize.first), CV_32FC3);
    imgF32.copyTo(canvas(Rect(0, 0, targetW, targetH)));  // 复制到画布左上角

    return make_tuple(canvas, scale, targetImgShape, oriImgShape);
}

namespace {
vector<float> boxesScale(const vector<float>& boxes, float scaleH, float scaleW)
{
    if (boxes.size() != BOX_SIZE) {
        throw runtime_error("Boxes vector length must be multiple of 4 (x1,y1,x2,y2 per box)");
    }
    vector<float> boxesScaled = boxes;
    boxesScaled[BOX_X1_INDEX] *= scaleW;
    boxesScaled[BOX_X2_INDEX] *= scaleW;
    boxesScaled[BOX_Y1_INDEX] *= scaleH;
    boxesScaled[BOX_Y2_INDEX] *= scaleH;

    return boxesScaled;
}
}  // namespace

bool SAMBoxPredictor::loadModel(const vector<string>& ModelPaths)
{
    if (ModelPaths.size() != MODEL_PATH_COUNT) {
        LOG(ERROR) << "num of model paths should be 3";
        return false;
    }
    if (imageEncoder_->Load(ModelPaths[0], ModelType::TinySam)) {
        LOG(ERROR) << "fail to load image encoder";
        return false;
    }
    if (promptEncoder_->Load(ModelPaths[1], ModelType::TinySam)) {
        LOG(ERROR) << "fail to load prompt encoder";
        imageEncoder_->Unload();
        return false;
    }
    if (maskDecoder_->Load(ModelPaths[MASK_DECODER_PATH_INDEX], ModelType::TinySam)) {
        LOG(ERROR) << "fail to load mask decoder";
        promptEncoder_->Unload();
        imageEncoder_->Unload();
        return false;
    }
    imageInputs_.clear();
    promptInputs_.clear();
    maskInputs_.clear();
    auto modelInfo = imageEncoder_->GetModelInfo();
    size_t inputNum = modelInfo.first.size();
    for (size_t i = 0; i < inputNum; ++i) {
        imageInputs_.emplace_back(modelInfo.first[i].defaultSize, modelInfo.first[i].defaultStride);
    }

    modelInfo = promptEncoder_->GetModelInfo();
    inputNum = modelInfo.first.size();
    for (size_t i = 0; i < inputNum; ++i) {
        promptInputs_.emplace_back(modelInfo.first[i].defaultSize, modelInfo.first[i].defaultStride);
    }

    modelInfo = maskDecoder_->GetModelInfo();
    inputNum = modelInfo.first.size();
    for (size_t i = 0; i < inputNum; ++i) {
        maskInputs_.emplace_back(modelInfo.first[i].defaultSize, modelInfo.first[i].defaultStride);
    }
    return true;
}

bool SAMBoxPredictor::setImage(const Mat& imgIn)
{
    Mat canvas;
    tie(canvas, scale_, targetImgShape_, originImgShape_) = preprocess(imgIn, imageSize_);
    scaleH_ = static_cast<float>(targetImgShape_.first) / originImgShape_.first;
    scaleW_ = static_cast<float>(targetImgShape_.second) / originImgShape_.second;

    Mat chwMat = HwcToChw(canvas);
    if (!chwMat.isContinuous()) {
        chwMat = chwMat.clone();
    }
    size_t imageSize = chwMat.total() * chwMat.elemSize();
    if (DevMemcpy(imageInputs_[0].GetRawPtr(), imageInputs_[0].size, chwMat.data, imageSize) != 0) {
        LOG(ERROR) << "fail to memcpy image data";
        return false;
    }

    auto imageOutputs = imageEncoder_->Infer(imageInputs_);
    if (imageOutputs.size() != IMAGE_OUTPUTS_SIZE || maskInputs_.size() != MASK_INPUTS_SIZE) {
        LOG(ERROR) << "fail to encode image";
        return false;
    }
    maskInputs_[0] = imageOutputs[0];
    return true;
}

pair<float, Mat> SAMBoxPredictor::predict(const vector<float>& boxes)
{
    // 缩放边界框到特征图尺寸
    vector<float> boxesScaled = boxesScale(boxes, scaleH_, scaleW_);
    vector<TensorBuf> inputBoxBufs;
    *(static_cast<float*>(promptInputs_[PROMPT_INPUT_XY1_INDEX].GetRawPtr())) = boxesScaled[BOX_X1_INDEX];
    *(static_cast<float*>(promptInputs_[PROMPT_INPUT_XY1_INDEX].GetRawPtr()) + PROMPT_OFFSET_ONE) =
        boxesScaled[BOX_Y1_INDEX];
    *(static_cast<float*>(promptInputs_[PROMPT_INPUT_XY2_INDEX].GetRawPtr())) = boxesScaled[BOX_X2_INDEX];
    *(static_cast<float*>(promptInputs_[PROMPT_INPUT_XY2_INDEX].GetRawPtr()) + PROMPT_OFFSET_ONE) =
        boxesScaled[BOX_Y2_INDEX];

    // 编码边界框（模型提示编码器推理）
    auto promptOutputs = promptEncoder_->Infer(promptInputs_);
    if (promptOutputs.size() != PROMPT_OUTPUTS_SIZE || maskInputs_.size() != MASK_INPUTS_SIZE) {
        LOG(ERROR) << "fail to encode image";
        return {};
    }
    maskInputs_[1] = promptOutputs[0];

    // 解码掩码（模型掩码解码器推理）
    auto maskOutput = maskDecoder_->Infer(maskInputs_);
    TensorBuf maskTensor = maskOutput[1];
    cv::Mat maskMat(MASK_H, MASK_W, CV_32FC1);
    std::memcpy(maskMat.data, maskTensor.GetRawPtr(), MASK_H * MASK_W * sizeof(float));
    cv::Mat clipMat = maskMat(cv::Range(0, targetImgShape_.first), cv::Range(0, targetImgShape_.second)).clone();
    cv::Mat resizeMat;
    cv::resize(clipMat, resizeMat, Size(originImgShape_.second, originImgShape_.first),
               0, 0, cv::INTER_LINEAR);
    cv::threshold(resizeMat, resizeMat, 0.0, THRESHOLD_MAX_VALUE, cv::THRESH_BINARY); // 大于0的像素值设置为255
    resizeMat.convertTo(resizeMat, CV_8UC1);

    static int i = 0;
    ofstream fout("./result/" + to_string(i), ios::binary | ios::out);
    if (!fout.is_open()) {
        return {};
    }
    i++;
    fout.write(
        static_cast<const char*>(static_cast<const void*>(resizeMat.data)),
        resizeMat.total() * resizeMat.elemSize());
    fout.close();
    float iou = *(static_cast<float*>(maskOutput[0].GetRawPtr()));

    return make_pair(iou, resizeMat);
}

bool SAMBoxPredictor::UnLoadModel()
{
    imageInputs_.clear();
    promptInputs_.clear();
    maskInputs_.clear();
    if (imageEncoder_ != nullptr && imageEncoder_->Unload() != 0) {
        LOG(ERROR) << "fail to unload image encoder";
        return false;
    }
    if (promptEncoder_ != nullptr && promptEncoder_->Unload() != 0) {
        LOG(ERROR) << "fail to unload prompt encoder";
        return false;
    }
    if (maskDecoder_ != nullptr && maskDecoder_->Unload() != 0) {
        LOG(ERROR) << "fail to unload mask decoder";
        return false;
    }
    return true;
}

}  // namespace TinySam