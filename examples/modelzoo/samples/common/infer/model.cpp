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

#include "model.h"

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "PillowResize/PillowResize.hpp"
#include "fastspeech2_postprocess.h"
#include "fastspeech2_preprocess.h"
#include "hrnet_postprocess.h"
#include "hrnet_preprocess.h"
#include "image_process.h"
#include "log.h"
#include "nlohmann/json.hpp"
#include "post_process.h"
#include "vdsr_postprocess.h"
#include "vdsr_preprocess.h"

namespace Infer {
constexpr float MS2S = 1000.0f;
constexpr int US2S = 1000000;
constexpr int S2MIN = 60;
constexpr float PERCENT100 = 100.00f;
// 循环耗时统计值（float）的字节大小
constexpr int FLOAT_SIZE_BYTES = 4;

// 日志时间统计的小数位精度
constexpr int TIME_LOG_PRECISION = 2;

using json = nlohmann::json;
struct ExecuteParam {
    size_t loop = 0;
    size_t processLoop = 0;
    std::vector<std::vector<std::string>> fileLists;
};

#ifdef SVP_ACL_PLATFORM
const std::unordered_map<ModelType, std::pair<ProcessFunc, ProcessFunc>> Model::modelTypeToProcessMap_ = {
    { ModelType::FastSpeech2, {std::bind(FastSpeech2NS::FastSpeech2Preprocess, std::placeholders::_1,
        std::placeholders::_2, std::placeholders::_3, std::placeholders::_4, true),
        std::bind(FastSpeech2NS::FastSpeech2Postprocess, std::placeholders::_1,
            std::placeholders::_2, std::placeholders::_3, std::placeholders::_4, true)} },
    { ModelType::VDSR, {VDSRPreprocess, VDSRPostProcess} },
    { ModelType::HRNet, {HRNetPreprocess, HrnetPostprocess} },
    { ModelType::TinySam, {nullptr, nullptr} },
    { ModelType::MiniCPM, {nullptr, nullptr} },
    { ModelType::Custom, {nullptr, nullptr} }
};
#else
const std::unordered_map<ModelType, std::pair<ProcessFunc, ProcessFunc>> Model::modelTypeToProcessMap_ = {
    { ModelType::FastSpeech2, {std::bind(FastSpeech2NS::FastSpeech2Preprocess, std::placeholders::_1,
        std::placeholders::_2, std::placeholders::_3, std::placeholders::_4, false),
        std::bind(FastSpeech2NS::FastSpeech2Postprocess, std::placeholders::_1,
            std::placeholders::_2, std::placeholders::_3, std::placeholders::_4, false)} },
    { ModelType::VDSR, {VDSRPreprocess, VDSRPostProcess} },
    { ModelType::HRNet, {HRNetPreprocess, HrnetPostprocess} },
    { ModelType::MiniCPM, {nullptr, nullptr} },
    { ModelType::Custom, {nullptr, nullptr} },
    { ModelType::TinySam, {nullptr, nullptr} }
};
#endif

static bool ParseInputJsonFile(const std::string& filePath, ExecuteParam& param)
{
    std::ifstream file(filePath);
    if (!file.is_open()) {
        return false;
    }
    try {
        json config;
        file >> config;

        auto& fileList = config["fileList"];
        if (!fileList.is_array()) {
            throw std::runtime_error("'fileList' 必须是数组类型");
        }
        for (const auto& array : fileList) {
            if (!array.is_array() || array.empty()) {
                continue;
            }
            std::vector<std::string> row;
            for (const auto& item : array) {
                row.push_back(item.get<std::string>());
            }
            param.fileLists.emplace_back(row);
        }
        if (config.contains("loop")) {
            param.loop = config["loop"].get<size_t>();
        }
        if (config.contains("processLoop")) {
            param.processLoop = config["processLoop"].get<size_t>();
        }
    } catch (const json::exception& e) {
        LOG(ERROR) << "JSON 解析/类型错误: " << e.what();
        return false;
    } catch (const std::exception& e) {
        LOG(ERROR) << "运行时错误: " << e.what();
        return false;
    }
    return true;
}

int32_t EnvInit(const std::string& configPath)
{
    return DevInit(configPath);
}
int32_t EnvDeinit()
{
    return DevDeInit();
}

int32_t Model::Load(const std::string& modelPath, ModelType modelType)
{
    if (modelTypeToProcessMap_.find(modelType) == modelTypeToProcessMap_.end()) {
        LOG(ERROR) << "unsupported model type";
        return -1;
    }
    preprocessFunc_ = modelTypeToProcessMap_.at(modelType).first;
    postprocessFunc_ = modelTypeToProcessMap_.at(modelType).second;
    if (mdl_->LoadModel(modelPath) != 0) {
        LOG(ERROR) << "failed to load model";
        return -1;
    }
    mdlInputDescs_.resize(mdl_->GetInTensorNum());
    mdlOutputDescs_.resize(mdl_->GetOutTensorNum());
    for (size_t i = 0; i < mdlInputDescs_.size(); ++i) {
        if (mdl_->GetInTensorDescByIdx(i, mdlInputDescs_[i]) != 0) {
            LOG(ERROR) << "failed to get input tensor desc";
            return -1;
        }
    }
    for (size_t i = 0; i < mdlOutputDescs_.size(); ++i) {
        if (mdl_->GetOutTensorDescByIdx(i, mdlOutputDescs_[i]) != 0) {
            LOG(ERROR) << "failed to get output tensor desc";
            return -1;
        }
    }
    return 0;
}

int32_t Model::Load(const std::string& modelPath)
{
    if (mdl_->LoadModel(modelPath) != 0) {
        LOG(ERROR) << "failed to load model";
        return -1;
    }
    mdlInputDescs_.resize(mdl_->GetInTensorNum());
    mdlOutputDescs_.resize(mdl_->GetOutTensorNum());
    for (size_t i = 0; i < mdlInputDescs_.size(); ++i) {
        if (mdl_->GetInTensorDescByIdx(i, mdlInputDescs_[i]) != 0) {
            LOG(ERROR) << "failed to get input tensor desc";
            return -1;
        }
    }
    for (size_t i = 0; i < mdlOutputDescs_.size(); ++i) {
        if (mdl_->GetOutTensorDescByIdx(i, mdlOutputDescs_[i]) != 0) {
            LOG(ERROR) << "failed to get output tensor desc";
            return -1;
        }
    }
    return 0;
}

int32_t Model::Unload()
{
    return mdl_->UnLoadModel();
}

void Model::SetProcessFunc(BaseProcess &func)
{
    processFunc_ = &func;
}

PlatformType Model::GetPlatformType()
{
    return mdl_->GetPlatformType();
}
int32_t Model::CheckProcessFunc()
{
    if (preprocessFunc_ == nullptr && processFunc_ == nullptr) {
        LOG(ERROR) << "pre process func has not been set";
        return FAILED;
    }
    if (postprocessFunc_ == nullptr && processFunc_ == nullptr) {
        LOG(ERROR) << "post process func has not been set";
        return FAILED;
    }
    return SUCCESS;
}


// 处理阶段上下文（收敛前/后处理调用参数）
struct ProcessCtx {
    ProcessFunc func;            // 回调模式的前/后处理函数
    BaseProcess* process;        // 多态模式的处理对象
    std::optional<std::reference_wrapper<std::any>> param; // 透传参数
};

// 耗时统计上下文
struct TimingStats {
    float preprocessCostTime = 0;
    float postprocessCostTime = 0;
    size_t loop = 1;
    size_t processLoop = 1;
};

// 解析推理输入（JSON 清单或单文件），返回是否成功
static bool ParseInferInput(const std::string& filePath, FileType fileType, size_t inputNum,
    ExecuteParam& exeParam)
{
    if (fileType == FileType::JsonFile) {
        if (!ParseInputJsonFile(filePath, exeParam)) {
            LOG(ERROR) << "failed to parse input json file";
            return false;
        }
        return true;
    }
    // 输入为单个文件（仅限单输入模型）
    exeParam.fileLists = { { filePath } };
    return true;
}

// 准备推理输入/输出缓冲
static void PrepareInferBufs(const std::vector<TensorDesc>& inDescs,
    const std::vector<TensorDesc>& outDescs,
    std::vector<TensorBuf>& inBuf, std::vector<TensorBuf>& outBuf)
{
    for (size_t i = 0; i < inDescs.size(); ++i) {
        inBuf.emplace_back(inDescs[i].defaultSize, inDescs[i].defaultStride);
    }
    for (size_t i = 0; i < outDescs.size(); ++i) {
        outBuf.emplace_back(outDescs[i].defaultSize, outDescs[i].defaultStride);
    }
}

// 调用预处理（兼容回调与多态两种模式）
static int32_t InvokePreprocess(const ProcessCtx& ctx,
    std::vector<std::string>& files, std::vector<TensorBuf>& bufs,
    std::vector<TensorDesc>& descs)
{
    if (ctx.func != nullptr) {
        return ctx.func(files, bufs, descs, ctx.param) ? SUCCESS : FAILED;
    }
    return ctx.process->PreProcess(files, bufs, descs, ctx.param);
}

// 调用后处理（兼容回调与多态两种模式）
static int32_t InvokePostprocess(const ProcessCtx& ctx,
    std::vector<std::string>& files, std::vector<TensorBuf>& bufs,
    std::vector<TensorDesc>& descs)
{
    if (ctx.func != nullptr) {
        return ctx.func(files, bufs, descs, ctx.param) ? SUCCESS : FAILED;
    }
    return ctx.process->PostProcess(files, bufs, descs, ctx.param);
}

// 执行预处理阶段并累计耗时
static bool RunPreprocessStage(const ProcessCtx& ctx,
    std::vector<std::string>& files, std::vector<TensorBuf>& bufs,
    std::vector<TensorDesc>& descs, TimingStats& stats)
{
    auto startTime = std::chrono::high_resolution_clock::now();
    for (size_t j = 0; j < stats.processLoop; j++) {
        if (InvokePreprocess(ctx, files, bufs, descs) != SUCCESS) {
            LOG(ERROR) << "failed to preprocess model input";
            return false;
        }
    }
    stats.preprocessCostTime += static_cast<float>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - startTime).count());
    return true;
}


// 执行后处理阶段并累计耗时
static bool RunPostprocessStage(const ProcessCtx& ctx,
    std::vector<std::string>& files, std::vector<TensorBuf>& bufs,
    std::vector<TensorDesc>& descs, TimingStats& stats)
{
    auto startTime = std::chrono::high_resolution_clock::now();
    for (size_t j = 0; j < stats.processLoop; j++) {
        if (InvokePostprocess(ctx, files, bufs, descs) != SUCCESS) {
            LOG(ERROR) << "failed to postprocess model output";
            return false;
        }
    }
    stats.postprocessCostTime += static_cast<float>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - startTime).count());
    return true;
}


// 输出推理进度日志
static void LogInferProgress(const std::chrono::high_resolution_clock::time_point& start,
    size_t currentIdx, size_t totalFiles)
{
    if (totalFiles == 0) {
        return; // 防除零：无文件时跳过进度日志
    }
    auto costTime = static_cast<float>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - start).count());
    costTime = costTime / US2S;
    auto finishedPercent = ((currentIdx + 1) * PERCENT100) / totalFiles;
    LOG(INFO) << std::fixed << std::setprecision(TIME_LOG_PRECISION) << "already infer " << (currentIdx + 1)
              << " image, cost " << costTime << " s, " << (PERCENT100 - finishedPercent)
              << "% remains, "
              << (costTime * (totalFiles - (currentIdx + 1)) * 1.00f) / ((currentIdx + 1) * S2MIN)
              << "min remains.";
}

// 输出推理耗时统计
static void LogInferTiming(const ExecuteParam& exeParam, const std::vector<TensorBuf>& inBuf,
    const TimingStats& stats)
{
    if (exeParam.loop > 0 && !exeParam.fileLists.empty()) {
        float msDur = *(static_cast<float*>(inBuf[inBuf.size() - 1].GetRawPtr())) /
            (exeParam.loop * exeParam.fileLists.size() * MS2S);
        LOG(INFO) << std::fixed << std::setprecision(TIME_LOG_PRECISION) << "execution time: " << msDur <<
            "ms, frame rate: " << (MS2S / msDur) << "fps";
    }
    if (exeParam.loop > 1 && !exeParam.fileLists.empty()) {
        float preprocessMsDur = stats.preprocessCostTime / MS2S;
        LOG(INFO) << std::fixed << std::setprecision(TIME_LOG_PRECISION) << "preprocess time: " <<
            preprocessMsDur / (stats.loop * exeParam.fileLists.size()) << " ms";
        float postprocessMsDur = stats.postprocessCostTime / MS2S;
        LOG(INFO) << std::fixed << std::setprecision(TIME_LOG_PRECISION) << "postprocess time: " <<
            postprocessMsDur / (stats.processLoop * exeParam.fileLists.size()) << " ms";
    }
}

std::vector<std::vector<Tensor>> Model::Infer(const std::string& filePath, FileType fileType,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (CheckProcessFunc() != SUCCESS) {
        LOG(ERROR) << "CheckProcessFunc failed";
        return {};
    }
    std::vector<TensorBuf> inBuf;
    std::vector<TensorBuf> outBuf;
    PrepareInferBufs(mdlInputDescs_, mdlOutputDescs_, inBuf, outBuf);

    ExecuteParam exeParam;
    if (!ParseInferInput(filePath, fileType, inBuf.size(), exeParam)) {
        return {};
    }
    if (exeParam.loop > 0) {
        inBuf.emplace_back(FLOAT_SIZE_BYTES, 0);
    }
    size_t loop = exeParam.loop > 0 ? exeParam.loop : 1;
    auto start = std::chrono::high_resolution_clock::now();
    TimingStats stats = {};
    stats.loop = loop;
    stats.processLoop = exeParam.processLoop > 0 ? exeParam.processLoop : 1;
    for (size_t i = 0; i < exeParam.fileLists.size(); ++i) {
        if (!RunPreprocessStage({preprocessFunc_, processFunc_, param},
            exeParam.fileLists[i], inBuf, mdlInputDescs_, stats)) {
            return {};
        }
        mdl_->FlashBuf(inBuf);
        for (size_t j = 0; j < loop; j++) {
            if (mdl_->Execute(inBuf, outBuf) != 0) {
                LOG(ERROR) << "failed to execute model";
                return {};
            }
        }
        mdl_->FlashBuf(outBuf);
        if (!RunPostprocessStage({postprocessFunc_, processFunc_, param},
            exeParam.fileLists[i], outBuf, mdlOutputDescs_, stats)) {
            return {};
        }
        LogInferProgress(start, i, exeParam.fileLists.size());
    }
    std::vector<Tensor> output;
    for (size_t k = 0; k < mdlOutputDescs_.size(); ++k) {
        output.push_back(Tensor(outBuf[k].DeepCopy(), mdlOutputDescs_[k]));
    }
    std::vector<std::vector<Tensor>> outputs;
    outputs.push_back(output);
    LogInferTiming(exeParam, inBuf, stats);
    return outputs;
}

std::vector<TensorBuf> Model::Infer(std::vector<TensorBuf>& tensorBufs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    std::vector<TensorBuf> inBuf;
    std::vector<TensorBuf> outBuf;
    if (tensorBufs.size() != mdlInputDescs_.size()) {
        LOG(ERROR) << "invalid input tensor num";
        return {};
    }
    for (size_t i = 0; i < mdlInputDescs_.size(); ++i) {
        inBuf.emplace_back(tensorBufs[i].GetRawPtr(), tensorBufs[i].size, tensorBufs[i].stride);
    }
    for (size_t i = 0; i < mdlOutputDescs_.size(); ++i) {
        outBuf.emplace_back(mdlOutputDescs_[i].defaultSize, mdlOutputDescs_[i].defaultStride);
    }
    if (mdl_->Execute(inBuf, outBuf) != 0) {
        LOG(ERROR) << "failed to execute model";
        return {};
    }
    return outBuf;
}

int Model::Infer(std::vector<TensorBuf>& inBufs, std::vector<TensorBuf>& outBufs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (mdl_->Execute(inBufs, outBufs) != 0) {
        LOG(ERROR) << "failed to execute model";
        return 0;
    }
    return 0;
}

std::pair<std::vector<TensorDesc>, std::vector<TensorDesc>> Model::GetModelInfo()
{
    return std::make_pair(mdlInputDescs_, mdlOutputDescs_);
}

std::vector<Tensor> Model::Infer(std::vector<Tensor>& tensors, std::string filePath,
    std::optional<std::reference_wrapper<std::any>> param)
{
    if (CheckProcessFunc() != SUCCESS) {
        LOG(ERROR) << "CheckProcessFunc failed";
        return {};
    }
    std::vector<TensorBuf> inBuf;
    std::vector<TensorBuf> outBuf;
    std::vector<Tensor> outputs;
    for (size_t i = 0; i < mdlOutputDescs_.size(); ++i) {
        outBuf.emplace_back(mdlOutputDescs_[i].defaultSize, mdlOutputDescs_[i].defaultStride);
    }
    for (size_t i = 0; i < mdlInputDescs_.size(); ++i) {
        inBuf.emplace_back(mdlInputDescs_[i].defaultSize, mdlInputDescs_[i].defaultStride);
    }
    for (size_t k = 0; k < tensors.size(); ++k) {
        inBuf.push_back(tensors[k].buf);
    }
    std::vector<std::string> filePaths = {filePath};
    int32_t ret = preprocessFunc_ ? (preprocessFunc_(filePaths, inBuf, mdlInputDescs_, param) ? SUCCESS : FAILED)
                                 : processFunc_->PreProcess(filePaths, inBuf, mdlInputDescs_, param);
    if (ret != SUCCESS) {
        LOG(ERROR) << "failed to preprocess model input";
        return {};
    }
    for (size_t k = 0; k < tensors.size(); ++k) {
        inBuf.pop_back();
    }
    if (mdl_->Execute(inBuf, outBuf) != 0) {
        LOG(ERROR) << "failed to execute model";
        return {};
    }
    for (size_t k = 0; k < mdlOutputDescs_.size(); ++k) {
        outputs.push_back(Tensor(outBuf[k].DeepCopy(), mdlOutputDescs_[k]));
    }
    ret = postprocessFunc_ ? (postprocessFunc_(filePaths, outBuf, mdlOutputDescs_, param) ? SUCCESS : FAILED)
                           : processFunc_->PostProcess(filePaths, outBuf, mdlOutputDescs_, param);
    if (ret != SUCCESS) {
        LOG(ERROR) << "failed to postprocess model output";
        return {};
    }
    return outputs;
}
}
