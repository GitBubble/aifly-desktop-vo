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

#ifndef CHINESE_CLIP_PROCESS_H
#define CHINESE_CLIP_PROCESS_H

#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "model.h"
#include "utils.h"

namespace Infer {

struct ChineseClipParam {
    std::string txtList;
    std::string imgList;
    std::string resultDir;
    std::string imgResult;
    std::string txtResult;
    bool doAccuary;
    bool performance;
    PlatformType platformType;

    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("txt_list") == cfg.end()) {
                throw std::runtime_error("未找到txt_list配置");
            }
            txtList = cfg["txt_list"];

            if (cfg.find("img_list") == cfg.end()) {
                throw std::runtime_error("未找到img_list配置");
            }
            imgList = cfg["img_list"];

            if (cfg.find("result_dir") == cfg.end()) {
                throw std::runtime_error("未找到result_dir配置");
            }
            resultDir = cfg["result_dir"];

            imgResult = cfg.count("img_result") ? cfg["img_result"] : "";
            txtResult = cfg.count("txt_result") ? cfg["txt_result"] : "";
            doAccuary = cfg.count("accuary") ? (std::stoi(cfg["accuary"]) == 1) : false;
            performance = cfg.count("performance") ? (std::stoi(cfg["performance"]) == 1) : false;
        } catch (const std::exception& e) {
            LOG(ERROR) << "解析配置参数时出错: " << e.what();
            return -1;
        }
        return 0;
    }
};

class ClipImgProcess : public BaseProcess {
public:
    int32_t PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
};

class ClipTxtProcess : public BaseProcess {
public:
    int32_t PreProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs, std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<std::string>& fileList, std::vector<TensorBuf>& tensorBufs,
        std::vector<TensorDesc>& tensorDescs, std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
};

namespace Clip {

void L2Normalize(std::vector<std::vector<float>> &feats);
std::vector<float> MeanByCol(std::vector<std::vector<float>> &feats);
void NormalizeSingleVec(std::vector<float> &vec);
std::vector<std::vector<float>> StackDim(std::vector<std::vector<float>> &vectors);
std::vector<float> MatmulWithScale(const std::vector<float> &imageFeats,
    const std::vector<std::vector<float>> &classifier, int batchSize, int featDim, int numClasses);
std::vector<float> Softmax(const std::vector<float> &logits, int batchSize, int numClasses);
std::string GetFileName(const std::string &path);

}

} // namespace Infer

#endif // CHINESE_CLIP_PROCESS_H
