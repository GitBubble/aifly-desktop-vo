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

#ifndef CHINESE_CLIP_INFER_H
#define CHINESE_CLIP_INFER_H

#pragma once

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include "chinese_clip_process.h"
#include "log.h"
#include "model.h"
#include "utils.h"

namespace Infer {
constexpr int QUESTION_PAIR_ITEM_NUM = 2;
constexpr int ID_0 = 0;
constexpr int ID_1 = 1;
constexpr int ZERO = 0;
constexpr int DEFAULT_BATCH = 1;
constexpr int TOP_K = 5;

class ClipInfer {
public:
    ClipInfer();
    std::vector<std::vector<float>> InferTxt(std::any &param);
    std::vector<float> InferImageSingle(std::string &imgFile, std::any &param);
    std::vector<std::vector<float>> InferTxtPerformance(std::any &param);
    std::vector<float> InferImagePerformance(std::any &param);
    bool ReadTxtToVector(const std::string &filename,
                         std::vector<std::vector<std::string>> &outLines,
                         bool skipEmpty = true);
    std::vector<std::string> GenerateCifar100TemplateTexts(const std::string &cnName);
    bool ExecuteParams(const std::vector<std::string>& args, ChineseClipParam &cfgParam);
    void LoadModel(ChineseClipParam &cfgParam, ClipImgProcess &imgProcess, ClipTxtProcess &txtProcess);
    void UnLoadModel();
    void UnLoadTxtModel();
    void UnLoadImgModel();    struct LogitsParam {
        std::vector<float> &imageFeats;
        std::vector<std::vector<float>> &classifier;
        int featDim;
        int numClasses;
        std::string &fileName;
        ChineseClipParam &cfgParam;
    };

    std::vector<float> ComputeModelLogits(LogitsParam &param);

    std::string aclPath_;
    std::vector<std::vector<std::string>> imgFileList_;
    std::vector<std::vector<std::string>> txtFileList_;

private:
    bool ParseCmdLine(const std::vector<std::string>& args, std::string &aclConfigPath);
    bool ParseOption(int opt, const std::string& argval, std::string& targetPath,
                     const std::string& errorMsg, std::string& aclConfigPath);
    void InitFromConfig(ChineseClipParam &cfgParam);
    std::string imgOmPath_;
    std::string txtOmPath_;
    std::string txtList_;
    std::string imgList_;
    std::unique_ptr<Model> imgModel_;
    std::unique_ptr<Model> txtModel_;
    std::vector<std::pair<float, size_t>> gt_;
    std::string resultDir_;
    bool doAccuary_ = false;
    int questionNum_ = 0;
    int loop_ = 0;
};

} // namespace Infer

#endif // CHINESE_CLIP_INFER_H
