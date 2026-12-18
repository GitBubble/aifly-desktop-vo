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

#pragma once

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "log.h"
#include "minicpm_postprocess.h"
#include "minicpm_preprocess.h"
#include "model.h"
#include "utils.h"

namespace minicpm {

constexpr const char* CFG_PATH = "../data/cfg.txt";
constexpr int QUESTION_PAIR_ITEM_NUM = 2;
constexpr int ID_0 = 0;
constexpr int ID_1 = 1;
constexpr int ZERO = 0;

class MiniCpmInfer {
public:
    MiniCpmInfer();
    void UnLoad();
    std::string InferSingle(const std::string& imgPath, const std::string& text);
    int GetTTFT();
    float GetTPS();
private:
    using CfgMap = std::unordered_map<std::string, std::string>;
    void LoadVocabAndEmbeddingTables(const CfgMap& cfg);
    void LoadAllModels(const CfgMap& cfg);
    std::unique_ptr<Infer::Model> visionModel_;
    std::unique_ptr<Infer::Model> resampleModel_;
    std::unique_ptr<Infer::Model> prefillModel_;
    std::unique_ptr<Infer::Model> decodeModel_;
    std::vector<Infer::TensorBuf> visionInputBufs_;
    std::vector<Infer::TensorBuf> resampleInputBufs_;
    std::vector<Infer::TensorBuf> prefillInputBufs_;
    std::vector<Infer::TensorBuf> prefillOutputBufs_;
    std::vector<Infer::TensorBuf> decodeInputBufs_;
    std::vector<Infer::TensorBuf> decodeOutputBufs_;
    std::pair<std::vector<Infer::TensorDesc>, std::vector<Infer::TensorDesc>> prefillModelInputInfo_;
    std::pair<std::vector<Infer::TensorDesc>, std::vector<Infer::TensorDesc>> decodeModelInputInfo_;
    std::string resultDir_;
    int questionNum_ = 0;
    double sumTTFT_ = 0.0;
    long long decodeTokenNum_ = 0;
    double sumDecodeTokenTime_ = 0.0;
    bool decodeModelLoaded_ = false;
};

}  // namespace minicpm
