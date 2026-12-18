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

#include "chinese_clip_infer.h"
#include <algorithm>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace Infer {

static constexpr int MAX_LINE_LEN = 1024;

std::string PreprocessTextClip(const std::string &text)
{
    std::string processedText = text;
    for (auto& pattern : {"\xe2\x80\x9c", "\xe2\x80\x9d"}) {
        size_t pos = 0;
        while ((pos = processedText.find(pattern, pos)) != std::string::npos) {
            processedText.replace(pos, strlen(pattern), "\"");
            pos += 1;
        }
    }
    return processedText;
}

std::vector<std::string> ClipInfer::GenerateCifar100TemplateTexts(const std::string &cnName)
{
    std::vector<std::function<std::string(const std::string &)>> cifar100Templates = {
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c + "\xe7\x9a\x84\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c + "\xe7\x9a\x84\xe6\xa8\xa1\xe7\xb3\x8a\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c;
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c +
                   "\xe7\x9a\x84\xe4\xbd\x8e\xe5\xaf\xb9\xe6\xaf\x94\xe5\xba\xa6\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c +
                   "\xe7\x9a\x84\xe9\xab\x98\xe5\xaf\xb9\xe6\xaf\x94\xe5\xba\xa6\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c + "\xe7\x9a\x84\xe5\xa5\xbd\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0\xe5\xb0\x8f" + c + "\xe7\x9a\x84\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0\xe5\xa4\xa7" + c + "\xe7\x9a\x84\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c + "\xe7\x9a\x84\xe9\xbb\x91\xe7\x99\xbd\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c +
                   "\xe7\x9a\x84\xe4\xbd\x8e\xe5\xaf\xb9\xe6\xaf\x94\xe5\xba\xa6\xe7\x9a\x84\xe7\x85\xa7\xe7\x89\x87";
        },
        [](const std::string &c) {
            return "\xe4\xb8\x80\xe5\xbc\xa0" + c +
                   "\xe7\x9a\x84\xe9\xab\x98\xe5\xaf\xb9\xe6\xaf\x94\xe5\xba\xa6\xe7\x9a\x84\xe7\x85\xa7\xe7\x89\x87";
        }
    };

    std::vector<std::string> templateTexts;
    for (const auto &func : cifar100Templates) {
        templateTexts.push_back(PreprocessTextClip(func(cnName)));
    }
    return templateTexts;
}

bool ClipInfer::ReadTxtToVector(
    const std::string &filename, std::vector<std::vector<std::string>> &outLines, bool skipEmpty)
{
    outLines.clear();
    std::ifstream file(filename, std::ios::in);
    if (!file.is_open()) {
        LOG(ERROR) << "file open error:" << filename;
        return false;
    }
    std::string line;
    while (std::getline(file, line)) {
        std::vector<std::string> tmp;
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    if (skipEmpty && line.empty()) {
        continue;
    }
        if (doAccuary_) {
            tmp = GenerateCifar100TemplateTexts(line);
        } else {
            tmp.push_back(line);
        }
        outLines.push_back(tmp);
    }
    if (file.bad()) {
        LOG(ERROR) << "IO error";
        file.close();
        outLines.clear();
        return false;
    }
    file.close();
    return true;
}

ClipInfer::ClipInfer() {}

std::vector<std::vector<float>> ClipInfer::InferTxt(std::any &param)
{
    std::vector<std::vector<float>> zeroshotWeights;
    std::vector<std::vector<float>> feats;
    std::vector<std::vector<Infer::Tensor>> ret;
    if (!txtModel_) {
        LOG(ERROR) << "infer txt model empty";
        return feats;
    }
    if (loop_) {
        LOG(INFO) << "only test TXT profiling";
        return InferTxtPerformance(param);
    }
    for (size_t i = 0; i < txtFileList_.size(); ++i) {
        feats.clear();
        for (size_t j = 0; j < txtFileList_[i].size(); ++j) {
            ret = txtModel_->Infer(txtFileList_[i][j], FileType::SingelImageFile, std::ref(param));
            if (ret.size() == 0) {
                LOG(ERROR) << "fail to infer txt model";
                return feats;
            }
            std::vector<float> result;
            float *outData = static_cast<float *>(ret[0][0].buf.GetRawPtr());
            size_t floatElementCount = ret[0][0].buf.size / sizeof(float);
            result.assign(outData, outData + floatElementCount);
            feats.push_back(result);
        }
        Infer::Clip::L2Normalize(feats);
        std::vector<float> combinedTensor = Infer::Clip::MeanByCol(feats);
        Infer::Clip::NormalizeSingleVec(combinedTensor);
        zeroshotWeights.push_back(combinedTensor);
    }
    std::vector<std::vector<float>> final = Infer::Clip::StackDim(zeroshotWeights);
    return final;
}

std::vector<float> ClipInfer::InferImagePerformance(std::any &param)
{
    std::vector<std::vector<float>> feats;
    std::vector<std::vector<Infer::Tensor>> ret;
    std::vector<float> result;
    if (!imgModel_) {
        LOG(ERROR) << "infer img model empty";
        return result;
    }
    ret = imgModel_->Infer(imgList_, FileType::JsonFile, std::ref(param));
    if (ret.size() == 0) {
        LOG(ERROR) << "fail to infer img model";
        return result;
    }
    float *outData = static_cast<float *>(ret[0][0].buf.GetRawPtr());
    size_t floatElementCount = ret[0][0].buf.size / sizeof(float);
    result.assign(outData, outData + floatElementCount);
    feats.push_back(result);
    Infer::Clip::L2Normalize(feats);
    return result;
}

std::vector<std::vector<float>> ClipInfer::InferTxtPerformance(std::any &param)
{
    std::vector<std::vector<float>> feats;
    std::vector<std::vector<Infer::Tensor>> ret;
    if (!txtModel_) {
        LOG(ERROR) << "infer txt single model empty";
        return feats;
    }
    ret = txtModel_->Infer(txtList_, FileType::JsonFile, std::ref(param));
    if (ret.size() == 0) {
        LOG(ERROR) << "fail to infer txt model";
        return feats;
    }
    std::vector<float> result;
    float *outData = static_cast<float *>(ret[0][0].buf.GetRawPtr());
    size_t floatElementCount = ret[0][0].buf.size / sizeof(float);
    result.assign(outData, outData + floatElementCount);
    feats.push_back(result);
    Infer::Clip::L2Normalize(feats);
    return feats;
}

void ClipInfer::LoadModel(ChineseClipParam &cfgParam, ClipImgProcess &imgProcess, ClipTxtProcess &txtProcess)
{
    if (imgOmPath_.size() > 0) {
        imgModel_ = std::make_unique<Model>();
        imgModel_->Load(imgOmPath_);
        cfgParam.platformType = imgModel_->GetPlatformType();
        imgModel_->SetProcessFunc(imgProcess);
    }
    if (txtOmPath_.size() > 0) {
        txtModel_ = std::make_unique<Model>();
        txtModel_->Load(txtOmPath_);
        cfgParam.platformType = txtModel_->GetPlatformType();
        txtModel_->SetProcessFunc(txtProcess);
    }
}

void ClipInfer::UnLoadModel()
{
    if (imgModel_) {
        imgModel_->Unload();
        imgModel_ = nullptr;
    }
    if (txtModel_) {
        txtModel_->Unload();
        txtModel_ = nullptr;
    }
}

void ClipInfer::UnLoadTxtModel()
{
    if (txtModel_) {
        txtModel_->Unload();
        txtModel_ = nullptr;
    }
}

void ClipInfer::UnLoadImgModel()
{
    if (imgModel_) {
        imgModel_->Unload();
        imgModel_ = nullptr;
    }
}

std::vector<float> ClipInfer::InferImageSingle(std::string &imgFile, std::any &param)
{
    std::vector<std::vector<float>> feats;
    std::vector<std::vector<Infer::Tensor>> ret;
    std::vector<float> result;
    if (!imgModel_) {
        LOG(ERROR) << "infer single img model empty";
        return result;
    }
    if (loop_) {
        LOG(INFO) << "only test img profiling";
        return InferImagePerformance(param);
    }
    LOG(INFO) << "inferImg: " << imgFile;
    ret = imgModel_->Infer(imgFile, FileType::SingelImageFile, std::ref(param));
    if (ret.size() == 0) {
        LOG(ERROR) << "fail to infer model";
        imgModel_->Unload();
        imgModel_ = nullptr;
        EnvDeinit();
        return result;
    }
    float *outData = static_cast<float *>(ret[0][0].buf.GetRawPtr());
    size_t floatElementCount = ret[0][0].buf.size / sizeof(float);
    result.assign(outData, outData + floatElementCount);
    feats.push_back(result);
    Infer::Clip::L2Normalize(feats);
    return feats[0];
}

std::vector<float> ClipInfer::ComputeModelLogits(LogitsParam &param)
{
    auto &imageFeats = param.imageFeats;
    auto &classifier = param.classifier;
    auto &featDim = param.featDim;
    auto &numClasses = param.numClasses;
    auto &fileName = param.fileName;
    auto &cfgParam = param.cfgParam;

    if (imageFeats.empty() || classifier.empty()) {
        return imageFeats;
    }
    std::vector<float> logits =
        Infer::Clip::MatmulWithScale(imageFeats, classifier, DEFAULT_BATCH, featDim, numClasses);
    std::vector<float> modelLogits = Infer::Clip::Softmax(logits, DEFAULT_BATCH, numClasses);

    std::string txtPath = cfgParam.resultDir + "out";
    if (!cfgParam.resultDir.empty() && !CreateDirectoryRecursive(cfgParam.resultDir)) {
        LOG(ERROR) << "Create result directory failed: " << cfgParam.resultDir;
    }
    if (!CreateDirectoryRecursive(txtPath)) {
        LOG(ERROR) << "Create output directory failed: " << txtPath;
    }
    size_t start = fileName.find_last_of("/");
    size_t end = fileName.find_last_of(".");
    std::string name = fileName.substr(start, end - start);
    std::string binFile = txtPath + name + "_0.txt";
    std::vector<std::pair<float, size_t>> result(modelLogits.size());
    for (size_t j = 0; j < modelLogits.size(); ++j) {
        result[j].first = modelLogits[j];
        result[j].second = j;
    }
    std::sort(result.begin(), result.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    LOG(INFO) << fileName << " inference result top 5:";
    int cnt = 0;
    for (auto it = result.begin(); it != result.end(); ++it) {
        if (++cnt > TOP_K) {
            break;
        }
        LOG(INFO) << "top " << cnt << ": index[" << it->second << "] value[" << it->first << "]";
    }

    std::ofstream fout(binFile, std::ios::out | std::ios::trunc);
    if (!fout.good()) {
        LOG(ERROR) << "create output file failed " << binFile;
        return modelLogits;
    }
    for (auto &t : result) {
        fout << t.second << "," << t.first << "\n";
    }
    fout.close();
    return modelLogits;
}

bool ClipInfer::ExecuteParams(const std::vector<std::string>& args, ChineseClipParam &cfgParam)
{
    std::string aclConfigPath;
    if (!ParseCmdLine(args, aclConfigPath)) {
        return false;
    }
    InitFromConfig(cfgParam);
    aclPath_ = aclConfigPath;
    std::cout << " txtFileList_ " << txtFileList_.size() << std::endl;
    return true;
}

bool ClipInfer::ParseOption(int opt, const std::string& argval, std::string& targetPath,
                            const std::string& errorMsg, std::string& aclConfigPath)
{
    if (opt == 'a') {
        if (!PathToRealPath(argval, aclConfigPath)) {
            ERROR_LOG("parse acl config path error");
            return false;
        }
        return true;
    }
    if (!argval.empty()) {
        if (!PathToRealPath(argval, targetPath)) {
            ERROR_LOG("%s", errorMsg.c_str());
            return false;
        }
    } else {
        targetPath = "";
        INFO_LOG("No model specified, using default behavior");
    }
    return true;
}

bool ClipInfer::ParseCmdLine(const std::vector<std::string>& args, std::string &aclConfigPath)
{
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& opt = args[i];
        if (opt == "--help" || opt == "-h") {
            INFO_LOG("Usage: [--help] [--imgmodel OM_MODEL_PATH] [--txtmodel OM_MODEL_PATH] [--acl "
                     "ACL_CONFIG_PATH] [--input CFG_PATH] [--loop LOOP_COUNT]");
            return false;
        } else if (opt == "--imgmodel" || opt == "-j") {
            if (i + 1 >= args.size()) {
                ERROR_LOG("parse model path error");
                return false;
            }
            if (!ParseOption('j', args[++i], imgOmPath_, "parse model path error", aclConfigPath)) {
                return false;
            }
        } else if (opt == "--txtmodel" || opt == "-t") {
            if (i + 1 >= args.size()) {
                ERROR_LOG("parse text model path error");
                return false;
            }
            if (!ParseOption('t', args[++i], txtOmPath_, "parse text model path error", aclConfigPath)) {
                return false;
            }
        } else if (opt == "--acl" || opt == "-a") {
            if (i + 1 >= args.size()) {
                ERROR_LOG("parse acl config path error");
                return false;
            }
            if (!ParseOption('a', args[++i], aclConfigPath, "", aclConfigPath)) {
                return false;
            }
        } else {
            ERROR_LOG("unknown option: %s", opt.c_str());
            return false;
        }
    }
    return true;
}

void ClipInfer::InitFromConfig(ChineseClipParam &cfgParam)
{
    txtList_ = cfgParam.txtList;
    imgList_ = cfgParam.imgList;
    resultDir_ = cfgParam.resultDir;
    doAccuary_ = cfgParam.doAccuary;
    loop_ = cfgParam.performance ? 1 : loop_;
    LOG(INFO) << "infer " << txtList_ << " img: " << imgList_;
    LOG(INFO) << "doAccuary_ " << doAccuary_ << " performance " << loop_;
    imgFileList_ = ParseFileList(imgList_);
    ReadTxtToVector(txtList_, txtFileList_);
}

} // namespace Infer
