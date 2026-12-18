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

#include <climits>
#include <cstdio>

#include "mdl_base.h"
#include "log.h"

using namespace Infer;
using namespace std;

namespace {
constexpr float MS2S = 1000.0f;
constexpr int INBUF_EXTRA_SIZE = 4;
constexpr int TIME_PRECISION = 2;
constexpr size_t SHORT_OPT_PREFIX_LEN = 2;

struct InferParam {
    string omModelPath;
    string aclConfigPath;
    size_t loop {1};
};
}  // namespace

static bool PathToRealPath(const std::string &path, std::string &realPath)
{
    if (path.empty()) {
        return false;
    }
    if (path.length() > PATH_MAX) {
        return false;
    }
    char tmpPath[PATH_MAX] = {};
    if (realpath(path.c_str(), tmpPath) == nullptr) {
        return false;
    }
    realPath = tmpPath;
    return true;
}

static char MapOption(const std::string &key)
{
    if (key == "-m" || key == "--model") {
        return 'm';
    }
    if (key == "-a" || key == "--acl") {
        return 'a';
    }
    if (key == "-l" || key == "--loop") {
        return 'l';
    }
    return 0;
}

static bool ApplyOption(char opt, const std::string &value, InferParam &inferParam)
{
    if (opt == 'm') {
        if (!PathToRealPath(value, inferParam.omModelPath)) {
            LOG(ERROR) << "parse model path error";
            return false;
        }
        return true;
    }
    if (opt == 'a') {
        if (!PathToRealPath(value, inferParam.aclConfigPath)) {
            LOG(ERROR) << "parse acl config path error";
            return false;
        }
        return true;
    }
    if (opt == 'l') {
        try {
            inferParam.loop = std::stoull(value);
        } catch (const std::exception& e) {
            LOG(ERROR) << "incorrect input after -l/--loop, " << value;
            return false;
        }
        return true;
    }
    return false;
}

static int ParseCmd(const std::vector<std::string> &args, InferParam &inferParam)
{
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string &arg = args[i];
        std::string key = arg;
        std::string value;
        bool hasInlineValue = false;
        size_t eqPos = arg.find('=');
        if (eqPos != std::string::npos) {
            key = arg.substr(0, eqPos);
            value = arg.substr(eqPos + 1);
            hasInlineValue = true;
        }
        char opt = MapOption(key);
        if (opt == 0 && arg.size() > SHORT_OPT_PREFIX_LEN && arg[0] == '-' && arg[1] != '-') {
            opt = MapOption(std::string("-") + arg[1]);
            value = arg.substr(SHORT_OPT_PREFIX_LEN);
        }
        if (opt == 0) {
            if (!arg.empty() && arg[0] == '-') {
                LOG(ERROR) << "incorrect config";
                return -1;
            }
            continue;
        }
        if (!hasInlineValue && value.empty()) {
            if (i + 1 >= args.size()) {
                LOG(ERROR) << "incorrect config";
                return -1;
            }
            value = args[++i];
        }
        if (!ApplyOption(opt, value, inferParam)) {
            return -1;
        }
    }
    return 0;
}

static int ModelInfer(InferParam &inferParam)
{
    std::shared_ptr<MdlBase> model = MdlCreate();
    int ret = model->LoadModel(inferParam.omModelPath);
    if (ret != 0) {
        LOG(ERROR) << "load model failed, path : " << inferParam.omModelPath;
        return ret;
    }
    /* set in and out bufs, only support single input */
    std::vector<TensorBuf> inBufs;
    std::vector<TensorBuf> outBufs;
    TensorDesc desc;
    size_t inputNum = model->GetInTensorNum();
    size_t outputNum = model->GetOutTensorNum();
    for (size_t i = 0; i < inputNum; i++) {
        model->GetInTensorDescByIdx(i, desc);
        inBufs.emplace_back(desc.defaultSize, desc.defaultStride);
    }
    for (size_t i = 0; i < outputNum; i++) {
        model->GetOutTensorDescByIdx(i, desc);
        outBufs.emplace_back(desc.defaultSize, desc.defaultStride);
    }
    inBufs.emplace_back(INBUF_EXTRA_SIZE, 0);
    std::chrono::microseconds dur(0);
    auto start = std::chrono::high_resolution_clock::now();
    for (size_t j = 0; j < inferParam.loop; j++) {
        ret = model->Execute(inBufs, outBufs);
        if (ret != SUCCESS) {
            LOG(ERROR) << "execute inference failed";
            model->UnLoadModel();
            return ret;
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    dur += std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    float msDur = static_cast<float>(dur.count()) / (inferParam.loop * MS2S);
    LOG(DEBUG) << std::fixed << std::setprecision(TIME_PRECISION)
               << "api execution time: " << msDur << "ms, "
               << "frame rate: " << (MS2S / msDur) << "fps";
    msDur = *(static_cast<float*>(inBufs[inBufs.size() - 1].GetRawPtr())) / (inferParam.loop * MS2S);
    LOG(INFO) << std::fixed << std::setprecision(TIME_PRECISION)
              << "execution time: " << msDur << "ms, "
              << "frame rate: " << (MS2S / msDur) << "fps";
    model->UnLoadModel();
    return 0;
}

int main(int argc, char *argv[])
{
    std::vector<std::string> cmdArgs(argv + 1, argv + argc);
    InferParam inferParam;
    if (ParseCmd(cmdArgs, inferParam) != 0) {
        LOG(ERROR) << "fail to parse cmd";
        return -1;
    }
    int ret = DevInit(inferParam.aclConfigPath);
    if (ret != 0) {
        LOG(ERROR) << "dev init failed";
        return -1;
    }
    ret = ModelInfer(inferParam);
    if (ret != 0) {
        LOG(ERROR) << "model infer failed";
        DevDeInit();
        return -1;
    }
    DevDeInit();
    return 0;
}