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
#pragma once

#include <any>
#include <optional>
#include <vector>
#include <functional>
#include <utility>
#include <unordered_map>
#include "mdl_base.h"

namespace Infer {
struct Tensor {
    Tensor(): buf(), desc() {}
    Tensor(const TensorBuf& tensorBuf, const TensorDesc& tensorDesc)
        : buf(tensorBuf), desc(tensorDesc) {}
    struct TensorBuf buf;
    struct TensorDesc desc;
};

int32_t EnvInit(const std::string& configPath = "");
int32_t EnvDeinit();

enum FileType {
    SingelImageFile,
    JsonFile
};

enum ModelType {
    Unknown,
    Resnet50,
    VGG16,
    Yolov5,
    Yolov3,
    Unet,
    Yolov7,
    Yolov11sSeg,
    Yolov6s,
    Yolov10s,
    Yolov8s,
    Yolov8sWorld,
    FireDetection
};

using ProcessFunc = std::function<bool(std::vector<std::string>&, std::vector<TensorBuf>&,
    std::vector<TensorDesc>&, std::optional<std::reference_wrapper<std::any>> param)>;

class BaseProcess {
public:
    virtual int32_t PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) = 0;
    virtual int32_t PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) = 0;
    virtual int32_t PreProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& outBufs,
        std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param) = 0;
    virtual int32_t PostProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param) = 0;
};

class Model {
public:

    virtual ~Model() = default;
    Model() : mdl_(MdlCreate()) {}
    int32_t Load(const std::string& modelPath, ModelType modelType);
    int32_t Load(const std::string& modelPath);
    int32_t Unload();

    int32_t Infer(const std::string& filePath, FileType fileType = JsonFile,
        std::optional<std::reference_wrapper<std::any>> param = std::nullopt);

    void SetProcessFunc(BaseProcess &func);

    PlatformType GetPlatformType();

private:
    std::vector<TensorDesc> mdlInputDescs_;
    std::vector<TensorDesc> mdlOutputDescs_;
    const std::shared_ptr<MdlBase> mdl_;
    ProcessFunc preprocessFunc_ = nullptr;
    ProcessFunc postprocessFunc_ = nullptr;
    BaseProcess *processFunc_ = nullptr;
    int32_t CheckProcessFunc();
    static const std::unordered_map<ModelType, std::pair<ProcessFunc, ProcessFunc>> modelTypeToProcessMap_;
};
}
