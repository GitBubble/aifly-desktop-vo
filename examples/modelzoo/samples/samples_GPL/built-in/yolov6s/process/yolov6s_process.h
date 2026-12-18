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

#include <opencv2/opencv.hpp>
#include "model.h"
#include "utils.h"

namespace Infer {
using namespace std;

struct Yolov6sParam {
    int srcImgWidth;
    int srcImgHeight;
    int targetWidth;
    int targetHeight;
    float confThres;
    float nmsThres;
    std::string saveBin;
    std::string saveTxt;
    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
            if (cfg.find("conf_threshold") == cfg.end()) {
                throw std::runtime_error("未找到conf_threshold配置");
            }
            confThres = stof(cfg["conf_threshold"]);

            if (cfg.find("nms_threshold") == cfg.end()) {
                throw std::runtime_error("未找到nms_threshold配置");
            }
            nmsThres = stof(cfg["nms_threshold"]);

            if (cfg.find("save_result_bin") == cfg.end()) {
                throw std::runtime_error("未找到save_result_bin配置");
            }
            saveBin = cfg["save_result_bin"];

            if (cfg.find("save_result_txt") == cfg.end()) {
                throw std::runtime_error("未找到save_result_txt配置");
            }
            saveTxt = cfg["save_result_txt"];

            if (cfg.find("img_width") == cfg.end()) {
                throw std::runtime_error("未找到img_width配置");
            }
            targetWidth = stoi(cfg["img_width"]);

            if (cfg.find("img_height") == cfg.end()) {
                throw std::runtime_error("未找到img_height配置");
            }
            targetHeight = stoi(cfg["img_height"]);
        } catch (const std::exception& e) {
            LOG(ERROR) << "解析配置参数时出错: " << e.what();
            return -1;
        }
        return 0;
    }
};

class Yolov6sProcess : public BaseProcess {
public:
    int32_t PreProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<TensorBuf>& inBufs, std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& outBufs, std::vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PreProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& outBufs,
        std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param) override;
    int32_t PostProcess(std::vector<std::string>& fileLists, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& descs, std::optional<std::reference_wrapper<std::any>> param) override;
private:
    struct BBox {
        float x1, y1, x2, y2, score;
        int classId;
        int cocoClassId;
    };

    struct PostProcParam {
        float scale = 0.0f;
        int padWidth = 0;
        int padHeight = 0;
    };

    // preprocess
    cv::Mat HwcToChw(const cv::Mat &hwcImg);
    cv::Mat Letterbox(const cv::Mat &img, const cv::Size &targetSize, bool scaleup);
    Result ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf);

    // post_process
    void SortResults(vector<BBox>& results);
    void ScaleBoxes(vector<BBox>& boxes, int originalWidth, int originalHeight, PostProcParam &tmpParam);
    void CalculateScaleAndPad(int originalHeight, int originalWidth, int targetWidth, int targetHeight,
        PostProcParam &tmpParam);
    float CalcIou(const BBox& boxI, const BBox& boxJ);
    void NmsPerClass(vector<BBox>& clsBoxes, float iouThres, vector<BBox>& nmsResult);
    void SuppressOverlapped(const vector<BBox>& clsBoxes, vector<bool>& keep, size_t keepIdx, float iouThres);
    vector<BBox> BatchedNMS(vector<BBox>& boxes, float iouThres);
    std::vector<BBox> GetBBox(const float* data, float confThres, int actualBoxDim);
    const float* GetOutDataAsFP32(const TensorBuf& buf, const TensorDesc& desc, std::vector<float>& preds);
    string GetFileName(const string& path);
    void SaveResult(std::vector<TensorBuf>& outBufs, const vector<BBox>& nmsResult, const std::string& fileName,
        const std::string& saveBin, const std::string& saveTxt);
    void SaveTxtResults(const vector<BBox>& sortedResult, const string& saveTxt, const string& fileName);
};
}

