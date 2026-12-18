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

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "model.h"
#include "param.h"

namespace Infer {
struct Yolov10Param {
    int srcImgWidth;
    int srcImgHeight;
    int targetWidth;
    int targetHeight;
    std::string saveBin;
    std::string saveTxt;
    PlatformType platformType;
    int InitParam(const std::string &cfgPath)
    {
        auto cfg = ReadCfgFile(cfgPath);
        try {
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

class Yolo10Process : public BaseProcess {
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

private:
    Result ReadImgFileToBuf(cv::Mat &chwImg, TensorDesc &desc, TensorBuf &inBuf);
    cv::Mat Letterbox(const cv::Mat &img, const cv::Size &targetSize, bool scaleup);
    cv::Mat HwcToChw(const cv::Mat &hwcImg);
    Result ReadImgToBufDlite(const cv::Mat &mat, const TensorDesc &desc, TensorBuf &inBuf);
    
    struct BBox {
        float x1, y1, x2, y2;
        float score;
        int label;
    };
    
    void ProcessPerDectectionInner(float *outData, int maxDet, int nc, std::vector<BBox> &detections);
    void ProcessPerDectectionInnerNNN(float *outData, int maxDet, int nc, std::vector<BBox> &detections);
    void ParseRowBasedOutput(float *outData, int numBoxes, int numClasses,
        std::vector<float> &boxes, std::vector<float> &scores);
    void ClipBoxes(std::vector<BBox> &detections, int height, int width);
    void ScaleBoxes(std::vector<BBox> &detections, const std::string &filePath, const Yolov10Param &cfgParam);
    void SaveResultBbox(std::vector<BBox> &bboxs, const std::string &filePath, const Yolov10Param &cfgParam);
    void SaveResultBin(std::vector<TensorBuf> &outBufs, const std::string &filePath, const Yolov10Param &cfgParam);
    void Bbox2xywh(std::vector<BBox> &detections);
    Result DecodeOutput(std::vector<TensorBuf> &tensorBufs, std::vector<TensorDesc> &tensorDescs,
        const Yolov10Param &cfgParam, std::vector<BBox> &detections);
    Result DecodeSingleOutput(float *data, const TensorDesc &desc, std::vector<BBox> &detections);
#ifdef YOLOV10S_CV610
    Result ReassembleSplitReports(const std::vector<TensorBuf> &tensorBufs,
        const std::vector<TensorDesc> &tensorDescs, std::vector<float> &assembled);
#endif
    static void FindMaxScores(const std::vector<float> &scores, int numBoxes, int numClasses,
        std::vector<float> &maxScores, std::vector<int> &maxIndices);
    static void CollectDetections(const std::vector<std::pair<float, int>> &allScores,
        int finalCount, const std::vector<float> &boxes, int numClasses,
        std::vector<BBox> &detections);
};

}
