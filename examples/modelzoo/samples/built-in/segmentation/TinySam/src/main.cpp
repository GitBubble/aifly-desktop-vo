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

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>

#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <sys/stat.h>

#include "mdl_base.h"
#include "log.h"
#include "model.h"
#include "SAMBoxPredictor.h"

using json = nlohmann::json;
using namespace cv;
using namespace std;
using namespace Infer;

namespace {
constexpr mode_t DIR_PERMISSIONS = 0777;
constexpr int GREEN_CHANNEL_VALUE = 255;
constexpr double BLEND_ALPHA = 0.5f;
constexpr int MODEL_PATH_COUNT = 3;
constexpr int COCO_IMGID_WIDTH = 12;
constexpr int JSON_FILE_ARGV_INDEX = 1;
constexpr int IMAGE_DIR_ARGV_INDEX = 2;
constexpr int MODEL_PATH_ARGV_INDEX = 3;

struct ProcessCtx {
    Mat& origImageBGR;
    const std::string& imageDir;
    TinySam::SAMBoxPredictor& predictor;
    int preImgId {-1};
};
}  // namespace

static std::vector<json> ReadResFromJson(const std::string& jsonFilePath)
{
    // 1. 打开JSON文件
    std::ifstream ifs(jsonFilePath);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open JSON file: " + jsonFilePath);
    }

    // 2. 解析JSON内容
    json jsonData;
    try {
        ifs >> jsonData;
    } catch (const json::parse_error& e) {
        throw std::runtime_error("JSON parse error: " + std::string(e.what()));
    }

    // 3. 检查是否为数组格式
    if (!jsonData.is_array()) {
        throw std::runtime_error("JSON file is not a valid array format");
    }

    // 4. 转换为vector<json::json>
    std::vector<json> resList = jsonData.get<std::vector<json>>();
    return resList;
}

static std::vector<std::string> SplitString(const std::string& s, char delim)
{
    std::vector<std::string> result;
    std::stringstream ss(s);
    std::string item;

    // 按分隔符循环读取子串
    while (std::getline(ss, item, delim)) {
        if (!item.empty()) {
            result.push_back(item);
        }
    }
    return result;
}

static void ProcessImage(json& resIns, ProcessCtx& ctx, size_t i)
{
    if (!resIns.contains("image_id") || !resIns["image_id"].is_number_integer()) {
        LOG(ERROR) << "Warning: Element " << i << " has no valid image_id, skip";
        return;
    }
    int imgId = resIns["image_id"].get<int>();
    std::ostringstream oss;
    oss << std::setfill('0') << std::setw(COCO_IMGID_WIDTH) << imgId << ".jpg";
    std::string imgFileName = oss.str();

    if (ctx.preImgId != imgId) {
        std::string fullImgPath = ctx.imageDir + "/" + imgFileName;
        Mat image = cv::imread(fullImgPath);
        if (image.empty()) {
            ctx.preImgId = imgId;
            return;
        }
        ctx.origImageBGR = image.clone();
        cvtColor(image, image, COLOR_BGR2RGB);
        ctx.predictor.setImage(image);
        ctx.preImgId = imgId;
    }
    float x = resIns["bbox"][0].get<float>();
    float y = resIns["bbox"][1].get<float>();
    float width = resIns["bbox"][2].get<float>();
    float height = resIns["bbox"][3].get<float>();
    vector<float> boxes = {x, y, x + width, y + height};
    pair<float, Mat> result = ctx.predictor.predict(boxes);
    Mat mask = result.second;
    if (!mask.empty() && !ctx.origImageBGR.empty()) {
        Mat overlay = ctx.origImageBGR.clone();
        Mat greenOnly(overlay.size(), overlay.type(), Scalar(0, GREEN_CHANNEL_VALUE, 0));
        Mat blended;
        addWeighted(overlay, BLEND_ALPHA, greenOnly, BLEND_ALPHA, 0, blended);
        blended.copyTo(overlay, mask);
        std::string outPath = "out/" + std::to_string(imgId) + "_" + std::to_string(i) + ".jpg";
        cv::imwrite(outPath, overlay);
        LOG(INFO) << "mask saved to " << outPath;
    }
    LOG(INFO) << "bbox " << i << " process successfully";
}

int main(int argc, char* argv[])
{
    if (argc != MODEL_PATH_COUNT + 1) {
        LOG(ERROR) << "【使用错误】参数数量不符";
        LOG(INFO) << "正确用法: " << argv[0] << " <json文件路径> <图片目录> <模型路径1;模型路径2;模型路径3>";
        return -1;
    }
    std::string jsonFilePath = argv[JSON_FILE_ARGV_INDEX];
    std::string imageDir = argv[IMAGE_DIR_ARGV_INDEX];

    std::vector<std::string> modelPaths = SplitString(argv[MODEL_PATH_ARGV_INDEX], ':');
    if (modelPaths.size() != MODEL_PATH_COUNT) {
        LOG(ERROR) << "【使用错误】模型路径数量错误";
        LOG(INFO) << "需传入3个模型路径(用:分隔)，实际传入: " << modelPaths.size() << "个";
        return -1;
    }
    EnvInit();
    TinySam::SAMBoxPredictor predictor;
    predictor.loadModel(modelPaths);
    struct stat info;
    if (stat("result", &info) != 0) {
        mkdir("result", DIR_PERMISSIONS);
    }
    if (stat("out", &info) != 0) {
        mkdir("out", DIR_PERMISSIONS);
    }
    std::vector<json> resList = ReadResFromJson(jsonFilePath);
    Mat origImageBGR;
    ProcessCtx ctx{origImageBGR, imageDir, predictor};
    for (size_t i = 0; i < resList.size(); ++i) {
        json& resIns = resList[i];
        ProcessImage(resIns, ctx, i);
    }
    LOG(INFO) << "completed";
    predictor.UnLoadModel();
    EnvDeinit();
    return 0;
}