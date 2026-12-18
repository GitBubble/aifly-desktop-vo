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

#include <any>
#include <optional>
#include <vector>
#include <string>

namespace Infer {
// 关键点结构：坐标、置信度与描述向量
struct KeyPoint {
    float x, y, score;
    std::vector<float> descriptor; // 256维
};

std::string ExtractFilename(const std::string &filePath);

std::vector<KeyPoint> ProcessKeypoints(const std::vector<float> &semi, const std::vector<float> &desc);

void VisualizeKeypoints(const std::vector<KeyPoint>& keypoints, const std::string& imagePath,
                        const std::string& outputPath);
} // namespace Infer
