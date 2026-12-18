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

#include "tracker.h"
#include <algorithm>
#include <iostream>
#include "HungarianAlgorithm.h"

namespace {
const float GATING_THRESHOLD = 9.4877f;  // 卡方分布 4 自由度 95% 置信度门限值
const double GATING_COST = 1e5;          // 门控截断时赋予的极大惩罚代价，等效禁止匹配
} // namespace

using namespace deepsort;

Tracker::Tracker(NearestNeighborDistanceMetric *metric, float maxIouDistance,
                 int maxAge, int nInit)
    : metric_(metric), maxIouDistance_(maxIouDistance), maxAge_(maxAge),
      nInit_(nInit) {}

Tracker::~Tracker()
{
    if (metric_) {
        delete metric_;
    }
}

void Tracker::Predict()
{
    for (auto &track : tracks_) {
        track.Predict();
    }
}

float Tracker::CalculateIouDistance(const BoundingBox &a,
                                    const BoundingBox &b)
{
    float w1 = a.a * a.h;
    float h1 = a.h;
    float x1 = a.x - w1 / 2.0f;
    float y1 = a.y - h1 / 2.0f;
    float w2 = b.a * b.h;
    float h2 = b.h;
    float x2 = b.x - w2 / 2.0f;
    float y2 = b.y - h2 / 2.0f;

    float interW = std::max(0.0f, std::min(x1 + w1, x2 + w2) - std::max(x1, x2));
    float interH = std::max(0.0f, std::min(y1 + h1, y2 + h2) - std::max(y1, y2));

    float intersectionArea = interW * interH;
    float unionArea = w1 * h1 + w2 * h2 - intersectionArea;
    if (unionArea <= 0.0f) {
        return 1.0f;  // 无交集时返回最大距离
    }
    return 1.0f - (intersectionArea / unionArea);
}

// ==========================================
// 阶段一匹配器 (主匹配)：表观特征与运动状态的联合级联匹配
// ==========================================
MatchResult Tracker::MatchFeatures(const std::vector<BoundingBox> &measurements,
    const std::vector<std::vector<float>> &features,
    const std::vector<int> &confirmedTracks)
{
    MatchResult result;
    if (confirmedTracks.empty() || measurements.empty()) {
        for (size_t d = 0; d < measurements.size(); ++d) {
            result.unmatchedDetections.push_back(d);
        }
        result.unmatchedTracks = confirmedTracks;
        return result;
    }

    std::vector<int> trackIndices(confirmedTracks.size(), 0);
    for (size_t i = 0; i < confirmedTracks.size(); ++i) {
        trackIndices[i] = tracks_[confirmedTracks[i]].trackId_;
    }

    std::vector<std::vector<float>> costMatrix =
        metric_->Distance(features, trackIndices);
    std::vector<std::vector<double>> costMatrixDouble(
        costMatrix.size(), std::vector<double>(measurements.size(), 0.0));

    for (size_t r = 0; r < costMatrix.size(); ++r) {
        for (size_t c = 0; c < costMatrix[0].size(); ++c) {
            float mDist = tracks_[confirmedTracks[r]].kf_.GetMahalanobisDistance(
                measurements[c]);
            costMatrixDouble[r][c] = (mDist > GATING_THRESHOLD) ? GATING_COST : costMatrix[r][c];
        }
    }

    std::vector<int> detectionIndices(measurements.size());
    for (size_t d = 0; d < measurements.size(); ++d) {
        detectionIndices[d] = d;
    }

    result = LinearAssignment(costMatrixDouble, metric_->GetMaxCosineDistance(),
        confirmedTracks, detectionIndices);
    return result;
}

// ==========================================
// 阶段二匹配器 (接力匹配)：基于物理坐标系空间的 IoU 兜底匹配
// 主要针对第一阶段因为表观特征残缺、形变或被遮挡而漏掉的目标，进行基于物理惯性的强行"拉一把"关联
// ==========================================
MatchResult Tracker::MatchIoU(const std::vector<BoundingBox> &measurements,
    const std::vector<int> &iouCandidates,
    const std::vector<int> &unmatchedDetections)
{
    MatchResult result;
    if (iouCandidates.empty() || unmatchedDetections.empty()) {
        result.unmatchedDetections.insert(result.unmatchedDetections.end(),
            unmatchedDetections.begin(),
            unmatchedDetections.end());
        result.unmatchedTracks.insert(result.unmatchedTracks.end(),
            iouCandidates.begin(),
            iouCandidates.end());
        return result;
    }

    std::vector<std::vector<double>> iouCostMatrix(
        iouCandidates.size(),
        std::vector<double>(unmatchedDetections.size(), 0.0));

    for (size_t r = 0; r < iouCandidates.size(); ++r) {
        int tIdx = iouCandidates[r];
        for (size_t c = 0; c < unmatchedDetections.size(); ++c) {
            int dIdx = unmatchedDetections[c];
            float cost =
                CalculateIouDistance(tracks_[tIdx].mean_, measurements[dIdx]);
            iouCostMatrix[r][c] = (cost > maxIouDistance_) ? GATING_COST : cost;
        }
    }

    result = LinearAssignment(iouCostMatrix, maxIouDistance_, iouCandidates,
        unmatchedDetections);
    return result;
}

void Tracker::SplitTracksByConfirmation(
    std::vector<int> &confirmedTracks,
    std::vector<int> &unconfirmedTracks) const
{
    for (size_t i = 0; i < tracks_.size(); i++) {
        if (tracks_[i].IsConfirmed()) {
            confirmedTracks.push_back(i);
        } else {
            unconfirmedTracks.push_back(i);
        }
    }
}

void Tracker::CollectIouCandidates(
    const std::vector<int> &unconfirmedTracks,
    const std::vector<int> &unmatchedTracksA,
    std::vector<int> &iouCandidates) const
{
    // 收集候选：尚未确认的 Tentative 航迹 + 第一阶段仅失联 1 帧的航迹
    iouCandidates = unconfirmedTracks;
    for (int tIdx : unmatchedTracksA) {
        if (tracks_[tIdx].timeSinceUpdate_ == 1) {
            iouCandidates.push_back(tIdx);
        }
    }
}

void Tracker::DeleteExpiredTracks(const std::vector<int> &finalUnmatchedTracks)
{
    // 冷板凳标记丢失并集中销毁所有已超过寿命期限的僵尸目标
    for (int tIdx : finalUnmatchedTracks) {
        tracks_[tIdx].MarkMissed();
    }
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [](const TrackObj &t) { return t.IsDeleted(); }),
                  tracks_.end());
}

void Tracker::UpdateMetric()
{
    // 在相似度滑窗存储器中提交局部增量特征，保持最新的记忆样貌模板
    std::vector<int> activeTargets;
    std::vector<std::vector<float>> activeFeats;
    std::vector<int> tgtIds;
    for (auto &t : tracks_) {
        activeTargets.push_back(t.trackId_);
        activeFeats.push_back(t.features_);
        tgtIds.push_back(t.trackId_);
    }
    metric_->PartialFit(activeFeats, tgtIds, activeTargets);
}

// ==========================================
// 全局生命周期调度入口
// 承担级联路由、新航迹注卷分离、僵尸航迹剪枝等管家任务
// ==========================================
void Tracker::Update(const std::vector<BoundingBox> &measurements,
                     const std::vector<std::vector<float>> &features,
                     const std::vector<int> &classIds)
{
    std::vector<int> confirmedTracks;
    std::vector<int> unconfirmedTracks;

    SplitTracksByConfirmation(confirmedTracks, unconfirmedTracks);

    // --- 第一级联阶段：特征深度学习主匹配 (严苛匹配) ---
    MatchResult featureResult = MatchFeatures(measurements, features, confirmedTracks);

    // --- 第二备用阶段：IoU 空间相交补漏兜底 (宽容接力匹配) ---
    std::vector<int> iouCandidates;
    CollectIouCandidates(unconfirmedTracks, featureResult.unmatchedTracks, iouCandidates);

    // 如果丢了超过两帧，不用 IoU 匹配，彻底被剥离
    std::vector<int> finalUnmatchedTracks;
    for (int tIdx : featureResult.unmatchedTracks) {
        if (tracks_[tIdx].timeSinceUpdate_ != 1) {
            finalUnmatchedTracks.push_back(tIdx);
        }
    }

    MatchResult iouResult = MatchIoU(measurements, iouCandidates, featureResult.unmatchedDetections);

    // 合并两阶段的匹配结果
    std::vector<std::pair<int, int>> matches = std::move(featureResult.matches);
    matches.insert(matches.end(), iouResult.matches.begin(), iouResult.matches.end());
    finalUnmatchedTracks.insert(finalUnmatchedTracks.end(),
                                iouResult.unmatchedTracks.begin(),
                                iouResult.unmatchedTracks.end());

    // 更新最终通过匈牙利角斗胜出匹配的大名单状态
    for (auto &match : matches) {
        tracks_[match.first].Update(measurements[match.second],
                                    features[match.second], classIds[match.second]);
    }

    // 对无任何匹配接壤的新生观测单独实施建档初始化 (新进入探测视域)
    for (int dIdx : iouResult.unmatchedDetections) {
        TrackObj newTrack(measurements[dIdx], features[dIdx], classIds[dIdx],
                          maxAge_, nInit_);
        tracks_.push_back(newTrack);
    }

    // 剪枝过期航迹并更新度量存储器
    DeleteExpiredTracks(finalUnmatchedTracks);
    UpdateMetric();
}

std::vector<Track> Tracker::GetConfirmedTracks() const
{
    std::vector<Track> out;
    for (const auto &t : tracks_) {
        if (t.IsConfirmed() && t.timeSinceUpdate_ <= 1) {
            Track tOut;
            tOut.id = t.trackId_;

            // 将中心宽高格式逆向推导转换为左上点坐标 (即左上角x1/y1和宽/高格式)
            tOut.x1 = t.mean_.x - (t.mean_.a * t.mean_.h) / 2.0f;
            tOut.y1 = t.mean_.y - t.mean_.h / 2.0f;
            tOut.width = t.mean_.a * t.mean_.h;
            tOut.height = t.mean_.h;

            out.push_back(tOut);
        }
    }
    return out;
}

// --- 封装：将匈牙利解与合规判定归纳到 LinearAssignment 模型中 ---
MatchResult Tracker::LinearAssignment(
    const std::vector<std::vector<double>> &costMatrix, float maxDistance,
    const std::vector<int> &tracksCandidates,
    const std::vector<int> &detectionsCandidates)
{
    MatchResult result;
    if (tracksCandidates.empty() || detectionsCandidates.empty()) {
        result.unmatchedTracks.insert(result.unmatchedTracks.end(), tracksCandidates.begin(),
            tracksCandidates.end());
        result.unmatchedDetections.insert(result.unmatchedDetections.end(),
            detectionsCandidates.begin(),
            detectionsCandidates.end());
        return result;
    }

    std::vector<std::vector<double>> costMatrixCopy = costMatrix;
    HungarianAlgorithm hungAlgo;
    std::vector<int> assignment;
    hungAlgo.Solve(costMatrixCopy, assignment);

    for (size_t d = 0; d < detectionsCandidates.size(); ++d) {
        bool matched = false;
        for (size_t t = 0; t < assignment.size(); ++t) {
            if (assignment[t] == (int)d && costMatrix[t][d] <= maxDistance) {
                result.matches.push_back({tracksCandidates[t], detectionsCandidates[d]});
                matched = true;
                break;
            }
        }
        if (!matched) {
            result.unmatchedDetections.push_back(detectionsCandidates[d]);
        }
    }

    for (size_t t = 0; t < tracksCandidates.size(); ++t) {
        bool matched = false;
        for (size_t d = 0; d < assignment.size(); ++d) {
            if (assignment[t] == (int)d && costMatrix[t][d] <= maxDistance) {
                matched = true;
                break;
            }
        }
        if (!matched) {
            result.unmatchedTracks.push_back(tracksCandidates[t]);
        }
    }
    return result;
}
