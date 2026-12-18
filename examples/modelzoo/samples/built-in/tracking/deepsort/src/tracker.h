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

#ifndef TRACKER_H
#define TRACKER_H

#include <map>
#include <vector>

#include "NearestNeighborDistanceMetric.h"
#include "TrackObj.h"

namespace deepsort {

// 前置声明对外界暴露的单个追踪目标结构体
struct Track {
    int id;
    float x1, y1, width, height;
};

struct MatchResult {
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatchedTracks;
    std::vector<int> unmatchedDetections;
};

class Tracker {
public:
    Tracker(NearestNeighborDistanceMetric *metric, float maxIouDistance,
           int maxAge, int nInit);
    ~Tracker();

    void Predict();
    void Update(const std::vector<BoundingBox> &measurements,
                const std::vector<std::vector<float>> &features,
                const std::vector<int> &classIds);

    std::vector<Track> GetConfirmedTracks() const;

private:
    NearestNeighborDistanceMetric *metric_;
    float maxIouDistance_;
    int maxAge_;
    int nInit_;

    std::vector<TrackObj> tracks_;

    void SplitTracksByConfirmation(std::vector<int> &confirmedTracks,
                                   std::vector<int> &unconfirmedTracks) const;
    void CollectIouCandidates(const std::vector<int> &unconfirmedTracks,
                              const std::vector<int> &unmatchedTracksA,
                              std::vector<int> &iouCandidates) const;
    void DeleteExpiredTracks(const std::vector<int> &finalUnmatchedTracks);
    void UpdateMetric();

    MatchResult LinearAssignment(const std::vector<std::vector<double>> &costMatrix,
                                 float maxDistance,
                                 const std::vector<int> &tracksCandidates,
                                 const std::vector<int> &detectionsCandidates);

    MatchResult MatchFeatures(const std::vector<BoundingBox> &measurements,
                              const std::vector<std::vector<float>> &features,
                              const std::vector<int> &confirmedTracks);

    MatchResult MatchIoU(const std::vector<BoundingBox> &measurements,
                         const std::vector<int> &iouCandidates,
                         const std::vector<int> &unmatchedDetections);

    float CalculateIouDistance(const BoundingBox &a, const BoundingBox &b);
};

} // namespace deepsort

#endif // TRACKER_H
