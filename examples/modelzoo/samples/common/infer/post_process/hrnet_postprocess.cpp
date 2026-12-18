/*
 * Copyright (c) ModelZoo. 2025-2025. All rights reserved.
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

#include "hrnet_postprocess.h"
#include <fstream>
#include <map>
#include <opencv2/opencv.hpp>
#include <sys/stat.h>
#include "log.h"

namespace Infer {
using namespace std;
using namespace cv;

const int MAX_NUM_PEOPLE_DEFAULT = 30;
const int DETECTION_THRESHOLD_MASK = 255;
const int NMS_KERNEL_DEFAULT = 3;
const int NMS_PADDING_DEFAULT = 1;
const int NUM_JOINTS_COCO = 17;
const int TOPK_FACTOR = 2;
const int ALIGNMENT_64 = 64;
const int ALIGNMENT_OFFSET = 63;
const int HUMAN_SCALE_BASE = 200;
const int DIR_PERMISSIONS = 0777;
const int RESNET_DIM = 4;
const int NUM_OUTPUTS = 2;
const int COL_CONFIDENCE = 2;
const int DETECTION_VAL_SCALE = 100;
const int DET_DIMS = 3;
const int TAG_DIMS = 4;
const int DET_DIMS_2D = 2;
const int COORD_DIMS = 2;
const int VAL_DIMS = 1;

// 二进制I/O封装：模板函数接收具体类型指针，内部用stream的char_type转换
template<typename T>
static void WriteBinary(std::ostream& os, const T* ptr, std::streamsize size)
{
    os.write(reinterpret_cast<const std::ostringstream::char_type*>(ptr), size);
}

template<typename T>
static void ReadBinary(std::istream& is, T* ptr, std::streamsize size)
{
    is.read(reinterpret_cast<std::istringstream::char_type*>(ptr), size);
}

struct MunkresState {
    std::vector<int>& u;
    std::vector<int>& v;
    std::vector<int>& minvals;
    std::vector<int>& used;
    std::vector<int>& way;
    std::vector<int>& p;
    int m;
    int delta;
    int j1;
};

class Munkres {
public:
    void FindMinCost(int i0, int j0, const std::vector<std::vector<float>>& matrix,
                     MunkresState& state)
    {
        state.delta = std::numeric_limits<int>::max();
        state.j1 = 0;
        for (int j = 1; j <= state.m; ++j) {
            if (state.used[j] == 0) {
                float curFloat = matrix[i0 - 1][j - 1] - state.u[i0] - state.v[j];
                int cur = static_cast<int>(curFloat);
                if (cur < state.minvals[j]) {
                    state.minvals[j] = cur;
                    state.way[j] = j0;
                }
                if (state.minvals[j] < state.delta) {
                    state.delta = state.minvals[j];
                    state.j1 = j;
                }
            }
        }
    }

    void UpdatePotentials(MunkresState& state, int delta)
    {
        for (int j = 0; j <= state.m; ++j) {
            if (state.used[j]) {
                state.u[state.p[j]] += delta;
                state.v[j] -= delta;
            } else {
                state.minvals[j] -= delta;
            }
        }
    }

    std::vector<std::pair<int, int>> Compute(const std::vector<std::vector<float>>& costMatrix)
    {
        int n = costMatrix.size();
        int m = n > 0 ? costMatrix[0].size() : 0;
        std::vector<int> u(n + 1, 0);
        std::vector<int> v(m + 1, 0);
        std::vector<int> p(m + 1, 0);
        std::vector<int> way(m + 1, 0);
        std::vector<std::vector<float>> matrix = costMatrix;

        for (int i = 1; i <= n; ++i) {
            p[0] = i;
            std::vector<int> minvals(m + 1, std::numeric_limits<int>::max());
            std::vector<int> used(m + 1, 0);
            int j0 = 0;
            MunkresState state{u, v, minvals, used, way, p, m, 0, 0};
            do {
                used[j0] = 1;
                int i0 = p[j0];
                FindMinCost(i0, j0, matrix, state);
                UpdatePotentials(state, state.delta);
                j0 = state.j1;
            } while (p[j0] != 0);

            do {
                int j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
            } while (j0 != 0);
        }

        std::vector<std::pair<int, int>> result;
        for (int j = 1; j <= m; ++j) {
            if (p[j] != 0) {
                result.emplace_back(p[j] - 1, j - 1);
            }
        }
        return result;
    }
};

struct ParamsConfig {
    int numJoints;
    int maxNumPeople;
    float detThresh;
    float tagThresh;
    bool useDetVal;
    bool ignoreTooMuch;
    std::vector<int> jointOrder;
};

class Params {
public:
    int numJoints;
    int maxNumPeople;
    float detectionThreshold;
    float tagThreshold;
    bool useDetectionVal;
    bool ignoreTooMuch;
    std::vector<int> jointOrder;

    Params()
        : numJoints(NUM_JOINTS_COCO),
          maxNumPeople(MAX_NUM_PEOPLE_DEFAULT),
          detectionThreshold(0.1f),
          tagThreshold(1.0f),
          useDetectionVal(true),
          ignoreTooMuch(true),
          jointOrder({0, 1, 2, 3, 4, 5, 6, 11, 12, 7, 8, 9, 10, 13, 14, 15, 16})
    {
    }

    explicit Params(const ParamsConfig& config)
        : numJoints(config.numJoints),
          maxNumPeople(config.maxNumPeople),
          detectionThreshold(config.detThresh),
          tagThreshold(config.tagThresh),
          useDetectionVal(config.useDetVal),
          ignoreTooMuch(config.ignoreTooMuch),
          jointOrder(config.jointOrder)
    {
    }
};

struct TagLocVal {
    const cv::Mat& tagK;
    const cv::Mat& locK;
    const cv::Mat& valK;
};

struct JointData {
    cv::Mat validJoints;
    cv::Mat validTags;
};

struct PersonMap {
    std::map<float, cv::Mat>& jointDict;
    std::map<float, std::vector<cv::Mat>>& tagDict;
};

struct CostMatrixData {
    std::vector<std::vector<float>>& diffNormed;
    cv::Mat& diffSavedMat;
};

struct ProcessMatchContext {
    const JointData& joints;
    const std::vector<float>& groupedKeys;
    const cv::Mat& diffSavedMat;
    const Params& params;
    int idx;
    const cv::Mat& defaultMat;
};

struct TopKOutput {
    cv::Mat& valK;
    cv::Mat& indMat;
};

struct TopKParams {
    int h;
    int w;
    int topK;
    int tagDim;
    int numJoints;
};

struct TagLocOutput {
    cv::Mat& tagK;
    cv::Mat& locK;
};

std::vector<std::pair<int, int>> PyMaxMatch(const std::vector<std::vector<float>>& scores)
{
    Munkres munkres;
    return munkres.Compute(scores);
}

static bool ExtractValidJoints(const TagLocVal& tlv, int idx, float detectionThreshold, JointData& out)
{
    cv::Mat tags = tlv.tagK.row(idx);
    cv::Mat locs = tlv.locK.row(idx);
    cv::Mat vals = tlv.valK.row(idx);

    cv::Mat joints;
    cv::hconcat(locs, vals.reshape(1, vals.rows), joints);
    cv::hconcat(joints, tags, joints);

    cv::Mat mask;
    cv::compare(joints.col(COL_CONFIDENCE), detectionThreshold, mask, cv::CMP_GT);
    std::vector<int> validIndices;
    for (int r = 0; r < joints.rows; ++r) {
        if (mask.at<uchar>(r) == DETECTION_THRESHOLD_MASK) {
            validIndices.push_back(r);
        }
    }

    if (validIndices.empty()) {
        return false;
    }

    for (int r : validIndices) {
        out.validJoints.push_back(joints.row(r));
        out.validTags.push_back(tags.row(r));
    }
    out.validJoints = out.validJoints.reshape(joints.cols, validIndices.size());
    out.validTags = out.validTags.reshape(tags.cols, validIndices.size());
    return true;
}

static void InitPersonsFromFirstJoint(const cv::Mat& defaultMat, const cv::Mat& validJoints,
    const cv::Mat& validTags, int idx, PersonMap& persons)
{
    for (int r = 0; r < validJoints.rows; ++r) {
        float key = validTags.at<float>(r, 0);
        cv::Mat person = defaultMat.clone();
        person.row(idx) = validJoints.row(r);
        persons.jointDict[key] = person;
        persons.tagDict[key].push_back(validTags.row(r));
    }
}

static std::vector<cv::Mat> ComputeGroupedAvgTags(const std::vector<float>& groupedKeys,
    const std::map<float, std::vector<cv::Mat>>& tagDict,
    int validTagsCols)
{
    std::vector<cv::Mat> groupedTags;
    for (float key : groupedKeys) {
        cv::Mat avgTag = cv::Mat::zeros(1, validTagsCols, CV_32F);
        for (const cv::Mat& t : tagDict.at(key)) {
            avgTag += t;
        }
        avgTag /= static_cast<float>(tagDict.at(key).size());
        groupedTags.push_back(avgTag);
    }
    return groupedTags;
}

static void ComputeCostMatrix(const cv::Mat& validJoints, const cv::Mat& validTags,
    const std::vector<cv::Mat>& groupedTags, const Params& params, CostMatrixData& out)
{
    int numAdded = validJoints.rows;
    int numGrouped = groupedTags.size();
    out.diffNormed.assign(numAdded, std::vector<float>(numGrouped, 0.0f));
    out.diffSavedMat = cv::Mat::zeros(numAdded, numGrouped, CV_32F);

    for (int r = 0; r < numAdded; ++r) {
        cv::Mat tag = validTags.row(r);
        for (int c = 0; c < numGrouped; ++c) {
            cv::Mat diff = tag - groupedTags[c];
            float norm = static_cast<float>(cv::norm(diff, cv::NORM_L2));
            out.diffNormed[r][c] = norm;
            out.diffSavedMat.at<float>(r, c) = norm;
        }
    }

    if (params.useDetectionVal) {
        for (int r = 0; r < numAdded; ++r) {
            float val = validJoints.at<float>(r, COL_CONFIDENCE);
            for (int c = 0; c < numGrouped; ++c) {
                out.diffNormed[r][c] = std::round(out.diffNormed[r][c]) * DETECTION_VAL_SCALE - val;
            }
        }
    }

    if (numAdded > numGrouped) {
        for (int r = 0; r < numAdded; ++r) {
            out.diffNormed[r].resize(numAdded, 1e10f);
        }
    }
}

static void ProcessMatchResults(const std::vector<std::pair<int, int>>& pairs,
    const ProcessMatchContext& ctx, PersonMap& persons)
{
    int numAdded = ctx.joints.validJoints.rows;
    int numGrouped = ctx.groupedKeys.size();
    for (auto& pair : pairs) {
        int row = pair.first;
        int col = pair.second;
        if (row < numAdded && col < numGrouped &&
            ctx.diffSavedMat.at<float>(row, col) < ctx.params.tagThreshold) {
            float key = ctx.groupedKeys[col];
            persons.jointDict[key].row(ctx.idx) = ctx.joints.validJoints.row(row);
            persons.tagDict[key].push_back(ctx.joints.validTags.row(row));
        } else if (row < numAdded) {
            float key = ctx.joints.validTags.at<float>(row, 0);
            cv::Mat person = ctx.defaultMat.clone();
            person.row(ctx.idx) = ctx.joints.validJoints.row(row);
            persons.jointDict[key] = person;
            persons.tagDict[key].push_back(ctx.joints.validTags.row(row));
        }
    }
}

static void MatchExistingPersons(const JointData& joints, PersonMap& persons,
    const Params& params, int idx, const cv::Mat& defaultMat)
{
    std::vector<float> groupedKeys;
    for (auto& pair : persons.jointDict) {
        groupedKeys.push_back(pair.first);
        if (groupedKeys.size() >= static_cast<size_t>(params.maxNumPeople)) { break; }
    }
    if (params.ignoreTooMuch &&
        groupedKeys.size() == static_cast<size_t>(params.maxNumPeople)) {
        return;
    }
    std::vector<cv::Mat> groupedTags = ComputeGroupedAvgTags(groupedKeys, persons.tagDict, joints.validTags.cols);
    std::vector<std::vector<float>> diffNormed;
    cv::Mat diffSavedMat;
    CostMatrixData costData{diffNormed, diffSavedMat};
    ComputeCostMatrix(joints.validJoints, joints.validTags, groupedTags, params, costData);
    auto pairs = PyMaxMatch(costData.diffNormed);
    ProcessMatchContext ctx{joints, groupedKeys, costData.diffSavedMat, params, idx, defaultMat};
    ProcessMatchResults(pairs, ctx, persons);
}

std::vector<cv::Mat> MatchByTag(const cv::Mat& tagK, const cv::Mat& locK, const cv::Mat& valK, const Params& params)
{
    int numJoints = params.numJoints;
    cv::Mat defaultMat = cv::Mat::zeros(numJoints, 3 + tagK.cols, CV_32F);

    std::map<float, cv::Mat> jointDict;
    std::map<float, std::vector<cv::Mat>> tagDict;

    TagLocVal tlv{tagK, locK, valK};
    for (int i = 0; i < numJoints; ++i) {
        int idx = params.jointOrder[i];
        JointData jointData;
        if (!ExtractValidJoints(tlv, idx, params.detectionThreshold, jointData)) {
            continue;
        }
        PersonMap persons{jointDict, tagDict};
        if (i == 0 || jointDict.empty()) {
            InitPersonsFromFirstJoint(defaultMat, jointData.validJoints, jointData.validTags, idx, persons);
        } else {
            MatchExistingPersons(jointData, persons, params, idx, defaultMat);
        }
    }

    std::vector<cv::Mat> ans;
    for (auto& pair : jointDict) {
        ans.push_back(pair.second);
    }
    return ans;
}

class HeatmapParser {
public:
    HeatmapParser()
        : mParams(Params()),
          mTagPerJoint(false),
          mNmsKernel(NMS_KERNEL_DEFAULT),
          mNmsPadding(NMS_PADDING_DEFAULT)
    {
    }

    HeatmapParser(const Params& params, bool tagPerJoint,
                  int nmsKernel = NMS_KERNEL_DEFAULT, int nmsPadding = NMS_PADDING_DEFAULT)
        : mParams(params),
          mTagPerJoint(tagPerJoint),
          mNmsKernel(nmsKernel),
          mNmsPadding(nmsPadding)
    {
    }

    std::vector<cv::Mat> Match(const cv::Mat& tagK, const cv::Mat& locK, const cv::Mat& valK)
    {
        return MatchByTag(tagK, locK, valK, mParams);
    }

    std::pair<std::vector<cv::Mat>, std::vector<float>> Parse(const cv::Mat& det, const cv::Mat& tag,
                                                               bool adjust = true, bool refine = true)
    {
        cv::Mat tagK;
        cv::Mat locK;
        cv::Mat valK;
        TopK(det, tag, tagK, locK, valK);

        std::vector<cv::Mat> ans = Match(tagK, locK, valK);

        if (adjust) {
            this->Adjust(ans, det);
        }

        std::vector<float> scores;
        for (const cv::Mat& person : ans) {
            cv::Mat vals = person.col(COL_CONFIDENCE);
            scores.push_back(static_cast<float>(cv::mean(vals)[0]));
        }

        if (refine) {
            cv::Mat detNumpy = det.reshape(1, det.size[0]);
            cv::Mat tagNumpy = tag;

            if (!mTagPerJoint) {
                int sz_exp[] = {mParams.numJoints, tagNumpy.size[1], tagNumpy.size[2], tagNumpy.size[3]};
                cv::Mat tagExpanded = cv::Mat::zeros(4, sz_exp, CV_32F);

                for (int j = 0; j < mParams.numJoints; ++j) {
                    cv::Range ranges_exp[] = {
                        cv::Range(j, j + 1),
                        cv::Range::all(),
                        cv::Range::all(),
                        cv::Range::all()
                    };
                    tagNumpy.copyTo(tagExpanded(ranges_exp));
                }
                tagNumpy = tagExpanded;
            }

            for (size_t p = 0; p < ans.size(); ++p) {
                ans[p] = Refine(detNumpy, tagNumpy, ans[p]);
            }
        }

        return {ans, scores};
    }

private:
    Params mParams;
    bool mTagPerJoint;
    int mNmsKernel;
    int mNmsPadding;

    cv::Mat Nms(const cv::Mat& det)
    {
        CV_Assert(det.dims == DET_DIMS);
        int numJoints = det.size[0];
        int h = det.size[1];
        int w = det.size[2];

        int ndims = det.dims;
        const int* sz = det.size.p;
        cv::Mat maxm = cv::Mat::zeros(ndims, sz, CV_32F);

        cv::Mat detMat = det.reshape(1, numJoints);

        for (int j = 0; j < numJoints; ++j) {
            cv::Mat jointHeatmap = detMat.row(j).reshape(1, h);
            cv::Mat poolHeatmap = cv::Mat::zeros(h, w, CV_32F);

            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    int yStart = std::max(0, y - mNmsPadding);
                    int yEnd = std::min(h - 1, y + mNmsPadding);
                    int xStart = std::max(0, x - mNmsPadding);
                    int xEnd = std::min(w - 1, x + mNmsPadding);

                    cv::Rect roi(xStart, yStart, xEnd - xStart + 1, yEnd - yStart + 1);
                    cv::Mat window = jointHeatmap(roi);
                    double maxVal;
                    cv::minMaxLoc(window, nullptr, &maxVal);
                    poolHeatmap.at<float>(y, x) = static_cast<float>(maxVal);
                }
            }

            const float eps = 1e-6;
            cv::Mat diff;
            cv::absdiff(poolHeatmap, jointHeatmap, diff);
            cv::Mat mask = (diff < eps);

            cv::Mat maskFloat;
            mask.convertTo(maskFloat, jointHeatmap.type());
            maskFloat /= static_cast<float>(DETECTION_THRESHOLD_MASK);

            jointHeatmap = jointHeatmap.mul(maskFloat);

            poolHeatmap.copyTo(maxm.reshape(1, numJoints).row(j));
        }

        return maxm;
    }

    void ExtractTopKPerJoint(const cv::Mat& detFlat, int h, int w, int topK, TopKOutput& out)
    {
        int numJoints = detFlat.rows;
        for (int j = 0; j < numJoints; ++j) {
            cv::Mat jointFlat = detFlat.row(j).reshape(1, h * w);
            std::vector<std::pair<float, int>> valIdx;

            for (int i = 0; i < h * w; ++i) {
                valIdx.emplace_back(jointFlat.at<float>(i), i);
            }

            std::sort(valIdx.begin(), valIdx.end(),
                [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                    return a.first > b.first;
                });

            for (int k = 0; k < topK; ++k) {
                int idx = static_cast<size_t>(k) < valIdx.size() ? valIdx[k].second : 0;
                float val = static_cast<size_t>(k) < valIdx.size() ? valIdx[k].first : 0.0f;
                out.valK.at<float>(j * topK + k, 0) = val;
                out.indMat.at<int>(j * topK + k, 0) = idx;
            }
        }
    }

    void ExtractTagsAndCoords(const cv::Mat& tag, const cv::Mat& indMat,
        const TopKParams& params, TagLocOutput& out)
    {
        for (int j = 0; j < params.numJoints; ++j) {
            for (int k = 0; k < params.topK; ++k) {
                int idx = indMat.at<int>(j * params.topK + k, 0);
                int w = params.w;
                if (w == 0) {
                    continue;
                }
                int x = idx % w;
                int y = idx / w;

                out.locK.at<int>(j * params.topK + k, 0) = x;
                out.locK.at<int>(j * params.topK + k, 1) = y;

                cv::Mat tagVal;
                if (!mTagPerJoint) {
                    cv::Range ranges[] = {
                        cv::Range(0, 1),
                        cv::Range(y, y + 1),
                        cv::Range(x, x + 1),
                        cv::Range::all()
                    };
                    tagVal = tag(ranges).reshape(1, params.tagDim);
                } else {
                    cv::Range ranges[] = {
                        cv::Range(j, j + 1),
                        cv::Range(y, y + 1),
                        cv::Range(x, x + 1),
                        cv::Range::all()
                    };
                    tagVal = tag(ranges).reshape(1, params.tagDim);
                }
                tagVal.copyTo(out.tagK.row(j * params.topK + k));
            }
        }
    }

    void TopK(const cv::Mat& det, const cv::Mat& tag, cv::Mat& tagK, cv::Mat& locK, cv::Mat& valK)
    {
        CV_Assert(det.dims == DET_DIMS && tag.dims == TAG_DIMS);
        int numJoints = det.size[0];
        int h = det.size[1];
        int w = det.size[2];
        int tagDim = tag.size[3];

        cv::Mat detNms = Nms(det);
        cv::Mat detFlat = detNms.reshape(1, numJoints);

        int topK = mParams.maxNumPeople;
        valK = cv::Mat::zeros(numJoints * topK, 1, CV_32F);
        cv::Mat indMat = cv::Mat::zeros(numJoints * topK, 1, CV_32S);

        TopKOutput topkOut{valK, indMat};
        ExtractTopKPerJoint(detFlat, h, w, topK, topkOut);

        tagK = cv::Mat::zeros(numJoints * topK, tagDim, CV_32F);
        locK = cv::Mat::zeros(numJoints * topK, COORD_DIMS, CV_32S);

        TopKParams topkParams{h, w, topK, tagDim, numJoints};
        TagLocOutput taglocOut{tagK, locK};
        ExtractTagsAndCoords(tag, indMat, topkParams, taglocOut);

        tagK = tagK.reshape(tagDim, numJoints);
        locK = locK.reshape(COORD_DIMS, numJoints);
        valK = valK.reshape(VAL_DIMS, numJoints);
    }

    static void AdjustSingleJoint(cv::Mat& person, int j, const cv::Mat& det, int h, int w)
    {
        float val = person.at<float>(j, COL_CONFIDENCE);
        if (val > 0) {
            float y = person.at<float>(j, 0);
            float x = person.at<float>(j, 1);
            int xx = static_cast<int>(x);
            int yy = static_cast<int>(y);

            cv::Mat jointDet = det.row(j).reshape(1, h);
            float right = (yy + 1 < w) ? jointDet.at<float>(xx, yy + 1) : 0;
            float left = (yy - 1 >= 0) ? jointDet.at<float>(xx, yy - 1) : 0;
            float down = (xx + 1 < h) ? jointDet.at<float>(xx + 1, yy) : 0;
            float up = (xx - 1 >= 0) ? jointDet.at<float>(xx - 1, yy) : 0;

            if (right > left) {
                y += 0.25f;
            } else {
                y -= 0.25f;
            }

            if (down > up) {
                x += 0.25f;
            } else {
                x -= 0.25f;
            }

            person.at<float>(j, 0) = y + 0.5f;
            person.at<float>(j, 1) = x + 0.5f;
        }
    }

    void Adjust(std::vector<cv::Mat>& ans, const cv::Mat& det)
    {
        int numJoints = det.size[0];
        int h = det.size[1];
        int w = det.size[2];

        for (size_t p = 0; p < ans.size(); ++p) {
            cv::Mat& person = ans[p];
            for (int j = 0; j < numJoints; ++j) {
                AdjustSingleJoint(person, j, det, h, w);
            }
        }
    }

    cv::Mat ComputeAverageTag(const cv::Mat& tag, const cv::Mat& keypoints, int numJoints, int tagDim)
    {
        std::vector<cv::Mat> tags;
        for (int j = 0; j < numJoints; ++j) {
            float val = keypoints.at<float>(j, COL_CONFIDENCE);
            if (val > 0) {
                int x = static_cast<int>(keypoints.at<float>(j, 0));
                int y = static_cast<int>(keypoints.at<float>(j, 1));
                cv::Range ranges[] = {
                    cv::Range(j, j + 1),
                    cv::Range(y, y + 1),
                    cv::Range(x, x + 1),
                    cv::Range::all()
                };
                tags.push_back(tag(ranges).reshape(1, tagDim));
            }
        }

        cv::Mat prevTag = cv::Mat::zeros(1, tagDim, CV_32F);
        for (const cv::Mat& t : tags) { prevTag += t; }
        if (!tags.empty()) {
            prevTag /= static_cast<float>(tags.size());
        }
        return prevTag;
    }

    void RefineSingleJoint(const cv::Mat& det, const cv::Mat& tag, const cv::Mat& prevTag,
                            int j, int h, int w, int tagDim, cv::Mat& ans)
    {
        cv::Mat jointDet = det.row(j).reshape(1, h);

        cv::Range ranges_j[] = {
            cv::Range(j, j + 1),
            cv::Range::all(),
            cv::Range::all(),
            cv::Range::all()
        };
        cv::Mat jointTagMat = tag(ranges_j);
        cv::Mat jointTag = jointTagMat.reshape(tagDim, h * w);

        cv::Mat diff = jointTag - prevTag;
        cv::Mat tt;
        cv::norm(diff, tt, cv::NORM_L2, 1);
        tt = tt.reshape(1, h);

        cv::Mat cost = jointDet - cv::Mat(tt.size(), CV_32F, cv::Scalar(0));
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                cost.at<float>(y, x) = jointDet.at<float>(y, x) - std::round(tt.at<float>(y, x));
            }
        }

        double maxVal;
        cv::Point maxLoc;
        cv::minMaxLoc(cost, nullptr, &maxVal, nullptr, &maxLoc);
        int xx = maxLoc.x;
        int yy = maxLoc.y;
        float val = jointDet.at<float>(yy, xx);

        float x = static_cast<float>(xx) + 0.5f;
        float y = static_cast<float>(yy) + 0.5f;

        float right = (xx + 1 < w) ? jointDet.at<float>(yy, xx + 1) : 0;
        float left = (xx - 1 >= 0) ? jointDet.at<float>(yy, xx - 1) : 0;
        float down = (yy + 1 < h) ? jointDet.at<float>(yy + 1, xx) : 0;
        float up = (yy - 1 >= 0) ? jointDet.at<float>(yy - 1, xx) : 0;

        if (right > left) {
            x += 0.25f;
        } else {
            x -= 0.25f;
        }

        if (down > up) {
            y += 0.25f;
        } else {
            y -= 0.25f;
        }

        ans.at<float>(j, 0) = x;
        ans.at<float>(j, 1) = y;
        ans.at<float>(j, COL_CONFIDENCE) = val;
    }

    cv::Mat Refine(const cv::Mat& det, const cv::Mat& tag, cv::Mat keypoints)
    {
        CV_Assert(det.dims == DET_DIMS_2D && tag.dims == TAG_DIMS);
        int numJoints = det.rows;
        int h = tag.size[1];
        int w = tag.size[2];
        int tagDim = tag.size[3];

        cv::Mat prevTag = ComputeAverageTag(tag, keypoints, numJoints, tagDim);

        cv::Mat ans = cv::Mat::zeros(numJoints, 3, CV_32F);
        for (int j = 0; j < numJoints; ++j) {
            RefineSingleJoint(det, tag, prevTag, j, h, w, tagDim, ans);
        }

        for (int j = 0; j < numJoints; ++j) {
            if (ans.at<float>(j, COL_CONFIDENCE) > 0 && keypoints.at<float>(j, COL_CONFIDENCE) == 0) {
                keypoints.at<float>(j, 0) = ans.at<float>(j, 0);
                keypoints.at<float>(j, 1) = ans.at<float>(j, 1);
                keypoints.at<float>(j, COL_CONFIDENCE) = ans.at<float>(j, COL_CONFIDENCE);
            }
        }

        return keypoints;
    }
};

static Mat GetAffineMatrix(const Point2f& center, float scaleW, float scaleH, const Size& outputSize)
{
    float dstW = outputSize.width;
    float dstH = outputSize.height;
    float srcW = scaleW * static_cast<float>(HUMAN_SCALE_BASE);
    float srcH = scaleH * static_cast<float>(HUMAN_SCALE_BASE);

    Mat trans = (Mat_<float>(2, 3) <<
        dstW / srcW, 0, dstW * (-center.x / srcW + 0.5f),
        0, dstH / srcH, dstH * (-center.y / srcH + 0.5f)
    );
    return trans;
}

std::tuple<Size, Point2f, std::pair<float, float>> GetScaleSize(const Mat& image)
{
    int h = image.rows;
    int w = image.cols;

    Point2f center(static_cast<int>(w / 2.0f + 0.5f), static_cast<int>(h / 2.0f + 0.5f));

    const int minInputSize = 512;
    int wResized;
    int hResized;
    float scaleW;
    float scaleH;

    if (w < h) {
        wResized = minInputSize;
        hResized = static_cast<int>(minInputSize / static_cast<float>(w) * h +
            ALIGNMENT_OFFSET) / ALIGNMENT_64 * ALIGNMENT_64;
        scaleW = w / static_cast<float>(HUMAN_SCALE_BASE);
        scaleH = (hResized / static_cast<float>(wResized)) * (w / static_cast<float>(HUMAN_SCALE_BASE));
    } else {
        hResized = minInputSize;
        wResized = static_cast<int>(minInputSize / static_cast<float>(h) * w +
            ALIGNMENT_OFFSET) / ALIGNMENT_64 * ALIGNMENT_64;
        scaleH = h / static_cast<float>(HUMAN_SCALE_BASE);
        scaleW = (wResized / static_cast<float>(hResized)) * (h / static_cast<float>(HUMAN_SCALE_BASE));
    }

    return {Size(wResized, hResized), center, {scaleW, scaleH}};
}

std::pair<Mat, Mat> GetMultiStageOutputs(const std::vector<Mat>& outputs, const Size& sizeProjected)
{
    Mat output;
    cv::resize(outputs[0], output, Size(outputs.back().cols, outputs.back().rows), 0, 0, cv::INTER_LINEAR);

    const int offsetFeat = NUM_JOINTS_COCO;
    std::vector<Mat> outputChannels;
    cv::split(output, outputChannels);

    std::vector<Mat> heatmapChannels1;
    std::vector<Mat> tagChannels;
    for (int i = 0; i < offsetFeat; i++) {
        heatmapChannels1.push_back(outputChannels[i]);
    }
    for (size_t i = offsetFeat; i < outputChannels.size(); i++) {
        tagChannels.push_back(outputChannels[i]);
    }

    Mat heatmapChannels;
    cv::merge(heatmapChannels1, heatmapChannels);
    Mat heatmaps = (heatmapChannels + outputs.back()) / 2.0f;

    Mat tags;
    cv::merge(tagChannels, tags);

    cv::resize(heatmaps, heatmaps, sizeProjected, 0, 0, cv::INTER_LINEAR);
    cv::resize(tags, tags, sizeProjected, 0, 0, cv::INTER_LINEAR);

    return {heatmaps, tags};
}

Mat ReadChwBinToMat(const std::string& binPath, const std::vector<int>& shape)
{
    std::ifstream file(binPath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("无法打开bin文件: " + binPath);
    }

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<float> data(fileSize / sizeof(float));
    ReadBinary(file, data.data(), static_cast<std::streamsize>(fileSize));

    int channel = shape[1];
    int height = shape[2];
    int width = shape[3];

    Mat chwMat(channel, height * width, CV_32FC1);
    std::memcpy(chwMat.data, data.data(), height * width * channel * sizeof(float));

    std::vector<cv::Mat> channels;
    for (int c = 0; c < channel; ++c) {
        cv::Mat channel_mat(height, width, CV_32FC1, chwMat.ptr<float>(c));
        channels.push_back(channel_mat.clone());
    }
    Mat result;
    merge(channels, result);

    return result;
}

static void EnsureOutputDirectories(const std::string& resultPath, const std::string& binPath,
    const std::string& txtPath)
{
    struct stat info;
    if (stat(resultPath.c_str(), &info) != 0) {
        mkdir(resultPath.c_str(), DIR_PERMISSIONS);
    }
    if (stat(binPath.c_str(), &info) != 0) {
        mkdir(binPath.c_str(), DIR_PERMISSIONS);
    }
    if (stat(txtPath.c_str(), &info) != 0) {
        mkdir(txtPath.c_str(), DIR_PERMISSIONS);
    }
}

static void SaveTensorBinFiles(std::vector<TensorBuf>& tensorBufs, const std::string& binPath,
    const std::string& fileName)
{
    for (size_t i = 0; i < tensorBufs.size(); ++i) {
        std::string outputPath = binPath + "/" + fileName + "_" + to_string(i) + ".bin";
        LOG(INFO) << outputPath;
        std::ofstream ofs(outputPath, std::ios::out | std::ios::trunc);
        if (!ofs) {
            LOG(ERROR) << "Failed to open file: " << outputPath;
            continue;
        }
        WriteBinary(ofs, static_cast<float*>(tensorBufs[i].GetRawPtr()),
                    static_cast<std::streamsize>(tensorBufs[i].size));
    }
}

static void LoadAndProcessOutputs(const std::string& binPath, const std::string& fileName,
    const Size& outputSize, const Mat& trans)
{
    std::vector<Mat> outputs;
    for (int i = 0; i < NUM_OUTPUTS; i++) {
        std::string binPathResult = binPath + fileName + "_" + std::to_string(i) + ".bin";
        std::vector<int> shape = {
            1,
            NUM_JOINTS_COCO * (NUM_OUTPUTS - i),
            128 * (i + 1),
            192 * (i + 1)
        };
        Mat output = ReadChwBinToMat(binPathResult, shape);
        outputs.push_back(output);
    }
    Mat invTrans;
    cv::invertAffineTransform(trans, invTrans);
    Mat heatmaps;
    Mat tags;
    std::tie(heatmaps, tags) = GetMultiStageOutputs(outputs, outputSize);

    cv::Mat reshapedMat = heatmaps.reshape(1, NUM_JOINTS_COCO * outputSize.height);
    if (!reshapedMat.isContinuous()) {
        reshapedMat = reshapedMat.clone();
    }
    int detDims[] = {NUM_JOINTS_COCO, outputSize.height, outputSize.width};
    cv::Mat detMat(DET_DIMS, detDims, CV_32F, reshapedMat.data);
    detMat = detMat.clone();

    reshapedMat = tags.reshape(1, NUM_JOINTS_COCO * outputSize.height);
    if (!reshapedMat.isContinuous()) {
        reshapedMat = reshapedMat.clone();
    }
    int tagSizes[] = {NUM_JOINTS_COCO, outputSize.height, outputSize.width, 1};
    cv::Mat tagMat(RESNET_DIM, tagSizes, CV_32F, reshapedMat.data);
    tagMat = tagMat.clone();
}

bool HrnetPostprocess(std::vector<std::string>& fileList,
    std::vector<TensorBuf>& tensorBufs,
    std::vector<TensorDesc>& tensorDescs,
    std::optional<std::reference_wrapper<std::any>> param)
{
    LOG(INFO) << fileList[0] << " save result";
    if (tensorBufs.size() != NUM_OUTPUTS || fileList.size() != 1) {
        return false;
    }
    static std::string resultPath = "./result";
    static std::string binPath = "./result/bin";
    static std::string txtPath = "./result/txt";
    EnsureOutputDirectories(resultPath, binPath, txtPath);
    size_t start = fileList[0].find_last_of("/");
    size_t end = fileList[0].find_last_of(".");
    std::string fileName = fileList[0].substr(start, end - start);

    SaveTensorBinFiles(tensorBufs, binPath, fileName);

    Mat image = imread(fileList[0]);
    if (image.empty()) {
        return false;
    }
    Size outputSize;
    Point2f center;
    std::pair<float, float> scalePair;
    std::tie(outputSize, center, scalePair) = GetScaleSize(image);
    float scaleW = scalePair.first;
    float scaleH = scalePair.second;

    Mat trans = GetAffineMatrix(center, scaleW, scaleH, outputSize);

    LoadAndProcessOutputs(binPath, fileName, outputSize, trans);
    return true;
}
}  // namespace Infer
