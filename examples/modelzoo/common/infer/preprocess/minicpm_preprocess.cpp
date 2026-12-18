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

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <random>
#include "nlohmann/json.hpp"
#include "minicpm_preprocess.h"

namespace minicpm {
using json = nlohmann::json;
using namespace std;
using namespace Infer;

namespace {
// 词表与 embedding 表仅在本编译单元内使用，避免作为跨模块全局接口暴露
Vocab g_vocabData;
Embedding g_embeddingData;
}

Vocab& GetVocabData()
{
    return g_vocabData;
}

// KV 缓存每层张量数（Key/Value 成对）
constexpr uint32_t KV_PER_LAYER = 2;

// 将二进制块的字节内容拷贝至目标浮点缓冲（istream::read 读取的字节流经
// string 缓冲中转，目标端按 string 数据指针的元素类型逐字节搬运）
static void CopyBlockBytes(std::string& block, float* dst)
{
    std::copy(block.begin(), block.end(), static_cast<decltype(block.data())>(static_cast<void*>(dst)));
}

// 特殊Token ID常量定义
namespace SpecialTokens {
constexpr int32_t BOS_TOKEN = 1; // <s>
constexpr int32_t IM_START_TOKEN = 73441; // <|im_start|>
constexpr int32_t USER_TOKEN = 3060; // ▁user
constexpr int32_t NEWLINE_TOKEN = 5; // \n
constexpr int32_t IMAGE_ID_TOKEN = 113; // <image_id>
constexpr int32_t UNDERSCORE_0_TOKEN = 59320; // ▁0
constexpr int32_t IMAGE_ID_END_TOKEN = 59344; // </image_id>
constexpr int32_t SPACE_TOKEN = 114; // 空格
constexpr int32_t IMAGE_TOKEN = 101; // <image>
constexpr int32_t IMAGE_END_TOKEN = 102; // </image>
constexpr int32_t IM_END_TOKEN = 73440; // <|im_end|>
constexpr int32_t ASSISTANT_TOKEN = 16434; // ▁assistant
}

// 模板长度常量
namespace TemplateParams {
constexpr int32_t MAX_TEXT_LEN = 118; // 最大文本长度
constexpr int32_t TOTAL_PREFILL_LEN = 200; // 总prefill长度
constexpr int32_t PRE_TEMPLATE_LEN = 9; // 前置模板长度
constexpr int32_t MID_TEMPLATE_LEN = 3; // 中间模板长度
constexpr int32_t POST_TEMPLATE_LEN = 6; // 后置模板长度
}

static vector<float> ReshapeByPatch(const vector<float>& input, int32_t channelNum, int32_t height, int32_t width,
    int32_t patchSize)
{
    if (patchSize <= 0) {
        LOG(ERROR) << "patchSize must be positive, got " << patchSize;
        return {};
    }
    int32_t patchNumW = std::div(width, patchSize).quot;
    int32_t patchNumH = std::div(height, patchSize).quot;
    int32_t patchNum = patchNumW * patchNumH;

    int32_t outWidth = patchNum * patchSize;
    vector<float> output(channelNum * patchSize * outWidth, 0.0f);

    for (int32_t c = 0; c < channelNum; ++c) {
        for (int32_t p = 0; p < patchSize * patchSize; ++p) {
            const std::div_t patchOffset = std::div(p, patchSize);
            int32_t ph = patchOffset.quot;
            int32_t pw = patchOffset.rem;
            for (int32_t idx = 0; idx < patchNum; ++idx) {
                int32_t i = idx / patchNumW;
                int32_t j = idx % patchNumW;
                int32_t inputIndex = c * height * width + (i * patchSize + ph) * width + (j * patchSize + pw);
                int32_t outputIndex = (c * patchSize * outWidth) + ph * outWidth + idx * patchSize + pw;
                output[outputIndex] = input[inputIndex];
            }
        }
    }
    return output;
}

static void PreProcessImage(const string& imagePath, vector<float>& pixelValues)
{
    // Read image from path
    char path[PATH_MAX] = { 0 };
    if (realpath(imagePath.c_str(), path) == nullptr) {
        LOG(ERROR) << "Failed to get real path of " << imagePath;
        return;
    }
    cv::Mat image = cv::imread(path);
    if (image.empty()) {
        LOG(ERROR) << "Failed to read image from path: " << path;
        return;
    }

    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);

    if (image.rows != SOURCE_TGT_SIZE || image.cols != SOURCE_TGT_SIZE) {
        cv::resize(image, image, cv::Size(SOURCE_TGT_SIZE, SOURCE_TGT_SIZE), 0, 0, cv::INTER_CUBIC);
    }

    // hwc->chw and do normalize
    int32_t mapSize = image.rows * image.cols;
    int32_t totalSize = mapSize * CHANNEL_NUM;
    vector<float> floatValues(totalSize);

    for (int32_t y = 0; y < image.rows; ++y) {
        for (int32_t x = 0; x < image.cols; ++x) {
            int32_t index = y * image.cols + x;
            cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);
            for (int32_t c = 0; c < CHANNEL_NUM; ++c) {
                floatValues[index] = (static_cast<float>(pixel[c]) / NORMALIZE_VALUE - HALF_VALUE) / HALF_VALUE;
                index += mapSize;
            }
        }
    }

    pixelValues = ReshapeByPatch(floatValues, CHANNEL_NUM, image.rows, image.cols, PATCH_SIZE);
}

void LoadVocab(const string& filePath)
{
    string realPath;
    char path[PATH_MAX] = { 0 };
    if (realpath(filePath.c_str(), path) == nullptr) {
        LOG(ERROR) << "Failed to get real path of vocab file";
        return;
    }
    realPath = path;
    ifstream file(realPath);
    if (!file.is_open()) {
        LOG(ERROR) << "Failed to open vocab file: " << realPath.c_str();
        return;
    }
    json jsonFile;
    file >> jsonFile;
    auto model = jsonFile["model"];
    g_vocabData.vocab = model["vocab"].get<unordered_map<string, int>>();
    for (auto& item : g_vocabData.vocab) {
        const string& token = item.first;
        int id = item.second;
        g_vocabData.idToToken[id] = token;
    }
    if (model.contains("unk_token") && !model["unk_token"].is_null()) {
        g_vocabData.unkToken = model["unk_token"];
    }
    if (g_vocabData.vocab.find(g_vocabData.unkToken) != g_vocabData.vocab.end()) {
        g_vocabData.unkTokenId = g_vocabData.vocab[g_vocabData.unkToken];
    }
    for (auto& item : g_vocabData.vocab) {
        const string& token = item.first;
        if (token.length() > g_vocabData.maxTokenLen) {
            g_vocabData.maxTokenLen = token.length();
        }
    }
    LOG(INFO) << "Vocabulary loaded successfully. Total tokens: " << g_vocabData.vocab.size() << ", Max token length: "
        << g_vocabData.maxTokenLen;
}

void LoadVocabEmbeddingTable(const std::string& binFileName, uint32_t dimSize, int32_t maxVocabIndex)
{
    g_embeddingData.vocabEmbeddingTable = make_shared<ifstream>(binFileName, ios::binary);
    if (!g_embeddingData.vocabEmbeddingTable->is_open()) {
        LOG(ERROR) << "Failed to open embedding table file: " << binFileName.c_str();
    }

    g_embeddingData.vocabEmbeddingDimSize = dimSize;
    g_embeddingData.vocabEmbeddingMaxIndex = maxVocabIndex;
}

void LoadRotaryPostionEmbeddingTable(const std::string& binFileName0, const std::string& binFileName1,
    uint32_t dimSize, int32_t maxPositionIndex)
{
    g_embeddingData.rotaryPositionEmbeddingTable0 = make_shared<ifstream>(binFileName0, ios::binary);
    if (!g_embeddingData.rotaryPositionEmbeddingTable0->is_open()) {
        LOG(ERROR) << "Failed to open embedding table file: " << binFileName0.c_str();
    }
    g_embeddingData.rotaryPositionEmbeddingTable1 = make_shared<ifstream>(binFileName1, ios::binary);
    if (!g_embeddingData.rotaryPositionEmbeddingTable1->is_open()) {
        LOG(ERROR) << "Failed to open embedding table file: " << binFileName1.c_str();
    }

    g_embeddingData.rotaryPositionEmbeddingDimSize = dimSize;
    g_embeddingData.rotaryPositionEmbeddingMaxIndex = maxPositionIndex;
}

static void LookUpVocabTable(float* data, const int32_t* ids, uint32_t idsLen)
{
    for (uint32_t i = 0; i < idsLen; i++) {
        if (ids[i] < 0 || ids[i] >= g_embeddingData.vocabEmbeddingMaxIndex) {
            LOG(ERROR) << "idx is out of range";
            return;
        }
        int32_t blockByteSize = g_embeddingData.vocabEmbeddingDimSize * sizeof(float);
        std::streampos offset = static_cast<std::streampos>(ids[i]) * blockByteSize;
        (*g_embeddingData.vocabEmbeddingTable).seekg(offset, std::ios::beg);
        if (!(*g_embeddingData.vocabEmbeddingTable)) {
            LOG(ERROR) << "Failed to seek in file at offset";
            return;
        }
        std::string blockBuffer(static_cast<size_t>(blockByteSize), '\0');
        (*g_embeddingData.vocabEmbeddingTable).read(&blockBuffer[0], blockByteSize);
        CopyBlockBytes(blockBuffer, data);
        data += g_embeddingData.vocabEmbeddingDimSize;
    }
}

static void TokenizerEncode(const string& text, vector<int32_t>& tokenLists)
{
    if (g_vocabData.vocab.empty()) {
        LOG(ERROR) << "Vocabulary is empty. Please load a valid vocab file first.";
        return;
    }

    vector<string> tokens;
    string curText = text;
    while (!curText.empty()) {
        bool found = false;
        int32_t maxLen = static_cast<int32_t>(min(g_vocabData.maxTokenLen, curText.length()));
        for (int32_t len = maxLen; len > 0; --len) {
            string candidate = curText.substr(0, len);
            if (g_vocabData.vocab.find(candidate) != g_vocabData.vocab.end()) {
                tokens.push_back(candidate);
                curText = curText.substr(len);
                found = true;
                break;
            }
        }
        if (!found) {
            tokens.push_back(curText.substr(0, 1)); // Use unknown token
            curText = curText.substr(1);
        }
    }

    vector<int32_t> ids;

    for (const auto& token : tokens) {
        auto it = g_vocabData.vocab.find(token);
        if (it != g_vocabData.vocab.end()) {
            ids.push_back(g_vocabData.vocab[token]);
        } else {
            ids.push_back(0); // Use unknown token ID
        }
    }

    for (auto word : ids) {
        tokenLists.push_back(word);
    }
}

static void FillTemplateTokens(float*& inData, const int32_t* tokens, int32_t tokensLen, int& prefillLen)
{
    LookUpVocabTable(inData, tokens, tokensLen);
    inData += (tokensLen * EMB_DATA_OFFSET);
    prefillLen += tokensLen;
}

static void SetInputEmbedding(float* inData, const TensorBuf& resampleBuf, const std::string& text,
    int& prefillLen)
{
    int mPrefillLen = 0;
    const int32_t preTemplate[] = {
        SpecialTokens::BOS_TOKEN,
        SpecialTokens::IM_START_TOKEN,
        SpecialTokens::USER_TOKEN,
        SpecialTokens::NEWLINE_TOKEN,
        SpecialTokens::IMAGE_ID_TOKEN,
        SpecialTokens::UNDERSCORE_0_TOKEN,
        SpecialTokens::IMAGE_ID_END_TOKEN,
        SpecialTokens::SPACE_TOKEN,
        SpecialTokens::IMAGE_TOKEN
    }; // <s><|im_start|>▁user\n<image_id>▁0</image_id><image>
    FillTemplateTokens(inData, preTemplate, TemplateParams::PRE_TEMPLATE_LEN, mPrefillLen);

    if (resampleBuf.size / sizeof(float) != VISION_TOKEN_LEN * EMB_DATA_OFFSET) {
        LOG(ERROR) << "Vision input size is not valid, resampleBuf size: " << resampleBuf.size
            << "VISION_TOKEN_LEN * EMB_DATA_OFFSET: " << VISION_TOKEN_LEN * EMB_DATA_OFFSET;
    }
    const float* resampleData = static_cast<const float*>(resampleBuf.GetRawPtr());
    size_t resampleFloatNum = resampleBuf.size / sizeof(float);
    std::copy(resampleData, resampleData + resampleFloatNum, inData);
    inData += resampleFloatNum;
    mPrefillLen += VISION_TOKEN_LEN;

    const int32_t midTemplate[] = {
        SpecialTokens::IMAGE_END_TOKEN,
        SpecialTokens::UNDERSCORE_0_TOKEN,
        SpecialTokens::NEWLINE_TOKEN
    }; // </image>▁\n
    FillTemplateTokens(inData, midTemplate, TemplateParams::MID_TEMPLATE_LEN, mPrefillLen);

    std::vector<int32_t> inputIds;
    TokenizerEncode(text, inputIds);
    if (inputIds.size() > static_cast<size_t>(TemplateParams::MAX_TEXT_LEN)) {
        LOG(INFO) << "Text length[" << inputIds.size() << "] is resized to " << TemplateParams::MAX_TEXT_LEN << ".";
        inputIds.resize(TemplateParams::MAX_TEXT_LEN);
    }
    LookUpVocabTable(inData, inputIds.data(), inputIds.size());
    inData += (inputIds.size() * EMB_DATA_OFFSET);
    mPrefillLen += inputIds.size(); // Total 200 tokens, so text tokens num is (200 - 9 - 64 - 3 - 6) = 118

    const int32_t postTemplate[] = {
        SpecialTokens::IM_END_TOKEN,
        SpecialTokens::UNDERSCORE_0_TOKEN,
        SpecialTokens::NEWLINE_TOKEN,
        SpecialTokens::IM_START_TOKEN,
        SpecialTokens::ASSISTANT_TOKEN,
        SpecialTokens::NEWLINE_TOKEN
    }; // <|im_end|>▁\n<|im_start|>▁assistant\n
    FillTemplateTokens(inData, postTemplate, TemplateParams::POST_TEMPLATE_LEN, mPrefillLen);
    prefillLen = mPrefillLen;
}

static void SetAttentionMask(float* inAttentionMask, const TensorDesc& prefillDesc, int prefillLen)
{
    auto inDataSize = prefillDesc.defaultSize / sizeof(float);
    size_t fixLen = prefillDesc.dims[prefillDesc.dimCount - 1];

    if (inDataSize != fixLen * fixLen) {
        LOG(ERROR) << "inAttentionMask size is not valid, should be " << fixLen << "*" << fixLen
            << ", while it is " << inDataSize;
        return;
    }

    for (size_t i = 0; i < fixLen; i++) {
        for (size_t j = 0; j <= i; j++) {
            inAttentionMask[i * fixLen + j] = 0;
        }
        for (size_t j = i + 1; j < fixLen; j++) {
            inAttentionMask[i * fixLen + j] = MASK_MIN_VALUE;
        }
    }
    for (size_t i = prefillLen; i < fixLen; i++) {
        for (size_t j = prefillLen; j <= i; j++) {
            inAttentionMask[i * fixLen + j] = MASK_MIN_VALUE;
        }
    }
}

static void LookUpTable(float* data, std::ifstream& ifs, int32_t idx,
    uint32_t dimSize, int32_t maxIndex)
{
    if (idx < 0 || idx >= maxIndex) {
        LOG(ERROR) << "idx is out of range";
        return;
    }

    int32_t blockByteSize = dimSize * sizeof(float);
    std::streampos offset = static_cast<std::streampos>(idx) * blockByteSize;
    ifs.seekg(offset, std::ios::beg);
    if (!ifs) {
        LOG(ERROR) << "Failed to seek in file at offset";
        return;
    }
    std::string blockBuffer(static_cast<size_t>(blockByteSize), '\0');
    ifs.read(&blockBuffer[0], blockByteSize);
    CopyBlockBytes(blockBuffer, data);
}

bool ParseInputJsonFile(const std::string& filePath, ExecuteParam& param)
{
    std::ifstream file(filePath);
    if (!file.is_open()) {
        return false;
    }
    try {
        json config;
        file >> config;

        auto& fileList = config["fileList"];
        if (!fileList.is_array()) {
            throw std::runtime_error("'fileList' 必须是数组类型");
        }
        for (const auto& array : fileList) {
            if (!array.is_array() || array.empty()) {
                continue;
            }
            std::vector<std::string> row;
            for (const auto& item : array) {
                row.push_back(item.get<std::string>());
            }
            param.fileLists.emplace_back(row);
        }
        if (config.contains("loop")) {
            param.loop = config["loop"].get<size_t>();
        }
    } catch (const json::exception& e) {
        LOG(ERROR) << "JSON 解析错误: " << e.what();
        return false;
    } catch (const std::exception& e) {
        LOG(ERROR) << "运行时错误: " << e.what();
        return false;
    }
    return true;
}

void SaveLog(const string& imgPath, const string& text, const string& result, const string& txtDir)
{
    string sep = "-";
    for (int i = 0; i < SEP_NUM; ++i) {
        sep += sep;
    }
    mode_t old = umask(0);
    std::string content = Format("%s\n [Question]: %s\n [Image path]: %s\n [MiniCPM infer result]:\n %s\n%s\n",
        sep.c_str(), text.c_str(), imgPath.c_str(), result.c_str(), sep.c_str());
    ofstream ofs(txtDir + "/result.txt", ios::app);
    if (!ofs.is_open()) {
        umask(old);
        return;
    }
    ofs << content << endl;
    ofs.close();
    umask(old);
}

double TimestampInner()
{
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    double t = static_cast<double>(tv.tv_sec) * TIME_CHANGE +
               static_cast<double>(tv.tv_usec) / TIME_CHANGE; // ms
    return t;
}

int VisionPreprocess(vector<TensorBuf>& inBuf, const string& imgPath)
{
    vector<float> pixelValues;
    PreProcessImage(imgPath, pixelValues);
    std::copy(pixelValues.begin(), pixelValues.end(), static_cast<float*>(inBuf[0].GetRawPtr()));
    return 0;
}

int ResamplePreprocess(vector<TensorBuf>& inBuf, const vector<TensorBuf>& fromBuf)
{
    inBuf[0] = fromBuf[0];
    return 0;
}

int PrefillPreprocess(vector<TensorBuf>& inBuf, const vector<TensorBuf>& fromBuf,
    const vector<TensorDesc>& inDesc, int& prefillLen, const string& text)
{
    float* inData = static_cast<float*>(inBuf[0].GetRawPtr());
    SetInputEmbedding(inData, fromBuf[0], text, prefillLen);
    float* inAttentionMask = static_cast<float*>(inBuf[1].GetRawPtr());
    SetAttentionMask(inAttentionMask, inDesc[1], prefillLen);
    return 0;
}

int PrefillAppendToken(vector<TensorBuf>& inBuf,
    const vector<TensorDesc>& inDesc, int& curLen, int32_t newTokenId)
{
    size_t fixLen = inDesc[1].dims[inDesc[1].dimCount - 1];
    if (curLen < 0 || static_cast<size_t>(curLen) >= fixLen) {
        return -1;
    }
    float* inData = static_cast<float*>(inBuf[0].GetRawPtr());
    LookUpVocabTable(inData + static_cast<size_t>(curLen) * EMB_DATA_OFFSET, &newTokenId, 1);
    curLen++;
    float* inAttentionMask = static_cast<float*>(inBuf[1].GetRawPtr());
    SetAttentionMask(inAttentionMask, inDesc[1], curLen);
    return 0;
}

// KV 缓存形状与尺寸描述（prefill/decode 两侧的张量维度及输出数）
struct KvCacheDims {
    size_t layers = 0;
    size_t prefillFixSeq = 0;
    size_t decodeFixSeq = 0;
    size_t keyValueSize = 0;
    size_t outputNum = 0;
};

// KV 缓存形状校验与告警（形状非法返回 false，仅尺寸不匹配时告警不阻断）
static bool CheckKvCacheShape(const std::vector<Infer::TensorBuf>& prefillOutBufs, const KvCacheDims& dims)
{
    if (dims.layers == 0 || dims.prefillFixSeq == 0 || dims.decodeFixSeq == 0) {
        return false;
    }
    size_t perLayerSize = prefillOutBufs[0].size / sizeof(float) / dims.layers / dims.prefillFixSeq;
    size_t perStepSize = dims.keyValueSize / dims.decodeFixSeq;
    if (perLayerSize != perStepSize) {
        LOG(ERROR) << "PrefillOutBufs[0] per-layer size " << perLayerSize
            << " != keyValueSize per decode step " << perStepSize;
    }
    if (dims.layers != static_cast<size_t>(dims.outputNum / KV_PER_LAYER)) {
        LOG(ERROR) << "layers " << dims.layers << " != outputNum / 2 " << (dims.outputNum / KV_PER_LAYER);
    }
    return true;
}

// 将 prefill 输出的 Key/Value 张量按层拷贝至 decode 输入缓冲
static void CopyKvCacheFromPrefill(std::vector<Infer::TensorBuf>& decodeInputBufs,
    const std::vector<Infer::TensorBuf>& prefillOutBufs, size_t layers,
    size_t prefillKeyValueSize, size_t fixPrefillKeyValueSize)
{
    for (size_t i = 0; i < layers; i++) {
        const float* keySrc = static_cast<const float*>(prefillOutBufs[0].GetRawPtr()) + i * fixPrefillKeyValueSize;
        float* keyDst = static_cast<float*>(decodeInputBufs[KV_START_INPUT_ID + (i * KV_PER_LAYER)].GetRawPtr());
        std::copy(keySrc, keySrc + prefillKeyValueSize, keyDst);
        const float* valueSrc = static_cast<const float*>(prefillOutBufs[1].GetRawPtr()) + i * fixPrefillKeyValueSize;
        float* valueDst = static_cast<float*>(decodeInputBufs[KV_START_INPUT_ID + (i * KV_PER_LAYER) + 1].GetRawPtr());
        std::copy(valueSrc, valueSrc + prefillKeyValueSize, valueDst);
    }
}

// 构造首次解码的因果注意力掩码：[0, loopId] 置 0，其余置 MASK_MIN_VALUE
static void BuildDecodeAttentionMask(std::vector<Infer::TensorBuf>& decodeInputBufs, int loopId)
{
    auto* inAttentionMask = static_cast<float*>(decodeInputBufs[ATTENTION_MASK_INPUT_ID].GetRawPtr());
    size_t loopIdSize = static_cast<size_t>(loopId);
    for (size_t i = 0; i <= loopIdSize; i++) {
        inAttentionMask[i] = 0;
    }
    for (size_t i = loopIdSize + 1; i < decodeInputBufs[ATTENTION_MASK_INPUT_ID].size / sizeof(float); i++) {
        inAttentionMask[i] = MASK_MIN_VALUE;
    }
}

// 首次自回归解码：从 prefill 输出初始化 KV 缓存并构造注意力掩码
static void InitKvCacheFromPrefill(std::vector<Infer::TensorBuf>& decodeInputBufs,
    const std::vector<Infer::TensorBuf>& prefillOutBufs,
    const std::pair<std::vector<Infer::TensorDesc>, std::vector<Infer::TensorDesc>>& descs,
    int loopId, int outputNum)
{
    KvCacheDims dims;
    dims.layers = descs.second[0].dims[0];
    dims.prefillFixSeq = descs.second[0].dims[1];
    dims.decodeFixSeq = descs.first[KV_START_INPUT_ID].dims[0];
    dims.keyValueSize = decodeInputBufs[KV_START_INPUT_ID].size / sizeof(float);
    dims.outputNum = static_cast<size_t>(outputNum);

    if (!CheckKvCacheShape(prefillOutBufs, dims)) {
        return;
    }

    auto prefillKeyValueSize = dims.keyValueSize / dims.decodeFixSeq * loopId;
    auto fixPrefillKeyValueSize = dims.keyValueSize / dims.decodeFixSeq * dims.prefillFixSeq;
    CopyKvCacheFromPrefill(decodeInputBufs, prefillOutBufs, dims.layers, prefillKeyValueSize,
        fixPrefillKeyValueSize);
    BuildDecodeAttentionMask(decodeInputBufs, loopId);
}


int DecodePreprocess(std::vector<Infer::TensorBuf>& decodeInputBufs, const std::vector<int32_t>& tokenIdVec,
    const std::pair<std::vector<Infer::TensorBuf>, std::vector<Infer::TensorBuf>>& fromBufs,
    const std::pair<std::vector<Infer::TensorDesc>, std::vector<Infer::TensorDesc>>& fromDescs,
    const std::pair<int, int>& fromParams)
{
    int loopId = fromParams.first;
    int outputNum = fromParams.second;
    const std::vector<Infer::TensorBuf>& lastDecodeOutBufs = fromBufs.first;
    const std::vector<Infer::TensorBuf>& prefillOutBufs = fromBufs.second;
    (void)fromDescs;

    LookUpTable(static_cast<float*>(decodeInputBufs[EMBEDDING_INPUT_ID].GetRawPtr()),
        *g_embeddingData.vocabEmbeddingTable, tokenIdVec.back(), g_embeddingData.vocabEmbeddingDimSize,
        g_embeddingData.vocabEmbeddingMaxIndex);
    auto* inData = static_cast<float*>(decodeInputBufs[LOOP_IDX_INPUT_ID].GetRawPtr());
    inData[0] = loopId;

    LookUpTable(static_cast<float*>(decodeInputBufs[ROTARY_POSITION_0_INPUT_ID].GetRawPtr()),
        *g_embeddingData.rotaryPositionEmbeddingTable0, loopId, g_embeddingData.rotaryPositionEmbeddingDimSize,
        g_embeddingData.rotaryPositionEmbeddingMaxIndex);
    LookUpTable(static_cast<float*>(decodeInputBufs[ROTARY_POSITION_1_INPUT_ID].GetRawPtr()),
        *g_embeddingData.rotaryPositionEmbeddingTable1, loopId, g_embeddingData.rotaryPositionEmbeddingDimSize,
        g_embeddingData.rotaryPositionEmbeddingMaxIndex);

    if (tokenIdVec.size() == 1) {
        InitKvCacheFromPrefill(decodeInputBufs, prefillOutBufs, fromDescs, loopId, outputNum);
    } else {
        auto* inAttentionMask = static_cast<float*>(decodeInputBufs[ATTENTION_MASK_INPUT_ID].GetRawPtr());
        inAttentionMask[loopId] = 0;
        // 非初次自回归KV矩阵更新
        for (size_t i = 0; i + 1 < lastDecodeOutBufs.size(); ++i) {
            decodeInputBufs[i + KV_START_INPUT_ID] = lastDecodeOutBufs[i];
        }
    }
    return 0;
}
} // namespace minicpm
