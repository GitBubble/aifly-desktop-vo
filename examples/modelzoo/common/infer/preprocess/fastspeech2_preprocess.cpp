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

#include "fastspeech2_preprocess.h"

#include <algorithm>
#include <codecvt>
#include <fstream>
#include <locale>
#include <numeric>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>
#include <sys/stat.h>
#include <sys/types.h>

#include "mdl_base.h"
#include "log.h"
#include "utils.h"

using json = nlohmann::json;

namespace Infer {
namespace FastSpeech2NS {
    // 常量定义
    constexpr char PAD_SYMBOL[] = "sp";
    constexpr char PUNCTUATION[] = "\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    constexpr char PAD_CHAR = '_';
    constexpr char SPECIAL_CHAR = '-';
    constexpr char PUNCTUATION_CHARS[] = "!'(),.:;? ";
    constexpr char LETTERS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    constexpr char SILENCES[][5] = { "@sp", "@spn", "@sil" };
    constexpr int SILENCES_COUNT = 3;
    constexpr int BYTE_BIT_NUM = 8;
    constexpr int UINT16_BIT_NUM = 16;
    constexpr int64_t SP_SYMBOL_ID = 357;
    constexpr int MIN_PARTS_COUNT = 4;
    constexpr int DELIMITER_LIMIT = 4;
    constexpr int TEXT_PARTS_INDEX = 3;
    constexpr int MIN_LEXICON_PARTS = 2;
    constexpr int REGEX_PREFIX_INDEX = 1;
    constexpr int REGEX_ARPABET_INDEX = 2;
    constexpr int REGEX_REMAINDER_INDEX = 3;
    constexpr mode_t FILE_PERMISSIONS = 0777;

    // 音素符号集合
    static const std::vector<std::string> initials = {
        "b", "c", "ch", "d", "f", "g", "h", "j", "k", "l", "m", "n",
        "p", "q", "r", "s", "sh", "t", "w", "x", "y", "z", "zh"
    };

    static const std::vector<std::string> finals = {
        "a1", "a2", "a3", "a4", "a5", "ai1", "ai2", "ai3", "ai4", "ai5",
        "an1", "an2", "an3", "an4", "an5", "ang1", "ang2", "ang3", "ang4", "ang5",
        "ao1", "ao2", "ao3", "ao4", "ao5", "e1", "e2", "e3", "e4", "e5",
        "ei1", "ei2", "ei3", "ei4", "ei5", "en1", "en2", "en3", "en4", "en5",
        "eng1", "eng2", "eng3", "eng4", "eng5", "er1", "er2", "er3", "er4", "er5",
        "i1", "i2", "i3", "i4", "i5", "ia1", "ia2", "ia3", "ia4", "ia5",
        "ian1", "ian2", "ian3", "ian4", "ian5", "iang1", "iang2", "iang3", "iang4", "iang5",
        "iao1", "iao2", "iao3", "iao4", "iao5", "ie1", "ie2", "ie3", "ie4", "ie5",
        "ii1", "ii2", "ii3", "ii4", "ii5", "iii1", "iii2", "iii3", "iii4", "iii5",
        "in1", "in2", "in3", "in4", "in5", "ing1", "ing2", "ing3", "ing4", "ing5",
        "iong1", "iong2", "iong3", "iong4", "iong5", "iou1", "iou2", "iou3", "iou4", "iou5",
        "o1", "o2", "o3", "o4", "o5", "ong1", "ong2", "ong3", "ong4", "ong5",
        "ou1", "ou2", "ou3", "ou4", "ou5", "u1", "u2", "u3", "u4", "u5",
        "ua1", "ua2", "ua3", "ua4", "ua5", "uai1", "uai2", "uai3", "uai4", "uai5",
        "uan1", "uan2", "uan3", "uan4", "uan5", "uang1", "uang2", "uang3", "uang4", "uang5",
        "uei1", "uei2", "uei3", "uei4", "uei5", "uen1", "uen2", "uen3", "uen4", "uen5",
        "uo1", "uo2", "uo3", "uo4", "uo5", "v1", "v2", "v3", "v4", "v5",
        "van1", "van2", "van3", "van4", "van5", "ve1", "ve2", "ve3", "ve4", "ve5",
        "vn1", "vn2", "vn3", "vn4", "vn5"
    };

    static const std::vector<std::string> cmudictValidSymbols = {
        "AA", "AA0", "AA1", "AA2", "AE", "AE0", "AE1", "AE2", "AH", "AH0", "AH1", "AH2",
        "AO", "AO0", "AO1", "AO2", "AW", "AW0", "AW1", "AW2", "AY", "AY0", "AY1", "AY2",
        "B", "CH", "D", "DH", "EH", "EH0", "EH1", "EH2", "ER", "ER0", "ER1", "ER2",
        "EY", "EY0", "EY1", "EY2", "F", "G", "HH", "IH", "IH0", "IH1", "IH2", "IY",
        "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG", "OW", "OW0", "OW1", "OW2",
        "OY", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T", "TH", "UH", "UH0", "UH1",
        "UH2", "UW", "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH"
    };

    // 符号映射表
    static std::unordered_map<std::string, int> symbolToId;
    static std::unordered_map<int, std::string> idToSymbol;

    // 初始化符号映射表
    static void InitSymbolMaps()
    {
        if (!symbolToId.empty()) {
            return;
        }

        std::vector<std::string> symbols;

        // 1. Pad字符 (_)
        symbols.push_back(std::string(1, PAD_CHAR));
        // 2. Special字符 (-)
        symbols.push_back(std::string(1, SPECIAL_CHAR));
        // 3. 标点符号（跳过\0结束符）
        for (char c : PUNCTUATION_CHARS) {
            if (c == '\0') {
                break;
            }
            symbols.push_back(std::string(1, c));
        }
        // 4. 大小写字母（跳过\0结束符）
        for (char c : LETTERS) {
            if (c == '\0') {
                break;
            }
            symbols.push_back(std::string(1, c));
        }

        // ARPAbet符号
        std::vector<std::string> arpabet;
        for (const auto& s : cmudictValidSymbols) {
            arpabet.push_back("@" + s);
        }
        symbols.insert(symbols.end(), arpabet.begin(), arpabet.end());

        // 拼音符号
        std::vector<std::string> pinyin;
        for (const auto& s : initials) {
            pinyin.push_back("@" + s);
        }
        for (const auto& s : finals) {
            pinyin.push_back("@" + s);
        }
        pinyin.push_back("@rr");
        symbols.insert(symbols.end(), pinyin.begin(), pinyin.end());

        // 静音符号
        for (int i = 0; i < SILENCES_COUNT; ++i) {
            symbols.push_back(SILENCES[i]);
        }

        // 构建映射表
        for (size_t i = 0; i < symbols.size(); ++i) {
            symbolToId[symbols[i]] = i;
            idToSymbol[i] = symbols[i];
        }
    }

    // 全局拼音映射表
    static std::unordered_map<std::wstring, std::string> CHINESE_TO_PINYIN;

    // 加载拼音字典文件
    static bool LoadPinyinDict(const std::string& dictPath)
    {
        std::ifstream file(dictPath);
        if (!file.is_open()) {
            LOG(ERROR) << "Failed to open pinyin dict file: " << dictPath;
            return false;
        }

        // 转换UTF-8到wstring的工具
        std::wstring_convert<std::codecvt_utf8<wchar_t>> conv;
        std::string line;

        while (std::getline(file, line)) {
            // 分割行：汉字\t拼音
            size_t tabPos = line.find('\t');
            if (tabPos == std::string::npos) {
                continue;
            }

            // 提取汉字（UTF-8转wstring）
            std::string charStr = line.substr(0, tabPos);
            std::wstring wchar = conv.from_bytes(charStr);

            // 提取拼音
            std::string pinyin = line.substr(tabPos + 1);

            // 加入映射表
            CHINESE_TO_PINYIN[wchar] = pinyin;
        }

        file.close();
        LOG(INFO) << "Loaded pinyin dict, total chars: " << CHINESE_TO_PINYIN.size();
        return true;
    }

    // 读取词典文件
    static std::unordered_map<std::string, std::vector<std::string>> ReadLexicon(const std::string& lexPath)
    {
        std::unordered_map<std::string, std::vector<std::string>> lexicon;
        std::ifstream file(lexPath);
        if (!file.is_open()) {
            LOG(ERROR) << "Failed to open lexicon file: " << lexPath;
            return lexicon;
        }

        std::string line;
        while (std::getline(file, line)) {
            // 移除行尾换行符
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }

            // 分割单词和音素
            std::vector<std::string> parts;
            size_t pos = 0;
            while (pos < line.size()) {
                size_t nextPos = line.find_first_of(" \t", pos);
                if (nextPos == std::string::npos) {
                    parts.push_back(line.substr(pos));
                    break;
                }
                if (nextPos > pos) {
                    parts.push_back(line.substr(pos, nextPos - pos));
                }
                pos = nextPos + 1;
            }

            if (parts.size() >= MIN_LEXICON_PARTS) {
                std::string word = parts[0];
                std::transform(word.begin(), word.end(), word.begin(), ::tolower);
                std::vector<std::string> phones(parts.begin() + 1, parts.end());
                // 仅当单词未存在时才添加（保证首次出现的音素被保留）
                if (lexicon.find(word) == lexicon.end()) {
                    lexicon[word] = phones;
                }
            }
        }

        file.close();
        LOG(INFO) << "lexicon size is " << lexicon.size();
        return lexicon;
    }

    // 填充音素序列至目标长度
    static std::vector<std::string> PadPhonesWithSp(const std::vector<std::string>& phones, int targetLen)
    {
        std::vector<std::string> paddedPhones;

        if (phones.size() >= static_cast<size_t>(targetLen)) {
            paddedPhones = std::vector<std::string>(phones.begin(), phones.begin() + targetLen);
        } else {
            paddedPhones = phones;
            int padNum = targetLen - phones.size();
            for (int i = 0; i < padNum; ++i) {
                paddedPhones.push_back(PAD_SYMBOL);
            }
        }

        return paddedPhones;
    }

    // 预处理英文文本
    static std::string PreprocessEnglish(const std::string& text, const std::unordered_map<std::string,
        std::vector<std::string>>& lexicon, int targetPhoneLength)
    {
        // 1. 仅移除末尾标点
        std::string processedText = text;
        size_t lastNonPunct = processedText.find_last_not_of(PUNCTUATION);
        if (lastNonPunct != std::string::npos) {
            processedText = processedText.substr(0, lastNonPunct + 1);
        }

        // 2. 按正则逻辑分词
        std::regex splitRegex(R"([,;.\-\?\!\s+])");
        std::sregex_token_iterator it(processedText.begin(), processedText.end(), splitRegex, -1);
        std::sregex_token_iterator end;
        std::vector<std::string> words;
        for (; it != end; ++it) {
            words.push_back(*it);
        }
        LOG(INFO) << "words size is " << words.size();

        // 3. 转换为音素
        std::vector<std::string> phones;
        for (const auto& w : words) {
            if (w.empty()) {
                continue;
            }
            std::string lowerWord = w;
            std::transform(lowerWord.begin(), lowerWord.end(), lowerWord.begin(), ::tolower);

            auto lexIt = lexicon.find(lowerWord);
            if (lexIt != lexicon.end()) {
                phones.insert(phones.end(), lexIt->second.begin(), lexIt->second.end());
            } else {
                phones.push_back(PAD_SYMBOL);
            }
        }

        // 4. 填充至目标长度
        std::vector<std::string> paddedPhones = PadPhonesWithSp(phones, targetPhoneLength);

        // 5. 格式化音素字符串
        std::string phoneStr = "{";
        for (size_t i = 0; i < paddedPhones.size(); ++i) {
            if (i > 0) {
                phoneStr += " ";
            }
            phoneStr += paddedPhones[i];
        }
        phoneStr += "}";

        // 6. 替换无效符号
        std::regex invalidRe(R"(\{[^\w\s]+\})");
        phoneStr = std::regex_replace(phoneStr, invalidRe, "{sp}");

        LOG(INFO) << "原始文本：" << text << "，转换为音素：" << phoneStr;
        return phoneStr;
    }

    // 预处理中文文本（完全对齐Python的preprocess_mandarin逻辑）
    static std::string PreprocessMandarin(const std::string& text, const std::unordered_map<std::string,
        std::vector<std::string>>& lexicon, int targetPhoneLength)
    {
        // 1. 转换UTF-8字符串到宽字符（处理中文）
        std::wstring_convert<std::codecvt_utf8<wchar_t>> conv;
        std::wstring wtext = conv.from_bytes(text);

        // 2. 逐字获取拼音（对齐Python: Style.TONE3 + strict=False + neutral_tone_with_five=True）
        std::vector<std::string> pinyins;
        for (const wchar_t& wc : wtext) {
            // 跳过非中文字符（兼容Python的宽松模式）
            if (wc < 0x4E00 || wc > 0x9FFF) {
                continue;
            }

            // 从预加载的拼音字典中查找拼音
            std::string py = "sp"; // 默认sp（对齐Python的else逻辑）
            auto pyIt = CHINESE_TO_PINYIN.find(std::wstring(1, wc));
            if (pyIt != CHINESE_TO_PINYIN.end()) {
                py = pyIt->second;
            }
            pinyins.push_back(py);
        }

        // 3. 拼音转音素（对齐Python逻辑：查lexicon，不存在则填sp）
        std::vector<std::string> phones;
        for (const std::string& p : pinyins) {
            auto lexIt = lexicon.find(p);
            if (lexIt != lexicon.end()) {
                // 拼音存在于词典，添加对应的音素列表
                phones.insert(phones.end(), lexIt->second.begin(), lexIt->second.end());
            } else {
                // 拼音不存在，添加sp（静音符号）
                phones.push_back(PAD_SYMBOL);
            }
        }

        // 4. 填充音素至目标长度（对齐Python的pad_phones_with_sp）
        std::vector<std::string> paddedPhones = PadPhonesWithSp(phones, targetPhoneLength);

        // 5. 格式化音素字符串（对齐Python: "{音素1 音素2 ...}"）
        std::string phoneStr = "{";
        for (size_t i = 0; i < paddedPhones.size(); ++i) {
            if (i > 0) {
                phoneStr += " ";
            }
            phoneStr += paddedPhones[i];
        }
        phoneStr += "}";

        LOG(INFO) << "原始中文文本：" << text << "，转换为音素：" << phoneStr;
        return phoneStr;
    }

    // 文本转换为序列
    static std::vector<int64_t> TextToSequence(const std::string& text)
    {
        std::vector<int64_t> sequence;
        std::regex curlyRe(R"((.*?)\{(.+?)\}(.*))");
        std::smatch match;
        std::string remainingText = text;

        while (std::regex_match(remainingText, match, curlyRe)) {
            std::string prefix = match[REGEX_PREFIX_INDEX];
            std::string arpabet = match[REGEX_ARPABET_INDEX];
            remainingText = match[REGEX_REMAINDER_INDEX];

            // 处理ARPAbet部分
            std::vector<std::string> arpabetSymbols;
            size_t pos = 0;
            while (pos < arpabet.size()) {
                size_t nextPos = arpabet.find(' ', pos);
                if (nextPos == std::string::npos) {
                    arpabetSymbols.push_back(arpabet.substr(pos));
                    break;
                }
                if (nextPos > pos) {
                    arpabetSymbols.push_back(arpabet.substr(pos, nextPos - pos));
                }
                pos = nextPos + 1;
            }

            for (const auto& symbol : arpabetSymbols) {
                std::string key = "@" + symbol;
                auto it = symbolToId.find(key);
                if (it != symbolToId.end()) {
                    sequence.push_back(it->second);
                }
            }
        }

        // ========== 新增打印信息 ==========
        LOG(INFO) << "[TextToSequence] 原始音素: " << text;
        LOG(INFO) << "[TextToSequence] 转换后的整数序列 (长度: " << sequence.size() << "): ";
        std::string seqStr;
        for (size_t i = 0; i < sequence.size(); ++i) {
            if (i > 0) {
                seqStr += ", ";
            }
            seqStr += std::to_string(sequence[i]);
        }
        LOG(INFO) << "[TextToSequence] " << seqStr;
        // =================================

        return sequence;
    }

    // 解析单行文本
    bool ParseLine(const std::string& line, std::string& textId, std::string& text)
    {
        std::vector<std::string> parts;
        size_t pos = 0;
        size_t delimiterCount = 0;

        while (pos < line.size() && delimiterCount < DELIMITER_LIMIT) {
            size_t nextPos = line.find('|', pos);
            if (nextPos == std::string::npos) {
                parts.push_back(line.substr(pos));
                break;
            }
            parts.push_back(line.substr(pos, nextPos - pos));
            pos = nextPos + 1;
            delimiterCount++;
        }

        if (parts.size() < MIN_PARTS_COUNT) {
            LOG(WARNING) << "Invalid line format: " << line;
            return false;
        }

        textId = parts[0];
        text = parts[TEXT_PARTS_INDEX];
        return true;
    }

    /**
     * @brief 将std::vector<int64_t>转换为std::vector<uint16_t>
     * @param src 源容器（int64_t类型）
     * @return 转换后的uint16_t类型容器（超出范围的值替换为边界值，打印ERROR日志）
     */
    std::vector<uint16_t> convertInt64VectorToUint16(const std::vector<int64_t>& src)
    {
        // 初始化目标容器，提前预留和源容器相同的空间，避免频繁扩容
        std::vector<uint16_t> dst;
        dst.reserve(src.size());

        for (size_t i = 0; i < src.size(); ++i) {
            // 获取当前要转换的int64_t值
            int64_t current_num = src[i];
            uint16_t converted_num = 0;

            // 1. 处理负数（替换为uint16_t最小值0）
            if (current_num < 0) {
                converted_num = 0;
                // 使用项目自定义的LOG(ERROR)打印提示，包含索引和具体值，方便定位
                LOG(ERROR) << "convertInt64VectorToUint16: index " << i
                           << " value " << current_num << " is negative, replaced with 0 (uint16_t min).";
            // 2. 处理超过uint16_t最大值的情况（替换为65535）
            } else if (current_num > UINT16_MAX) {
                converted_num = UINT16_MAX;
                LOG(ERROR) << "convertInt64VectorToUint16: index " << i
                           << " value " << current_num << " exceeds uint16_t max (" << UINT16_MAX
                           << "), replaced with " << UINT16_MAX << ".";
            // 3. 正常范围，直接转换
            } else {
                converted_num = static_cast<uint16_t>(current_num);
            }

            // 将转换后的值加入目标容器
            dst.push_back(converted_num);
        }

        return dst;
    }

    static Result CopyUInt16SeqDpico(const std::vector<uint16_t>& sequenceUInt16,
        TensorDesc& desc, TensorBuf& inBuf)
    {
        LOG(INFO) << "Copy UINT16 sequence to dpico core buffer (with stride)";

        const uint16_t* srcData = sequenceUInt16.data();
        uint16_t* destData = static_cast<uint16_t*>(inBuf.GetRawPtr());

        int64_t loopTimes = 1;
        for (size_t loop = 0; loop < desc.dimCount - 1; loop++) {
            loopTimes *= desc.dims[loop];
        }

        int64_t width = desc.dims[desc.dimCount - 1];
        size_t dataSize = desc.typeSize / BYTE_BIT_NUM;
        size_t strideElemNum = inBuf.stride / dataSize;
        size_t srcTotalElem = sequenceUInt16.size();

        for (int64_t loop = 0; loop < loopTimes; loop++) {
            uint16_t* destPtr = destData + loop * strideElemNum;
            int64_t srcStartIdx = loop * width;
            const uint16_t* srcPtr = srcData + srcStartIdx;

            if (destPtr == nullptr || srcPtr == nullptr) {
                LOG(ERROR) << "Null pointer in loop " << loop;
                return FAILED;
            }
            if (srcStartIdx + width > static_cast<int64_t>(srcTotalElem)) {
                LOG(ERROR) << "Source data out of range in loop " << loop
                           << "! srcStartIdx = " << srcStartIdx
                           << ", width = " << width
                           << ", total elem = " << srcTotalElem;
                return FAILED;
            }

            std::copy(srcPtr, srcPtr + width, destPtr);
            LOG(INFO) << "Loop " << loop << " copy " << width * dataSize << " bytes";
        }

        return SUCCESS;
    }

    /**
     * @brief 将UINT16类型的音素序列拷贝到模型输入缓冲区
     * @param sequenceUInt16: 预处理后的UINT16类型音素序列（一维）
     * @param desc: 模型输入Tensor的描述信息（维度、类型、大小等）
     * @param inBuf: 模型输入缓冲区（需要写入数据的目标缓冲区）
     * @return Result: SUCCESS/FAILED，拷贝成功/失败
     */
    static Result ReadUInt16SeqToBuf(const std::vector<uint16_t>& sequenceUInt16,
        TensorDesc& desc,
        TensorBuf& inBuf)
    {
        // 1. 基础参数校验
        LOG(INFO) << "ReadUInt16SeqToBuf: desc.dimCount = " << desc.dimCount
                  << ", desc.typeSize = " << desc.typeSize
                  << ", desc.defaultSize = " << desc.defaultSize;

        // 校验输入序列非空
        if (sequenceUInt16.empty()) {
            LOG(ERROR) << "Input UINT16 sequence is empty!";
            return FAILED;
        }

        // 校验数据类型匹配（必须是UINT16）
        if (desc.typeSize != UINT16_BIT_NUM) {
            LOG(ERROR) << "Unsupported tensor type size! Expect UINT16(" << UINT16_BIT_NUM
                       << "), actual = " << desc.typeSize;
            return FAILED;
        }

        // 校验缓冲区大小足够
        size_t seqDataSize = sequenceUInt16.size() * sizeof(uint16_t);
        if (seqDataSize > desc.defaultSize) {
            LOG(ERROR) << "Sequence data size exceeds buffer size! Seq size = " << seqDataSize
                       << ", buffer size = " << desc.defaultSize;
            return FAILED;
        }

        // 2. 获取源数据指针和目标缓冲区指针
        const uint16_t* srcData = sequenceUInt16.data();
        void* destRawPtr = inBuf.GetRawPtr();
        if (srcData == nullptr || destRawPtr == nullptr) {
            LOG(ERROR) << "Null pointer detected! srcData = " << static_cast<const void*>(srcData)
                       << ", destRawPtr = " << destRawPtr;
            return FAILED;
        }
        uint16_t* destData = static_cast<uint16_t*>(destRawPtr);

        // 3. 分两种场景处理拷贝（兼容dlite/dpico核）
        // 场景1: dlite核（无字节对齐，直接拷贝）
        if (desc.defaultStride == 0) {
            LOG(INFO) << "Copy UINT16 sequence to dlite core buffer, size = " << seqDataSize;
            std::copy(srcData, srcData + seqDataSize / sizeof(uint16_t), destData);
            // 若缓冲区有剩余空间，填充0（可选，根据模型要求）
            if (desc.defaultSize > seqDataSize) {
                size_t padSize = desc.defaultSize - seqDataSize;
                std::fill(destData + sequenceUInt16.size(), destData + desc.defaultSize / sizeof(uint16_t), 0);
                LOG(INFO) << "Pad remaining buffer with 0, pad size = " << padSize;
            }
            return SUCCESS;
        }

        // 场景2: dpico核（需要处理字节对齐/步长）
        return CopyUInt16SeqDpico(sequenceUInt16, desc, inBuf);
    }

    /**
     * @brief 填充或截断序列到目标长度，填充使用@sp的id(357)
     * @param sequence: 预处理后的int64类型音素序列（一维）
     * @param targetPhoneLength: 目标音素长度，序列将填充/截断到该长度
     * @return std::vector<int64_t>: 填充/截断后的序列
     */
    static std::vector<int64_t> PadOrTruncateSequence(const std::vector<int64_t>& sequence,
        int targetPhoneLength)
    {
        std::vector<int64_t> paddedSeq;
        paddedSeq.reserve(targetPhoneLength);
        if (sequence.size() >= static_cast<size_t>(targetPhoneLength)) {
            paddedSeq.assign(sequence.begin(), sequence.begin() + targetPhoneLength);
        } else {
            paddedSeq = sequence;
            for (size_t i = sequence.size(); i < static_cast<size_t>(targetPhoneLength); ++i) {
                paddedSeq.push_back(SP_SYMBOL_ID);
            }
        }
        return paddedSeq;
    }

    /**
     * @brief 将int64类型的音素序列及长度信息拷贝到模型输入缓冲区
     * @param sequence: 预处理后的int64类型音素序列（一维）
     * @param targetPhoneLength: 目标音素长度，序列将填充/截断到该长度
     * @param inDescs: 模型输入Tensor描述信息列表（inDescs[0]为text，inDescs[1]为src_lens）
     * @param inBufs: 模型输入缓冲区列表（inBufs[0]为text，inBufs[1]为src_lens）
     * @return Result: SUCCESS/FAILED
     */
    static Result ReadInt64SeqToBuf(const std::vector<int64_t>& sequence,
        int targetPhoneLength,
        std::vector<TensorDesc>& inDescs,
        std::vector<TensorBuf>& inBufs)
    {
        // 1. 填充或截断序列到targetPhoneLength，填充使用@sp的id(357)
        std::vector<int64_t> paddedSeq = PadOrTruncateSequence(sequence, targetPhoneLength);
        // 2. 拷贝填充后的int64序列到inBufs[0]
        size_t seqDataSize = paddedSeq.size() * sizeof(int64_t);
        if (seqDataSize > inDescs[0].defaultSize) {
            LOG(ERROR) << "Sequence data size exceeds inBufs[0] size! seqDataSize = " << seqDataSize
                       << ", defaultSize = " << inDescs[0].defaultSize;
            return FAILED;
        }
        auto destPtr0 = static_cast<uint8_t*>(inBufs[0].GetRawPtr());
        if (destPtr0 == nullptr) {
            LOG(ERROR) << "inBufs[0] GetRawPtr() returned nullptr!";
            return FAILED;
        }
        std::copy_n(static_cast<const uint8_t*>(static_cast<const void*>(paddedSeq.data())),
                    seqDataSize, destPtr0);
        LOG(INFO) << "Copied int64 sequence to inBufs[0], size = " << seqDataSize;

        // 3. 计算src_lens并拷贝到inBufs[1]
        int64_t srcLens = static_cast<int64_t>(sequence.size());
        if (srcLens > targetPhoneLength) {
            srcLens = targetPhoneLength;
        }
        size_t lensDataSize = sizeof(int64_t);
        if (lensDataSize > inDescs[1].defaultSize) {
            LOG(ERROR) << "src_lens data size exceeds inBufs[1] size! lensDataSize = " << lensDataSize
                       << ", defaultSize = " << inDescs[1].defaultSize;
            return FAILED;
        }
        auto destPtr1 = static_cast<uint8_t*>(inBufs[1].GetRawPtr());
        if (destPtr1 == nullptr) {
            LOG(ERROR) << "inBufs[1] GetRawPtr() returned nullptr!";
            return FAILED;
        }
        std::copy_n(static_cast<const uint8_t*>(static_cast<const void*>(&srcLens)),
                    lensDataSize, destPtr1);
        LOG(INFO) << "Copied src_lens to inBufs[1], value = " << srcLens;
        return SUCCESS;
    }

    static void SavePreprocessBin(const std::string& saveBin, const std::string& textId,
        const std::vector<int64_t>& sequence)
    {
        if (saveBin.empty()) {
            return;
        }
        std::string binPath = saveBin + "/" + textId + ".bin";
        std::ofstream binFile(binPath, std::ios::binary);
        if (!binFile.is_open()) {
            LOG(WARNING) << "Failed to open bin file: " << binPath;
            return;
        }
        binFile.write(
            static_cast<const char*>(static_cast<const void*>(sequence.data())),
            sequence.size() * sizeof(int64_t));
        binFile.close();

        if (chmod(binPath.c_str(), FILE_PERMISSIONS) != 0) {
            LOG(WARNING) << "Failed to set permissions for bin file: " << binPath;
        }
        LOG(INFO) << "Saved preprocess bin: " << binPath;
    }

    struct PreprocessConfig {
        std::string lexiconEnPath;
        std::string lexiconZhPath;
        std::string chinesePinyinDictPath;
        std::string language;
        std::string saveBin;
        std::string saveTxt;
        int targetPhoneLength;
    };

    static PreprocessConfig ReadPreprocessConfig()
    {
        auto cfg = ReadCfgFile("../data/cfg.txt");
        PreprocessConfig config;
        config.lexiconEnPath = cfg["lexicon_en_path"];
        config.lexiconZhPath = cfg["lexicon_zh_path"];
        config.chinesePinyinDictPath = cfg["chinese_pinyin_dict"];
        config.language = cfg["language"];
        config.saveBin = cfg["save_preprocess_bin"];
        config.saveTxt = cfg["save_preprocess_txt"];
        config.targetPhoneLength = std::stoi(cfg["target_phone_length"]);
        return config;
    }

    static int ProcessDpicoSequence(const std::vector<int64_t>& sequence, int targetPhoneLength,
        std::vector<TensorDesc>& inDescs, std::vector<TensorBuf>& inBufs)
    {
        std::vector<int64_t> paddedSeq = PadOrTruncateSequence(sequence, targetPhoneLength);
        std::vector<uint16_t> sequenceUInt16 = convertInt64VectorToUint16(paddedSeq);
        if (sequenceUInt16.empty()) {
            LOG(ERROR) << "Failed to convert int64 vector to uint16";
            return FAILED;
        }
        Result ret = ReadUInt16SeqToBuf(sequenceUInt16, inDescs[1], inBufs[1]);
        if (ret != SUCCESS) {
            LOG(ERROR) << "Copy UINT16 sequence to buffer failed!";
            return -1;
        }
        int64_t srcLens = static_cast<int64_t>(sequence.size());
        if (srcLens > targetPhoneLength) {
            srcLens = targetPhoneLength;
        }
        uint16_t srcLensUint16 = static_cast<uint16_t>(srcLens);
        size_t lensDataSize = sizeof(uint16_t);
        if (lensDataSize > inDescs[0].defaultSize) {
            LOG(ERROR) << "src_lens data size exceeds inBufs[0] size! lensDataSize = " << lensDataSize
                       << ", defaultSize = " << inDescs[0].defaultSize;
            return FAILED;
        }
        auto destPtr0 = static_cast<uint8_t*>(inBufs[0].GetRawPtr());
        if (destPtr0 == nullptr) {
            LOG(ERROR) << "inBufs[0] GetRawPtr() returned nullptr!";
            return FAILED;
        }
        std::copy_n(static_cast<const uint8_t*>(static_cast<const void*>(&srcLensUint16)),
                    lensDataSize, destPtr0);
        LOG(INFO) << "Copied src_lens to inBufs[0], value = " << srcLens;
        return SUCCESS;
    }

    static bool InitPreprocessResources(const PreprocessConfig& config,
        std::unordered_map<std::string, std::vector<std::string>>& lexicon)
    {
        static bool isSymbolMapsInited = false;
        if (!isSymbolMapsInited) {
            InitSymbolMaps();
            isSymbolMapsInited = true;
            LOG(INFO) << "Symbol maps initialized once only!";
        }
        if (!config.saveBin.empty() && !CreateDirectoryRecursive(config.saveBin)) {
            LOG(ERROR) << "Create preprocess bin dir failed: " << config.saveBin;
            return false;
        }
        if (!config.saveTxt.empty() && !CreateDirectoryRecursive(config.saveTxt)) {
            LOG(ERROR) << "Create preprocess txt dir failed: " << config.saveTxt;
            return false;
        }
        if (lexicon.empty()) {
            std::string lexiconPath;
            if (config.language == "en") {
                lexiconPath = config.lexiconEnPath;
            } else if (config.language == "zh") {
                lexiconPath = config.lexiconZhPath;
            } else {
                LOG(ERROR) << "Unsupported language: " << config.language;
                return false;
            }
            lexicon = ReadLexicon(lexiconPath);
            if (lexicon.empty()) {
                LOG(ERROR) << "Failed to load lexicon from: " << lexiconPath;
                return false;
            }
            LOG(INFO) << "Lexicon loaded once from: " << lexiconPath;
        }
        static bool isPinyinDictLoaded = false;
        if (!isPinyinDictLoaded) {
            if (!LoadPinyinDict(config.chinesePinyinDictPath)) {
                LOG(ERROR) << "Failed to load chinese_pinyin_dict from: " << config.chinesePinyinDictPath;
                return false;
            }
            isPinyinDictLoaded = true;
        }
        return true;
    }

    struct LineProcessCtx {
        const PreprocessConfig& config;
        const std::unordered_map<std::string, std::vector<std::string>>& lexicon;
        bool isDpico;
        std::vector<TensorDesc>& inDescs;
        std::vector<TensorBuf>& inBufs;
    };

    static std::optional<bool> ProcessOneTextLine(const std::string& line, LineProcessCtx& ctx)
    {
        std::string textId;
        std::string text;
        if (!ParseLine(line, textId, text)) {
            LOG(ERROR) << "Skip invalid line: " << line;
            return std::nullopt;
        }
        std::string phones;
        if (ctx.config.language == "en") {
            phones = PreprocessEnglish(text, ctx.lexicon, ctx.config.targetPhoneLength);
        } else if (ctx.config.language == "zh") {
            phones = PreprocessMandarin(text, ctx.lexicon, ctx.config.targetPhoneLength);
        } else {
            LOG(ERROR) << "Unsupported language: " << ctx.config.language;
            return false;
        }
        std::vector<int64_t> sequence = TextToSequence(phones);
        if (sequence.empty()) {
            LOG(ERROR) << "Failed to convert text to sequence: " << text;
            return false;
        }
        if (ctx.isDpico) {
            int dpicoRet = ProcessDpicoSequence(sequence, ctx.config.targetPhoneLength, ctx.inDescs, ctx.inBufs);
            if (dpicoRet != SUCCESS) {
                return true;
            }
        } else {
            Result ret = ReadInt64SeqToBuf(sequence, ctx.config.targetPhoneLength, ctx.inDescs, ctx.inBufs);
            if (ret != SUCCESS) {
                LOG(ERROR) << "Copy int64 sequence to buffer failed!";
                return false;
            }
        }
        SavePreprocessBin(ctx.config.saveBin, textId, sequence);
        return std::nullopt;
    }

    // 主预处理函数
    bool FastSpeech2Preprocess(std::vector<std::string>& fileList, std::vector<TensorBuf>& inBufs,
        std::vector<TensorDesc>& inDescs,
        std::optional<std::reference_wrapper<std::any>> param,
        bool isDpico)
    {
        LOG(INFO) << "====== 前处理启动 ======";
        auto config = ReadPreprocessConfig();
        mode_t oldUmask = umask(0);
        static std::unordered_map<std::string, std::vector<std::string>> lexicon;
        if (!InitPreprocessResources(config, lexicon)) {
            return false;
        }
        LineProcessCtx ctx {config, lexicon, isDpico, inDescs, inBufs};
        for (size_t i = 0; i < fileList.size(); ++i) {
            std::optional<bool> lineRet = ProcessOneTextLine(fileList[i], ctx);
            if (lineRet.has_value()) {
                return lineRet.value();
            }
        }
        umask(oldUmask);
        LOG(INFO) << "====== 前处理完成 ======";
        return true;
    }
}
}