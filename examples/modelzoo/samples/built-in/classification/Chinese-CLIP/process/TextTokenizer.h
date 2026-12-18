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

#ifndef TEXT_TOKENIZER_H
#define TEXT_TOKENIZER_H

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "log.h"

namespace Infer {

class TextTokenizer {
public:
    explicit TextTokenizer(const std::string &vocabFile = "../data/vocab.txt",
        bool lowerCase = true, const std::string &unknownToken = "[UNK]", int maxChars = 200)
        : doLowerCase(lowerCase), unkToken(unknownToken), maxInputCharsPerWord(maxChars)
    {
        vocab = loadVocab(vocabFile);
        for (const auto &pair : vocab) invVocab[pair.second] = pair.first;
    }

    std::vector<std::string> tokenize(const std::string &text)
    {
        std::vector<std::string> result;
        auto basicTokens = BasicTokenize(text);
        for (const auto &token : basicTokens) {
            auto subTokens = WordPieceTokenize(token);
            result.insert(result.end(), subTokens.begin(), subTokens.end());
        }
        return result;
    }

    std::vector<int> ConvertTokensToIds(const std::vector<std::string> &tokens) const
    {
        std::vector<int> ids;
        int unkId = 100;
        auto unkIt = vocab.find(unkToken);
        if (unkIt != vocab.end()) {
            unkId = unkIt->second;
        }
        for (const auto &token : tokens) {
            auto it = vocab.find(token);
            if (it != vocab.end()) {
                ids.push_back(it->second);
            } else {
                ids.push_back(unkId);
            }
        }
        return ids;
    }

private:
    static constexpr int PUNCT_START_1 = 33;
    static constexpr int PUNCT_END_1 = 47;
    static constexpr int PUNCT_START_2 = 58;
    static constexpr int PUNCT_END_2 = 64;
    static constexpr int PUNCT_START_3 = 91;
    static constexpr int PUNCT_END_3 = 96;
    static constexpr int PUNCT_START_4 = 123;
    static constexpr int PUNCT_END_4 = 126;
    static constexpr int UTF8_BYTE_COUNT_1 = 1;
    static constexpr int UTF8_BYTE_COUNT_2 = 2;
    static constexpr int UTF8_BYTE_COUNT_3 = 3;
    static constexpr int UTF8_BYTE_COUNT_4 = 4;
    static constexpr int UTF8_SHIFT_6 = 6;
    static constexpr int UTF8_SHIFT_12 = 12;
    static constexpr int UTF8_SHIFT_18 = 18;
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> invVocab;
    bool doLowerCase;
    std::string unkToken;
    int maxInputCharsPerWord;

    bool IsWhitespace(char32_t cp) const
    {
        if (cp == U' ' || cp == U'\t' || cp == U'\n' || cp == U'\r') {
            return true;
        }
        const uint32_t whitespaceCodes[] = {
            0x0020, 0x00A0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005,
            0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x202F, 0x205F, 0x3000};
        for (uint32_t code : whitespaceCodes) {
            if (cp == code) {
                return true;
            }
        }
        return false;
    }

    bool IsonCtrol(char32_t cp) const
    {
        if (cp == U'\t' || cp == U'\n' || cp == U'\r') {
            return false;
        }
        if ((cp >= 0x0000 && cp <= 0x001F) || (cp >= 0x007F && cp <= 0x009F)) {
            return true;
        }
        return false;
    }

    bool IsPunctuation(char32_t cp) const
    {
        if ((cp >= PUNCT_START_1 && cp <= PUNCT_END_1) || (cp >= PUNCT_START_2 && cp <= PUNCT_END_2) ||
            (cp >= PUNCT_START_3 && cp <= PUNCT_END_3) || (cp >= PUNCT_START_4 && cp <= PUNCT_END_4)) {
            return true;
        }
        const uint32_t punctuationCodes[] = {
            0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007,
            0x2008, 0x2009, 0x200A, 0x200B, 0x202F, 0x205F, 0x3000, 0x3001,
            0x3002, 0xFF0C, 0xFF1B, 0xFF1A, 0xFF08, 0xFF09, 0xFF01, 0xFF1F,
            0xFF0E, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026, 0x00B7};
        for (uint32_t code : punctuationCodes) {
            if (cp == code) {
                return true;
            }
        }
        return false;
    }

    bool IsChineseChar(char32_t cp) const
    {
        return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
            (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F) ||
            (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
            (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
    }

    std::u32string Utf8ToUtf32(const std::string &utf8Str) const
    {
        std::u32string result;
        auto it = utf8Str.begin();
        auto endIt = utf8Str.end();
        while (it < endIt) {
            uint8_t b = static_cast<uint8_t>(*it);
            char32_t cp = 0;
            int bytes = 0;
            if ((b & 0x80) == 0) {
                cp = b;
                bytes = UTF8_BYTE_COUNT_1;
            } else if ((b & 0xE0) == 0xC0) {
                cp = (b & 0x1F) << UTF8_SHIFT_6;
                bytes = UTF8_BYTE_COUNT_2;
            } else if ((b & 0xF0) == 0xE0) {
                cp = (b & 0x0F) << UTF8_SHIFT_12;
                bytes = UTF8_BYTE_COUNT_3;
            } else if ((b & 0xF8) == 0xF0) {
                cp = (b & 0x07) << UTF8_SHIFT_18;
                bytes = UTF8_BYTE_COUNT_4;
            } else {
                ++it;
                continue;
            }
            for (int i = 1; i < bytes && it + i < endIt; i++) {
                uint8_t nextB = static_cast<uint8_t>(*(it + i));
                if ((nextB & 0xC0) != 0x80) {
                    cp = 0;
                    break;
                }
                cp |= (nextB & 0x3F) << (UTF8_SHIFT_6 * (bytes - i - 1));
            }
            if (cp != 0) {
                result.push_back(cp);
            }
            it += bytes;
        }
        return result;
    }

    std::string Utf32ToUtf8(const std::u32string &utf32Str) const
    {
        std::string result;
        for (char32_t cp : utf32Str) {
            if (cp <= 0x7F) {
                result.push_back(static_cast<char>(cp));
            } else if (cp <= 0x7FF) {
                result.push_back(static_cast<char>(0xC0 | ((cp >> UTF8_SHIFT_6) & 0x1F)));
                result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp <= 0xFFFF) {
                result.push_back(static_cast<char>(0xE0 | ((cp >> UTF8_SHIFT_12) & 0x0F)));
                result.push_back(static_cast<char>(0x80 | ((cp >> UTF8_SHIFT_6) & 0x3F)));
                result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp <= 0x10FFFF) {
                result.push_back(static_cast<char>(0xF0 | ((cp >> UTF8_SHIFT_18) & 0x07)));
                result.push_back(static_cast<char>(0x80 | ((cp >> UTF8_SHIFT_12) & 0x3F)));
                result.push_back(static_cast<char>(0x80 | ((cp >> UTF8_SHIFT_6) & 0x3F)));
                result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }
        return result;
    }

    std::u32string CleanText(const std::u32string &text) const
    {
        std::u32string result;
        for (char32_t cp : text) {
            if (cp == 0 || cp == 0xFFFD || IsonCtrol(cp)) {
                continue;
            }
            if (IsWhitespace(cp)) {
                result.push_back(U' ');
            } else {
                result.push_back(cp);
            }
        }
        return result;
    }

    std::u32string TokenizeChineseChars(const std::u32string &text) const
    {
        std::u32string result;
        for (char32_t cp : text) {
            if (IsChineseChar(cp)) {
                result.push_back(U' ');
                result.push_back(cp);
                result.push_back(U' ');
            } else {
                result.push_back(cp);
            }
        }
        return result;
    }

    std::vector<std::string> WhitespaceTokenize(const std::string &text) const
    {
        std::vector<std::string> result;
        std::string currentToken;
        std::u32string u32Text = Utf8ToUtf32(text);
        for (char32_t cp : u32Text) {
            if (IsWhitespace(cp)) {
                if (!currentToken.empty()) {
                result.push_back(currentToken);
                currentToken.clear();
            }
            } else {
                currentToken += Utf32ToUtf8(std::u32string(1, cp));
            }
        }
        if (!currentToken.empty()) {
            result.push_back(currentToken);
        }
        return result;
    }

    std::string StripAccents(const std::string &text) const
    {
        std::u32string u32Text = Utf8ToUtf32(text);
        std::u32string result;
        for (char32_t cp : u32Text) {
            if (!((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
                (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
                (cp >= 0xFE20 && cp <= 0xFE2F))) {
                result.push_back(cp);
            }
        }
        return Utf32ToUtf8(result);
    }

    std::vector<std::string> SplitOnPunctuation(const std::string &text) const
    {
        std::vector<std::string> result;
        std::u32string u32Text = Utf8ToUtf32(text);
        size_t i = 0;
        bool startNewWord = true;
        while (i < u32Text.length()) {
            char32_t cp = u32Text[i];
            if (IsPunctuation(cp)) {
                result.push_back(Utf32ToUtf8(std::u32string(1, cp)));
                startNewWord = true;
            } else {
                if (startNewWord) {
                    result.push_back("");
                }
                startNewWord = false;
                result.back() += Utf32ToUtf8(std::u32string(1, cp));
            }
            i++;
        }
        return result;
    }

    std::vector<std::string> BasicTokenize(const std::string &text) const
    {
        std::u32string u32Text = Utf8ToUtf32(text);
        u32Text = CleanText(u32Text);
        u32Text = TokenizeChineseChars(u32Text);
        std::string utf8Text = Utf32ToUtf8(u32Text);
        auto origTokens = WhitespaceTokenize(utf8Text);
        std::vector<std::string> splitTokens;
        for (const auto &token : origTokens) {
            std::string processedToken = token;
            if (doLowerCase) {
                std::transform(processedToken.begin(), processedToken.end(),
                    processedToken.begin(), [](unsigned char c) { return std::tolower(c); });
                processedToken = StripAccents(processedToken);
            }
            auto puncSplitTokens = SplitOnPunctuation(processedToken);
            splitTokens.insert(splitTokens.end(), puncSplitTokens.begin(), puncSplitTokens.end());
        }
        std::string joined;
        for (size_t i = 0; i < splitTokens.size(); ++i) { if (i > 0) joined += " "; joined += splitTokens[i]; }
        return WhitespaceTokenize(joined);
    }

    std::vector<std::string> WordPieceTokenize(const std::string &token) const
    {
        std::vector<std::string> clipOutTokens;
        if (token.length() > static_cast<size_t>(maxInputCharsPerWord)) {
            clipOutTokens.push_back(unkToken);
            return clipOutTokens;
        }
        bool badToken = false;
        size_t start = 0;
        std::vector<std::string> subTokens;
        while (start < token.length()) {
            size_t end = token.length();
            std::string curSubstr;
            bool found = false;
            while (start < end) {
                std::string substr = token.substr(start, end - start);
                if (start > 0) {
                    substr = "##" + substr;
                }
                if (vocab.find(substr) != vocab.end()) {
                    curSubstr = substr;
                    found = true;
                    break;
                }
                end--;
            }
            if (!found) {
                badToken = true;
                break;
            }
            subTokens.push_back(curSubstr);
            start = end;
        }
        if (badToken) {
            // 添加无效token
            clipOutTokens.push_back(unkToken);
        } else {
            clipOutTokens.insert(clipOutTokens.end(), subTokens.begin(), subTokens.end());
        }
        return clipOutTokens;
    }

    std::unordered_map<std::string, int> loadVocab(const std::string &vocabFile) const
    {
        std::unordered_map<std::string, int> vocabMap;
        std::ifstream file(vocabFile);
        if (!file.is_open()) {
            LOG(ERROR) << "VOCAB ERROR";
            return vocabMap;
        }
        std::string line;
        int id = 0;
        while (std::getline(file, line)) {
            size_t endPos = line.find_last_not_of(" \t\n\r");
            if (endPos == std::string::npos) {
                continue;
            }
            line = line.substr(0, endPos + 1);
            if (!line.empty()) {
                vocabMap[line] = id++;
            }
        }
        file.close();
        return vocabMap;
    }

    std::string CleanUpTokenization(const std::string &text) const
    {
        std::string result = text;
        std::vector<std::pair<std::string, std::string>> replacements = {
            {" .", "."}, {" ?", "?"}, {" !", "!"}, {" ,", ","},
            {" ' ", "'"}, {" n't", "n't"}, {" 'm", "'m"}, {" 's", "'s"},
            {" 've", "'ve"}, {" 're", "'re"}};
        for (const auto &repl : replacements) {
            size_t pos = 0;
            while ((pos = result.find(repl.first, pos)) != std::string::npos) {
                result.replace(pos, repl.first.length(), repl.second);
                pos += repl.second.length();
            }
        }
        return result;
    }
};

}  // namespace Infer

#endif  // TEXT_TOKENIZER_H
