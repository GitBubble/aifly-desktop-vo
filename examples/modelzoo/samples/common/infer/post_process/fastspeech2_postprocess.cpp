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

#include "fastspeech2_postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <sys/stat.h>

#include "fastspeech2_preprocess.h"
#include "log.h"
#include "utils.h"

namespace Infer {
namespace FastSpeech2NS {
    using namespace std;

    // 补充WAV文件相关常量（对齐Python代码）
    const int WAV_SAMPLING_RATE = 22050; // 采样率（和Python一致）
    const int WAV_BITS_PER_SAMPLE = 16; // 位深（16bit）
    const int WAV_CHANNELS = 1; // 单声道
    const float WAV_INT16_MAX = 32767.0f;
    const int MIN_OUTPUT_BUFS = 2;
    const int BITS_PER_BYTE = 8;
    const int WAV_HEADER_PADDING = 4;

    // WAV文件头结构体（小端序）
    struct WavHeader {
        // RIFF Chunk
        char riffId[4] = { 'R', 'I', 'F', 'F' };
        uint32_t riffSize; // 整个文件大小 - 8
        char riffType[4] = { 'W', 'A', 'V', 'E' };

        // Format Chunk
        char fmtId[4] = { 'f', 'm', 't', ' ' };
        uint32_t fmtSize = 16; // PCM格式固定为16
        uint16_t audioFormat = 1; // 1=PCM（无压缩）
        uint16_t numChannels = WAV_CHANNELS; // 声道数
        uint32_t sampleRate = WAV_SAMPLING_RATE; // 采样率
        uint32_t byteRate; // 字节率 = 采样率 * 声道数 * 位深/8
        uint16_t blockAlign; // 块对齐 = 声道数 * 位深/8
        uint16_t bitsPerSample = WAV_BITS_PER_SAMPLE; // 位深

        // Data Chunk
        char dataId[4] = { 'd', 'a', 't', 'a' };
        uint32_t dataSize; // 音频数据字节数
    };

    static void SaveOutputBins(const std::string& saveBinDir, const std::string& textId,
        vector<TensorBuf>& outBufs, size_t wavIdx, size_t melIdx)
    {
        std::string waveBinPath = saveBinDir + "/" + textId + "_wave.bin";
        std::ofstream waveBinFile(waveBinPath, std::ios::binary);
        if (waveBinFile.is_open()) {
            waveBinFile.write(
                static_cast<const char*>(static_cast<const void*>(outBufs[wavIdx].data.get())),
                outBufs[wavIdx].size);
            LOG(INFO) << "Saved wave output bin to: " << waveBinPath;
        } else {
            LOG(WARNING) << "Save wave output bin failed: " << waveBinPath;
        }

        std::string melBinPath = saveBinDir + "/" + textId + "_mel.bin";
        std::ofstream melBinFile(melBinPath, std::ios::binary);
        if (melBinFile.is_open()) {
            melBinFile.write(
                static_cast<const char*>(static_cast<const void*>(outBufs[melIdx].data.get())),
                outBufs[melIdx].size);
            LOG(INFO) << "Saved mel output bin to: " << melBinPath;
        } else {
            LOG(WARNING) << "Save mel output bin failed: " << melBinPath;
        }
    }

    static void WriteWavOutput(const std::string& saveWavDir, const std::string& textId,
        vector<TensorBuf>& outBufs, size_t wavIdx)
    {
        std::string wavPath = saveWavDir + "/" + textId + ".wav";
        std::ofstream wavFile(wavPath, std::ios::binary);
        if (!wavFile.is_open()) {
            LOG(WARNING) << "Save WAV audio file failed: " << wavPath;
            return;
        }
        float* waveFloatData = static_cast<float*>(outBufs[wavIdx].data.get());
        int waveDataLen = outBufs[wavIdx].size / sizeof(float);
        LOG(INFO) << "Wave float data length: " << waveDataLen;

        vector<int16_t> waveInt16Data;
        waveInt16Data.reserve(waveDataLen);
        for (int i = 0; i < waveDataLen; ++i) {
            float tanhVal = std::tanh(waveFloatData[i]);
            float val = tanhVal * WAV_INT16_MAX;
            val = std::max(-WAV_INT16_MAX - 1.0f, std::min(val, WAV_INT16_MAX));
            waveInt16Data.push_back(static_cast<int16_t>(val));
        }

        WavHeader wavHeader;
        wavHeader.blockAlign = wavHeader.numChannels * wavHeader.bitsPerSample / BITS_PER_BYTE;
        wavHeader.byteRate = wavHeader.sampleRate * wavHeader.blockAlign;
        wavHeader.dataSize = waveInt16Data.size() * sizeof(int16_t);
        wavHeader.riffSize =
            WAV_HEADER_PADDING +
            (BITS_PER_BYTE + wavHeader.fmtSize) +
            (BITS_PER_BYTE + wavHeader.dataSize);

        wavFile.write(
            static_cast<const char*>(static_cast<const void*>(&wavHeader)),
            sizeof(WavHeader));
        wavFile.write(
            static_cast<const char*>(static_cast<const void*>(waveInt16Data.data())),
            wavHeader.dataSize);

        wavFile.close();
        LOG(INFO) << "Saved WAV audio file to: " << wavPath;
    }

    // -------------------------- 对外接口函数 --------------------------
    bool FastSpeech2Postprocess(vector<string>& fileList,
        vector<TensorBuf>& outBufs,
        vector<TensorDesc>& outDescs,
        std::optional<std::reference_wrapper<std::any>> param,
        bool isDpico)
    {
        LOG(INFO) << "====== 后处理启动 ======";
        if (outBufs.size() < MIN_OUTPUT_BUFS || fileList.size() != 1) {
            LOG(ERROR) << "size error: outBufs.size()=" << outBufs.size() << ", fileList.size()=" << fileList.size();
            return false;
        }

        auto cfg = ReadCfgFile("../data/cfg.txt");
        std::string saveWavDir = cfg["save_result_wav"];
        std::string saveBinDir = cfg["save_result_bin"];

        if (!CreateDirectoryRecursive(saveWavDir)) {
            LOG(ERROR) << "Create output txt directory failed: " << saveWavDir;
            return false;
        }
        if (!saveBinDir.empty() && !CreateDirectoryRecursive(saveBinDir)) {
            LOG(ERROR) << "Create result bin directory failed: " << saveBinDir;
            return false;
        }

        size_t wavIdx = 1;
        size_t melIdx = 0;
        if (!isDpico) {
            wavIdx = 0;
            melIdx = 1;
        }
        std::string textId;
        std::string text;
        std::string line = fileList[0];
        if (!ParseLine(line, textId, text)) {
            LOG(ERROR) << "Skip invalid line: " << line;
            return false;
        }

        if (!saveBinDir.empty()) {
            SaveOutputBins(saveBinDir, textId, outBufs, wavIdx, melIdx);
        }

        if (!saveWavDir.empty()) {
            WriteWavOutput(saveWavDir, textId, outBufs, wavIdx);
        }

        LOG(INFO) << "====== 后处理完成 ======";
        return true;
    }

}
} // namespace Infer