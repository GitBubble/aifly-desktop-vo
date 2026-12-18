# HiSpark ModelZoo 并发推理示例（FastSpeech2 + MiniCPM-V 0.5B）

本目录集成两个来自 [HiSpark/modelzoo](https://gitcode.com/HiSpark/modelzoo) 的官方端侧 AI 样例，并针对 **Orange Pi Ai Fly (Hi3403 / SS928V100, Linux 6.6.86 社区用户态下沉 SDK)** 与本项目 **`aifly-desktop-vo` 桌面/NPU 剥离模式** 完成开箱即用适配：

1. **`fastspeech2/`**：端到端英文语音合成（TTS），输入文本直接输出 22050 Hz 单声道 `.wav` 音频。
2. **`minicpm_v_0_5b/`**：面壁智能 **MiniCPM-V 0.5B** 多模态视觉语言模型（VLM），输入图片 + 中文提问，完成视觉编码 → 重采样 → Prefill → 自回归解码并输出中文图像描述。

两个样例底层均直接调用 `svp_acl_init()`（不调用 `SDK_init()`，也不链接 `libot_vo.so`），在 `aifly-desktop-vo` 模式下**无需关闭桌面、无需重启、无需 `LD_PRELOAD` / `aifly-npu-run`** 即可与 1080p XFCE 桌面直接并发运行。

---

## 针对 Orange Pi Ai Fly 社区 6.6.86 SDK 的关键适配点

1. **用户态下沉库链接集**：`CMakeLists.txt` 自动链接 `svp_acl protobuf-c ss_mpi ss_voice_engine ss_upvqe ss_dnvqe ot_sys ot_base ot_osal ot_irq securec`（`-Wl,--allow-shlib-undefined` + `-Wl,-rpath,/usr/lib/svp_npu`），并直接使用 Ubuntu 系统 OpenCV 4.5 + `nlohmann/json`，摆脱上游商业版路径依赖。
2. **内置官方 Apache-2.0 头文件**：`third_party/svp_npu/include/` 已包含来自 `HiSpark/ss928v100_clang` 的 7 个 `svp_acl*.h` 头文件，克隆即编（亦可用 `NPU_INCLUDE_PATH` 覆盖）。
3. **MiniCPM-V 0.5B 三项实板修复**：
   - **突破 `decode.om` 32 IO 限制实现完整中文自回归续写**：本板 `libsvp_acl.so` 对单模型总输入输出数限制为 `(0, 32]`，而 `decode.om` 含 `53+49=102` 个 IO，原版样例加载失败后只输出首 token（1 个词）。本示例在检测到 `decode.om` 不可加载时，自动复用 `prefill_decode.om`（200 token 上下文窗口）完成完整自回归解码，输出通顺的完整中文图像描述。
   - **修复 `TimestampInner()` `float` 精度溢出**：原版以 32 位 `float` 存放毫秒时间戳导致 `Avg TTFT` 恒为 `131072 ms`，改为 `double` 后输出真实首字延迟（`~530 ms`）。
   - **修复析构顺序**：确保 `MiniCpmInfer` 局部对象在 `EnvDeinit()` 之前释放。

---

## 前置依赖（Ubuntu 22.04 板端）

```bash
sudo apt-get update
sudo apt-get install -y cmake libopencv-dev nlohmann-json3-dev curl
```

---

## 一键下载模型、编译与并发运行

```bash
cd examples/modelzoo

# 1. 下载 SS928V100 SVP_NNN (.om) 模型与词表/权重（自动校验 PICO 魔数）
./download_models.sh all          # 或分别执行: fastspeech2 / minicpm

# 2. 板端原生编译
./build.sh

# 3. 开着桌面直接运行（无需 media-test 或 aifly-npu-run）
./run_examples.sh fastspeech2     # 生成 WAV 位于 fastspeech2/out/result/wav/
./run_examples.sh minicpm         # 输出文本位于 minicpm_v_0_5b/out/result/txt/result.txt
```

---

## 实板测试结果（Orange Pi Ai Fly 8GB, 桌面全程运行）

测试条件：`aifly-desktop-vo.service` + `lightdm` + `Xorg` + `xfdesktop` 全程运行（`1920x1080 32bpp ARGB8888`，空闲 MMZ `3,788 MiB`）。

| 样例 | 模型文件（SVP_NNN `PICO`） | 实测指标 | 输出结果 | 桌面与 MMZ 状态 |
|---|---|---|---|---|
| **FastSpeech2** | `fastspeech_hifigan_en.om` (38 MB) | 单句 NPU 推理 **`~53 ms`**（`~18.8 FPS`，2 句总计含词典加载 `1.55 s`） | 生成 `LJ031-0233.wav` / `LJ049-0122.wav`（各 161 KB，16-bit PCM 22050 Hz mono） | 桌面全程正常，MMZ 零泄漏 |
| **MiniCPM-V 0.5B** | `vision.om` + `resample.om` + `prefill_decode.om`（`decode.om` 超过 32 IO 限制自动走 `prefill_decode.om` 自回归） | **`TTFT ~530 ms`**，**`~5.4 token/s`**（200-token 窗口完整续写） | 对 `sample.png`（金色剪纸马）提问“请描述图片内容。”，输出准确流畅中文描述 | 桌面全程正常，MMZ 零泄漏 |

---

## 模型来源与许可说明

- 预转换 `.om` 与权重下载源来自 [HiSilicon Developer Portal Mirror](https://gitbubble.github.io/hisilicon-developer-portal-mirror/) 索引的 HuggingFace 镜像：
  - FastSpeech2：`https://huggingface.co/shadow-cann/hispark-modelzoo-fastspeech2`
  - MiniCPM-V 0.5B：`https://huggingface.co/shadow-cann/minicpm-v-0.5B`
- 样例源码与头文件遵循上游 Apache-2.0 许可证（保留原版权声明及各子目录 `LICENSE`）。
