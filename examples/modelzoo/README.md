# HiSpark ModelZoo 双核全量并发推理示例（48 DPICO `SVP_NNN` + 43 DLite `NNN`）

本目录集成 [HiSpark/modelzoo](https://gitcode.com/HiSpark/modelzoo) 中**全部支持 Hi3403 / SS928V100 双 NPU 核心的官方模型样例**，涵盖分类、目标检测、语义/实例分割、OCR、姿态估计、深度估计、超分辨率、人脸/图像识别、特征点、人群计数、多目标跟踪、语音合成（TTS）、图文多模态（Chinese-CLIP / MiniCPM-V 0.5B）与具身机器人策略（ACT）：

| NPU 引擎 / 核 | 算力 | `.om` 魔数 | 运行时库 | 已验证模型数 | 实测报告 |
|---|---:|---|---|---:|---|
| **DPICO (`SVP_NNN`)** | `5.6 TOPS` | `PICO` | `/usr/lib/svp_npu/libsvp_acl.so` | **48 / 48 PASS** | [TEST_REPORT.md](TEST_REPORT.md) |
| **DLite (`NNN`)** | `4.8 TOPS` | `IMOD` | `libascendcl.so` + [dlite_compat](dlite_compat/README.md) | **43 / 43 PASS** | [TEST_REPORT_NNN.md](TEST_REPORT_NNN.md) |

全部样例底层均不调用 `SDK_init()`、不链接 `libot_vo.so`，在 **`aifly-desktop-vo` 桌面/NPU 剥离模式**下**无需关闭桌面、无需重启、无需 `LD_PRELOAD` 与 `LD_LIBRARY_PATH`**，即可与 1080p XFCE 桌面并发运行，且 **DPICO (`SVP_NNN`) 与 DLite (`NNN`) 可同时并行推理**（实测双核同时跑 `YOLOv8s` 达 `42.41 + 25.58 = 68.0 FPS`，MMZ `0 KB` 泄漏）。

> **说明**：上游门户共 63 个模型，其中 14 个仅面向 `Hi3516CV610`、1 个（`CodeFormer`）未发布预编译 `.om`；剩余 48 个模型全部支持 DPICO (`SVP_NNN`)，其中 43 个发布了 DLite (`NNN`, `IMOD`) 预编译 `.om`（仅 `resnet18`、`lrstereo-b`、`minicpm`、`act`、`yolov8l` 为 DPICO 专属）。

---

## 针对 Orange Pi Ai Fly 社区 Linux `6.6.86-hi3403` 的关键适配

1. **双引擎统一 CMake 构建系统（[CMakeLists.txt](CMakeLists.txt)）**：
   - 支持 `-DAIFLY_ENGINE=AUTO|SVP_NNN|NNN|ALL`（`AUTO` 在检测到 `libascendcl.so` 时自动同时构建双核目标，否则保持纯 `SVP_NNN` 100% 向后兼容）。
   - **DPICO (`SVP_NNN`)**：输出 `<sample>/out/main`，自动链接社区 6.6.86 用户态下沉库集合，内置官方 Apache-2.0 `third_party/svp_npu/include/`。
   - **DLite (`NNN`)**：输出 `<sample>/out/main_nnn`（权重独立存放于 `model_nnn/`，与 `model/` 零冲突），内置 ABI 校验过的 Apache-2.0 `third_party/nnn/include/acl.h`，自动编译并前置链接 `libaifly_dlite_mmz_compat.so`（配合 `-Wl,--disable-new-dtags` 写入 `DT_RPATH`，运行期**零 `LD_PRELOAD`、零 `LD_LIBRARY_PATH`**）。
2. **开源 Linux `6.6.86-hi3403` DLite 兼容层（[dlite_compat/](dlite_compat/README.md)）**：
   - 仅含 100% 开源兼容桥接代码与构建脚本（不含任何闭源 `.ko`/`.so`），完整桥接 `4.19.90 → 6.6.86-hi3403` 的全部 11 项 ABI 差异：包含 `osal_dev_t`、`ot_sys` 导出表、`SP_EL0` 偏移、`phys_to_virt`、`__ksymtab`、原厂 6.6 `ot_osal.ko` `cmpi_mmz_free` >4 GB 地址 32 位截断泄漏修复（64 位 `compat_cmpi_mmz_free`）、`compat_svm_smmu_power_on` 热重载自愈、`/dev/mmz_userdev` ioctl 重映射（`0xC0786D14/15/16 → 0xC0786D0F/10/11`）以及 AICPU `/usr/lib64/aicpu_kernels/` 零入侵重定向。
3. **双引擎清单驱动下载与魔数校验（[models_manifest.json](models_manifest.json) / [models_manifest_nnn.json](models_manifest_nnn.json)）**：
   - 预转换 `.om` 来自 [HiSilicon Developer Portal Mirror](https://gitbubble.github.io/hisilicon-developer-portal-mirror/)（HuggingFace `shadow-cann/*`，默认 `hf-mirror.com`，支持 `HF_MIRROR=https://huggingface.co`）。
   - 自动校验 `SVP_NNN` 全部 55 个 `PICO` 文件与 `NNN` 全部 47 个 `IMOD` 文件的 4 字节魔数，并修正了上游 `ResNet101` 的 `SVP_NNN`/`NNN` 文件名互换。
4. **关键实板问题修复**：
   - **PaddleOCRv4-det**：修复上游 `ocr_det_process.cpp` 中 `std::copy_n(float*, width * dataSize, float*)` 的 4 倍缓冲区越界写 Bug（导致 DLite `aclrtFree` 阶段 `SIGSEGV`）。
   - **MiniCPM-V 0.5B**：突破 `libsvp_acl.so` `(0, 32]` IO 限制、修复 `TimestampInner()` 浮点溢出与 `modelBuf` 重复释放。
   - **YOLOv10s**：兼容 Hi3403 `SVP_NNN` 双输出张量与 `NNN` 单输出张量解码。

---

## 前置依赖（Ubuntu 22.04 板端）

```bash
sudo apt-get update
sudo apt-get install -y cmake g++ libopencv-dev nlohmann-json3-dev curl python3 python3-numpy
```

如需启用 **DLite (`NNN`)** 核，请先按 [dlite_compat/README.md](dlite_compat/README.md) 从用户自备 Hi3403/SS928 BSP 构建并加载 6.6.86 兼容内核模块：

```bash
cd dlite_compat
./build_dlite_compat.sh
sudo ./load_dlite.sh
cd ..
```

---

## 快速上手：下载、编译、运行与双引擎全量验证

```bash
cd examples/modelzoo

# 1. 查看模型 ID（默认 svp_nnn，可指定 --engine nnn 或 --engine all）
./download_models.sh --list
./download_models.sh --engine nnn --list

# 2. 按需下载或全量下载（自动校验 PICO / IMOD 魔数）
./download_models.sh resnet50 yolov8s minicpm                 # DPICO (SVP_NNN)
./download_models.sh --engine nnn resnet50 yolov8s fastspeech2 # DLite (NNN)
# ./download_models.sh --engine all all

# 3. 板端原生编译（默认 auto：若检测到 libascendcl.so 则同时编双核）
./build.sh
# ./build.sh --engine svp_nnn
# ./build.sh --engine nnn --nnn-lib-dir /opt/orangepi-dlite/eulerpi_lib_npu

# 4. 开着 1080p 桌面直接并发运行（双核均无需 LD_PRELOAD / media-test）
./run_examples.sh resnet50 yolov8s minicpm
./run_examples.sh --engine nnn resnet50 yolov8s fastspeech2

# 5. 双核同时并行示例（DPICO 与 DLite 在同一块板卡与 1080p 桌面同时推理）
(cd samples/samples_GPL/built-in/yolov8s/out && ./main     --model ../model/yolov8s.om     --input ../data/file_list_1.json) &
(cd samples/samples_GPL/built-in/yolov8s/out && ./main_nnn --model ../model_nnn/yolov8s.om --input ../data/file_list_1.json) &
wait

# 6. 全量自动化实测（检测推理输出、桌面 GFBG0/HDMI0 存活、MMZ 零泄漏并生成报告）
python3 test_all_models.py --engine svp_nnn --report TEST_REPORT.md
python3 test_all_models.py --engine nnn     --report TEST_REPORT_NNN.md
```

---

## 双核实板对比概览（DPICO 48/48 PASS · DLite 43/43 PASS）

测试环境：Orange Pi Ai Fly 8GB（Hi3403V100, Ubuntu 22.04.5, Kernel `6.6.86-hi3403`），DPICO 默认开启 `ENABLE_SVP_ACCELERATE=ON`（cached MMZ + flush），`aifly-desktop-vo.service` + `lightdm` + `Xorg :0`（`1920x1080 32bpp`）全程常驻，双套全量实测 MMZ 均严格 **`+0.0 MiB`（`0 KB`）零泄漏**。同 OM 在 Orange Pi（社区 SDK 6.6 + 兼容层）与 EulerPi-A（商用 SDK 4.19）稳态对标偏差仅 `0.1%–3%`。完整逐模型数据见 [TEST_REPORT.md](TEST_REPORT.md)（DPICO）与 [TEST_REPORT_NNN.md](TEST_REPORT_NNN.md)（DLite）。

| 类别 | DPICO (`SVP_NNN`, 5.6T) | DLite (`NNN`, 4.8T) | 代表双核同模型单帧耗时对比（DPICO vs DLite，`loop=1` 实测） |
|---|---:|---:|---|
| **分类（Classification）** | 14/14 | 13/13 | SqueezeNet `0.63` vs `1.76 ms`（稳态 `0.51` vs `1.26 ms`） · MobileNetV2 `0.96` vs `3.73 ms` · ResNet50 `3.09` vs `8.27 ms` · ViT-B/16 `23.6` vs `43.9 ms` · **SE-ResNet50 `648.7` vs `16.6 ms`**（公版 DPICO OM 含 48 个 AICPU SE 算子，EulerPi 商业 SDK 同为 `631.6` vs `15.7 ms`；DLite 全 NPU 执行） |
| **目标检测（Detection）** | 14/14 | 13/13 | PFLD `0.63` vs `3.39 ms` · YOLOv5s `12.0` vs `28.9 ms` · YOLOv8s `23.6` vs `39.0 ms` · YOLO11s `23.5` vs `44.5 ms` · YOLOv10s `28.8` vs `118.1 ms` · YOLOv8s-World `24.2` vs `49.8 ms` |
| **分割（Segmentation）** | 4/4 | 4/4 | YOLO11s-seg `29.4` vs `56.0 ms` · YOLOv8s-seg `46.1` vs `49.3 ms` · TinySam `0.74s` vs `3.19s` · UNet `103.8` vs `479.0 ms` |
| **OCR** | 3/3 | 3/3 | CRNN `7.59` vs `67.3 ms` · PaddleOCRv4-rec `10.3` vs `24.0 ms`（AICPU） · PaddleOCRv4-det `60.4` vs `291 ms` |
| **深度 / 姿态 / 识别 / 语音 / 其他** | 13/13 | 10/10 | FaceNet `4.17` vs `6.87 ms` · FastSpeech2 `42.5` vs `73.3 ms`（AICPU） · Depth-Anything-v2 `264.9` vs `275.8 ms` · DeepSort `53.0` vs `158.3 ms/f` |
| **双核同时并行（`YOLOv8s`）** | `23.58 ms (42.41 FPS)` | `39.10 ms (25.58 FPS)` | **同板并发合计 `68.0 FPS`**，1080p 桌面常驻，`MMZ delta = 0 KB` |

---

## 许可证说明

- `dlite_compat/kernel/`：**GPL-2.0-only**（仅限用户本地自建兼容，禁二次分发含闭源 payload 的重建 `.ko`）；`dlite_compat/userspace/`：**MIT**；`third_party/nnn/`：**Apache-2.0**。
- `samples/built-in/`、`samples/common/`、`samples/contribute/ACT/`、`third_party/svp_npu/`、`third_party/pillow-resize/`：遵循上游 **Apache-2.0** 许可证。
- `samples/samples_GPL/`：遵循各自上游 copyleft 许可证（其中 `UNet`、`yolov8*`、`yolo11*`、`yolo26s` 等 16 个样例为 **AGPL-3.0**，`yolov6s`/`yolov7` 为 **GPL-3.0**；详见根目录 [`LICENSE-NOTICE.md`](../../LICENSE-NOTICE.md)）。
- `.om` 预编译模型权重与闭源厂商驱动/运行时库均不包含在 Git 仓库中。
