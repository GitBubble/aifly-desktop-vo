# HiSpark ModelZoo 全量支持模型并发推理示例（48 Models, Hi3403 `SVP_NNN`）

本目录集成 [HiSpark/modelzoo](https://gitcode.com/HiSpark/modelzoo) 中**全部 48 个支持 Hi3403 / SS928V100（`SVP_NNN` 引擎）的官方模型样例**，涵盖分类、目标检测、语义/实例分割、OCR、姿态估计、深度估计、超分辨率、人脸/图像识别、特征点、人群计数、多目标跟踪、语音合成（TTS）、图文多模态（Chinese-CLIP / MiniCPM-V 0.5B）与具身机器人策略（ACT）。

全部 48 个样例底层均直接调用 `svp_acl_init()`（不调用 `SDK_init()`，也不链接 `libot_vo.so`），在 **`aifly-desktop-vo` 桌面/NPU 剥离模式**下**无需关闭桌面、无需重启、无需 `LD_PRELOAD` / `aifly-npu-run`**，即可与 1080p XFCE 桌面直接并发运行。

> **说明**：上游门户共 63 个模型，其中 14 个仅面向 `Hi3516CV610`、1 个（`CodeFormer`）未发布预编译 `.om`，其余 **48 个支持 Hi3403 `SVP_NNN` 的模型已 100% 集成并在实板 1080p 桌面并发状态下全量通过验证**。完整 48 模型实测数据表见 [TEST_REPORT.md](TEST_REPORT.md)。

---

## 针对 Orange Pi Ai Fly 社区 6.6.86 SDK 的关键适配

1. **统一 CMake 构建系统（[CMakeLists.txt](CMakeLists.txt)）**：
   - 将上游分散的 48 个子工程（31 个 Apache-2.0 `built-in` + 16 个 GPL-3.0 `samples_GPL` + 1 个 `contribute/ACT/SVP_NNN`）整合为单一顶层 CMake 工程，支持一键全量编（`./build.sh`）或按目标单编（`./build.sh mz_yolov8s`）。
   - 自动链接社区 6.6.86 用户态下沉库集合：`svp_acl protobuf-c ss_mpi ss_voice_engine ss_upvqe ss_dnvqe ot_sys ot_base ot_osal ot_irq securec`（`-Wl,--allow-shlib-undefined -Wl,-rpath,/usr/lib/svp_npu`），并直接使用 Ubuntu 系统 OpenCV 4.5 + `nlohmann/json`。
   - 内置官方 Apache-2.0 `third_party/svp_npu/include/`（含 `acl -> .` 软链适配 `ACT`）与 `third_party/pillow-resize/`，克隆即编。
2. **清单驱动的自动化模型下载与 `PICO` 头校验（[models_manifest.json](models_manifest.json) / [download_models.sh](download_models.sh)）**：
   - 预转换 `SVP_NNN`（`.om`）权重与辅助文件来自 [HiSilicon Developer Portal Mirror](https://gitbubble.github.io/hisilicon-developer-portal-mirror/)（HuggingFace `shadow-cann/*`，默认走 `hf-mirror.com`，可通过 `HF_MIRROR=https://huggingface.co` 切换）。
   - 自动校验全部 55 个 `.om` 文件的 4 字节 `PICO` 魔数，自动解压 `TinySam`（zip 封装的 `.om`）和 `YOLOv8s-World`（`text_feature.zip`），并修正了上游 `ResNet101` 仓库中 `SVP_NNN`/`NNN` 文件名互换的问题。
3. **关键实板问题修复**：
   - **MiniCPM-V 0.5B**：突破 `libsvp_acl.so` `(0, 32]` IO 限制（自动复用 `prefill_decode.om` 完成 200-token 完整中文自回归续写）、修复 `TimestampInner()` `float` 精度溢出、修复公共库 `svp_acl_infer_mdl.cpp` 模型加载失败路径中的 `modelBuf` 重复释放。
   - **YOLOv10s**：兼容 Hi3403 `SVP_NNN` 双输出张量（`[1,84,8400]` + `[1,300,6]`）解码。
   - **测试数据开箱即用**：保留 18 个必要测试样本（`datasets/testdata/`），补齐 `VDSR`（`X4/LR` + `X4/GT`）、`Vit-B-16`、`TinySam`、`DeepSort` 的默认测试路径。

---

## 前置依赖（Ubuntu 22.04 板端）

```bash
sudo apt-get update
sudo apt-get install -y cmake g++ libopencv-dev nlohmann-json3-dev curl python3 python3-numpy
```

---

## 快速上手：下载、编译、运行与全量验证

```bash
cd examples/modelzoo

# 1. 查看全部 48 个模型 ID
./download_models.sh --list

# 2. 下载指定模型，或一键下载全部 48 个模型（总计约 2.3 GB，自动校验 55 个 PICO .om）
./download_models.sh resnet50 yolov8s fastspeech2 minicpm
# ./download_models.sh all

# 3. 板端原生编译（支持全量或按 CMake target 单编，如 ./build.sh mz_resnet50）
./build.sh

# 4. 开着 1080p 桌面直接并发运行（无需 media-test 或 aifly-npu-run）
./run_examples.sh resnet50 yolov8s fastspeech2 minicpm
# ./run_examples.sh all

# 5. 全量自动化实测（逐模型检测推理输出、桌面 GFBG0/HDMI0 存活、MMZ 泄漏并生成报告）
python3 test_all_models.py --report TEST_REPORT.md
```

---

## 全部 48 个支持模型概览（实板桌面并发验证 48/48 PASS）

测试环境：Orange Pi Ai Fly 8GB（Hi3403V100, Ubuntu 22.04.5, Kernel `6.6.86-hi3403`），`aifly-desktop-vo.service` + `lightdm` + `Xorg :0`（`1920x1080 32bpp`）全程常驻，空闲 MMZ 全程稳定在 `3,788.1 MiB`（零泄漏）。详细逐模型耗时、帧率与输出见 [TEST_REPORT.md](TEST_REPORT.md)。

| 类别 | 数量 | 模型 ID 列表 | 代表实测指标（NPU 单帧） |
|---|---:|---|---|
| **分类（Classification）** | 14 | `densenet121`, `efficientnetv2`, `inceptionv3`, `mobilenetv2`, `resnet18`, `resnet50`, `resnet101`, `seresnet50`, `shufflenetv2`, `squeezenet1_1`, `swin-transformer`, `vgg16`, `vit-b-16`, `chinese-clip` | SqueezeNet `0.67 ms (1488 FPS)` · MobileNetV2 `1.00 ms (1004 FPS)` · ResNet50 `3.15 ms (317 FPS)` · ViT-B/16 `23.8 ms (42 FPS)` |
| **目标检测（Detection）** | 14 | `pfld_ghostone`, `yolov3`, `yolov4`, `yolov5`, `yolov6s`, `yolov7`, `yolov8s`, `yolov8l`, `yolov8s-obb`, `yolov8s-world`, `yolov9s`, `yolov10s`, `yolo11s`, `yolo26s` | PFLD `0.67 ms (1486 FPS)` · YOLOv5s `12.0 ms (83 FPS)` · YOLO26s `20.8 ms (48 FPS)` · YOLOv8s/11s `23.5 ms (42.5 FPS)` · YOLOv8s-World `24.2 ms (41.3 FPS)` |
| **分割（Segmentation）** | 4 | `unet`, `tinysam`, `yolov8s-seg`, `yolo11s-seg` | YOLO11s-seg `29.5 ms (33.9 FPS)` · YOLOv8s-seg `46.1 ms (21.7 FPS)` · UNet `103.9 ms (9.6 FPS)` |
| **OCR** | 3 | `crnn`, `paddleocrv4-det`, `paddleocrv4-rec` | CRNN `7.63 ms (131 FPS)` · PaddleOCRv4-rec `10.3 ms (96.7 FPS)` · PaddleOCRv4-det `60.4 ms (16.5 FPS)` |
| **深度估计（Depth）** | 2 | `depth-anything-v2`, `lrstereo-b` | LRStereo-B `42.4 ms (23.6 FPS)` · Depth-Anything-v2 `264.9 ms (3.8 FPS)` |
| **姿态估计（Pose）** | 2 | `hrnet`, `yolo11s-pose` | YOLO11s-pose `26.6 ms (37.6 FPS)` · HRNet `72.2 ms (13.8 FPS)` |
| **人脸/图像识别（Recognition）** | 2 | `facenet`, `siamese-network` | FaceNet `4.26 ms (235 FPS)` · SiameseNetwork `4.97 ms (201 FPS)` |
| **语音合成（Audio/TTS）** | 1 | `fastspeech2` | FastSpeech2 `53.2 ms (18.8 FPS)`，输出 22050 Hz PCM WAV |
| **多模态大模型（VLM）** | 1 | `minicpm` | MiniCPM-V 0.5B **`TTFT ~520 ms`** / **`~5.4 token/s`**（200-token 窗口完整中文续写） |
| **具身机器人（Robotics）** | 1 | `act` | ACT Policy `37.0 ms (27.0 FPS)`（`SVP1` 二进制协议推理） |
| **人群计数 / 特征点 / 超分 / 跟踪** | 4 | `crowdcount`, `superpoint`, `vdsr`, `deepsort` | SuperPoint `3.33 ms (300 FPS)` · DeepSort `55.7 ms/f (18 FPS)` · VDSR `66.4 ms (15.1 FPS, PSNR 32.4 dB)` · CrowdCount `215 ms` |

---

## 许可证说明

- `samples/built-in/`、`samples/common/`、`samples/contribute/ACT/`、`third_party/svp_npu/`、`third_party/pillow-resize/`：遵循上游 **Apache-2.0** 许可证（保留原始版权与 `LICENSE` 文件）。
- `samples/samples_GPL/`（UNet 及 YOLO 系列 16 个样例）：遵循上游 **GPL-3.0** 许可证（保留 `samples_GPL/LICENSE`）。
- `.om` 预编译模型权重不包含在 Git 仓库中，由 `download_models.sh` 按需从外部镜像拉取，其商业授权请遵循原模型作者及 HiSpark 门户说明。
