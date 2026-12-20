# Hi3403 DLite (NNN) ModelZoo Live Verification Report

- **Board**: Orange Pi Ai Fly (Hi3403V100 / SS928V100, 8 GB RAM, Ubuntu 22.04.5, kernel `6.6.86-hi3403`)
- **NPU Engine**: `NNN (DLite)`
- **Desktop Mode**: Decoupled (`aifly-desktop-vo.service` + `lightdm` + `Xorg :0` @ 1920x1080 HDMI0 + GFBG0 live throughout all tests)
- **Verified**: **43 / 43** models passed live NPU inference concurrently with 1080p desktop (zero `LD_PRELOAD`, zero `LD_LIBRARY_PATH`)
- **MMZ Free Memory**: `3783.3 MiB` before suite -> `3783.3 MiB` after suite (delta `+0.0 MiB`, exact `0 KB / 0 blocks` leak)

| # | Model | Category | License | OM Size | Status | Inference Metric (Wall) | Output | Desktop & MMZ |
|---|-------|----------|---------|---------|--------|-------------------------|--------|---------------|
| 1 | `fastspeech2` (FastSpeech2) | audio | Apache-2.0 | 73.5 MB | **PASS** | 73.26 ms, 13.7 FPS (4.82s) | 3 file(s) | OK (3783 MiB) |
| 2 | `chinese-clip` (Chinese-CLIP) | multimodal | Apache-2.0 | 364.7 MB | **PASS** | wall 8.33s (8.33s) | 7 file(s) | OK (3783 MiB) |
| 3 | `densenet121` (DenseNet121) | classification | Apache-2.0 | 18.4 MB | **PASS** | 9.83 ms, 101.7 FPS (4.22s) | 1 file(s) | OK (3783 MiB) |
| 4 | `efficientnetv2` (EfficientNetV2) | classification | Apache-2.0 | 36.1 MB | **PASS** | 38.26 ms, 26.1 FPS (5.39s) | 1 file(s) | OK (3783 MiB) |
| 5 | `inceptionv3` (InceptionV3) | classification | Apache-2.0 | 50.9 MB | **PASS** | 11.21 ms, 89.2 FPS (4.21s) | 1 file(s) | OK (3783 MiB) |
| 6 | `mobilenetv2` (MobileNetV2) | classification | Apache-2.0 | 9.1 MB | **PASS** | 3.73 ms, 268.1 FPS (3.69s) | 1 file(s) | OK (3783 MiB) |
| 7 | `resnet101` (ResNet101) | classification | Apache-2.0 | 86.4 MB | **PASS** | 12.81 ms, 78.0 FPS (4.23s) | 2 file(s) | OK (3783 MiB) |
| 8 | `resnet50` (ResNet50) | classification | Apache-2.0 | 49.6 MB | **PASS** | 8.27 ms, 120.9 FPS (3.70s) | 1 file(s) | OK (3783 MiB) |
| 9 | `seresnet50` (SE-ResNet50) | classification | Apache-2.0 | 55.5 MB | **PASS** | 16.62 ms, 60.1 FPS (4.20s) | 1 file(s) | OK (3783 MiB) |
| 10 | `shufflenetv2` (ShuffleNetV2) | classification | Apache-2.0 | 6.4 MB | **PASS** | 4.45 ms, 224.6 FPS (3.69s) | 1 file(s) | OK (3783 MiB) |
| 11 | `squeezenet1_1` (SqueezeNet1_1) | classification | Apache-2.0 | 2.7 MB | **PASS** | 1.76 ms, 569.5 FPS (3.70s) | 1 file(s) | OK (3783 MiB) |
| 12 | `swin-transformer` (Swin-Transformer) | classification | Apache-2.0 | 59.5 MB | **PASS** | 103.05 ms, 9.7 FPS (5.74s) | 1 file(s) | OK (3783 MiB) |
| 13 | `vgg16` (VGG16) | classification | Apache-2.0 | 264.5 MB | **PASS** | 32.32 ms, 30.9 FPS (4.72s) | 1 file(s) | OK (3783 MiB) |
| 14 | `vit-b-16` (Vit-B-16) | classification | Apache-2.0 | 166.8 MB | **PASS** | 43.87 ms, 22.8 FPS (5.23s) | 1 file(s) | OK (3783 MiB) |
| 15 | `crowdcount` (CrowdCount) | count | Apache-2.0 | 67.0 MB | **PASS** | 357.33 ms, 2.8 FPS (2.19s) | 3 file(s) | OK (3783 MiB) |
| 16 | `depth-anything-v2` (Depth-Anything-v2) | depth | Apache-2.0 | 50.8 MB | **PASS** | 275.84 ms, 3.6 FPS (2.70s) | 2 file(s) | OK (3783 MiB) |
| 17 | `pfld_ghostone` (PFLD_GhostOne) | detection | Apache-2.0 | 3.2 MB | **PASS** | 3.39 ms, 294.7 FPS (1.65s) | 1 file(s) | OK (3783 MiB) |
| 18 | `yolov4` (YOLOv4) | detection | Apache-2.0 | 126.0 MB | **PASS** | 418.44 ms, 2.4 FPS (5.24s) | 4 file(s) | OK (3783 MiB) |
| 19 | `crnn` (CRNN) | ocr | Apache-2.0 | 16.5 MB | **PASS** | 67.30 ms, 14.9 FPS (1.66s) | 2 file(s) | OK (3783 MiB) |
| 20 | `paddleocrv4-det` (PaddleOCRv4-det) | ocr | Apache-2.0 | 16.2 MB | **PASS** | 291.25 ms, 3.4 FPS (2.87s) | 1 file(s) | OK (3783 MiB) |
| 21 | `paddleocrv4-rec` (PaddleOCRv4-rec) | ocr | Apache-2.0 | 23.7 MB | **PASS** | 23.98 ms, 41.7 FPS (2.16s) | 1 file(s) | OK (3783 MiB) |
| 22 | `superpoint` (SuperPoint) | point | Apache-2.0 | 2.8 MB | **PASS** | 16.82 ms, 59.4 FPS (2.17s) | 2 file(s) | OK (3783 MiB) |
| 23 | `hrnet` (HRNet) | pose | Apache-2.0 | 59.6 MB | **PASS** | 182.59 ms, 5.5 FPS (22.60s) | 2 file(s) | OK (3783 MiB) |
| 24 | `facenet` (FaceNet) | recognition | Apache-2.0 | 46.5 MB | **PASS** | 6.87 ms, 145.7 FPS (2.17s) | 1 file(s) | OK (3783 MiB) |
| 25 | `siamese-network` (Siamese Network) | recognition | Apache-2.0 | 78.9 MB | **PASS** | 17.79 ms, 56.2 FPS (1.67s) | 1 file(s) | OK (3783 MiB) |
| 26 | `tinysam` (TinySam) | segmentation | Apache-2.0 | 29.2 MB | **PASS** | wall 3.19s (3.19s) | 1 file(s) | OK (3783 MiB) |
| 27 | `vdsr` (VDSR) | super_resolution | Apache-2.0 | 1.8 MB | **PASS** | 231.31 ms, 4.3 FPS (2.17s) | 1 file(s) | OK (3783 MiB) |
| 28 | `deepsort` (DeepSort) | tracking | Apache-2.0 | 37.0 MB | **PASS** | 158.3 ms/frame, 6.3 FPS (2.69s) | stdout | OK (3783 MiB) |
| 29 | `unet` (UNet) | segmentation | GPL-3.0 | 59.8 MB | **PASS** | 479.03 ms, 2.1 FPS (2.69s) | 2 file(s) | OK (3783 MiB) |
| 30 | `yolo11s` (YOLO11s) | detection | GPL-3.0 | 20.5 MB | **PASS** | 44.52 ms, 22.5 FPS (2.19s) | 1 file(s) | OK (3783 MiB) |
| 31 | `yolo11s-pose` (YOLO11s-pose) | pose | GPL-3.0 | 22.0 MB | **PASS** | 46.33 ms, 21.6 FPS (2.16s) | 1 file(s) | OK (3783 MiB) |
| 32 | `yolo11s-seg` (YOLO11s-seg) | segmentation | GPL-3.0 | 22.0 MB | **PASS** | 55.95 ms, 17.9 FPS (3.19s) | 1 file(s) | OK (3783 MiB) |
| 33 | `yolo26s` (YOLO26s) | detection | GPL-3.0 | 21.1 MB | **PASS** | 117.72 ms, 8.5 FPS (2.19s) | 1 file(s) | OK (3783 MiB) |
| 34 | `yolov10s` (YOLOv10s) | detection | GPL-3.0 | 18.3 MB | **PASS** | 118.08 ms, 8.5 FPS (2.18s) | 1 file(s) | OK (3783 MiB) |
| 35 | `yolov3` (YOLOv3) | detection | GPL-3.0 | 119.9 MB | **PASS** | 133.46 ms, 7.5 FPS (3.19s) | 1 file(s) | OK (3783 MiB) |
| 36 | `yolov5` (YOLOv5s) | detection | GPL-3.0 | 15.0 MB | **PASS** | 28.85 ms, 34.7 FPS (2.17s) | 1 file(s) | OK (3783 MiB) |
| 37 | `yolov6s` (YOLOv6s) | detection | GPL-3.0 | 36.7 MB | **PASS** | 34.01 ms, 29.4 FPS (2.18s) | 2 file(s) | OK (3783 MiB) |
| 38 | `yolov7` (YOLOv7) | detection | GPL-3.0 | 72.7 MB | **PASS** | 132.61 ms, 7.5 FPS (2.70s) | 2 file(s) | OK (3783 MiB) |
| 39 | `yolov8s` (YOLOv8s) | detection | GPL-3.0 | 22.9 MB | **PASS** | 39.03 ms, 25.6 FPS (2.18s) | 1 file(s) | OK (3783 MiB) |
| 40 | `yolov8s-obb` (YOLOv8s-OBB) | detection | GPL-3.0 | 23.9 MB | **PASS** | 275.53 ms, 3.6 FPS (2.16s) | 1 file(s) | OK (3783 MiB) |
| 41 | `yolov8s-seg` (YOLOv8s-seg) | segmentation | GPL-3.0 | 24.5 MB | **PASS** | 49.28 ms, 20.3 FPS (2.67s) | 3 file(s) | OK (3783 MiB) |
| 42 | `yolov8s-world` (Yolov8s-World) | detection | GPL-3.0 | 26.8 MB | **PASS** | 49.78 ms, 20.1 FPS (2.17s) | 1 file(s) | OK (3783 MiB) |
| 43 | `yolov9s` (YOLOv9s) | detection | GPL-3.0 | 18.0 MB | **PASS** | 48.31 ms, 20.7 FPS (81.21s) | 1 file(s) | OK (3783 MiB) |

---

## Dual-Core Simultaneous Parallel Verification (`DPICO` + `DLite` + 1080p HDMI Desktop)

Executed concurrently on the same board (`env -u LD_PRELOAD -u LD_LIBRARY_PATH`, zero `dmesg` errors, `aifly-desktop-vo` decoupled 1080p HDMI desktop live throughout):

| Concurrent Workload | NPU Engine / Core | Exit Code | Measured Latency / Throughput | MMZ Delta | Desktop (`GFBG0` / `HDMI0`) |
|---|---|---:|---|---:|---|
| `YOLOv8s` (`out/main`, 11.8 MB `PICO`) | DPICO (`SVP_NNN`, 5.6 TOPS) | `0` | **`23.58 ms` (`42.41 FPS`)** | `0 KB` | `ON (1920x1080)` / `OPEN START` |
| `YOLOv8s` (`out/main_nnn`, 22.9 MB `IMOD`) | DLite (`NNN`, 4.8 TOPS) | `0` | **`39.10 ms` (`25.58 FPS`)** | `0 KB` | `ON (1920x1080)` / `OPEN START` |
| **Combined Simultaneous Throughput** | **Dual-Core (`10.4 TOPS`)** | **Both `0`** | **`68.0 FPS` (`100%` wall-time overlap)** | **`0 KB / 0 blocks`** | **100% Live** |

*(Note: `#20 paddleocrv4-det` initially hit `SIGSEGV` at teardown due to an upstream 4× `std::copy_n(float*, width * dataSize, float*)` buffer overflow in `ocr_det_process.cpp`; fixed to `std::copy_n(srcPtr, width, destPtr)` and re-verified 2× back-to-back PASS with valid 13-box JSON output and `0 KB` MMZ delta.)*
