# Hi3403 SVP_NNN ModelZoo Live Verification Report

- **Board**: Orange Pi Ai Fly (Hi3403V100 / SS928V100, 8 GB RAM, Ubuntu 22.04.5, kernel `6.6.86-hi3403`)
- **NPU Engine**: `SVP_NNN (DPICO)`
- **Desktop Mode**: Decoupled (`aifly-desktop-vo.service` + `lightdm` + `Xorg :0` @ 1920x1080 HDMI0 + GFBG0 live throughout all tests)
- **Verified**: **48 / 48** models passed live NPU inference concurrently with 1080p desktop
- **MMZ Free Memory**: `3783.3 MiB` before suite -> `3783.3 MiB` after suite (delta `+0.0 MiB`)

| # | Model | Category | License | OM Size | Status | Inference Metric (Wall) | Output | Desktop & MMZ |
|---|-------|----------|---------|---------|--------|-------------------------|--------|---------------|
| 1 | `fastspeech2` (FastSpeech2) | audio | Apache-2.0 | 38.2 MB | **PASS** | 42.45 ms, 23.6 FPS (2.73s) | 3 file(s) | OK (3783 MiB) |
| 2 | `chinese-clip` (Chinese-CLIP) | multimodal | Apache-2.0 | 231.3 MB | **PASS** | wall 5.08s (5.08s) | 7 file(s) | OK (3783 MiB) |
| 3 | `densenet121` (DenseNet121) | classification | Apache-2.0 | 9.9 MB | **PASS** | 6.08 ms, 164.5 FPS (2.65s) | 1 file(s) | OK (3783 MiB) |
| 4 | `efficientnetv2` (EfficientNetV2) | classification | Apache-2.0 | 15.3 MB | **PASS** | 27.45 ms, 36.4 FPS (3.69s) | 1 file(s) | OK (3783 MiB) |
| 5 | `inceptionv3` (InceptionV3) | classification | Apache-2.0 | 23.3 MB | **PASS** | 5.59 ms, 178.7 FPS (2.77s) | 1 file(s) | OK (3783 MiB) |
| 6 | `mobilenetv2` (MobileNetV2) | classification | Apache-2.0 | 3.7 MB | **PASS** | 0.96 ms, 1040.6 FPS (2.55s) | 1 file(s) | OK (3783 MiB) |
| 7 | `resnet101` (ResNet101) | classification | Apache-2.0 | 43.5 MB | **PASS** | 4.79 ms, 208.6 FPS (2.80s) | 2 file(s) | OK (3783 MiB) |
| 8 | `resnet18` (ResNet18) | classification | Apache-2.0 | 11.3 MB | **PASS** | 1.44 ms, 692.5 FPS (2.65s) | 1 file(s) | OK (3783 MiB) |
| 9 | `resnet50` (ResNet50) | classification | Apache-2.0 | 24.9 MB | **PASS** | 3.09 ms, 323.3 FPS (2.73s) | 1 file(s) | OK (3783 MiB) |
| 10 | `seresnet50` (SE-ResNet50) | classification | Apache-2.0 | 35.2 MB | **PASS** | 648.65 ms, 1.5 FPS (3.40s) | 1 file(s) | OK (3783 MiB) |
| 11 | `shufflenetv2` (ShuffleNetV2) | classification | Apache-2.0 | 2.7 MB | **PASS** | 2.60 ms, 384.0 FPS (2.59s) | 1 file(s) | OK (3783 MiB) |
| 12 | `squeezenet1_1` (SqueezeNet1_1) | classification | Apache-2.0 | 1.3 MB | **PASS** | 0.63 ms, 1589.8 FPS (2.55s) | 1 file(s) | OK (3783 MiB) |
| 13 | `swin-transformer` (Swin-Transformer) | classification | Apache-2.0 | 29.4 MB | **PASS** | 25.97 ms, 38.5 FPS (3.78s) | 1 file(s) | OK (3783 MiB) |
| 14 | `vgg16` (VGG16) | classification | Apache-2.0 | 132.1 MB | **PASS** | 13.39 ms, 74.7 FPS (3.24s) | 1 file(s) | OK (3783 MiB) |
| 15 | `vit-b-16` (Vit-B-16) | classification | Apache-2.0 | 87.1 MB | **PASS** | 23.63 ms, 42.3 FPS (4.05s) | 1 file(s) | OK (3783 MiB) |
| 16 | `crowdcount` (CrowdCount) | count | Apache-2.0 | 33.4 MB | **PASS** | 215.34 ms, 4.6 FPS (0.96s) | 3 file(s) | OK (3783 MiB) |
| 17 | `depth-anything-v2` (Depth-Anything-v2) | depth | Apache-2.0 | 26.6 MB | **PASS** | 264.94 ms, 3.8 FPS (1.08s) | 2 file(s) | OK (3783 MiB) |
| 18 | `lrstereo-b` (LRStereo-B) | depth | Apache-2.0 | 6.3 MB | **PASS** | 42.38 ms, 23.6 FPS (0.65s) | 1 file(s) | OK (3783 MiB) |
| 19 | `pfld_ghostone` (PFLD_GhostOne) | detection | Apache-2.0 | 0.9 MB | **PASS** | 0.63 ms, 1592.4 FPS (0.51s) | 1 file(s) | OK (3783 MiB) |
| 20 | `yolov4` (YOLOv4) | detection | Apache-2.0 | 62.4 MB | **PASS** | 252.39 ms, 4.0 FPS (1.40s) | 4 file(s) | OK (3783 MiB) |
| 21 | `crnn` (CRNN) | ocr | Apache-2.0 | 8.3 MB | **PASS** | 7.59 ms, 131.8 FPS (0.57s) | 2 file(s) | OK (3783 MiB) |
| 22 | `paddleocrv4-det` (PaddleOCRv4-det) | ocr | Apache-2.0 | 4.6 MB | **PASS** | 60.41 ms, 16.6 FPS (0.89s) | 1 file(s) | OK (3783 MiB) |
| 23 | `paddleocrv4-rec` (PaddleOCRv4-rec) | ocr | Apache-2.0 | 7.6 MB | **PASS** | 10.31 ms, 97.0 FPS (0.56s) | 1 file(s) | OK (3783 MiB) |
| 24 | `superpoint` (SuperPoint) | point | Apache-2.0 | 1.3 MB | **PASS** | 3.28 ms, 304.7 FPS (1.11s) | 2 file(s) | OK (3783 MiB) |
| 25 | `hrnet` (HRNet) | pose | Apache-2.0 | 28.8 MB | **PASS** | 72.24 ms, 13.8 FPS (9.29s) | 2 file(s) | OK (3783 MiB) |
| 26 | `facenet` (FaceNet) | recognition | Apache-2.0 | 23.3 MB | **PASS** | 4.17 ms, 239.8 FPS (0.65s) | 1 file(s) | OK (3783 MiB) |
| 27 | `siamese-network` (Siamese Network) | recognition | Apache-2.0 | 76.9 MB | **PASS** | 4.93 ms, 203.1 FPS (0.78s) | 1 file(s) | OK (3783 MiB) |
| 28 | `tinysam` (TinySam) | segmentation | Apache-2.0 | 15.1 MB | **PASS** | wall 0.74s (0.74s) | 1 file(s) | OK (3783 MiB) |
| 29 | `vdsr` (VDSR) | super_resolution | Apache-2.0 | 0.7 MB | **PASS** | 66.40 ms, 15.1 FPS (1.00s) | 1 file(s) | OK (3783 MiB) |
| 30 | `deepsort` (DeepSort) | tracking | Apache-2.0 | 19.0 MB | **PASS** | 53.0 ms/frame, 18.9 FPS (1.17s) | stdout | OK (3783 MiB) |
| 31 | `minicpm` (MiniCPM-4v-0.5B) | vlm | Apache-2.0 | 933.7 MB | **PASS** | TTFT 525 ms, 5.41 tok/s (28.18s) | 1 file(s) | OK (3783 MiB) |
| 32 | `act` (ACT) | robotics | Apache-2.0 | 69.4 MB | **PASS** | 37.02 ms, 27.0 FPS (1.79s) | 1 file(s) | OK (3783 MiB) |
| 33 | `unet` (UNet) | segmentation | GPL-3.0 | 29.8 MB | **PASS** | 103.81 ms, 9.6 FPS (1.09s) | 2 file(s) | OK (3783 MiB) |
| 34 | `yolo11s` (YOLO11s) | detection | GPL-3.0 | 9.9 MB | **PASS** | 23.50 ms, 42.5 FPS (0.67s) | 1 file(s) | OK (3783 MiB) |
| 35 | `yolo11s-pose` (YOLO11s-pose) | pose | GPL-3.0 | 10.4 MB | **PASS** | 26.62 ms, 37.6 FPS (0.65s) | 1 file(s) | OK (3783 MiB) |
| 36 | `yolo11s-seg` (YOLO11s-seg) | segmentation | GPL-3.0 | 10.6 MB | **PASS** | 29.44 ms, 34.0 FPS (0.72s) | 1 file(s) | OK (3783 MiB) |
| 37 | `yolo26s` (YOLO26s) | detection | GPL-3.0 | 10.1 MB | **PASS** | 20.81 ms, 48.0 FPS (0.65s) | 1 file(s) | OK (3783 MiB) |
| 38 | `yolov10s` (YOLOv10s) | detection | GPL-3.0 | 7.9 MB | **PASS** | 28.84 ms, 34.7 FPS (0.71s) | 1 file(s) | OK (3783 MiB) |
| 39 | `yolov3` (YOLOv3) | detection | GPL-3.0 | 59.9 MB | **PASS** | 57.38 ms, 17.4 FPS (1.14s) | 1 file(s) | OK (3783 MiB) |
| 40 | `yolov5` (YOLOv5s) | detection | GPL-3.0 | 7.4 MB | **PASS** | 12.02 ms, 83.2 FPS (0.71s) | 1 file(s) | OK (3783 MiB) |
| 41 | `yolov6s` (YOLOv6s) | detection | GPL-3.0 | 18.6 MB | **PASS** | 23.97 ms, 41.7 FPS (0.71s) | 2 file(s) | OK (3783 MiB) |
| 42 | `yolov7` (YOLOv7) | detection | GPL-3.0 | 36.3 MB | **PASS** | 73.84 ms, 13.5 FPS (0.89s) | 2 file(s) | OK (3783 MiB) |
| 43 | `yolov8l` (YOLOv8l) | detection | GPL-3.0 | 42.7 MB | **PASS** | 94.15 ms, 10.6 FPS (0.92s) | 1 file(s) | OK (3783 MiB) |
| 44 | `yolov8s` (YOLOv8s) | detection | GPL-3.0 | 11.3 MB | **PASS** | 23.55 ms, 42.5 FPS (0.65s) | 1 file(s) | OK (3783 MiB) |
| 45 | `yolov8s-obb` (YOLOv8s-OBB) | detection | GPL-3.0 | 11.7 MB | **PASS** | 53.00 ms, 18.9 FPS (0.80s) | 1 file(s) | OK (3783 MiB) |
| 46 | `yolov8s-seg` (YOLOv8s-seg) | segmentation | GPL-3.0 | 12.0 MB | **PASS** | 46.10 ms, 21.7 FPS (0.98s) | 3 file(s) | OK (3783 MiB) |
| 47 | `yolov8s-world` (Yolov8s-World) | detection | GPL-3.0 | 13.1 MB | **PASS** | 24.19 ms, 41.3 FPS (0.66s) | 1 file(s) | OK (3783 MiB) |
| 48 | `yolov9s` (YOLOv9s) | detection | GPL-3.0 | 8.3 MB | **PASS** | 24.99 ms, 40.0 FPS (28.66s) | 1 file(s) | OK (3783 MiB) |
