# Hi3403 SVP_NNN ModelZoo Live Verification Report

- **Board**: Orange Pi Ai Fly (Hi3403V100 / SS928V100, 8 GB RAM, Ubuntu 22.04.5, kernel `6.6.86-hi3403`)
- **Desktop Mode**: Decoupled (`aifly-desktop-vo.service` + `lightdm` + `Xorg :0` @ 1920x1080 HDMI0 + GFBG0 live throughout all tests)
- **Verified**: **48 / 48** models passed live NPU inference concurrently with 1080p desktop
- **MMZ Free Memory**: `3788.1 MiB` before suite -> `3788.1 MiB` after suite (delta `+0.0 MiB`, zero MMZ leak)

| # | Model | Category | License | OM Size | Status | Inference Metric (Wall) | Output | Desktop & MMZ |
|---|-------|----------|---------|---------|--------|-------------------------|--------|---------------|
| 1 | `fastspeech2` (FastSpeech2) | audio | Apache-2.0 | 38.2 MB | **PASS** | 53.16 ms, 18.8 FPS (2.87s) | 3 file(s) | OK (3788 MiB) |
| 2 | `chinese-clip` (Chinese-CLIP) | multimodal | Apache-2.0 | 231.3 MB | **PASS** | wall 5.22s (5.22s) | 7 file(s) | OK (3788 MiB) |
| 3 | `densenet121` (DenseNet121) | classification | Apache-2.0 | 9.9 MB | **PASS** | 6.12 ms, 163.4 FPS (2.62s) | 1 file(s) | OK (3788 MiB) |
| 4 | `efficientnetv2` (EfficientNetV2) | classification | Apache-2.0 | 15.3 MB | **PASS** | 27.48 ms, 36.4 FPS (3.71s) | 1 file(s) | OK (3788 MiB) |
| 5 | `inceptionv3` (InceptionV3) | classification | Apache-2.0 | 23.3 MB | **PASS** | 5.65 ms, 177.1 FPS (2.76s) | 1 file(s) | OK (3788 MiB) |
| 6 | `mobilenetv2` (MobileNetV2) | classification | Apache-2.0 | 3.7 MB | **PASS** | 1.00 ms, 1004.0 FPS (2.49s) | 1 file(s) | OK (3788 MiB) |
| 7 | `resnet101` (ResNet101) | classification | Apache-2.0 | 43.5 MB | **PASS** | 4.87 ms, 205.5 FPS (2.93s) | 2 file(s) | OK (3788 MiB) |
| 8 | `resnet18` (ResNet18) | classification | Apache-2.0 | 11.3 MB | **PASS** | 1.51 ms, 662.7 FPS (2.59s) | 1 file(s) | OK (3788 MiB) |
| 9 | `resnet50` (ResNet50) | classification | Apache-2.0 | 24.9 MB | **PASS** | 3.15 ms, 317.2 FPS (2.77s) | 1 file(s) | OK (3788 MiB) |
| 10 | `seresnet50` (SE-ResNet50) | classification | Apache-2.0 | 35.2 MB | **PASS** | 18697.44 ms, 0.1 FPS (21.52s) | 1 file(s) | OK (3788 MiB) |
| 11 | `shufflenetv2` (ShuffleNetV2) | classification | Apache-2.0 | 2.7 MB | **PASS** | 2.65 ms, 377.9 FPS (2.57s) | 1 file(s) | OK (3788 MiB) |
| 12 | `squeezenet1_1` (SqueezeNet1_1) | classification | Apache-2.0 | 1.3 MB | **PASS** | 0.67 ms, 1488.1 FPS (2.58s) | 1 file(s) | OK (3788 MiB) |
| 13 | `swin-transformer` (Swin-Transformer) | classification | Apache-2.0 | 29.4 MB | **PASS** | 26.03 ms, 38.4 FPS (3.79s) | 1 file(s) | OK (3788 MiB) |
| 14 | `vgg16` (VGG16) | classification | Apache-2.0 | 132.1 MB | **PASS** | 13.44 ms, 74.4 FPS (3.30s) | 1 file(s) | OK (3788 MiB) |
| 15 | `vit-b-16` (Vit-B-16) | classification | Apache-2.0 | 87.1 MB | **PASS** | 23.78 ms, 42.0 FPS (4.09s) | 1 file(s) | OK (3788 MiB) |
| 16 | `crowdcount` (CrowdCount) | count | Apache-2.0 | 33.4 MB | **PASS** | 215.37 ms, 4.6 FPS (0.99s) | 3 file(s) | OK (3788 MiB) |
| 17 | `depth-anything-v2` (Depth-Anything-v2) | depth | Apache-2.0 | 26.6 MB | **PASS** | 264.89 ms, 3.8 FPS (1.12s) | 2 file(s) | OK (3788 MiB) |
| 18 | `lrstereo-b` (LRStereo-B) | depth | Apache-2.0 | 6.3 MB | **PASS** | 42.42 ms, 23.6 FPS (0.69s) | 1 file(s) | OK (3788 MiB) |
| 19 | `pfld_ghostone` (PFLD_GhostOne) | detection | Apache-2.0 | 0.9 MB | **PASS** | 0.67 ms, 1485.9 FPS (0.53s) | 1 file(s) | OK (3788 MiB) |
| 20 | `yolov4` (YOLOv4) | detection | Apache-2.0 | 62.4 MB | **PASS** | 252.36 ms, 4.0 FPS (3.38s) | 4 file(s) | OK (3788 MiB) |
| 21 | `crnn` (CRNN) | ocr | Apache-2.0 | 8.3 MB | **PASS** | 7.63 ms, 131.0 FPS (0.55s) | 2 file(s) | OK (3788 MiB) |
| 22 | `paddleocrv4-det` (PaddleOCRv4-det) | ocr | Apache-2.0 | 4.6 MB | **PASS** | 60.44 ms, 16.5 FPS (0.95s) | 1 file(s) | OK (3788 MiB) |
| 23 | `paddleocrv4-rec` (PaddleOCRv4-rec) | ocr | Apache-2.0 | 7.6 MB | **PASS** | 10.34 ms, 96.7 FPS (0.64s) | 1 file(s) | OK (3788 MiB) |
| 24 | `superpoint` (SuperPoint) | point | Apache-2.0 | 1.3 MB | **PASS** | 3.33 ms, 300.5 FPS (1.17s) | 2 file(s) | OK (3788 MiB) |
| 25 | `hrnet` (HRNet) | pose | Apache-2.0 | 28.8 MB | **PASS** | 72.23 ms, 13.8 FPS (9.61s) | 2 file(s) | OK (3788 MiB) |
| 26 | `facenet` (FaceNet) | recognition | Apache-2.0 | 23.3 MB | **PASS** | 4.26 ms, 234.6 FPS (0.67s) | 1 file(s) | OK (3788 MiB) |
| 27 | `siamese-network` (Siamese Network) | recognition | Apache-2.0 | 76.9 MB | **PASS** | 4.97 ms, 201.2 FPS (0.92s) | 1 file(s) | OK (3788 MiB) |
| 28 | `tinysam` (TinySam) | segmentation | Apache-2.0 | 15.1 MB | **PASS** | wall 0.91s (0.92s) | 1 file(s) | OK (3788 MiB) |
| 29 | `vdsr` (VDSR) | super_resolution | Apache-2.0 | 0.7 MB | **PASS** | 66.42 ms, 15.1 FPS (1.00s) | 1 file(s) | OK (3788 MiB) |
| 30 | `deepsort` (DeepSort) | tracking | Apache-2.0 | 19.0 MB | **PASS** | 55.7 ms/frame, 18.0 FPS (1.22s) | stdout | OK (3788 MiB) |
| 31 | `minicpm` (MiniCPM-4v-0.5B) | vlm | Apache-2.0 | 933.7 MB | **PASS** | TTFT 520 ms, 5.41 tok/s (27.00s) | 1 file(s) | OK (3788 MiB) |
| 32 | `act` (ACT) | robotics | Apache-2.0 | 69.4 MB | **PASS** | 37.01 ms, 27.0 FPS (1.77s) | 1 file(s) | OK (3788 MiB) |
| 33 | `unet` (UNet) | segmentation | GPL-3.0 | 29.8 MB | **PASS** | 103.88 ms, 9.6 FPS (1.07s) | 2 file(s) | OK (3788 MiB) |
| 34 | `yolo11s` (YOLO11s) | detection | GPL-3.0 | 9.9 MB | **PASS** | 23.55 ms, 42.5 FPS (0.84s) | 1 file(s) | OK (3788 MiB) |
| 35 | `yolo11s-pose` (YOLO11s-pose) | pose | GPL-3.0 | 10.4 MB | **PASS** | 26.62 ms, 37.6 FPS (0.67s) | 1 file(s) | OK (3788 MiB) |
| 36 | `yolo11s-seg` (YOLO11s-seg) | segmentation | GPL-3.0 | 10.6 MB | **PASS** | 29.50 ms, 33.9 FPS (1.65s) | 1 file(s) | OK (3788 MiB) |
| 37 | `yolo26s` (YOLO26s) | detection | GPL-3.0 | 10.1 MB | **PASS** | 20.82 ms, 48.0 FPS (0.73s) | 1 file(s) | OK (3788 MiB) |
| 38 | `yolov10s` (YOLOv10s) | detection | GPL-3.0 | 7.9 MB | **PASS** | 51.02 ms, 19.6 FPS (0.92s) | 1 file(s) | OK (3788 MiB) |
| 39 | `yolov3` (YOLOv3) | detection | GPL-3.0 | 59.9 MB | **PASS** | 57.42 ms, 17.4 FPS (1.65s) | 1 file(s) | OK (3788 MiB) |
| 40 | `yolov5` (YOLOv5s) | detection | GPL-3.0 | 7.4 MB | **PASS** | 12.05 ms, 83.0 FPS (1.14s) | 1 file(s) | OK (3788 MiB) |
| 41 | `yolov6s` (YOLOv6s) | detection | GPL-3.0 | 18.6 MB | **PASS** | 23.99 ms, 41.7 FPS (0.92s) | 2 file(s) | OK (3788 MiB) |
| 42 | `yolov7` (YOLOv7) | detection | GPL-3.0 | 36.3 MB | **PASS** | 73.89 ms, 13.5 FPS (1.10s) | 2 file(s) | OK (3788 MiB) |
| 43 | `yolov8l` (YOLOv8l) | detection | GPL-3.0 | 42.7 MB | **PASS** | 94.13 ms, 10.6 FPS (1.03s) | 1 file(s) | OK (3788 MiB) |
| 44 | `yolov8s` (YOLOv8s) | detection | GPL-3.0 | 11.3 MB | **PASS** | 23.54 ms, 42.5 FPS (0.80s) | 1 file(s) | OK (3788 MiB) |
| 45 | `yolov8s-obb` (YOLOv8s-OBB) | detection | GPL-3.0 | 11.7 MB | **PASS** | 53.00 ms, 18.9 FPS (0.90s) | 1 file(s) | OK (3788 MiB) |
| 46 | `yolov8s-seg` (YOLOv8s-seg) | segmentation | GPL-3.0 | 12.0 MB | **PASS** | 46.13 ms, 21.7 FPS (3.91s) | 3 file(s) | OK (3788 MiB) |
| 47 | `yolov8s-world` (Yolov8s-World) | detection | GPL-3.0 | 13.1 MB | **PASS** | 24.22 ms, 41.3 FPS (0.82s) | 1 file(s) | OK (3788 MiB) |
| 48 | `yolov9s` (YOLOv9s) | detection | GPL-3.0 | 8.3 MB | **PASS** | 24.97 ms, 40.0 FPS (72.46s) | 1 file(s) | OK (3788 MiB) |
