<p align="center">
  <samp>aifly-desktop-switch decoupled  ──→  1080p HDMI ON · 48/48 ModelZoo PASS · MMZ 0 KB leak</samp>
</p>

<h1 align="center">aifly-desktop-vo</h1>

<p align="center">
  <b>Orange Pi Ai Fly（Hi3403 / SS928V100）1080p HDMI 桌面与 SVP_NNN NPU 并发解耦方案。</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Hi3403-Kernel_6.6.86-0ea5e9?style=flat-square" alt="kernel">
  <img src="https://img.shields.io/badge/ModelZoo-48%2F48_PASS-10b981?style=flat-square" alt="modelzoo">
  <img src="https://img.shields.io/badge/MMZ_Leak-0.0_MiB-14b8a6?style=flat-square" alt="mmz">
  <img src="https://img.shields.io/badge/Daemon_RAM-216_KB-6366f1?style=flat-square" alt="ram">
  <img src="https://img.shields.io/badge/license-MIT_%2F_GPL--2.0--only-64748b?style=flat-square" alt="license">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_demo.gif" alt="Orange Pi Ai Fly 1080p 桌面与双核 NPU 并发及零泄漏退出实机演示" width="94%">
</p>

<br>

---

## Release Notes

### v1.2.1
- 补齐多协议原文（`LICENSES/` 含 `MIT` / `GPL-2.0-only` / `Apache-2.0` / `GPL-3.0` / `AGPL-3.0`）与 `LICENSE-NOTICE.md`。
- `dlite_compat/kernel/` 统一 `SPDX-License-Identifier: GPL-2.0-only` 与 `MODULE_LICENSE("GPL v2")`，明确仅限本地自建。

### v1.2.0
- 默认开启 `ENABLE_SVP_ACCELERATE`，48/48 ModelZoo 模型在 1080p 桌面在线状态下全量通过，MMZ 净泄漏 `0.0 MiB`。
- 新增 `examples/modelzoo/dlite_compat/` Linux 6.6.86 ABI 兼容层（用户本地自建，不分发任何厂商 `.ko/.so`）。

### v1.0.0
- 首发 `aifly-desktop-vo` 纯内核 VO/HDMI 守护进程（216 KB 常驻）、`libaifly_vo_guard.so` 复位拦截与 `aifly-desktop-switch` 免重启热切。

## 社区原版 vs `aifly-desktop-vo`（实板 8 GB 实测）

| 能力维度 | 社区原版 (`sample_gfbg` + `media-test`) | `aifly-desktop-vo`（解耦共存） |
| :--- | :--- | :--- |
| **1080p HDMI 与 NPU 并发** | 需关闭桌面释放 MPP | 全程 1920×1080 在线，零黑屏 |
| **ModelZoo 48 模型压测** | 逐个杀桌面手测 | 48/48 自动通过，MMZ delta +0.0 MiB |
| **未修改社区 SDK 二进制** | 退出时复位 VDP 致黑屏 | `aifly-npu-run` 拦截复位（ResNet50 347.5 FPS） |
| **模式切换与还原** | 手动改脚本并重启 | `aifly-desktop-switch toggle` 秒级热切 |

## 快速开始

```bash
git clone https://gitcode.com/ArthurBetter/aifly-desktop-vo.git
cd aifly-desktop-vo
sudo ./scripts/install.sh --apply

# 状态查看与免重启热切
aifly-desktop-switch status
sudo aifly-desktop-switch toggle

# 与桌面并发运行社区示例或 ModelZoo 模型
aifly-npu-run /opt/hi3403_samples/svp/svp_npu/sample_svp_npu_main g
cd examples/modelzoo && ./download_models.sh resnet50 yolov8s && ./build.sh mz_resnet50 mz_yolov8s && ./run_examples.sh resnet50 yolov8s
```

## 双层解耦架构

```text
桌面侧 (纯内核态 · 零用户态 MPP)                 NPU / ISP 业务侧 (独占用户态 MPP + NPU)
lightdm / Xorg (/dev/fb0, 1920×1080)            1. 纯 svp_acl_init() 程序 (零 libot_vo) ──→ 直跑共存
        ▲                                       2. 未修改社区二进制 ──→ aifly-npu-run (vo_guard 拦截复位)
aifly-desktop-vo (systemd, 216 KB RAM)
  └─ /dev/sys ─→ /dev/vo_dev ─→ /dev/hdmi
```

- [48 模型并发指南](examples/modelzoo/README.md) · [48/48 实板测试报告](examples/modelzoo/TEST_REPORT.md) · [守护进程 `aifly_desktop_vo.c`](src/aifly_desktop_vo.c) · [多协议边界说明](LICENSE-NOTICE.md)

<br>

---

<p align="center">
  <a href="examples/modelzoo/TEST_REPORT.md">48 模型实测报告</a> ·
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 Skills</a> ·
  <a href="https://gitcode.com/HiSpark/modelzoo">HiSpark ModelZoo</a>
</p>

<p align="center">
  <sub><a href="LICENSE">MIT</a> (核心) · <a href="LICENSES/GPL-2.0-only.txt">GPL-2.0-only</a> (<code>dlite_compat/kernel/</code>) · <a href="LICENSE-NOTICE.md">多协议边界说明</a>（含上游 Apache-2.0 / GPL-3.0 / AGPL-3.0 样例）</sub>
</p>
