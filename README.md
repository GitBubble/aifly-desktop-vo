<p align="center">
  <samp>aifly-desktop-switch decoupled  ──→  1080p HDMI ON · 48/48 ModelZoo PASS · MMZ 0 KB leak</samp>
</p>

<h1 align="center">aifly-desktop-vo</h1>

<p align="center">
  <b>Orange Pi Ai Fly (Hi3403 / SS928V100) 桌面显示与 SVP_NNN NPU 并发解耦方案。</b>
  <br>
  告别每次跑模型必须关闭桌面的 <code>media-test</code>：216 KB 守护进程维持 1080p HDMI，支持一键免重启热切换与 48 个 ModelZoo 模型直跑。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Hi3403-Kernel_6.6.86-0ea5e9?style=flat-square" alt="kernel">
  <img src="https://img.shields.io/badge/ModelZoo-48%2F48_PASS-10b981?style=flat-square" alt="modelzoo">
  <img src="https://img.shields.io/badge/MMZ_Leak-0.0_MiB-14b8a6?style=flat-square" alt="mmz">
  <img src="https://img.shields.io/badge/Daemon_RAM-216_KB-6366f1?style=flat-square" alt="ram">
  <img src="https://img.shields.io/badge/license-MIT-64748b?style=flat-square" alt="license">
</p>

<br>

---

```text
$ aifly-desktop-switch status
Boot config (/etc/default/aifly-desktop) : decoupled
Live VO holder                           : decoupled (aifly-desktop-vo)
GFBG0 (/dev/fb0)                         : open=2 show=ON graphic_enable=ON res=(1920, 1080)
HDMI0 (/dev/hdmi)                        : run=OPEN START phy output enable : YES
User-space NPU/MPP free                  : YES

$ python3 examples/modelzoo/test_all_models.py --models all --report TEST_REPORT.md
[48/48] PASS | SqueezeNet 0.67ms (1488 FPS) | ResNet50 3.15ms | YOLOv8s 23.5ms | MiniCPM 5.41 tok/s
[DONE] 48/48 PASSED | MMZ start=3788.1 MiB -> end=3788.1 MiB (delta=+0.0 MiB) | VO=OK
```

<br>

---

## 内核态+用户态混跑

- ✗ **桌面保活独占用户态 MPP**：社区默认 `sample_gfbg` 调用完整 `SDK_init()`，独占 `/dev/ot_proc`、`/dev/ot_irq` 与 `IRQ 74`，第二个 NPU 进程直接报 `vb register module failed`。
- ✗ **退出路径误复位 VDP 硬件**：社区未改二进制链接 `libot_vo.so`，退出时无条件调用 `vo_lpw_bus_reset(1)` 清空 `gfbg0` 使能位，导致 1080p 桌面瞬间黑屏。
- ✓ **双层剥离根治**：`aifly-desktop-vo` 仅走内核 `/dev/{sys,vo_dev,hdmi,fb0}` 维持桌面；业务侧纯 `svp_acl_init()` 直跑，或通过 `aifly-npu-run` 预加载 `libaifly_vo_guard.so` 拦截用户态 VO 复位。

## 社区原版 vs `aifly-desktop-vo` 实板对比（Orange Pi Ai Fly 8GB）

| 能力维度 | 社区原版 (`sample_gfbg` + `media-test`) | `aifly-desktop-vo`（剥离共存模式） |
| :--- | :--- | :--- |
| **1080p HDMI 桌面与 NPU 并发** | ✗ 必须停桌面才能跑推理 | **✓ 全程 1920×1080 在线，零黑屏** |
| **ModelZoo 48 模型实板压测** | ✗ 逐个杀桌面手测 | **✓ 48/48 自动 PASS，MMZ +0.0 MiB** |
| **未修改社区 SDK 二进制兼容** | ✗ 与桌面互斥 | **✓ `aifly-npu-run` 无缝托管（ResNet50 `347.5 FPS`）** |
| **模式切换与回退** | ✗ 改脚本并重启 | **✓ `aifly-desktop-switch toggle` 秒级免重启热切** |

## 看一眼就能用的 3 条并发规则

1. 自研纯 `svp_acl_init()` 程序（如本仓 48 个 ModelZoo 样例与 `npu_pure_test`）只要不链接 `libot_vo.so`，直接运行即可与桌面共存，无需 `LD_PRELOAD`。
2. 社区未修改 SDK 二进制（如 `/opt/hi3403_samples/svp/svp_npu/sample_svp_npu_main`）统一加前缀 `aifly-npu-run <cmd>` 启动。
3. 需独占 HDMI 硬件视频层输出的样例仍用 `media-test <cmd>`，脚本会自动暂停守护并在结束后无感恢复桌面。

## 快速开始

```bash
# 1. 在 Orange Pi Ai Fly (Hi3403) 上一键编译、安装并切入剥离共存模式
git clone https://gitcode.com/ArthurBetter/aifly-desktop-vo.git
cd aifly-desktop-vo
sudo ./scripts/install.sh --apply

# 2. 常用运维与免重启热切换
aifly-desktop-switch status          # 查看 VO 持有者、GFBG0/HDMI0 与 NPU 空闲状态
sudo aifly-desktop-switch toggle     # decoupled <-> legacy 实时切换

# 3. 跑社区 SDK 示例（无需停桌面）或一键压测 ModelZoo 48 个官方模型
aifly-npu-run /opt/hi3403_samples/svp/svp_npu/sample_svp_npu_main g
cd examples/modelzoo && ./download_models.sh resnet50 yolov8s && ./build.sh mz_resnet50 mz_yolov8s && ./run_examples.sh resnet50 yolov8s
```

## 双层解耦架构

```text
桌面侧 (纯内核态 · 零用户态 MPP 依赖)             NPU / ISP 业务侧 (独占完整用户态 MPP + NPU)
lightdm / Xorg (/dev/fb0, 1920×1080)            方式 1: 纯 svp_acl_init() 程序 (零 libot_vo)
        ▲                                               ──→ 48 个 ModelZoo 样例 / 1B 大模型直跑
aifly-desktop-vo (systemd, 216 KB RAM)          方式 2: aifly-npu-run <未修改 SDK 二进制>
  └─ /dev/sys ─→ /dev/vo_dev ─→ /dev/hdmi              ──→ libaifly_vo_guard.so 拦截 VO 复位
```

## 核心目录与文档

- [48 个 Hi3403 SVP_NNN ModelZoo 并发推理指南（下载 / CMake / 运行）](examples/modelzoo/README.md)
- [48/48 实板 1080p 桌面并发完整测试报告（含每模型延迟、FPS 与 MMZ）](examples/modelzoo/TEST_REPORT.md)
- 核心源码：[桌面保活守护 `aifly_desktop_vo.c`](src/aifly_desktop_vo.c) · [VO 复位拦截库 `aifly_vo_guard.c`](src/aifly_vo_guard.c) · [热切换工具 `aifly-desktop-switch`](scripts/aifly-desktop-switch)
- 打包与还原：`make package VERSION=v1.2.0` 生成发布包；`sudo ./scripts/uninstall.sh` 完整还原原系统脚本。

<br>

---

<p align="center">
  <a href="examples/modelzoo/TEST_REPORT.md">48 模型实测报告</a> ·
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 开发者实战 Skills</a> ·
  <a href="https://gitcode.com/HiSpark/modelzoo">HiSpark ModelZoo</a>
</p>

<p align="center">
  <sub><a href="LICENSE">MIT</a> (核心) · <a href="LICENSES/GPL-2.0-only.txt">GPL-2.0-only</a> (<code>dlite_compat/kernel/</code>) · <a href="LICENSE-NOTICE.md">多协议边界说明</a>（含上游 Apache-2.0 / GPL-3.0 / AGPL-3.0 样例）</sub>
</p>
