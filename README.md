# aifly-desktop-vo

**Orange Pi Ai Fly (HiSilicon Hi3403 / SS928V100) 桌面显示与 NPU 推理完全剥离方案**

将桌面显示（`lightdm` / `Xorg` / `/dev/fb0` / HDMI VO）与用户态 MPP / SVP NPU 推理栈解耦，实现**桌面与 NPU 并发共存**，并提供**一键热切换脚本**，无需重启即可在「剥离共存模式」与「社区原版 `sample_gfbg` 模式」之间来回切换。

---

## 背景与根因分析

Orange Pi Ai Fly 社区镜像默认在开机时启动 `sample_gfbg 0 0 0` 维持 HDMI/VO/fb0 显示，导致桌面与 NPU 推理完全互斥，存在两层冲突：

1. **桌面保活侧（`sample_gfbg` 独占用户态 MPP）**
   - `sample_gfbg` 调用完整 `SDK_init()`，独占 `/dev/ot_proc`、`/dev/ot_irq`、`/proc/umap/{vb_user,sys_user,svp_npu}` 以及中断 `IRQ 74 (svp_npu_ns)`。
   - 任何第二个 NPU/MPP 进程启动都会触发 `vb register module failed` 或内核异常，社区只能通过 `media-test` 强制关闭桌面后再跑推理。
2. **NPU 媒体侧（用户态 `libot_vo.so` 复位 VDP 硬件）**
   - 未修改的 SDK 二进制（如 `sample_svp_npu_main`）调用 `SDK_init()`/`SDK_exit()` 时会初始化用户态 `libot_vo.so`。
   - 即使推理进程完全不使用 VO，`libot_vo.so` 的 `vo_exit()` 与 `vo_mod_exit()` 也会无条件执行 `vo_lpw_bus_reset(1)` 和 `vo_drv_set_all_crg_clk(0)`，清空内核 `gfbg0` 的硬件层使能位（`graphic_enable -> OFF`），导致桌面黑屏。

---

## 双层解耦架构

```text
+--------------------------------------------+    +-----------------------------------------------+
| 桌面侧 (纯内核态, 零用户态 MPP/NPU 依赖)     |    | NPU / ISP 业务侧 (独占完整用户态 MPP + NPU)    |
|                                            |    |                                               |
|  lightdm / Xorg (/dev/fb0, 1920x1080 32bpp)|    |  方式 1: 自研纯 svp_acl_init() 程序             |
|        ^                                   |    |          (不链接 libot_vo.so, 无需 LD_PRELOAD)  |
|        |                                   |    |                                               |
|  aifly-desktop-vo (systemd, ~216 KB RAM)   |    |  方式 2: 社区未修改 SDK 二进制                 |
|    |- /dev/sys     (SYS_INIT)              |    |          aifly-npu-run <cmd>                  |
|    |- /dev/vo_dev  (exit_dev_en=0, DHD0)   |    |          -> libaifly_vo_guard.so 拦截         |
|    |- /dev/hdmi    (libot_hdmi.so, 1080P60)|    |             用户态 ot_vo_mod_init/exit        |
|    |- /dev/fb0     (gfbg0, ARGB8888)       |    |                                               |
+--------------------------------------------+    +-----------------------------------------------+
```

---

## 目录结构

```text
aifly-desktop-vo/
├── Makefile                         # 构建、安装、打包入口
├── LICENSE                          # MIT 许可证
├── README.md                        # 本文档
├── src/
│   ├── aifly_desktop_vo.c           # 纯内核 VO/HDMI/GFBG 桌面保活守护进程
│   ├── aifly_vo_guard.c             # 防止用户态 libot_vo.so 复位 VDP/时钟的 LD_PRELOAD 拦截库
│   └── npu_pure_test.c              # 零 SDK_init / 零 LD_PRELOAD 的纯 svp_acl NPU 并发测试
├── scripts/
│   ├── aifly-desktop-switch         # 一键热切换脚本 (decoupled / legacy / toggle / status)
│   ├── aifly-npu-run                # 未修改 SDK 二进制并发运行包装脚本
│   ├── install.sh                   # 一键编译 + 安装 + 启动脚本集成（自动备份原文件）
│   ├── uninstall.sh                 # 一键卸载并完整还原原系统脚本
│   └── package.sh                   # 一键打包源码包与 arm64 完整发布包
├── systemd/
│   ├── aifly-desktop-vo.service     # systemd 守护单元
│   └── aifly-desktop.default        # /etc/default/aifly-desktop 配置模板
└── examples/
    └── modelzoo/                    # HiSpark ModelZoo 双核全量并发推理示例（48 DPICO + 43 DLite）
        ├── README.md
        ├── TEST_REPORT.md           # DPICO (SVP_NNN) 48/48 实板 1080p 桌面并发实测报告
        ├── TEST_REPORT_NNN.md       # DLite (NNN) 43/43 + 双核并行实板 1080p 桌面并发实测报告
        ├── CMakeLists.txt           # 双引擎统一构建（48 SVP_NNN + 43 NNN = 93 目标）
        ├── models_manifest.json     # 48 个 DPICO (SVP_NNN, PICO) 模型清单
        ├── models_manifest_nnn.json # 43 个 DLite (NNN, IMOD) 模型清单
        ├── download_models.sh       # 自动下载并校验 PICO / IMOD .om 模型
        ├── build.sh                 # 板端原生 CMake 编译（--engine auto|svp_nnn|nnn|all）
        ├── run_examples.sh          # 开着桌面直接运行单个或全部双核示例
        ├── test_all_models.py       # 自动化并发验证脚本（检测推理、桌面 VO 与 MMZ 零泄漏）
        ├── dlite_compat/            # 开源 Linux 6.6.86 DLite 内核/用户态 ABI 兼容层（零闭源二进制）
        ├── datasets/testdata/       # 18 个内置测试样例素材
        ├── third_party/             # 官方 Apache-2.0 svp_acl / acl.h 头文件与 pillow-resize
        └── samples/                 # 31 built-in + 16 samples_GPL + 1 contribute/ACT
```

---

## 快速安装

在 Orange Pi Ai Fly (Hi3403) 开发板上执行：

```bash
git clone https://github.com/GitBubble/aifly-desktop-vo.git
cd aifly-desktop-vo
sudo ./scripts/install.sh --apply
```

- 不加 `--apply` 仅完成编译、安装与开机脚本集成，之后可用 `sudo aifly-desktop-switch decoupled` 随时切换。
- 如使用预编译发布包（`*-arm64-bundle.tar.gz`），也可加 `--prebuilt` 跳过本地编译。

---

## 一键来回热切换（无需重启）

安装后可随时在「剥离共存模式」与「社区原版 `sample_gfbg` 模式」之间实时热切换，同时自动持久化到 `/etc/default/aifly-desktop`（重启后保持当前选择）：

```bash
# 查看当前状态（开机配置、实时 VO 持有者、lightdm、gfbg0/hdmi0、NPU 是否空闲）
aifly-desktop-switch status

# 切换到剥离模式（桌面 + NPU 并发共存）
sudo aifly-desktop-switch decoupled

# 切回原版 sample_gfbg 模式（启用原版内嵌 GFBG_CAMERA 桥接，不支持桌面+NPU 共存）
sudo aifly-desktop-switch legacy

# 一键在两种模式之间来回切换
sudo aifly-desktop-switch toggle
```

常用附加选项：
- `--force`：即使已在目标模式也强制重载
- `--no-camera`：切到 `legacy` 时不开启 `GFBG_CAMERA=1`
- `--no-desktop` / `--start-desktop`：控制切换后是否拉起 `lightdm.service`

---

## NPU 与 ISP 并发运行方式

1. **运行社区未修改 SDK 样例（无需停桌面）**：
   ```bash
   cd /opt/hi3403_samples/svp/svp_npu
   aifly-npu-run ./sample_svp_npu_main 0   # ResNet50 分类
   aifly-npu-run ./sample_svp_npu_main b   # ResNet50 FP16 TOPS
   aifly-npu-run ./sample_svp_npu_main g   # YOLOv8 INT8 TOPS
   aifly-npu-run ./sample_svp_npu_main 3   # LSTM
   ```
2. **运行自研纯 `svp_acl_init()` NPU 程序（无需 `aifly-npu-run` / `LD_PRELOAD`）**：
   ```bash
   ./build/npu_pure_test /opt/hi3403_samples/svp/svp_npu/data/model/yolov8.om
   ```
3. **ISP 摄像头 + NPU + 桌面显示**：
   - 在**单个用户态进程**中完成 `VI -> ISP -> VPSS -> SVP_NPU`（跳过 `VO_init` 或使用 `aifly-npu-run` 启动），然后通过 X11（OpenCV `imshow` / SDL2 / XShm）或 `v4l2loopback`（`/dev/video8~11`）将推理画面显示在桌面上。
4. **需要独占 HDMI 硬件视频层输出的样例**（如 `sample_svp_npu_main 4/5/6`）：
   - `media-test` 已同步兼容 `aifly-desktop-vo.service`，执行 `media-test <cmd>` 会自动暂停止桌面服务、放行用户态 VO（`AIFLY_ALLOW_USER_VO=1`），并在结束后自动恢复桌面。

---

## 实板测试数据（Orange Pi Ai Fly 8GB, Kernel `6.6.86-hi3403`）

在 `lightdm` + `Xorg` + `xfdesktop` 全程运行、`/dev/fb0` 正常显示（`1920x1080 32bpp ARGB8888`, `graphic_enable=ON`）的前提下实测：

| 测试用例 | 运行方式 | 结果 | 推理性能 | 桌面状态 |
|---|---|---|---|---|
| `sample_svp_npu_main 0` (ResNet50) | `aifly-npu-run` | `EXIT=0`, `top 0: 0.855469 (class 399)` | 连续多轮稳定 | 全程正常 |
| `sample_svp_npu_main b` (ResNet50 FP16) | `aifly-npu-run` | `EXIT=0` | `2.878 ms avg` / `347.5 infer/s` / `2.680 TOPS` | 全程正常 |
| `sample_svp_npu_main g` (YOLOv8 INT8) | `aifly-npu-run` | `EXIT=0` | `9.868 ms avg` / `101.3 infer/s` / `1.763 TOPS` | 全程正常 |
| `sample_svp_npu_main 3` (LSTM) | `aifly-npu-run` | `EXIT=0` | 正常完成 | 全程正常 |
| `npu_pure_test` (`yolov8.om` / `resnet50.om`) | 直接运行（无 `LD_PRELOAD`） | `EXIT=0` | 连续多轮稳定 | 全程正常 |
| **ModelZoo 全部 48 个 Hi3403 DPICO (`SVP_NNN`) 模型** | 直接运行（无 `LD_PRELOAD`） | **48/48 `PASS`**（见 [TEST_REPORT.md](examples/modelzoo/TEST_REPORT.md)） | SqueezeNet `0.67 ms` · ResNet50 `3.15 ms` · YOLOv8s `23.5 ms` · ACT `37.0 ms` · FastSpeech2 `53.2 ms` · MiniCPM `TTFT 520 ms / 5.4 tok/s` | 全程正常，MMZ 零泄漏（`3788.1 -> 3788.1 MiB`） |
| **ModelZoo 全部 43 个 Hi3403 DLite (`NNN`) 模型** | 直接运行（6.6 兼容层，无 `LD_PRELOAD`） | **43/43 `PASS`**（见 [TEST_REPORT_NNN.md](examples/modelzoo/TEST_REPORT_NNN.md)） | SqueezeNet `1.76 ms` · ResNet50 `8.27 ms` · SE-ResNet50 `16.6 ms` · YOLOv8s `39.0 ms` · FastSpeech2 `73.3 ms` · Depth-Anything-v2 `275.8 ms` | 全程正常，MMZ 零泄漏（`3783.3 -> 3783.3 MiB`） |
| **双核并发：`YOLOv8s` DPICO + DLite 同时运行** | 双进程并行（无 `LD_PRELOAD`） | **双核 `EXIT=0`** | DPICO `23.58 ms (42.41 FPS)` + DLite `39.10 ms (25.58 FPS)` = **合计 `68.0 FPS`** | 全程正常，MMZ `0 KB` 泄漏 |

---

## ModelZoo 双核全量并发推理示例（48 DPICO `SVP_NNN` + 43 DLite `NNN`）

项目已完整集成 HiSpark ModelZoo 全部 **48 个 Hi3403 DPICO (`SVP_NNN`, 5.6 TOPS, `PICO`)** 与 **43 个 Hi3403 DLite (`NNN`, 4.8 TOPS, `IMOD`)** 官方模型，并提供纯开源 Linux `6.6.86-hi3403` DLite 内核/用户态兼容层（[dlite_compat/README.md](examples/modelzoo/dlite_compat/README.md)），双核全部在 1080p 桌面并发状态下实板全量通过验证，详见 [examples/modelzoo/README.md](examples/modelzoo/README.md)、[TEST_REPORT.md](examples/modelzoo/TEST_REPORT.md) 与 [TEST_REPORT_NNN.md](examples/modelzoo/TEST_REPORT_NNN.md)：

```bash
sudo apt-get update && sudo apt-get install -y cmake g++ libopencv-dev nlohmann-json3-dev curl python3 python3-numpy
cd examples/modelzoo
./download_models.sh --list                       # 查看 DPICO 48 模型（--engine nnn 查看 DLite 43 模型）
./download_models.sh resnet50 yolov8s minicpm     # 下载 DPICO 模型（--engine nnn 下载 DLite 模型）
./build.sh                                        # 板端原生 CMake 编译（自动检测并编双核）
./run_examples.sh resnet50 yolov8s minicpm        # 运行 DPICO 模型（--engine nnn 运行 DLite 模型）
python3 test_all_models.py --engine nnn --report TEST_REPORT_NNN.md  # DLite 全量 43 模型一键验证
```

---

## 打包发布与完全卸载

```bash
# 生成源码发布包与 arm64 完整包到 dist/
make package VERSION=v1.2.0

# 完全卸载并从 .orig_gfbg_backup 还原原系统脚本
sudo ./scripts/uninstall.sh
```

## License

[MIT](LICENSE)
