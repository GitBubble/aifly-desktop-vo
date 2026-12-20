# Orange Pi Ai Fly (Hi3403 / Linux 6.6.86) DLite (`NNN`) Compatibility Kit

本目录提供在 **Orange Pi Ai Fly（Hi3403V100 / SS928V100, Ubuntu 22.04, Linux `6.6.86-hi3403`）** 上运行 **Hi3403 DLite (`NNN` 核, 4.8 TOPS, `IMOD` `.om`, `libascendcl.so`)** 的完整开源 ABI 兼容层（内核态 + 用户态），使其与官方原生的 **DPICO (`SVP_NNN` 核, 5.6 TOPS, `PICO` `.om`, `libsvp_acl.so`)** 以及 **`aifly-desktop-vo` 1080p HDMI 桌面**三者无缝并发共存，且 **MMZ 零泄漏（`0 KB` delta）**。

> **开源声明**：本仓库**不包含任何闭源厂商二进制文件**（`.ko` / `.so`）。用户需自行从 Hi3403 / SS928 官方 BSP 或 EulerPi 镜像提供 4 个原始 DLite 内核模块（`ot_npu_{device,aicpu,dfx,tsfw}.ko`）及用户态 `lib/npu/*.so`（`libascendcl.so` 栈），本工具链将其在板端原生重建为 Linux `6.6.86-hi3403` 模块并通过静态 ABI 门禁审计。

---

## Linux `4.19.90` → `6.6.86-hi3403` 全部 11 项实测 ABI 差异与桥接方案

| # | 差异项 | `4.19.90` (EulerPi BSP) | `6.6.86-hi3403` (Orange Pi Ai Fly) | 本兼容层桥接方式 |
|---|---|---|---|---|
| 1 | Stack canary | 全局 `__stack_chk_guard` | `CONFIG_STACKPROTECTOR_PER_TASK=y` | `ot_npu_66_compat.ko` 导出 `__stack_chk_guard` |
| 2 | `osal_dev_t` 布局 | `minor@+0x38`, `fops@+0x40` | `minor@+0x50`, `fops@+0x58` | `compat_osal_{create,register,deregister,destroy}dev` |
| 3 | `ot_sys.ko` 导出表 | `+0x78` `get_mmz_name`, `+0xc8` `efuse`, `+0x138` `is_tee` | `+0x70` `get_mmz_name`, `+0xc8` `sys_base`, `+0x138` `get_local_pts` | `compat_cmpi_get_module_func_by_id` 代理表 |
| 4 | `SP_EL0` 内核偏移 | `preempt@+0x10`, `task_struct.comm@+0x660` | `preempt@+0x08`, `task_struct.comm@+0x700` | `probe_offsets.c` 编译期实测 + `patch_npu_device_text.py` 确定性修补 29 条指令（`ot_npu_device.ko` 15 处，其余 3 模块 0 处） |
| 5 | `drv_mm_phy_2_virt` | 硬编码 `0xffffffc000000000`（6.6 的 `MODULES_VADDR`！） | `VA_BITS=39` `PAGE_OFFSET=0xffffff8000000000` | `ot_npu_device_wrap.c` 原生 `phys_to_virt(phys)` |
| 6 | `platform_driver` | 4.19 结构体布局 | 6.6 `module_platform_driver` (`"vendor,npu"`) | `ot_npu_device_wrap.c` 原生注册并 `ioremap` 5 段 MMIO + 9 路 IRQ |
| 7 | 模块元数据与符号表 | `struct module` `0x280` B, `__ksymtab` 8 B | `struct module` `0x440` B, `__ksymtab` 12 B | 剥离旧段，由 6.6 Kbuild 与 `*_wrap.c` 原生重建 |
| 8 | 内核 MMZ 分配与释放 | `cmpi_mmz_malloc_*` 5 参；`cmpi_mmz_free` 64 位 | `cmpi_mmz_malloc_*` 6 参（新增 `kernel_only`）；且 6.6 `ot_osal.ko` `cmpi_mmz_free` 存在 `mov w0, w19` 32 位截断 Bug，8 GB 板卡 >4 GB MMZ 地址无法释放导致每次运行泄漏 268 KB | `ot_npu_66_compat.ko` 提供 `compat_cmpi_mmz_malloc_{nocache,cached}`（`kernel_only=0`）与 64 位 `compat_cmpi_mmz_free`（直调 `ot_mmb_getby_phys` + `ot_mmb_free`），实现严格 `0 KB` 泄漏 |
| 9 | SMMU 热重载自愈 | 首次上电由 `svm_smmu_power_on` 初始化 | `rmmod ot_npu_device` 复位 `14040000.smmu_npu` 硬件但 `arm-smmu-v3` 仍绑定，重载后触发 `CMD_SYNC timeout` | `ot_npu_66_compat.ko` 包装 `compat_svm_smmu_power_on`（加锁调用 `svm_smmu_power_on` + `svm_smmu_device_reset("svm_npu")`），实测 `rmmod/insmod` 热重载 100% 自愈 |
| 10 | 用户态 `/dev/mmz_userdev` | `REMAP/REMAP_CACHED/UNMAP` = `0xC0786D14/15/16` | `struct mmb_info` (`0x78` B) 字节级一致，仅 3 个命令号前移 5 位为 `0xC0786D0F/10/11` | `userspace/aifly_dlite_mmz_compat.c` 编为 `libaifly_dlite_mmz_compat.so`，配合 `-Wl,--disable-new-dtags`（`DT_RPATH`）前置链接，**无需 `LD_PRELOAD` 与 `LD_LIBRARY_PATH`** |
| 11 | AICPU 内核硬编码路径 | `/usr/lib64/aicpu_kernels/{libcpu_kernels.so,libaicpu_kernels.so}` | Orange Pi Ubuntu 22.04 无 `/usr/lib64/aicpu_kernels/`，含 AICPU 算子的模型（如 `PaddleOCRv4-rec`、`FastSpeech2`）报 `ErrCode=507900` | `libaifly_dlite_mmz_compat.so` 同步拦截 `realpath`/`dlopen`/`access`/`__xstat{,64}`，按运行期 `libascendcl.so` 所在目录（`dl_iterate_phdr`）自动重定向到 `${NNN_LIB_DIR}`，零系统目录入侵 |

---

## 快速构建与加载

假设你已将原始 4 个 DLite `.ko` 放入 `/opt/orangepi-dlite/eulerpi_ko/`、将用户态 `lib/npu/*.so` 放入 `/opt/orangepi-dlite/eulerpi_lib_npu/`：

```bash
# 1. 板端原生编译 5 个 6.6.86-hi3403 .ko + libaifly_dlite_mmz_compat.so，并执行 [7/7] 静态 ABI 审计
#    （全程隔离在 /opt/orangepi-dlite/，不改动 /lib/modules 或 /etc）
./build_dlite_compat.sh

# 2. 按依赖顺序安全加载 5 个 DLite 内核模块（不触碰 ot_svp_npu 与 1080p 桌面 VO）
sudo ./load_dlite.sh

# 3. 按需卸载
sudo ./unload_dlite.sh
```

加载完成后，回到 `examples/modelzoo/` 即可一键编译并运行全部 43 个 DLite (`NNN`, `IMOD`) 模型：

```bash
cd ..
./download_models.sh --engine nnn squeezenet1_1 resnet50 yolov8s
./build.sh --engine nnn --nnn-lib-dir /opt/orangepi-dlite/eulerpi_lib_npu
./run_examples.sh --engine nnn squeezenet1_1 resnet50 yolov8s
```
