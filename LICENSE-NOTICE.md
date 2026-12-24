# Multi-License Compliance & Boundary Notice

This repository contains independent components governed by distinct open-source licenses. Each component's full verbatim license text is provided in [`LICENSES/`](LICENSES/).

| Component / Path | SPDX License | Full License Text | Notes |
| :--- | :--- | :--- | :--- |
| Core daemon & scripts (`src/`, `scripts/`, `systemd/`, `Makefile`) | `MIT` | [`LICENSE`](LICENSE) / [`LICENSES/MIT.txt`](LICENSES/MIT.txt) | Userspace VO/HDMI keep-alive daemon (`aifly_desktop_vo.c`), `aifly_vo_guard.c`, `npu_pure_test.c`, and switch scripts. |
| ModelZoo harness & userspace compat (`examples/modelzoo/*.py`, `*.sh`, `CMakeLists.txt`, `dlite_compat/userspace/`, `dlite_compat/kernel/patch_npu_device_text.py`) | `MIT` | [`LICENSES/MIT.txt`](LICENSES/MIT.txt) | Build orchestration, benchmark runner, and userspace `/dev/mmz_userdev` ioctl bridge. |
| Out-of-tree DLite kernel bridge (`examples/modelzoo/dlite_compat/kernel/{Kbuild,*.c}`) | `GPL-2.0-only` | [`LICENSES/GPL-2.0-only.txt`](LICENSES/GPL-2.0-only.txt) | Linux 6.6.86 kernel module ABI shims (`MODULE_LICENSE("GPL v2")`). **Source-only local-build tool**: this repo ships **zero** `.ko`/`.so` vendor binaries. Users supply their own licensed Hi3403/SS928 BSP `.ko` locally via `build_dlite_compat.sh` and **must NOT redistribute rebuilt `ot_npu_*.ko` binaries linked with third-party vendor payloads**. |
| Vendor-published / portable headers & resize lib (`examples/modelzoo/third_party/{svp_npu,nnn,pillow-resize}/`) | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Official HiSilicon Apache-2.0 SVP_ACL headers, AscendCL ABI header, and `pillow-resize`. |
| ModelZoo permissive samples (`examples/modelzoo/samples/{built-in,common,contribute}/`) | `Apache-2.0` / `MIT` / `BSD-3-Clause` | Per-sample `LICENSE` & `samples/LICENSE.OpenSource` | Upstream `HiSpark/modelzoo` samples with original notices preserved intact. |
| ModelZoo copyleft samples (`examples/modelzoo/samples/samples_GPL/`) | `AGPL-3.0-only` & `GPL-3.0-only` | [`LICENSES/AGPL-3.0-only.txt`](LICENSES/AGPL-3.0-only.txt) & [`LICENSES/GPL-3.0-only.txt`](LICENSES/GPL-3.0-only.txt) | 16 samples (`UNet`, `yolov8*`, `yolo11*`, `yolo26s`, etc.) are **`AGPL-3.0`**; `yolov6s` and `yolov7` are **`GPL-3.0`** (each directory retains its upstream `LICENSE`). |
