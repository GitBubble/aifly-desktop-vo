#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Native Linux 6.6.86-hi3403 build & pre-insmod static audit script for
# Orange Pi Ai Fly Hi3403V100 DLite (NNN) kernel & userspace compatibility.
#
# Runs 100% isolated inside WORKDIR (default: /opt/orangepi-dlite) —
# ZERO writes to /lib/modules, /etc, dpkg database, or aifly-desktop-vo.
#
# Required inputs (user-supplied from Hi3403/SS928 DLite BSP / EulerPi):
#   ORIG_KO_DIR : directory containing ot_npu_{device,aicpu,dfx,tsfw}.ko
#                 (default: ${WORKDIR}/eulerpi_ko)
#   HDR_DEB     : Orange Pi 6.6.86-hi3403 kernel headers .deb
#                 (default: /opt/linux-headers-current-hi3403_1.0.0_arm64.deb)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KERN_DIR="${SCRIPT_DIR}/kernel"
USER_DIR="${SCRIPT_DIR}/userspace"

WORKDIR="${WORKDIR:-/opt/orangepi-dlite}"
ORIG_KO_DIR="${ORIG_KO_DIR:-${WORKDIR}/eulerpi_ko}"
HDR_ROOT="${WORKDIR}/kbuild_hdr"
HDR_DEB="${HDR_DEB:-/opt/linux-headers-current-hi3403_1.0.0_arm64.deb}"
OUT_KO_DIR="${WORKDIR}/ko_66"
OUT_LIB_DIR="${WORKDIR}/lib_compat"

for mod in ot_npu_device ot_npu_aicpu ot_npu_dfx ot_npu_tsfw; do
    if [[ ! -f "${ORIG_KO_DIR}/${mod}.ko" ]]; then
        echo "[ERROR] Missing ${ORIG_KO_DIR}/${mod}.ko" >&2
        echo "        Copy your Hi3403/SS928 DLite kernel modules into ORIG_KO_DIR and re-run." >&2
        exit 1
    fi
done

echo "=== [1/7] Prepare isolated Linux 6.6.86-hi3403 Kbuild headers ==="
mkdir -p "${HDR_ROOT}" "${OUT_KO_DIR}" "${OUT_LIB_DIR}"
KDIR="${HDR_ROOT}/usr/src/linux-headers-6.6.86-hi3403"
if [[ ! -f "${KDIR}/Makefile" ]]; then
    if [[ ! -f "${HDR_DEB}" ]]; then
        echo "[ERROR] Kernel headers .deb not found at ${HDR_DEB}" >&2
        exit 1
    fi
    dpkg-deb -x "${HDR_DEB}" "${HDR_ROOT}"
fi
if ! file "${KDIR}/scripts/mod/modpost" | grep -q "ARM aarch64"; then
    echo "[kbuild] Compiling native aarch64 hostprogs (fixdep, mk_elfconfig, modpost)..."
    gcc -O2 "${KDIR}/scripts/basic/fixdep.c" -o "${KDIR}/scripts/basic/fixdep"
    gcc -O2 "${KDIR}/scripts/mod/mk_elfconfig.c" -o "${KDIR}/scripts/mod/mk_elfconfig"
    "${KDIR}/scripts/mod/mk_elfconfig" < "${KDIR}/scripts/mod/empty.o" > "${KDIR}/scripts/mod/elfconfig.h" 2>/dev/null || {
        gcc -c -x c /dev/null -o "${KDIR}/scripts/mod/empty.o"
        "${KDIR}/scripts/mod/mk_elfconfig" < "${KDIR}/scripts/mod/empty.o" > "${KDIR}/scripts/mod/elfconfig.h"
    }
    gcc -O2 -I"${KDIR}/scripts/mod" \
        "${KDIR}/scripts/mod/modpost.c" \
        "${KDIR}/scripts/mod/file2alias.c" \
        "${KDIR}/scripts/mod/sumversion.c" \
        "${KDIR}/scripts/mod/symsearch.c" \
        -o "${KDIR}/scripts/mod/modpost"
fi
file "${KDIR}/scripts/mod/modpost"

echo "=== [2/7] Probe exact 6.6.86-hi3403 struct offsets at compile time ==="
PROBE_DIR="${WORKDIR}/probe_build"
rm -rf "${PROBE_DIR}" && mkdir -p "${PROBE_DIR}"
cp "${KERN_DIR}/probe_offsets.c" "${PROBE_DIR}/"
printf 'obj-m += probe_offsets.o\n' > "${PROBE_DIR}/Kbuild"
make -C "${KDIR}" M="${PROBE_DIR}" probe_offsets.s
COMM_OFF="$(grep -oE 'ABI_TASK_COMM=[0-9]+' "${PROBE_DIR}/probe_offsets.s" | head -1 | cut -d= -f2)"
PREEMPT_OFF="$(grep -oE 'ABI_THREAD_PREEMPT=[0-9]+' "${PROBE_DIR}/probe_offsets.s" | head -1 | cut -d= -f2)"
MUTEX_SZ="$(grep -oE 'ABI_SIZEOF_MUTEX=[0-9]+' "${PROBE_DIR}/probe_offsets.s" | head -1 | cut -d= -f2)"
SPIN_SZ="$(grep -oE 'ABI_SIZEOF_SPINLOCK=[0-9]+' "${PROBE_DIR}/probe_offsets.s" | head -1 | cut -d= -f2)"
echo "[probe] task_struct.comm   = ${COMM_OFF} (0x$(printf '%x' "${COMM_OFF}"))"
echo "[probe] thread_info.preempt= ${PREEMPT_OFF} (0x$(printf '%x' "${PREEMPT_OFF}"))"
echo "[probe] sizeof(mutex)      = ${MUTEX_SZ}"
echo "[probe] sizeof(spinlock_t) = ${SPIN_SZ}"
test "${PREEMPT_OFF}" -eq 8
test "${MUTEX_SZ}" -eq 32
test "${SPIN_SZ}" -eq 4

echo "=== [3/7] Strip 4.19 metadata & redefine ABI-bridged symbols on payloads ==="
BUILD_DIR="${WORKDIR}/kbuild_work"
rm -rf "${BUILD_DIR}" && mkdir -p "${BUILD_DIR}"
cp "${KERN_DIR}"/*.c "${KERN_DIR}/Kbuild" "${BUILD_DIR}/"

STRIP_SECS=(
    -R .note.gnu.build-id
    -R .note.Linux
    -R .modinfo
    -R .gnu.linkonce.this_module
    -R __ksymtab
    -R __ksymtab_gpl
    -R __ksymtab_strings
    -R .plt
    -R .init.plt
    -R .text.ftrace_trampoline
    -R .eh_frame
    -R .comment
)
REDEF_COMMON=(
    --redefine-sym osal_createdev=compat_osal_createdev
    --redefine-sym osal_registerdevice=compat_osal_registerdevice
    --redefine-sym osal_deregisterdevice=compat_osal_deregisterdevice
    --redefine-sym osal_destroydev=compat_osal_destroydev
    --redefine-sym cmpi_get_module_func_by_id=compat_cmpi_get_module_func_by_id
    --redefine-sym cmpi_mmz_malloc_nocache=compat_cmpi_mmz_malloc_nocache
    --redefine-sym cmpi_mmz_malloc_cached=compat_cmpi_mmz_malloc_cached
    --redefine-sym cmpi_mmz_free=compat_cmpi_mmz_free
    --redefine-sym svm_smmu_power_on=compat_svm_smmu_power_on
)

objcopy "${STRIP_SECS[@]}" -R .init.text -R .exit.text \
    -N __this_module -N init_module -N cleanup_module \
    "${REDEF_COMMON[@]}" \
    --redefine-sym drv_mm_phy_2_virt=__orig_419_drv_mm_phy_2_virt \
    "${ORIG_KO_DIR}/ot_npu_device.ko" "${BUILD_DIR}/ot_npu_device_prepatch.o"

python3 "${KERN_DIR}/patch_npu_device_text.py" \
    "${BUILD_DIR}/ot_npu_device_prepatch.o" \
    "${BUILD_DIR}/ot_npu_device_payload.o_shipped" \
    "${PREEMPT_OFF}" "${COMM_OFF}"

echo "[verify] Checking objdump -d diff of ot_npu_device payload..."
(diff -u <(objdump -d "${BUILD_DIR}/ot_npu_device_prepatch.o") \
         <(objdump -d "${BUILD_DIR}/ot_npu_device_payload.o_shipped") || true) \
    | grep -E '^[+-] *[0-9a-f]+:' | tee "${BUILD_DIR}/device_patch.diff"
DIFF_LINES="$(wc -l < "${BUILD_DIR}/device_patch.diff")"
echo "[verify] Total +/- disassembly lines: ${DIFF_LINES} (expected 58 = 29 old + 29 new)"
test "${DIFF_LINES}" -eq 58

for mod in ot_npu_aicpu ot_npu_dfx ot_npu_tsfw; do
    objcopy "${STRIP_SECS[@]}" -N __this_module "${REDEF_COMMON[@]}" \
        "${ORIG_KO_DIR}/${mod}.ko" "${BUILD_DIR}/${mod}_payload.o_shipped"
done

echo "=== [4/7] Build all 5 native 6.6.86-hi3403 .ko modules via Kbuild ==="
make -C "${KDIR}" M="${BUILD_DIR}" KBUILD_MODPOST_WARN=1 modules -j"$(nproc)"

echo "=== [5/7] Install built modules to ${OUT_KO_DIR} ==="
for mod in ot_npu_66_compat ot_npu_device ot_npu_aicpu ot_npu_dfx ot_npu_tsfw; do
    cp -v "${BUILD_DIR}/${mod}.ko" "${OUT_KO_DIR}/${mod}.ko"
done

echo "=== [6/7] Build userspace MMZ ioctl compat library ==="
gcc -O2 -Wall -Wextra -shared -fPIC \
    "${USER_DIR}/aifly_dlite_mmz_compat.c" \
    -ldl -lpthread -o "${OUT_LIB_DIR}/libaifly_dlite_mmz_compat.so"
ls -lh "${OUT_LIB_DIR}/libaifly_dlite_mmz_compat.so"

echo "=== [7/7] PRE-INSMOD STATIC AUDIT ==="
REF_MOD="/lib/modules/6.6.86-hi3403/hi3403_mpp_ko/svp_npu/ot_svp_npu.ko"
[[ -f "${REF_MOD}" ]] || REF_MOD="/lib/modules/6.6.86-hi3403/hi3403_mpp_ko/ot_svp_npu.ko"
REF_THIS_MOD_SZ="$(readelf -SW "${REF_MOD}" | sed -n 's/^.*\] *//p' | awk '$1==".gnu.linkonce.this_module"{print $5}')"
echo "[audit] Reference ot_svp_npu.ko .gnu.linkonce.this_module size = 0x${REF_THIS_MOD_SZ}"

python3 - "${OUT_KO_DIR}" "${KDIR}/Module.symvers" "${REF_THIS_MOD_SZ}" <<'PYEOF'
import subprocess, sys, os

out_dir, symvers_path, ref_sz = sys.argv[1], sys.argv[2], sys.argv[3]
mods = ["ot_npu_66_compat", "ot_npu_device", "ot_npu_aicpu", "ot_npu_dfx", "ot_npu_tsfw"]

known_syms = set()
with open(symvers_path) as f:
    for l in f:
        parts = l.split()
        if len(parts) >= 2:
            known_syms.add(parts[1])

for ko in ("/lib/modules/6.6.86-hi3403/hi3403_mpp_ko/ot_osal.ko",
           "/lib/modules/6.6.86-hi3403/hi3403_mpp_ko/ot_base.ko"):
    out = subprocess.check_output(["readelf", "-p", "__ksymtab_strings", ko], text=True, errors="replace")
    for l in out.splitlines():
        if "]" in l:
            s = l.split("]", 1)[1].strip()
            if s:
                known_syms.add(s)

for m in mods:
    p = os.path.join(out_dir, f"{m}.ko")
    mi = subprocess.check_output(["modinfo", p], text=True)
    vermagic = [l for l in mi.splitlines() if l.startswith("vermagic:")][0]
    lic = [l for l in mi.splitlines() if l.startswith("license:")][0]
    secs = subprocess.check_output(["readelf", "-SW", p], text=True)
    this_mod_sz = ""
    ksym_sz = 0
    ksym_gpl_sz = 0
    for l in secs.splitlines():
        if "]" not in l:
            continue
        after = l.split("]", 1)[1].split()
        if len(after) < 5:
            continue
        sec_name, sec_size = after[0], after[4]
        if sec_name == ".gnu.linkonce.this_module":
            this_mod_sz = sec_size
        elif sec_name == "__ksymtab":
            ksym_sz = int(sec_size, 16)
        elif sec_name == "__ksymtab_gpl":
            ksym_gpl_sz = int(sec_size, 16)
    assert this_mod_sz == ref_sz, f"{m}: struct module size 0x{this_mod_sz} != ref 0x{ref_sz}!"
    assert ksym_sz % 12 == 0 and ksym_gpl_sz % 12 == 0, f"{m}: __ksymtab not 12B aligned!"

    rel = subprocess.check_output(["readelf", "-rW", p], text=True)
    in_tm = False
    tm_rels = []
    for l in rel.splitlines():
        if l.startswith("Relocation section"):
            in_tm = ".rela.gnu.linkonce.this_module" in l
        elif in_tm and "R_AARCH64_" in l:
            tm_rels.append(l.split()[-1])

    nm = subprocess.check_output(["nm", "-u", p], text=True)
    undef = [l.split()[-1] for l in nm.splitlines() if l.strip()]
    missing = [s for s in undef if s not in known_syms]

    print(f"\n[{m}.ko] {os.path.getsize(p)} B")
    print(f"  {vermagic} | {lic}")
    print(f"  this_module=0x{this_mod_sz} (MATCH) | __ksymtab={ksym_sz//12} syms (12B) | __ksymtab_gpl={ksym_gpl_sz//12} syms (12B)")
    print(f"  this_module relocs: {tm_rels}")
    assert any("init_module" in r for r in tm_rels), f"{m}: init_module NOT wired!"
    assert any("cleanup_module" in r for r in tm_rels), f"{m}: cleanup_module NOT wired!"
    print(f"  undef={len(undef)} | MISSING={missing}")
    assert not missing, f"UNRESOLVED SYMBOLS in {m}.ko: {missing}"

    exp = subprocess.check_output(["readelf", "-p", "__ksymtab_strings", p], text=True, errors="replace")
    for l in exp.splitlines():
        if "]" in l:
            s = l.split("]", 1)[1].strip()
            if s:
                known_syms.add(s)

print("\n=== ALL 5 MODULES PASSED 100% STATIC 6.6.86-hi3403 PRE-INSMOD AUDIT! ===")
PYEOF
