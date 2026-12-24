#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Deterministic ELF64 AArch64 .text patcher for EulerPi 4.19.90 ot_npu_device.ko
to adapt its 15 SP_EL0 direct struct offsets to Linux 6.6.86-hi3403:

  - 14 inline spin_lock_bh sites:
      ldr wM, [xN, #0x10]  ->  ldr wM, [xN, #PREEMPT_OFF]   (0x08 on 6.6.86)
      str wM, [xN, #0x10]  ->  str wM, [xN, #PREEMPT_OFF]   (0x08 on 6.6.86)
  - 1 npu_dev_release current->comm site (0x350):
      add x5, x21, #0x660  ->  add x5, x21, #COMM_OFF       (exact 6.6.86 offset)

Fails loudly if ANY instruction byte does not match expected 4.19.90 encoding,
or if any unexpected `mrs ..., SP_EL0` exists anywhere in .text.
"""

import struct
import sys

SPIN_LOCK_BH_SITES = [
    0x0ef0, 0x1370, 0x1664, 0x19a0, 0x1c64, 0x1fb4, 0x235c,
    0x3190, 0x338c, 0x36f8, 0x3cf4, 0x3ea4, 0x4408, 0x47dc,
]
COMM_MRS_SITE = 0x0324
COMM_ADD_SITE = 0x0350


def find_text_section(buf: bytes):
    assert buf[:4] == b"\x7fELF", "Not an ELF file"
    assert buf[4] == 2 and buf[5] == 1, "Expected ELF64 little-endian"
    e_shoff = struct.unpack_from("<Q", buf, 0x28)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 0x3A)
    shstr_off = struct.unpack_from("<Q", buf, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    shstr_sz = struct.unpack_from("<Q", buf, e_shoff + e_shstrndx * e_shentsize + 32)[0]
    shstr = buf[shstr_off : shstr_off + shstr_sz]
    for i in range(e_shnum):
        ent = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", buf, ent)[0]
        name = shstr[sh_name:].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        if name == ".text":
            sh_off, sh_sz = struct.unpack_from("<QQ", buf, ent + 24)
            return sh_off, sh_sz
    raise RuntimeError(".text section not found")


def main():
    if len(sys.argv) != 5:
        print(f"Usage: {sys.argv[0]} <in.o> <out.o> <preempt_off> <comm_off>", file=sys.stderr)
        sys.exit(2)

    in_path, out_path = sys.argv[1], sys.argv[2]
    preempt_off = int(sys.argv[3], 0)
    comm_off = int(sys.argv[4], 0)

    assert preempt_off % 4 == 0 and 0 <= preempt_off < 0x1000, f"Invalid preempt_off={preempt_off}"
    assert 0 < comm_off < 0x1000, f"comm_off={hex(comm_off)} out of 12-bit ADD imm range!"

    raw = bytearray(open(in_path, "rb").read())
    text_off, text_sz = find_text_section(raw)
    print(f"[patch] .text at file offset 0x{text_off:x}, size 0x{text_sz:x}")

    # 1. Exhaustively scan ENTIRE .text for ALL `mrs xN, SP_EL0` (0xd5384100..0xd538411f)
    found_sp_el0 = []
    for rel in range(0, text_sz, 4):
        insn = struct.unpack_from("<I", raw, text_off + rel)[0]
        if (insn & 0xFFFFFFE0) == 0xD5384100:
            found_sp_el0.append((rel, insn & 0x1F))

    expected_sites = sorted([COMM_MRS_SITE] + SPIN_LOCK_BH_SITES)
    found_addrs = [a for a, _ in found_sp_el0]
    assert found_addrs == expected_sites, (
        f"SP_EL0 sites mismatch!\n  found   : {[hex(x) for x in found_addrs]}\n"
        f"  expected: {[hex(x) for x in expected_sites]}"
    )
    print(f"[patch] Verified all {len(found_addrs)} SP_EL0 sites exhaustively (0 unexpected).")

    patched_words = 0

    # 2. Patch 14 inline spin_lock_bh sites: [xN, #0x10] -> [xN, #preempt_off]
    old_imm12 = 0x10 >> 2
    new_imm12 = preempt_off >> 2
    for site in SPIN_LOCK_BH_SITES:
        mrs = struct.unpack_from("<I", raw, text_off + site)[0]
        rn = mrs & 0x1F
        ldr_pos = None
        str_pos = None
        add_ok = False
        rt = None
        for delta in range(4, 24, 4):
            w = struct.unpack_from("<I", raw, text_off + site + delta)[0]
            # LDR Wt, [Xn, #0x10]: 0xb9400000 | (imm12 << 10) | (rn << 5) | rt
            if (w & 0xFFFFFFE0) == (0xB9400000 | (old_imm12 << 10) | (rn << 5)) and ldr_pos is None:
                ldr_pos = site + delta
                rt = w & 0x1F
            # ADD Wt, Wt, #0x200: 0x11080000 | (rt << 5) | rt
            elif rt is not None and w == (0x11080000 | (rt << 5) | rt):
                add_ok = True
            # STR Wt, [Xn, #0x10]: 0xb9000000 | (imm12 << 10) | (rn << 5) | rt
            elif rt is not None and w == (0xB9000000 | (old_imm12 << 10) | (rn << 5) | rt):
                str_pos = site + delta
                break
        assert ldr_pos is not None and add_ok and str_pos is not None, (
            f"Failed to match spin_lock_bh pattern at 0x{site:x}: "
            f"ldr={ldr_pos} add={add_ok} str={str_pos}"
        )
        new_ldr = 0xB9400000 | (new_imm12 << 10) | (rn << 5) | rt
        new_str = 0xB9000000 | (new_imm12 << 10) | (rn << 5) | rt
        struct.pack_into("<I", raw, text_off + ldr_pos, new_ldr)
        struct.pack_into("<I", raw, text_off + str_pos, new_str)
        patched_words += 2
        print(f"  [spin_lock_bh @ 0x{site:04x}] x{rn}/w{rt}: ldr@0x{ldr_pos:04x} & str@0x{str_pos:04x} #0x10 -> #0x{preempt_off:x}")

    # 3. Patch npu_dev_release current->comm @ 0x350: add x5, x21, #0x660 -> #comm_off
    mrs_comm = struct.unpack_from("<I", raw, text_off + COMM_MRS_SITE)[0]
    add_comm = struct.unpack_from("<I", raw, text_off + COMM_ADD_SITE)[0]
    assert mrs_comm == 0xD5384115, f"Unexpected insn at 0x{COMM_MRS_SITE:x}: 0x{mrs_comm:08x}"
    assert add_comm == 0x911982A5, f"Unexpected insn at 0x{COMM_ADD_SITE:x}: 0x{add_comm:08x}"
    new_add_comm = 0x910002A5 | ((comm_off & 0xFFF) << 10)
    struct.pack_into("<I", raw, text_off + COMM_ADD_SITE, new_add_comm)
    patched_words += 1
    print(f"  [npu_dev_release @ 0x{COMM_ADD_SITE:04x}] add x5, x21, #0x660 -> #0x{comm_off:x} (0x{add_comm:08x} -> 0x{new_add_comm:08x})")

    assert patched_words == 29, f"Expected 29 patched words, got {patched_words}"
    with open(out_path, "wb") as f:
        f.write(raw)
    print(f"[patch] SUCCESS: wrote {out_path} ({patched_words} words patched, 0 other bytes touched).")


if __name__ == "__main__":
    main()
