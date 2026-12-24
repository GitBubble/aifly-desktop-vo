#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec python3 - "${SCRIPT_DIR}" "$@" << 'PYEOF'
import json
import os
import subprocess
import sys
import time

script_dir = sys.argv[1]
raw_args = sys.argv[2:]

engine = "svp_nnn"
args = []
i = 0
while i < len(raw_args):
    if raw_args[i] == "--engine" and i + 1 < len(raw_args):
        engine = raw_args[i + 1].lower()
        i += 2
    else:
        args.append(raw_args[i])
        i += 1

if engine not in ("svp_nnn", "nnn"):
    print(f"[ERROR] Invalid --engine '{engine}'. Expected svp_nnn or nnn.", file=sys.stderr)
    sys.exit(1)

manifest_path = os.path.join(script_dir, "models_manifest.json" if engine == "svp_nnn" else "models_manifest_nnn.json")
with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

models = manifest["models"]
by_id = {m["id"]: m for m in models}

if not args or args[0] in ("-h", "--help"):
    print("Usage:")
    print("  ./run_examples.sh [--engine svp_nnn|nnn] --list")
    print("  ./run_examples.sh [--engine svp_nnn|nnn] all")
    print("  ./run_examples.sh [--engine svp_nnn|nnn] <id1> [id2 ...]")
    print("Defaults to --engine svp_nnn (DPICO, 48 models); use --engine nnn for DLite (43 models).")
    sys.exit(0)

if args[0] == "--list":
    for m in models:
        print(f"  {m['id']:20s} [{m['category']:16s}] {m['name']}")
    sys.exit(0)

if args == ["all"]:
    selected = models
else:
    selected = []
    for a in args:
        k = a.lower()
        if k not in by_id:
            print(f"[ERROR] Unknown {engine.upper()} model id: {a}", file=sys.stderr)
            sys.exit(1)
        selected.append(by_id[k])

passed = 0
failed = []
for idx, m in enumerate(selected, 1):
    sdir = os.path.join(script_dir, "samples", m["sample_dir"])
    cwd = os.path.join(sdir, m["run"]["cwd"])
    cmd = m["run"]["cmd"]
    os.makedirs(os.path.join(sdir, "out", "result", "bin"), exist_ok=True)
    os.makedirs(os.path.join(sdir, "out", "result", "txt"), exist_ok=True)
    os.makedirs(os.path.join(sdir, "out", "result", "img"), exist_ok=True)
    os.makedirs(os.path.join(sdir, "out", "result", "wav"), exist_ok=True)
    os.makedirs(os.path.join(sdir, "data", "preprocess", "bin"), exist_ok=True)
    print(f"\n=== [{engine.upper()} {idx:02d}/{len(selected):02d}] {m['id']} ({m['name']}) ===")
    print(f"  cwd: {cwd}")
    print(f"  cmd: {' '.join(cmd)}")
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=cwd)
    dt = time.monotonic() - t0
    if res.returncode == 0:
        print(f"  [PASS] {m['id']} in {dt:.2f}s")
        passed += 1
    else:
        print(f"  [FAIL] {m['id']} exited {res.returncode} in {dt:.2f}s", file=sys.stderr)
        failed.append((m["id"], res.returncode))

print(f"\n=== [{engine.upper()}] Summary: {passed}/{len(selected)} passed ===")
if failed:
    for mid, rc in failed:
        print(f"  FAIL: {mid} (rc={rc})", file=sys.stderr)
    sys.exit(1)
PYEOF
