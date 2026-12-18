#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${SCRIPT_DIR}/models_manifest.json"

exec python3 - "${SCRIPT_DIR}" "${MANIFEST}" "$@" << 'PYEOF'
import json
import os
import subprocess
import sys
import time

script_dir = sys.argv[1]
manifest_path = sys.argv[2]
args = sys.argv[3:]

with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

models = manifest["models"]
by_id = {m["id"]: m for m in models}

if not args or args[0] in ("-h", "--help"):
    print("Usage:")
    print("  ./run_examples.sh --list              # List all 48 supported Hi3403 SVP_NNN models")
    print("  ./run_examples.sh all                 # Run all 48 examples sequentially")
    print("  ./run_examples.sh <id1> [id2 ...]     # Run selected examples (e.g. fastspeech2 minicpm yolov8s)")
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
            print(f"[ERROR] Unknown model id: {a}", file=sys.stderr)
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
    print(f"\n=== [{idx:02d}/{len(selected):02d}] {m['id']} ({m['name']}) ===")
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

print(f"\n=== Summary: {passed}/{len(selected)} passed ===")
if failed:
    for mid, rc in failed:
        print(f"  FAIL: {mid} (rc={rc})", file=sys.stderr)
    sys.exit(1)
PYEOF
