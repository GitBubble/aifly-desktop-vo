#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec python3 - "${SCRIPT_DIR}" "$@" << 'PYEOF'
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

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

if engine not in ("svp_nnn", "nnn", "all"):
    print(f"[ERROR] Invalid --engine '{engine}'. Expected svp_nnn, nnn, or all.", file=sys.stderr)
    sys.exit(1)

if not args or args[0] in ("-h", "--help"):
    print("Usage:")
    print("  ./download_models.sh [--engine svp_nnn|nnn|all] --list")
    print("  ./download_models.sh [--engine svp_nnn|nnn|all] all")
    print("  ./download_models.sh [--engine svp_nnn|nnn|all] <id1> [id2 ...]")
    print("Defaults to --engine svp_nnn (48 DPICO PICO models); use --engine nnn for 43 DLite IMOD models.")
    sys.exit(0)

engines_to_run = ["svp_nnn", "nnn"] if engine == "all" else [engine]

hf_mirror = os.environ.get("HF_MIRROR", "https://hf-mirror.com").rstrip("/")


def rewrite_url(url: str) -> str:
    if url.startswith("https://hf-mirror.com") and hf_mirror != "https://hf-mirror.com":
        return hf_mirror + url[len("https://hf-mirror.com"):]
    return url


def check_magic(path: str, expected_magic: bytes) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == expected_magic
    except OSError:
        return False


def download_file(url: str, dest: str, fallback_url: str = "") -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    urls = [rewrite_url(url)]
    if fallback_url:
        urls.append(fallback_url)
    last_err = None
    for u in urls:
        cmd = ["curl", "-fSL", "--retry", "3", "--retry-delay", "2", "-C", "-", "-o", tmp, u]
        res = subprocess.run(cmd)
        if res.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            os.replace(tmp, dest)
            return
        last_err = f"curl exited {res.returncode} for {u}"
    raise RuntimeError(f"Download failed for {dest}: {last_err}")


def extract_zip(zip_path: str, target_dir: str) -> None:
    os.makedirs(target_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            base = os.path.basename(info.filename)
            if not base or base.startswith("."):
                continue
            out_path = os.path.join(target_dir, base)
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)


overall_bad = []
for eng in engines_to_run:
    manifest_file = "models_manifest.json" if eng == "svp_nnn" else "models_manifest_nnn.json"
    expected_magic = b"PICO" if eng == "svp_nnn" else b"IMOD"
    magic_str = expected_magic.decode("ascii")
    manifest_path = os.path.join(script_dir, manifest_file)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    models = manifest["models"]
    by_id = {m["id"]: m for m in models}

    if args[0] == "--list":
        print(f"Supported Hi3403 {eng.upper()} ({magic_str}) models ({len(models)}):")
        for m in models:
            print(f"  {m['id']:20s} [{m['category']:16s}] ({m['license']:10s}) {m['name']}")
        if len(engines_to_run) > 1:
            print()
        continue

    if args == ["all"]:
        selected = models
    else:
        selected = []
        for a in args:
            key = a.lower()
            if key not in by_id:
                if engine == "all":
                    print(f"[SKIP] {a} not available on {eng.upper()}")
                    continue
                print(f"[ERROR] Unknown {eng.upper()} model id: {a}. Run --engine {eng} --list.", file=sys.stderr)
                sys.exit(1)
            selected.append(by_id[key])

    ok_oms = 0
    bad_oms = []

    for idx, m in enumerate(selected, 1):
        sdir = os.path.join(script_dir, "samples", m["sample_dir"])
        print(f"[{eng.upper()} {idx:02d}/{len(selected):02d}] {m['id']} ({m['name']})")

        for om in m["om_downloads"]:
            if om.get("is_zip"):
                expected = [os.path.join(sdir, p) for p in om.get("expected_files", [])]
                if expected and all(os.path.exists(p) and check_magic(p, expected_magic) for p in expected):
                    print(f"  [SKIP] Already extracted ({len(expected)} {magic_str} OMs)")
                    ok_oms += len(expected)
                    continue
                target_dir = os.path.join(sdir, om["path"])
                with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
                    tmp_zip = tf.name
                try:
                    print(f"  [GET ] {om['url']} (zip)")
                    download_file(om["url"], tmp_zip)
                    extract_zip(tmp_zip, target_dir)
                finally:
                    if os.path.exists(tmp_zip):
                        os.remove(tmp_zip)
                for p in expected:
                    if check_magic(p, expected_magic):
                        print(f"  [OK  ] {magic_str} verified: {os.path.relpath(p, sdir)} ({os.path.getsize(p)/1048576:.1f} MB)")
                        ok_oms += 1
                    else:
                        print(f"  [FAIL] Missing or non-{magic_str}: {p}", file=sys.stderr)
                        bad_oms.append((eng, m["id"], p))
            else:
                dest = os.path.join(sdir, om["path"])
                if os.path.exists(dest) and os.path.getsize(dest) > 1024 and check_magic(dest, expected_magic):
                    print(f"  [SKIP] {om['path']} ({os.path.getsize(dest)/1048576:.1f} MB, {magic_str})")
                    ok_oms += 1
                    continue
                print(f"  [GET ] {om['path']} <- {om['url']}")
                download_file(om["url"], dest)
                if check_magic(dest, expected_magic):
                    print(f"  [OK  ] {magic_str} verified: {om['path']} ({os.path.getsize(dest)/1048576:.1f} MB)")
                    ok_oms += 1
                else:
                    with open(dest, "rb") as f:
                        magic = f.read(8)
                    print(f"  [WARN] Non-{magic_str} magic {magic!r} for {dest}", file=sys.stderr)
                    bad_oms.append((eng, m["id"], dest))

        for aux in m.get("aux_downloads", []):
            if aux.get("is_zip"):
                expected = os.path.join(sdir, aux["expected_file"])
                if os.path.exists(expected) and os.path.getsize(expected) > 0:
                    print(f"  [SKIP] {aux['expected_file']}")
                    continue
                target_dir = os.path.join(sdir, aux["path"])
                with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
                    tmp_zip = tf.name
                try:
                    print(f"  [GET ] {aux['url']} (zip)")
                    download_file(aux["url"], tmp_zip, aux.get("fallback_url", ""))
                    extract_zip(tmp_zip, target_dir)
                finally:
                    if os.path.exists(tmp_zip):
                        os.remove(tmp_zip)
                if not os.path.exists(expected):
                    raise RuntimeError(f"Expected extracted file missing: {expected}")
                print(f"  [OK  ] Extracted {aux['expected_file']} ({os.path.getsize(expected)/1024:.1f} KB)")
            else:
                dest = os.path.join(sdir, aux["path"])
                if os.path.exists(dest) and os.path.getsize(dest) > 0:
                    print(f"  [SKIP] {aux['path']}")
                    continue
                print(f"  [GET ] {aux['path']}")
                download_file(aux["url"], dest, aux.get("fallback_url", ""))
                print(f"  [OK  ] {aux['path']} ({os.path.getsize(dest)/1048576:.2f} MB)")

    print(f"\n[{eng.upper()}] Summary: {ok_oms} {magic_str} OM files ready, {len(bad_oms)} non-{magic_str}/missing.")
    overall_bad.extend(bad_oms)

if args[0] == "--list":
    sys.exit(0)

if overall_bad:
    for eng, mid, p in overall_bad:
        print(f"  BAD [{eng.upper()}]: {mid} -> {p}", file=sys.stderr)
    sys.exit(2)
PYEOF
