#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${SCRIPT_DIR}/models_manifest.json"

exec python3 - "${SCRIPT_DIR}" "${MANIFEST}" "$@" << 'PYEOF'
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

script_dir = sys.argv[1]
manifest_path = sys.argv[2]
args = sys.argv[3:]

with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

models = manifest["models"]
by_id = {m["id"]: m for m in models}

if not args or args[0] in ("-h", "--help"):
    print("Usage:")
    print("  ./download_models.sh --list                 # List all 48 supported Hi3403 SVP_NNN models")
    print("  ./download_models.sh all                    # Download all 48 models (~2.2 GB total)")
    print("  ./download_models.sh <id1> [id2 ...]        # Download selected models (e.g. resnet50 yolov8s minicpm)")
    sys.exit(0)

if args[0] == "--list":
    print(f"Supported Hi3403 SVP_NNN models ({len(models)}):")
    for m in models:
        print(f"  {m['id']:20s} [{m['category']:16s}] ({m['license']:10s}) {m['name']}")
    sys.exit(0)

if args == ["all"]:
    selected = models
else:
    selected = []
    for a in args:
        key = a.lower()
        if key not in by_id:
            print(f"[ERROR] Unknown model id: {a}. Run --list to see valid IDs.", file=sys.stderr)
            sys.exit(1)
        selected.append(by_id[key])

hf_mirror = os.environ.get("HF_MIRROR", "https://hf-mirror.com").rstrip("/")


def rewrite_url(url: str) -> str:
    if url.startswith("https://hf-mirror.com") and hf_mirror != "https://hf-mirror.com":
        return hf_mirror + url[len("https://hf-mirror.com"):]
    return url


def check_pico(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"PICO"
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


ok_oms = 0
bad_oms = []

for idx, m in enumerate(selected, 1):
    sdir = os.path.join(script_dir, "samples", m["sample_dir"])
    print(f"[{idx:02d}/{len(selected):02d}] {m['id']} ({m['name']})")

    for om in m["om_downloads"]:
        if om.get("is_zip"):
            expected = [os.path.join(sdir, p) for p in om.get("expected_files", [])]
            if expected and all(os.path.exists(p) and check_pico(p) for p in expected):
                print(f"  [SKIP] Already extracted ({len(expected)} PICO OMs)")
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
                if check_pico(p):
                    print(f"  [OK  ] PICO verified: {os.path.relpath(p, sdir)} ({os.path.getsize(p)/1048576:.1f} MB)")
                    ok_oms += 1
                else:
                    print(f"  [FAIL] Missing or non-PICO: {p}", file=sys.stderr)
                    bad_oms.append((m["id"], p))
        else:
            dest = os.path.join(sdir, om["path"])
            if os.path.exists(dest) and os.path.getsize(dest) > 1024 and check_pico(dest):
                print(f"  [SKIP] {om['path']} ({os.path.getsize(dest)/1048576:.1f} MB, PICO)")
                ok_oms += 1
                continue
            print(f"  [GET ] {om['path']} <- {om['url']}")
            download_file(om["url"], dest)
            if check_pico(dest):
                print(f"  [OK  ] PICO verified: {om['path']} ({os.path.getsize(dest)/1048576:.1f} MB)")
                ok_oms += 1
            else:
                with open(dest, "rb") as f:
                    magic = f.read(8)
                print(f"  [WARN] Non-PICO magic {magic!r} for {dest}", file=sys.stderr)
                bad_oms.append((m["id"], dest))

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

print(f"\nSummary: {ok_oms} PICO OM files ready, {len(bad_oms)} non-PICO/missing.")
if bad_oms:
    for mid, p in bad_oms:
        print(f"  BAD: {mid} -> {p}", file=sys.stderr)
    sys.exit(2)
PYEOF
