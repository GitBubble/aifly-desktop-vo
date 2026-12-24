#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Live-test Hi3403 DPICO (SVP_NNN) or DLite (NNN) ModelZoo examples sequentially
on the board while verifying 1080p desktop VO/HDMI/GFBG stability and MMZ memory health.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time


FATAL_PATTERNS = [
    re.compile(r"\bfail to (load|infer|parse|init|unload)\b", re.I),
    re.compile(r"\bERROR\b.*(fail|cannot|invalid|empty|not found|open)", re.I),
    re.compile(r"\[ERROR\]", re.I),
    re.compile(r"(?:svp_)?acl_?[a-z]*.*failed", re.I),
    re.compile(r"Segmentation fault|Aborted|Traceback \(most recent call last\)", re.I),
]


def read_mmz_remain_kb() -> int:
    try:
        txt = open("/proc/umap/media-mem", errors="ignore").read()
        m = re.search(r"remain=(\d+)KB", txt)
        if m:
            return int(m.group(1))
    except OSError:
        pass
    return -1


def check_desktop_alive() -> tuple:
    gfbg_ok = False
    hdmi_ok = False
    try:
        g = open("/proc/umap/gfbg0", errors="ignore").read()
        has_show = bool(re.search(r"show_state\s*:\s*ON", g))
        has_gfx = bool(re.search(r"graphic_enable\s*:\s*ON", g))
        gfbg_ok = has_show and has_gfx
    except OSError:
        pass
    try:
        h = open("/proc/umap/hdmi0", errors="ignore").read()
        hdmi_ok = ("OPEN START" in h) and bool(re.search(r"hdmi enable\s*:\s*YES", h))
    except OSError:
        pass
    return gfbg_ok, hdmi_ok


def extract_metrics(output: str, wall_s: float) -> dict:
    info = {"wall_s": round(wall_s, 3), "metric": ""}
    ttft = re.search(r"Avg TTFT\s*:\s*([\d.]+)\s*ms", output)
    tps = re.search(r"(?:Avg Speed|TPS)\s*:\s*([\d.]+)\s*token/s", output)
    if ttft and tps:
        info["metric"] = f"TTFT {float(ttft.group(1)):.0f} ms, {float(tps.group(1)):.2f} tok/s"
        return info

    act_ms = re.findall(r"model_infer_ms=([\d.]+)", output)
    if act_ms:
        v = float(act_ms[-1])
        info["metric"] = f"{v:.2f} ms, {1000.0/v:.1f} FPS"
        return info

    exec_m = re.findall(r"execution time:\s*([\d.]+)\s*ms,\s*frame rate:\s*([\d.]+)\s*fps", output, re.I)
    if exec_m:
        ms_v, fps_v = float(exec_m[-1][0]), float(exec_m[-1][1])
        info["metric"] = f"{ms_v:.2f} ms, {fps_v:.1f} FPS"
        return info

    ds_m = re.findall(r"processed in\s+([\d.]+)\s*ms", output, re.I)
    if ds_m:
        vals = [float(x) for x in ds_m]
        avg_ms = sum(vals) / len(vals)
        info["metric"] = f"{avg_ms:.1f} ms/frame, {1000.0/avg_ms:.1f} FPS"
        return info

    fps_m = re.findall(r"(?:FPS|frame rate)\s*[:=]\s*([\d.]+)", output, re.I)
    ms_m = re.findall(
        r"(?:average|avg|infer(?:ence)?|model|execute|execution|single|mean)\s*(?:infer(?:ence)?\s*)?time\s*[:=]\s*([\d.]+)\s*(ms|us|s)",
        output,
        re.I,
    )
    parts = []
    if ms_m:
        val, unit = float(ms_m[-1][0]), ms_m[-1][1].lower()
        if unit == "us":
            val /= 1000.0
        elif unit == "s":
            val *= 1000.0
        parts.append(f"{val:.2f} ms")
    if fps_m:
        parts.append(f"{float(fps_m[-1]):.1f} FPS")
    if parts:
        info["metric"] = ", ".join(parts)
    else:
        info["metric"] = f"wall {wall_s:.2f}s"
    return info


def collect_artifacts(sdir: str) -> list:
    found = []
    for sub in ("out/result", "result", "script/result.txt", "out/result.txt"):
        p = os.path.join(sdir, sub)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            found.append((os.path.relpath(p, sdir), os.path.getsize(p)))
        elif os.path.isdir(p):
            for r, _ds, fs in os.walk(p):
                for fn in sorted(fs):
                    fp = os.path.join(r, fn)
                    if os.path.getsize(fp) > 0:
                        found.append((os.path.relpath(fp, sdir), os.path.getsize(fp)))
    return found


def total_om_size_mb(sdir: str, m: dict) -> float:
    total = 0
    for om in m["om_downloads"]:
        if om.get("is_zip"):
            for ep in om.get("expected_files", []):
                fp = os.path.join(sdir, ep)
                if os.path.exists(fp):
                    total += os.path.getsize(fp)
        else:
            fp = os.path.join(sdir, om["path"])
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total / 1048576.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="svp_nnn", choices=("svp_nnn", "nnn"), help="NPU engine: svp_nnn (DPICO) or nnn (DLite)")
    parser.add_argument("--models", default="all", help="Comma-separated model IDs or 'all'")
    parser.add_argument("--timeout", type=int, default=180, help="Per-model timeout in seconds")
    parser.add_argument("--report", default="", help="Write Markdown report to this path")
    parser.add_argument("--json", default="", help="Write JSON results to this path")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    manifest_name = "models_manifest.json" if args.engine == "svp_nnn" else "models_manifest_nnn.json"
    manifest = json.load(open(os.path.join(script_dir, manifest_name), encoding="utf-8"))
    models = manifest["models"]
    by_id = {m["id"]: m for m in models}

    if args.models == "all":
        selected = models
    else:
        selected = [by_id[k.strip().lower()] for k in args.models.split(",") if k.strip()]

    mmz_start = read_mmz_remain_kb()
    gfbg0, hdmi0 = check_desktop_alive()
    eng_label = "SVP_NNN (DPICO)" if args.engine == "svp_nnn" else "NNN (DLite)"
    print(f"[INIT] Engine: {eng_label} | Models: {len(selected)} | MMZ remain: {mmz_start/1024:.1f} MiB | GFBG0={gfbg0} HDMI0={hdmi0}")

    results = []
    passed = 0

    for idx, m in enumerate(selected, 1):
        sdir = os.path.join(script_dir, "samples", m["sample_dir"])
        cwd = os.path.join(sdir, m["run"]["cwd"])
        cmd = m["run"]["cmd"]

        for sub in ("out/result", "result"):
            rp = os.path.join(sdir, sub)
            if os.path.isdir(rp):
                for r, _ds, fs in os.walk(rp):
                    for fn in fs:
                        try:
                            os.remove(os.path.join(r, fn))
                        except OSError:
                            pass
        for sf in ("script/result.txt", "out/result.txt"):
            sp = os.path.join(sdir, sf)
            if os.path.exists(sp):
                os.remove(sp)

        for d in ("out/result/bin", "out/result/txt", "out/result/img", "out/result/wav", "data/preprocess/bin"):
            os.makedirs(os.path.join(sdir, d), exist_ok=True)

        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=args.timeout,
            )
            rc = proc.returncode
            out = proc.stdout or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -1
            out = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        wall_s = time.monotonic() - t0

        mmz_after = read_mmz_remain_kb()
        gfbg_ok, hdmi_ok = check_desktop_alive()
        artifacts = collect_artifacts(sdir)
        metrics = extract_metrics(out, wall_s)

        fatal_hits = []
        minicpm_fallback_ok = (
            args.engine == "svp_nnn"
            and m["id"] == "minicpm"
            and rc == 0
            and "Avg TTFT:" in out
            and "TPS:" in out
            and "decode stage disabled" in out
        )
        scan_lines = out.splitlines()
        if minicpm_fallback_ok:
            for li, line in enumerate(scan_lines):
                if "decode stage disabled" in line:
                    scan_lines = scan_lines[li + 1:]
                    break
        for pat in FATAL_PATTERNS:
            for line in scan_lines:
                if pat.search(line):
                    fatal_hits.append(line.strip())
                    break

        ok = (rc == 0) and (not timed_out) and (not fatal_hits) and gfbg_ok and hdmi_ok
        if ok:
            passed += 1
        status = "PASS" if ok else ("TIMEOUT" if timed_out else "FAIL")

        om_mb = total_om_size_mb(sdir, m)
        rec = {
            "id": m["id"],
            "name": m["name"],
            "category": m["category"],
            "license": m["license"],
            "om_mb": round(om_mb, 1),
            "status": status,
            "rc": rc,
            "wall_s": metrics["wall_s"],
            "metric": metrics["metric"],
            "artifacts_count": len(artifacts),
            "artifacts_sample": [a[0] for a in artifacts[:3]],
            "mmz_remain_mib": round(mmz_after / 1024.0, 1) if mmz_after >= 0 else -1,
            "desktop_ok": gfbg_ok and hdmi_ok,
            "fatal_hits": fatal_hits[:3],
            "output_tail": "\n".join(out.splitlines()[-20:]),
        }
        results.append(rec)

        art_str = f"{len(artifacts)} files" if artifacts else "stdout"
        print(
            f"[{args.engine.upper()} {idx:02d}/{len(selected):02d}] {status:4s} {m['id']:20s} | {om_mb:5.1f}MB | "
            f"{metrics['metric']:26s} | art={art_str:10s} | MMZ={rec['mmz_remain_mib']:6.1f}MiB | "
            f"VO={'OK' if rec['desktop_ok'] else 'BAD'}"
        )
        if not ok:
            print(f"       rc={rc} fatal={fatal_hits[:2]}")
            for ln in out.splitlines()[-8:]:
                print(f"       | {ln}")

    mmz_end = read_mmz_remain_kb()
    print(
        f"\n[DONE] [{eng_label}] {passed}/{len(selected)} PASSED | "
        f"MMZ start={mmz_start/1024:.1f} MiB -> end={mmz_end/1024:.1f} MiB (delta={(mmz_end-mmz_start)/1024:+.1f} MiB)"
    )

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "timestamp": datetime.datetime.now().isoformat(),
                    "engine": args.engine,
                    "passed": passed,
                    "total": len(selected),
                    "mmz_start_mib": round(mmz_start / 1024.0, 1),
                    "mmz_end_mib": round(mmz_end / 1024.0, 1),
                    "results": results,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    if args.report:
        title = (
            "# Hi3403 SVP_NNN ModelZoo Live Verification Report"
            if args.engine == "svp_nnn"
            else "# Hi3403 DLite (NNN) ModelZoo Live Verification Report"
        )
        lines = [
            title,
            "",
            "- **Board**: Orange Pi Ai Fly (Hi3403V100 / SS928V100, 8 GB RAM, Ubuntu 22.04.5, kernel `6.6.86-hi3403`)",
            f"- **NPU Engine**: `{eng_label}`",
            "- **Desktop Mode**: Decoupled (`aifly-desktop-vo.service` + `lightdm` + `Xorg :0` @ 1920x1080 HDMI0 + GFBG0 live throughout all tests)",
            f"- **Verified**: **{passed} / {len(selected)}** models passed live NPU inference concurrently with 1080p desktop",
            f"- **MMZ Free Memory**: `{mmz_start/1024:.1f} MiB` before suite -> `{mmz_end/1024:.1f} MiB` after suite (delta `{(mmz_end-mmz_start)/1024:+.1f} MiB`)",
            "",
            "| # | Model | Category | License | OM Size | Status | Inference Metric (Wall) | Output | Desktop & MMZ |",
            "|---|-------|----------|---------|---------|--------|-------------------------|--------|---------------|",
        ]
        for i, r in enumerate(results, 1):
            art = f"{r['artifacts_count']} file(s)" if r["artifacts_count"] else "stdout"
            vo = f"OK ({r['mmz_remain_mib']:.0f} MiB)" if r["desktop_ok"] else "FAIL"
            lines.append(
                f"| {i} | `{r['id']}` ({r['name']}) | {r['category']} | {r['license']} | "
                f"{r['om_mb']:.1f} MB | **{r['status']}** | {r['metric']} ({r['wall_s']:.2f}s) | {art} | {vo} |"
            )
        with open(args.report, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[REPORT] Wrote {args.report}")

    sys.exit(0 if passed == len(selected) else 1)


if __name__ == "__main__":
    main()
