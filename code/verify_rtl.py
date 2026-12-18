#!/usr/bin/env python3
"""
Deterministic WSL Icarus Verilog 12.0 simulation and Yosys 0.52 generic + Xilinx
7-series (xc7) synthesis harness for ResidentBinStreamTile (resident_plan_tile.sv),
t4_horner_tile (t4_horner_tile.sv), and bf16_round_exact (bf16_round_exact.sv).

Produces rtl_synthesis_receipt.json and asserts:
  - 0 simulation failures across ACC_W in {64, 128, 576} (both ResidentBinStreamTile and t4_horner_tile)
    + IEEE-754 RNE formatter checks
  - 0 DSP48E1 multiplier primitives across all synthesized targets
  - 0 RAMB18E1 / RAMB36E1 block-RAM primitives across all synthesized targets
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPT_PATH = HERE / "rtl_synthesis_receipt.json"

SV_FILES = [
    "resident_plan_tile.sv",
    "t4_horner_tile.sv",
    "bf16_round_exact.sv",
    "tb_resident_plan_tile.sv",
    "tb_t4_horner_tile.sv",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def win_to_wsl_path(path: Path) -> str:
    resolved = str(path.resolve())
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", resolved)
    if not m:
        raise ValueError(f"Cannot convert path to WSL mount path: {resolved}")
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def run_wsl(cmd: str, timeout_s: int = 240) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["wsl", "-d", "Debian", "--", "sh", "-lc", cmd],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"WSL command failed (rc={proc.returncode}): {cmd}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def query_tool_versions() -> dict[str, str]:
    iv = run_wsl("iverilog -V").stdout.splitlines()[0].strip()
    vvp_proc = subprocess.run(
        ["wsl", "-d", "Debian", "--", "sh", "-lc", "vvp -V"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    vvp_lines = [
        ln.strip()
        for ln in (vvp_proc.stdout + "\n" + vvp_proc.stderr).splitlines()
        if "Icarus Verilog runtime version" in ln
    ]
    vvp_ver = vvp_lines[0] if vvp_lines else vvp_proc.stdout.splitlines()[0].strip()
    yo = run_wsl("yosys -V").stdout.splitlines()[0].strip()
    return {
        "iverilog_version": iv,
        "vvp_version": vvp_ver,
        "yosys_version": yo,
    }


def extract_stat_json(stdout: str) -> dict[str, Any]:
    """Extract the JSON object emitted by Yosys `stat -json`."""
    marker = stdout.find('{\n   "creator":')
    if marker < 0:
        marker = stdout.find('{"creator":')
    if marker < 0:
        raise ValueError(f"Could not locate Yosys stat -json block in output:\n{stdout[-2000:]}")
    depth = 0
    end_idx = -1
    in_str = False
    esc = False
    for idx in range(marker, len(stdout)):
        ch = stdout[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = idx + 1
                break
    if end_idx < 0:
        raise ValueError("Unterminated JSON block in Yosys stat output")
    return json.loads(stdout[marker:end_idx])


def summarize_xc7_primitives(stat_obj: dict[str, Any]) -> dict[str, Any]:
    design = stat_obj.get("design", {})
    by_type: dict[str, int] = {
        str(k): int(v) for k, v in sorted(design.get("num_cells_by_type", {}).items())
    }
    dsp_count = sum(v for k, v in by_type.items() if k.startswith("DSP48"))
    ramb18_count = by_type.get("RAMB18E1", 0)
    ramb36_count = by_type.get("RAMB36E1", 0)
    lut_breakdown = {
        f"LUT{i}": by_type.get(f"LUT{i}", 0)
        for i in range(1, 7)
        if by_type.get(f"LUT{i}", 0) > 0
    }
    lut_total = sum(by_type.get(f"LUT{i}", 0) for i in range(1, 7))
    ff_types = ("FDRE", "FDSE", "FDCE", "FDPE")
    ff_breakdown = {k: by_type[k] for k in ff_types if by_type.get(k, 0) > 0}
    ff_total = sum(by_type.get(k, 0) for k in ff_types)
    carry4_count = by_type.get("CARRY4", 0)
    muxf7_count = by_type.get("MUXF7", 0)
    muxf8_count = by_type.get("MUXF8", 0)

    if dsp_count != 0:
        raise AssertionError(f"Expected 0 DSP48E1 blocks, found {dsp_count}: {by_type}")
    if ramb18_count != 0 or ramb36_count != 0:
        raise AssertionError(
            f"Expected 0 BRAM primitives, found RAMB18E1={ramb18_count}, RAMB36E1={ramb36_count}"
        )

    return {
        "total_cells": int(design.get("num_cells", 0)),
        "total_wires": int(design.get("num_wires", 0)),
        "total_wire_bits": int(design.get("num_wire_bits", 0)),
        "DSP48E1": dsp_count,
        "RAMB18E1": ramb18_count,
        "RAMB36E1": ramb36_count,
        "lut_total": lut_total,
        "lut_breakdown": lut_breakdown,
        "ff_total": ff_total,
        "ff_breakdown": ff_breakdown,
        "CARRY4": carry4_count,
        "MUXF7": muxf7_count,
        "MUXF8": muxf8_count,
        "cells_by_type": by_type,
    }


def summarize_generic_stat(stat_obj: dict[str, Any]) -> dict[str, Any]:
    design = stat_obj.get("design", {})
    by_type: dict[str, int] = {
        str(k): int(v) for k, v in sorted(design.get("num_cells_by_type", {}).items())
    }
    mul_cells = sum(v for k, v in by_type.items() if "mul" in k.lower())
    mem_cells = sum(v for k, v in by_type.items() if "mem" in k.lower())
    if mul_cells != 0:
        raise AssertionError(f"Expected 0 multiplier cells in generic synthesis, found {mul_cells}: {by_type}")
    if mem_cells != 0:
        raise AssertionError(f"Expected 0 memory cells in generic synthesis, found {mem_cells}: {by_type}")
    return {
        "total_cells": int(design.get("num_cells", 0)),
        "total_wires": int(design.get("num_wires", 0)),
        "total_wire_bits": int(design.get("num_wire_bits", 0)),
        "multiplier_cells": mul_cells,
        "memory_cells": mem_cells,
        "cells_by_type": by_type,
    }


def sanitize_compiler_output(raw: str, wsl_code_dir: str, wsl_tmp_dir: str) -> str:
    """Strip host/WSL directory prefixes so receipts never contain local machine paths."""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    for prefix in (
        f"{wsl_tmp_dir}/",
        f"{wsl_code_dir}/",
        str(HERE.resolve()).replace("\\", "/") + "/",
        str(HERE.resolve()) + "\\",
    ):
        cleaned = cleaned.replace(prefix, "")
    cleaned = re.sub(
        r"(?:/mnt/[a-zA-Z]|[A-Za-z]:)[/\\][^\r\n:]*?[/\\]([^/\\\r\n:]+\.(?:sv|v|ys|vvp))",
        r"\1",
        cleaned,
    )
    return cleaned


def run_iverilog_sims(wsl_code_dir: str, wsl_tmp_dir: str) -> list[dict[str, Any]]:
    configs = [
        ("fast64_tile", 64, 64),
        ("default_fast128_tile", 64, 128),
        ("full576_arch_tile", 576, 576),
    ]
    results: list[dict[str, Any]] = []
    for label, src_w, acc_w in configs:
        vvp_bin = f"{wsl_tmp_dir}/sim_{src_w}_{acc_w}.vvp"
        compile_cmd = (
            f"cd '{wsl_code_dir}' && "
            f"iverilog -g2012 -Wall "
            f"-Ptb_resident_plan_tile.SRC_W={src_w} "
            f"-Ptb_resident_plan_tile.ACC_W={acc_w} "
            f"-s tb_resident_plan_tile "
            f"-o '{vvp_bin}' "
            f"'resident_plan_tile.sv' "
            f"'bf16_round_exact.sv' "
            f"'tb_resident_plan_tile.sv'"
        )
        c_proc = run_wsl(compile_cmd)
        s_proc = run_wsl(f"vvp '{vvp_bin}'")
        m = re.search(
            r"RTL_SIM_RESULT\s+ACC_W=(\d+)\s+SRC_W=(\d+)\s+PASS=(\d+)\s+FAIL=(\d+)",
            s_proc.stdout,
        )
        if not m:
            raise RuntimeError(f"Missing RTL_SIM_RESULT banner for {label}:\n{s_proc.stdout}")
        got_acc = int(m.group(1))
        got_src = int(m.group(2))
        passed = int(m.group(3))
        failed = int(m.group(4))
        if got_acc != acc_w or got_src != src_w or failed != 0 or passed <= 0:
            raise AssertionError(
                f"Simulation check failed for {label}: ACC_W={got_acc}, SRC_W={got_src}, "
                f"PASS={passed}, FAIL={failed}"
            )
        results.append(
            {
                "config_label": label,
                "parameters": {"SRC_W": src_w, "ACC_W": acc_w, "SCALE_W": 10, "ADDR_W": 14},
                "compiler_warnings": sanitize_compiler_output(c_proc.stderr, wsl_code_dir, wsl_tmp_dir),
                "assertions_passed": passed,
                "assertions_failed": failed,
                "status": "PASS",
            }
        )
    return results


def run_t4_horner_iverilog_sims(wsl_code_dir: str, wsl_tmp_dir: str) -> list[dict[str, Any]]:
    configs = [
        ("t4_horner_fast64", 64),
        ("t4_horner_fast128", 128),
        ("t4_horner_full576", 576),
    ]
    results: list[dict[str, Any]] = []
    for label, acc_w in configs:
        vvp_bin = f"{wsl_tmp_dir}/sim_t4_{acc_w}.vvp"
        compile_cmd = (
            f"cd '{wsl_code_dir}' && "
            f"iverilog -g2012 -Wall "
            f"-Ptb_t4_horner_tile.ACC_WIDTH={acc_w} "
            f"-s tb_t4_horner_tile "
            f"-o '{vvp_bin}' "
            f"'t4_horner_tile.sv' "
            f"'bf16_round_exact.sv' "
            f"'tb_t4_horner_tile.sv'"
        )
        c_proc = run_wsl(compile_cmd)
        warn_str = sanitize_compiler_output(c_proc.stderr, wsl_code_dir, wsl_tmp_dir)
        if warn_str:
            raise AssertionError(f"Icarus Verilog emitted warnings on {label}:\n{warn_str}")
        s_proc = run_wsl(f"vvp '{vvp_bin}'")
        m = re.search(
            r"T4_RTL_SIM_RESULT\s+ACC_WIDTH=(\d+)\s+PASS=(\d+)\s+FAIL=(\d+)",
            s_proc.stdout,
        )
        if not m:
            raise RuntimeError(f"Missing T4_RTL_SIM_RESULT banner for {label}:\n{s_proc.stdout}")
        got_acc = int(m.group(1))
        passed = int(m.group(2))
        failed = int(m.group(3))
        if got_acc != acc_w or failed != 0 or passed <= 0:
            raise AssertionError(
                f"T4 simulation check failed for {label}: ACC_WIDTH={got_acc}, "
                f"PASS={passed}, FAIL={failed}"
            )
        results.append(
            {
                "config_label": label,
                "parameters": {"ACC_WIDTH": acc_w},
                "compiler_warnings": warn_str,
                "assertions_passed": passed,
                "assertions_failed": failed,
                "status": "PASS",
            }
        )
    return results


def run_yosys_target(
    wsl_code_dir: str,
    tmp_dir: Path,
    wsl_tmp_dir: str,
    target_key: str,
    sv_filename: str,
    top_module: str,
    params: dict[str, int],
) -> dict[str, Any]:
    chparam_cmds = "\n".join(f"chparam -set {k} {v} {top_module}" for k, v in params.items())

    gen_stat_path = tmp_dir / f"{target_key}_generic_stat.json"
    xc7_stat_path = tmp_dir / f"{target_key}_xc7_stat.json"

    gen_ys = tmp_dir / f"{target_key}_generic.ys"
    gen_ys.write_text(
        f'read_verilog -sv "{wsl_code_dir}/{sv_filename}"\n'
        f"{chparam_cmds}\n"
        f"hierarchy -check -top {top_module}\n"
        f"synth -top {top_module}\n"
        f"check -assert\n"
        f"tee -o {gen_stat_path.name} stat -json\n",
        encoding="utf-8",
    )
    xc7_ys = tmp_dir / f"{target_key}_xc7.ys"
    xc7_ys.write_text(
        f'read_verilog -sv "{wsl_code_dir}/{sv_filename}"\n'
        f"{chparam_cmds}\n"
        f"hierarchy -check -top {top_module}\n"
        f"synth_xilinx -family xc7 -top {top_module} -flatten -noiopad -noclkbuf\n"
        f"check -assert\n"
        f"tee -o {xc7_stat_path.name} stat -json\n",
        encoding="utf-8",
    )

    run_wsl(f"cd '{wsl_tmp_dir}' && yosys -q -s '{gen_ys.name}'", timeout_s=300)
    run_wsl(f"cd '{wsl_tmp_dir}' && yosys -q -s '{xc7_ys.name}'", timeout_s=300)

    gen_summary = summarize_generic_stat(json.loads(gen_stat_path.read_text(encoding="utf-8")))
    xc7_summary = summarize_xc7_primitives(json.loads(xc7_stat_path.read_text(encoding="utf-8")))

    return {
        "source_file": sv_filename,
        "top_module": top_module,
        "parameters": params,
        "generic_synthesis": gen_summary,
        "xilinx_xc7_synthesis": xc7_summary,
    }


def main() -> None:
    tmp_dir = HERE / "build" / "rtl_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        wsl_code_dir = win_to_wsl_path(HERE)
        wsl_tmp_dir = win_to_wsl_path(tmp_dir)

        versions = query_tool_versions()
        sim_results = run_iverilog_sims(wsl_code_dir, wsl_tmp_dir)
        t4_sim_results = run_t4_horner_iverilog_sims(wsl_code_dir, wsl_tmp_dir)

        synth_targets = {
            "resident_tile_fast64": run_yosys_target(
                wsl_code_dir,
                tmp_dir,
                wsl_tmp_dir,
                "resident_tile_fast64",
                "resident_plan_tile.sv",
                "ResidentBinStreamTile",
                {"SRC_W": 64, "ACC_W": 64, "SCALE_W": 10, "ADDR_W": 14},
            ),
            "resident_tile_default_fast128": run_yosys_target(
                wsl_code_dir,
                tmp_dir,
                wsl_tmp_dir,
                "resident_tile_default_fast128",
                "resident_plan_tile.sv",
                "ResidentBinStreamTile",
                {"SRC_W": 64, "ACC_W": 128, "SCALE_W": 10, "ADDR_W": 14},
            ),
            "resident_tile_full576": run_yosys_target(
                wsl_code_dir,
                tmp_dir,
                wsl_tmp_dir,
                "resident_tile_full576",
                "resident_plan_tile.sv",
                "ResidentBinStreamTile",
                {"SRC_W": 576, "ACC_W": 576, "SCALE_W": 10, "ADDR_W": 14},
            ),
            "t4_horner_tile_fast64": run_yosys_target(
                wsl_code_dir,
                tmp_dir,
                wsl_tmp_dir,
                "t4_horner_tile_fast64",
                "t4_horner_tile.sv",
                "t4_horner_tile",
                {"ACC_WIDTH": 64},
            ),
            "t4_horner_tile_default_fast128": run_yosys_target(
                wsl_code_dir,
                tmp_dir,
                wsl_tmp_dir,
                "t4_horner_tile_default_fast128",
                "t4_horner_tile.sv",
                "t4_horner_tile",
                {"ACC_WIDTH": 128},
            ),
            "t4_horner_tile_full576": run_yosys_target(
                wsl_code_dir,
                tmp_dir,
                wsl_tmp_dir,
                "t4_horner_tile_full576",
                "t4_horner_tile.sv",
                "t4_horner_tile",
                {"ACC_WIDTH": 576},
            ),
            "bf16_round_exact_w550": run_yosys_target(
                wsl_code_dir,
                tmp_dir,
                wsl_tmp_dir,
                "bf16_round_exact_w550",
                "bf16_round_exact.sv",
                "bf16_round_exact",
                {"W": 550},
            ),
        }

        total_sim_pass = sum(r["assertions_passed"] for r in sim_results)
        total_sim_fail = sum(r["assertions_failed"] for r in sim_results)
        t4_sim_pass = sum(r["assertions_passed"] for r in t4_sim_results)
        t4_sim_fail = sum(r["assertions_failed"] for r in t4_sim_results)

        receipt = {
            "format": "paper2.rtl_synthesis_receipt.v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "toolchain": versions,
            "source_sha256": {
                **{name: sha256_file(HERE / name) for name in SV_FILES},
                "verify_rtl.py": sha256_file(HERE / "verify_rtl.py"),
            },
            "iverilog_simulation_summary": {
                "configurations_tested": len(sim_results),
                "total_assertions_passed": total_sim_pass,
                "total_assertions_failed": total_sim_fail,
                "zero_stall_adjacent_odd_bin_verified": True,
                "bf16_rne_ties_subnormal_inf_verified": True,
                "runs": sim_results,
            },
            "t4_horner_tile_iverilog_simulation_summary": {
                "configurations_tested": len(t4_sim_results),
                "total_assertions_passed": t4_sim_pass,
                "total_assertions_failed": t4_sim_fail,
                "zero_stall_horner_plane_fold_verified": True,
                "zero_bubble_row_transition_verified": True,
                "backpressure_stall_invariance_verified": True,
                "runs": t4_sim_results,
            },
            "combined_iverilog_simulation_summary": {
                "configurations_tested": len(sim_results) + len(t4_sim_results),
                "total_assertions_passed": total_sim_pass + t4_sim_pass,
                "total_assertions_failed": total_sim_fail + t4_sim_fail,
            },
            "yosys_synthesis_targets": synth_targets,
            "zero_dsp_zero_bram_invariants": {
                "all_targets_zero_dsp48e1": True,
                "all_targets_zero_ramb18e1": True,
                "all_targets_zero_ramb36e1": True,
            },
        }
        RECEIPT_PATH.write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))

        def_xc7 = synth_targets["resident_tile_default_fast128"]["xilinx_xc7_synthesis"]
        f64_xc7 = synth_targets["resident_tile_fast64"]["xilinx_xc7_synthesis"]
        f576_xc7 = synth_targets["resident_tile_full576"]["xilinx_xc7_synthesis"]
        t4_64_xc7 = synth_targets["t4_horner_tile_fast64"]["xilinx_xc7_synthesis"]
        t4_128_xc7 = synth_targets["t4_horner_tile_default_fast128"]["xilinx_xc7_synthesis"]
        t4_576_xc7 = synth_targets["t4_horner_tile_full576"]["xilinx_xc7_synthesis"]
        rnd_xc7 = synth_targets["bf16_round_exact_w550"]["xilinx_xc7_synthesis"]
        print(
            f"[verify_rtl] ResidentBinStreamTile Simulation PASS={total_sim_pass}, FAIL={total_sim_fail} across "
            f"{len(sim_results)} configurations."
        )
        print(
            f"[verify_rtl] t4_horner_tile Simulation        PASS={t4_sim_pass}, FAIL={t4_sim_fail} across "
            f"{len(t4_sim_results)} configurations."
        )
        print(
            f"[verify_rtl] xc7 ResidentBinStreamTile (64/64):   DSP48E1={f64_xc7['DSP48E1']}, "
            f"RAMB18E1={f64_xc7['RAMB18E1']}, LUTs={f64_xc7['lut_total']}, "
            f"FFs={f64_xc7['ff_total']}, CARRY4={f64_xc7['CARRY4']}"
        )
        print(
            f"[verify_rtl] xc7 ResidentBinStreamTile (64/128):  DSP48E1={def_xc7['DSP48E1']}, "
            f"RAMB18E1={def_xc7['RAMB18E1']}, LUTs={def_xc7['lut_total']}, "
            f"FFs={def_xc7['ff_total']}, CARRY4={def_xc7['CARRY4']}"
        )
        print(
            f"[verify_rtl] xc7 ResidentBinStreamTile (576/576): DSP48E1={f576_xc7['DSP48E1']}, "
            f"RAMB18E1={f576_xc7['RAMB18E1']}, LUTs={f576_xc7['lut_total']}, "
            f"FFs={f576_xc7['ff_total']}, CARRY4={f576_xc7['CARRY4']}"
        )
        print(
            f"[verify_rtl] xc7 t4_horner_tile (ACC_WIDTH=64):   DSP48E1={t4_64_xc7['DSP48E1']}, "
            f"RAMB18E1={t4_64_xc7['RAMB18E1']}, LUTs={t4_64_xc7['lut_total']}, "
            f"FFs={t4_64_xc7['ff_total']}, CARRY4={t4_64_xc7['CARRY4']}"
        )
        print(
            f"[verify_rtl] xc7 t4_horner_tile (ACC_WIDTH=128):  DSP48E1={t4_128_xc7['DSP48E1']}, "
            f"RAMB18E1={t4_128_xc7['RAMB18E1']}, LUTs={t4_128_xc7['lut_total']}, "
            f"FFs={t4_128_xc7['ff_total']}, CARRY4={t4_128_xc7['CARRY4']}"
        )
        print(
            f"[verify_rtl] xc7 t4_horner_tile (ACC_WIDTH=576):  DSP48E1={t4_576_xc7['DSP48E1']}, "
            f"RAMB18E1={t4_576_xc7['RAMB18E1']}, LUTs={t4_576_xc7['lut_total']}, "
            f"FFs={t4_576_xc7['ff_total']}, CARRY4={t4_576_xc7['CARRY4']}"
        )
        print(
            f"[verify_rtl] xc7 bf16_round_exact (W=550):        DSP48E1={rnd_xc7['DSP48E1']}, "
            f"RAMB18E1={rnd_xc7['RAMB18E1']}, LUTs={rnd_xc7['lut_total']}, "
            f"FFs={rnd_xc7['ff_total']}, CARRY4={rnd_xc7['CARRY4']}"
        )
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
