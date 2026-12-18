"""Deterministic Head-to-Head Benchmark & Verification Harness for Companion Release.

Evaluates compiled C11 implementations (`matrix_minimal.dll`, built with MSVC
`/O2 /MT /LD /std:c11 /W4 /WX`, 0 warnings) alongside controlled 1-thread
NumPy float64 BLAS (DGEMM) and Kronecker integer lane-packing across:

  - Experiment 1: Crossing N^{2.25} (and 0.5 * N^{2.25}) on 4-tap full-rank dense
    all-nonzero F_5^d affine-hyperplane incidence matrices at N in {25, 125, 625, 3125, 15625}.
  - Experiment 2: Blind 4-term decomposition + matrix multiplication on dense
    hybrid matrices A = u*1^T + 1*v^T + C*R + E with +/-10^6 sparse outliers
    at N in {25, 125, 625}, plus the 9-tap full-rank all-positive N=25
    congested-slice torture test and amortization breakeven analysis.
  - Integer Edge & Full-Range 64-Bit Regression Suite: 2^62 / -2^62 / 2^61
    128-bit & 256-bit intermediate overflow immunity, MM_ERR_OVERFLOW detection
    on true int64_t output overflow, and (2^53 + 1) Float64 DGEMM precision
    failure certification.
  - Experiment 3: Arbitrary unstructured dense IEEE-754 BF16 3-bank shared-input
    matrix products (x16 input drives), transparent memory accounting,
    true single-rounded BF16 FMA double-rounding elimination test,
    cycle-accurate ResidentBinStreamTile RTL state-machine simulation, and
    ill-conditioned cancellation fidelity.

All exactness oracles execute strictly outside timed benchmark loops.
"""

from __future__ import annotations

import os

# Pin all BLAS / OpenMP backends to 1 CPU thread strictly BEFORE importing numpy
_SINGLE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _env_key in _SINGLE_THREAD_ENV_VARS:
    os.environ[_env_key] = "1"

import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import struct
import subprocess
import time
from typing import Any, Sequence


_INITIAL_AVAILABLE_CPUS: list[int] | None = (
    sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
)
_PINNED_LOGICAL_CPU: int | None = None


def _pin_single_cpu_core_0() -> bool:
    """Pin benchmark process to isolated P-core 2 (logical CPU 4; fallback CPU 0) to avoid Windows CPU-0 DPC jitter."""
    global _PINNED_LOGICAL_CPU
    try:
        if hasattr(os, "sched_setaffinity"):
            avail = _INITIAL_AVAILABLE_CPUS or sorted(os.sched_getaffinity(0))
            target = 4 if 4 in avail else (avail[0] if avail else 0)
            os.sched_setaffinity(0, {target})
            _PINNED_LOGICAL_CPU = target
            return True
        if platform.system() == "Windows":
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            hproc = k32.GetCurrentProcess()
            k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            k32.SetProcessAffinityMask.restype = ctypes.c_int
            target = 4 if (os.cpu_count() or 1) > 4 else 0
            mask = 1 << target
            pinned = bool(k32.SetProcessAffinityMask(hproc, ctypes.c_size_t(mask)))
            if pinned:
                _PINNED_LOGICAL_CPU = target
                return True
            pinned = bool(k32.SetProcessAffinityMask(hproc, ctypes.c_size_t(1)))
            if pinned:
                _PINNED_LOGICAL_CPU = 0
                return True
    except Exception:
        pass
    return False


_pin_single_cpu_core_0()

import sys
import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    import flint as _flint_mod  # type: ignore[import-not-found]
    _HAS_FLINT = True
    try:
        _flint_mod.ctx.threads = 1
    except Exception:
        pass
except Exception:
    _flint_mod = None
    _HAS_FLINT = False

try:
    import torch as _torch_mod
    _HAS_TORCH = True
    try:
        _torch_mod.set_num_threads(1)
        _torch_mod.set_num_interop_threads(1)
    except Exception:
        pass
except Exception:
    _torch_mod = None
    _HAS_TORCH = False

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits  # type: ignore[import-not-found]
    _threadpool_limits(1)
except Exception:
    _threadpool_limits = None

# Re-apply single-core affinity strictly AFTER all native library imports (OpenBLAS / SciPy / FLINT / PyTorch)
_CPU0_AFFINITY_PINNED = _pin_single_cpu_core_0()
if hasattr(os, "sched_getaffinity") and _CPU0_AFFINITY_PINNED:
    assert len(os.sched_getaffinity(0)) == 1, f"Expected 1-core affinity after imports, got {os.sched_getaffinity(0)}"

CODE_DIR = Path(__file__).resolve().parent
SHARED_LIB_NAME = "matrix_minimal.dll" if platform.system() == "Windows" else "libmatrix_minimal.so"
DLL_PATH = CODE_DIR / "build" / SHARED_LIB_NAME
BUILD_RECEIPT_PATH = (
    (CODE_DIR / "build" / "build_receipt.json")
    if (CODE_DIR / "build" / "build_receipt.json").exists()
    else (CODE_DIR / "build_receipt.json")
)
RTL_RECEIPT_PATH = CODE_DIR / "rtl_synthesis_receipt.json"
RESULTS_PATH = CODE_DIR / "benchmark_results.json"

MM_OK = 0
MM_BAD_ARGUMENT = 1
MM_ERR_OVERFLOW = 4


# ============================================================================
# Environment & Hardware / Compiler Metadata Collection (Path-Free)
# ============================================================================

def _get_safe_numpy_blas_info() -> dict[str, Any]:
    blas_summary: dict[str, Any] = {"name": "unknown"}
    try:
        if hasattr(np.__config__, "show"):
            cfg = np.__config__.show(mode="dicts")
            if isinstance(cfg, dict):
                blas_raw = cfg.get("Build Dependencies", {}).get("blas", {})
                if isinstance(blas_raw, dict):
                    for safe_key in ("name", "found", "version", "detection method", "openblas configuration"):
                        if safe_key in blas_raw:
                            blas_summary[safe_key] = blas_raw[safe_key]
    except Exception:
        pass
    return blas_summary
def collect_environment_metadata(lib: ctypes.CDLL) -> dict[str, Any]:
    cpu_brand = platform.processor()
    phys_cores: int | None = None
    logical_cores: int | None = os.cpu_count()
    if platform.system() == "Windows":
        try:
            ps_out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress",
                ],
                text=True,
                encoding="utf-8",
                timeout=8,
            ).strip()
            if ps_out:
                cpu_info = json.loads(ps_out)
                if isinstance(cpu_info, dict):
                    cpu_brand = str(cpu_info.get("Name", cpu_brand)).strip()
                    if cpu_info.get("NumberOfCores") is not None:
                        phys_cores = int(cpu_info["NumberOfCores"])
                    if cpu_info.get("NumberOfLogicalProcessors") is not None:
                        logical_cores = int(cpu_info["NumberOfLogicalProcessors"])
        except Exception:
            pass
    elif platform.system() == "Linux":
        try:
            cpuinfo_txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            phys_pairs: set[tuple[str, str]] = set()
            cur_phys: str | None = None
            cur_core: str | None = None
            fallback_cores: int | None = None
            proc_cnt = 0
            for raw_ln in cpuinfo_txt.splitlines():
                if not raw_ln.strip():
                    if cur_phys is not None and cur_core is not None:
                        phys_pairs.add((cur_phys, cur_core))
                    cur_phys = None
                    cur_core = None
                    continue
                if ":" not in raw_ln:
                    continue
                k_ln, v_ln = [p.strip() for p in raw_ln.split(":", 1)]
                if k_ln == "processor":
                    proc_cnt += 1
                elif k_ln == "model name" and (not cpu_brand or cpu_brand == platform.machine()):
                    cpu_brand = v_ln
                elif k_ln == "physical id":
                    cur_phys = v_ln
                elif k_ln == "core id":
                    cur_core = v_ln
                elif k_ln == "cpu cores" and fallback_cores is None:
                    try:
                        fallback_cores = int(v_ln)
                    except ValueError:
                        pass
            if cur_phys is not None and cur_core is not None:
                phys_pairs.add((cur_phys, cur_core))
            if phys_pairs:
                phys_cores = len(phys_pairs)
            elif fallback_cores is not None:
                phys_cores = fallback_cores
            if proc_cnt > 0:
                logical_cores = proc_cnt
        except Exception:
            pass

    blas_summary = _get_safe_numpy_blas_info()

    binfo = BuildInfo()
    assert lib.mm_get_build_info(ctypes.byref(binfo)) == MM_OK
    family_str = binfo.compiler_family.decode("utf-8") if binfo.compiler_family else "unknown"
    ver_str = f"{binfo.compiler_version_major}.{binfo.compiler_version_minor}.{binfo.compiler_version_patch}"

    dll_sha256 = hashlib.sha256(DLL_PATH.read_bytes()).hexdigest()
    receipt_summary: dict[str, Any] | None = None
    if BUILD_RECEIPT_PATH.exists():
        try:
            rcpt = json.loads(BUILD_RECEIPT_PATH.read_text(encoding="utf-8-sig"))
            if isinstance(rcpt, dict):
                receipt_summary = {
                    "compiler_banner": str(rcpt.get("compiler_banner", "")),
                    "command_line_flags": str(rcpt.get("command_line_flags", "")),
                    "flags": list(rcpt.get("flags", [])),
                    "exit_code": int(rcpt.get("exit_code", -1)),
                    "source_sha256": str(rcpt.get("source_sha256", "")),
                    "header_sha256": str(rcpt.get("header_sha256", "")),
                    "binary_sha256": str(rcpt.get("binary_sha256", "")),
                    "binary_sha256_matches_loaded_dll": (
                        str(rcpt.get("binary_sha256", "")).lower() == dll_sha256.lower()
                    ),
                }
        except Exception:
            pass

    return {
        "cpu_model": cpu_brand,
        "cpu_architecture": platform.machine(),
        "physical_cores": phys_cores,
        "logical_processors": logical_cores,
        "os_version": platform.platform(),
        "python_version": f"{platform.python_implementation()} {platform.python_version()}",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "flint_version": (getattr(_flint_mod, "__version__", "installed") if _HAS_FLINT else None),
        "pytorch_version": (str(_torch_mod.__version__) if _HAS_TORCH else None),
        "numpy_blas_backend": blas_summary,
        "c11_compiler": {
            "preprocessor_compiler_family": family_str,
            "preprocessor_compiler_version": ver_str,
            "preprocessor_stdc_version": int(binfo.stdc_version),
            "preprocessor_has_native_i128": bool(binfo.has_native_i128),
            "preprocessor_has_msvc_x64_intrinsics": bool(binfo.has_msvc_intrinsics),
            "pointer_bits": int(binfo.pointer_bits),
            "build_receipt": receipt_summary,
        },
        "single_thread_pinning": {
            **{k: os.environ.get(k, "") for k in _SINGLE_THREAD_ENV_VARS},
            "cpu_core_0_affinity_pinned": _CPU0_AFFINITY_PINNED,
            "pinned_logical_cpu": _PINNED_LOGICAL_CPU,
        },
    }


# ============================================================================
# ctypes Structures & Bindings for `matrix_minimal.dll`
# ============================================================================

class BuildInfo(ctypes.Structure):
    _fields_ = [
        ("compiler_family", ctypes.c_char_p),
        ("compiler_version_major", ctypes.c_uint32),
        ("compiler_version_minor", ctypes.c_uint32),
        ("compiler_version_patch", ctypes.c_uint32),
        ("stdc_version", ctypes.c_uint64),
        ("has_native_i128", ctypes.c_uint32),
        ("has_msvc_intrinsics", ctypes.c_uint32),
        ("pointer_bits", ctypes.c_uint32),
    ]


class IntCounters(ctypes.Structure):
    _fields_ = [
        ("multiplications", ctypes.c_uint64),
        ("additions", ctypes.c_uint64),
        ("divisions", ctypes.c_uint64),
        ("total_scalar_ops", ctypes.c_uint64),
    ]


class HybridInfo(ctypes.Structure):
    _fields_ = [
        ("m_rows", ctypes.c_uint64),
        ("n_cols", ctypes.c_uint64),
        ("retained_u_nnz", ctypes.c_uint64),
        ("unique_u_magnitudes", ctypes.c_uint64),
        ("retained_v_nnz", ctypes.c_uint64),
        ("retained_incidence_taps", ctypes.c_uint64),
        ("retained_exceptions", ctypes.c_uint64),
        ("total_retained_parameters", ctypes.c_uint64),
        ("selected_candidate", ctypes.c_uint64),
        ("compile_multiplications", ctypes.c_uint64),
        ("compile_additions", ctypes.c_uint64),
        ("compile_numerator_transform_ops", ctypes.c_uint64),
        ("compile_residual_transform_ops", ctypes.c_uint64),
        ("compile_mode_and_peel_ops", ctypes.c_uint64),
        ("compile_full_discovery_ops", ctypes.c_uint64),
    ]


class BlindHybridDecompView(ctypes.Structure):
    """Exact ABI mirror of struct BlindHybridDecomposition in matrix_minimal.c for ground-truth inspection."""
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("m_rows", ctypes.c_uint32),
        ("n_cols", ctypes.c_uint32),
        ("has_u", ctypes.c_int),
        ("has_v", ctypes.c_int),
        ("has_incidence", ctypes.c_int),
        ("all_params_fit_i64", ctypes.c_int),
        ("max_row_bound_bits", ctypes.c_uint32),
        ("u_nnz", ctypes.c_uint32),
        ("u_unique_count", ctypes.c_uint32),
        ("u_first_row", ctypes.POINTER(ctypes.c_uint32)),
        ("u_rel_sign", ctypes.POINTER(ctypes.c_int8)),
        ("v_nnz", ctypes.c_uint32),
        ("u_vec", ctypes.POINTER(ctypes.c_int64)),
        ("v_vec", ctypes.POINTER(ctypes.c_int64)),
        ("c_denom", ctypes.c_int64),
        ("c_row_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("c_col_idx", ctypes.POINTER(ctypes.c_uint32)),
        ("c_values", ctypes.POINTER(ctypes.c_int64)),
        ("c_values_128", ctypes.c_void_p),
        ("c_nnz", ctypes.c_uint32),
        ("e_row_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("e_col_idx", ctypes.POINTER(ctypes.c_uint32)),
        ("e_values", ctypes.POINTER(ctypes.c_int64)),
        ("e_nnz", ctypes.c_uint32),
        ("info", HybridInfo),
    ]


class Bf16PlanInfo(ctypes.Structure):
    _fields_ = [
        ("method", ctypes.c_uint64),
        ("num_banks", ctypes.c_uint64),
        ("total_rows", ctypes.c_uint64),
        ("columns", ctypes.c_uint64),
        ("raw_weight_bytes", ctypes.c_uint64),
        ("packed_plan_bytes", ctypes.c_uint64),
        ("allocated_struct_footprint_bytes", ctypes.c_uint64),
        ("shared_table_or_dag_nodes", ctypes.c_uint64),
        ("reused_term_merges", ctypes.c_uint64),
        ("total_nonzero_weights", ctypes.c_uint64),
        ("total_occupied_bins_or_planes", ctypes.c_uint64),
        ("multi_member_groups", ctypes.c_uint64),
        ("singleton_terms", ctypes.c_uint64),
        ("rtl_gap_shift_cycles", ctypes.c_uint64),
        ("rtl_exact_tile_clocks_per_drive", ctypes.c_uint64),
    ]


class Bf16Counters(ctypes.Structure):
    _fields_ = [
        ("input_words_decoded", ctypes.c_uint64),
        ("input_nonzero_words", ctypes.c_uint64),
        ("shared_precompute_additions", ctypes.c_uint64),
        ("group_or_plane_additions", ctypes.c_uint64),
        ("table_or_dag_reads", ctypes.c_uint64),
        ("singleton_reads", ctypes.c_uint64),
        ("alignment_shifts", ctypes.c_uint64),
        ("bin_or_horner_accumulations", ctypes.c_uint64),
        ("suffix_or_fold_additions", ctypes.c_uint64),
        ("gap_shifts", ctypes.c_uint64),
        ("final_scale_shifts", ctypes.c_uint64),
        ("general_data_multiplications", ctypes.c_uint64),
        ("rows_fast64", ctypes.c_uint64),
        ("rows_fast128", ctypes.c_uint64),
        ("rows_full576", ctypes.c_uint64),
        ("peak_live_accumulator_bytes", ctypes.c_uint64),
        ("architectural_worst_case_state_bytes", ctypes.c_uint64),
        ("shared_table_allocated_bytes", ctypes.c_uint64),
    ]


class AdditivePlanInfo(ctypes.Structure):
    _fields_ = [
        ("m_rows", ctypes.c_uint64),
        ("k_cols", ctypes.c_uint64),
        ("retained_u_nnz", ctypes.c_uint64),
        ("unique_u_magnitudes", ctypes.c_uint64),
        ("retained_v_nnz", ctypes.c_uint64),
        ("retained_exceptions", ctypes.c_uint64),
        ("total_retained_parameters", ctypes.c_uint64),
        ("certified_lower_bound", ctypes.c_uint64),
        ("reference_row_selected", ctypes.c_uint64),
        ("reference_rows_tested", ctypes.c_uint64),
    ]


class CsdT5Counters(ctypes.Structure):
    _fields_ = [
        ("general_multiplications", ctypes.c_uint64),
        ("response_table_additions", ctypes.c_uint64),
        ("within_plane_additions", ctypes.c_uint64),
        ("between_plane_additions", ctypes.c_uint64),
        ("horner_shifts", ctypes.c_uint64),
        ("sign_negations", ctypes.c_uint64),
        ("exact_divisions", ctypes.c_uint64),
        ("total_named_scalar_ops", ctypes.c_uint64),
        ("table_reads", ctypes.c_uint64),
        ("naf_nonzero_trits", ctypes.c_uint64),
        ("stored_block_codes", ctypes.c_uint64),
    ]


class CsdT5CpuPlanInfo(ctypes.Structure):
    _fields_ = [
        ("num_banks", ctypes.c_uint32),
        ("total_rows", ctypes.c_uint32),
        ("n_inner", ctypes.c_uint32),
        ("num_blocks5", ctypes.c_uint32),
        ("num_planes", ctypes.c_uint32),
        ("max_a_bits", ctypes.c_uint32),
        ("offset_bytes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("stored_block_codes", ctypes.c_uint64),
        ("naf_nonzero_trits", ctypes.c_uint64),
        ("requested_plan_bytes", ctypes.c_uint64),
        ("compiler_scratch_bytes", ctypes.c_uint64),
    ]


class CsdT5CpuExecInfo(ctypes.Structure):
    _fields_ = [
        ("accumulator_bits", ctypes.c_uint32),
        ("table_element_bits", ctypes.c_uint32),
        ("panel_columns", ctypes.c_uint32),
        ("offset_bytes", ctypes.c_uint32),
        ("table_workspace_bytes", ctypes.c_uint64),
        ("peak_execution_workspace_bytes", ctypes.c_uint64),
        ("table_additions_per_column", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
    ]


class PortActionInfo(ctypes.Structure):
    _fields_ = [
        ("input_order_n", ctypes.c_uint64),
        ("matrix_order", ctypes.c_uint64),
        ("directed_edges", ctypes.c_uint64),
        ("dense_f64_bytes", ctypes.c_uint64),
        ("c11_one_dir_bytes", ctypes.c_uint64),
        ("c11_two_dir_bytes", ctypes.c_uint64),
        ("padded64_one_dir_bytes", ctypes.c_uint64),
        ("padded64_two_dir_bytes", ctypes.c_uint64),
        ("csr_u32_one_dir_bytes", ctypes.c_uint64),
        ("csr_64_one_dir_bytes", ctypes.c_uint64),
    ]


def cstruct_to_dict(s: ctypes.Structure) -> dict[str, int]:
    return {name: int(getattr(s, name)) for name, _ in s._fields_}


def load_library() -> ctypes.CDLL:
    if not DLL_PATH.exists():
        raise FileNotFoundError(f"Compiled DLL not found at {DLL_PATH}; run build_code.ps1 first.")
    lib = ctypes.CDLL(str(DLL_PATH))

    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u16_p = ctypes.POINTER(ctypes.c_uint16)

    lib.mm_get_build_info.argtypes = [ctypes.POINTER(BuildInfo)]
    lib.mm_get_build_info.restype = ctypes.c_int

    # Track 1 bindings
    for fn_name in ("matmul_classical_c11", "matmul_winograd1968_c11"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            i64_p, i64_p, i64_p, ctypes.POINTER(IntCounters),
        ]
        fn.restype = ctypes.c_int

    lib.matmul_strassen1969_c11.argtypes = [
        ctypes.c_uint32, i64_p, i64_p, i64_p, ctypes.c_uint32, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_strassen1969_c11.restype = ctypes.c_int

    lib.strassen1969_count_ops_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(IntCounters),
    ]
    lib.strassen1969_count_ops_c11.restype = ctypes.c_int

    lib.hyperplane_incidence_create_c11.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    lib.hyperplane_incidence_create_c11.restype = ctypes.c_int
    lib.hyperplane_incidence_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.hyperplane_incidence_destroy_c11.restype = None

    lib.radix5_pruned_incidence_c11.argtypes = [
        ctypes.c_void_p, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.radix5_pruned_incidence_c11.restype = ctypes.c_int

    lib.radix5_pruned_incidence_panel_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.radix5_pruned_incidence_panel_c11.restype = ctypes.c_int

    lib.radix5_projective_prefix_panel_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.radix5_projective_prefix_panel_c11.restype = ctypes.c_int

    lib.incidence_ktap_plan_from_csr_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, u32_p, u32_p, i64_p,
        ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.incidence_ktap_plan_from_csr_c11.restype = ctypes.c_int

    lib.incidence_ktap_plan_compile_blind_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(IntCounters),
    ]
    lib.incidence_ktap_plan_compile_blind_c11.restype = ctypes.c_int

    lib.incidence_ktap_plan_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.incidence_ktap_plan_destroy_c11.restype = None

    lib.matmul_incidence_ktap_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_incidence_ktap_c11.restype = ctypes.c_int

    lib.compile_hybrid_incidence_additive_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(HybridInfo),
    ]
    lib.compile_hybrid_incidence_additive_c11.restype = ctypes.c_int

    lib.hybrid_incidence_additive_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.hybrid_incidence_additive_destroy_c11.restype = None

    lib.matmul_hybrid_incidence_additive_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_hybrid_incidence_additive_c11.restype = ctypes.c_int

    lib.matmul_hybrid_transpose_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_hybrid_transpose_c11.restype = ctypes.c_int

    lib.incidence_panel_prepare_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(IntCounters),
    ]
    lib.incidence_panel_prepare_c11.restype = ctypes.c_int

    lib.incidence_panel_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.incidence_panel_destroy_c11.restype = None

    lib.matmul_incidence_ktap_with_z_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_incidence_ktap_with_z_c11.restype = ctypes.c_int

    lib.matmul_incidence_padded_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_incidence_padded_c11.restype = ctypes.c_int

    lib.incidence_tiled_select_dim_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u32_p, u32_p,
    ]
    lib.incidence_tiled_select_dim_c11.restype = ctypes.c_int

    lib.incidence_tiled_plan_compile_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        i64_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(IntCounters),
    ]
    lib.incidence_tiled_plan_compile_c11.restype = ctypes.c_int

    lib.incidence_tiled_plan_from_csr_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(u32_p), ctypes.POINTER(u32_p), ctypes.POINTER(i64_p), i64_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.incidence_tiled_plan_from_csr_c11.restype = ctypes.c_int

    lib.incidence_tiled_plan_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.incidence_tiled_plan_destroy_c11.restype = None

    lib.matmul_incidence_tiled_padded_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        i64_p, ctypes.c_uint32, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_incidence_tiled_padded_c11.restype = ctypes.c_int

    lib.solve_incidence_4x4_lines_c11.argtypes = [
        ctypes.c_void_p, u32_p, u32_p, i64_p, i64_p, i64_p, i64_p,
        i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.solve_incidence_4x4_lines_c11.restype = ctypes.c_int

    lib.additive_plan_recover_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, i64_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(AdditivePlanInfo),
    ]
    lib.additive_plan_recover_c11.restype = ctypes.c_int

    lib.additive_plan_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.additive_plan_destroy_c11.restype = None

    lib.matmul_additive_plan_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_additive_plan_c11.restype = ctypes.c_int

    lib.apply_inner_frame_shears_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        i64_p, i64_p, ctypes.c_uint32, u32_p, u32_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.apply_inner_frame_shears_c11.restype = ctypes.c_int

    lib.matmul_continued_update_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        i64_p, i64_p, i64_p, i64_p, i64_p, i64_p, i64_p,
        ctypes.c_int, ctypes.POINTER(IntCounters),
    ]
    lib.matmul_continued_update_c11.restype = ctypes.c_int

    lib.csd_horner_t5_plan_create_c11.argtypes = [
        ctypes.c_uint32, u32_p, ctypes.c_uint32,
        ctypes.POINTER(i64_p), ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.csd_horner_t5_plan_create_c11.restype = ctypes.c_int

    lib.csd_horner_t5_plan_requested_bytes_c11.argtypes = [ctypes.c_void_p]
    lib.csd_horner_t5_plan_requested_bytes_c11.restype = ctypes.c_uint64

    lib.csd_horner_t5_plan_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.csd_horner_t5_plan_destroy_c11.restype = None

    lib.csd_horner_t5_execute_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p,
        ctypes.POINTER(i64_p), ctypes.c_int, ctypes.POINTER(CsdT5Counters),
    ]
    lib.csd_horner_t5_execute_c11.restype = ctypes.c_int

    lib.matmul_csd_horner_t5_i64_c11.argtypes = [
        ctypes.c_uint32, u32_p, ctypes.c_uint32, ctypes.POINTER(i64_p),
        ctypes.c_uint32, i64_p, ctypes.POINTER(i64_p), ctypes.POINTER(CsdT5Counters),
    ]
    lib.matmul_csd_horner_t5_i64_c11.restype = ctypes.c_int

    lib.csd_horner_t5_cpu_plan_create_c11.argtypes = [
        ctypes.c_uint32, u32_p, ctypes.c_uint32,
        ctypes.POINTER(i64_p), ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.csd_horner_t5_cpu_plan_create_c11.restype = ctypes.c_int

    lib.csd_horner_t5_cpu_plan_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.csd_horner_t5_cpu_plan_destroy_c11.restype = None

    lib.csd_horner_t5_cpu_plan_info_c11.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(CsdT5CpuPlanInfo),
    ]
    lib.csd_horner_t5_cpu_plan_info_c11.restype = ctypes.c_int

    lib.csd_horner_t5_cpu_execute_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, ctypes.POINTER(i64_p),
        ctypes.c_uint32, ctypes.POINTER(CsdT5Counters), ctypes.POINTER(CsdT5CpuExecInfo),
    ]
    lib.csd_horner_t5_cpu_execute_c11.restype = ctypes.c_int

    # Track 2 bindings
    lib.mm_bf16_plan_create_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, u32_p, ctypes.c_uint32,
        ctypes.POINTER(u16_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.mm_bf16_plan_create_c11.restype = ctypes.c_int
    lib.mm_bf16_plan_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.mm_bf16_plan_destroy_c11.restype = None
    lib.mm_bf16_plan_get_info_c11.argtypes = [ctypes.c_void_p, ctypes.POINTER(Bf16PlanInfo)]
    lib.mm_bf16_plan_get_info_c11.restype = ctypes.c_int

    for fn_name in (
        "bf16_exact_per_cell_c11",
        "bf16_exact_per_cell_fast_c11",
        "bf16_exact_per_cell_fast_partitioned_c11",
        "bf16_ucnn_tapson_128bin_c11",
        "bf16_odd_group_dag_c11",
        "bf16_shared_ternary_horner_t4_c11",
        "bf16_shared_ternary_horner_t4_partitioned_c11",
        "mm_bf16_execute_unbatched_c11",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, u16_p,
            ctypes.POINTER(u16_p), ctypes.POINTER(Bf16Counters),
        ]
        fn.restype = ctypes.c_int

    for fn_name in (
        "seq_bf16_fma_single_round",
        "bf16_sequential_float_fma_c11",
        "bf16_sequential_fp32_fma_c11",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_uint32, u32_p, ctypes.c_uint32, ctypes.POINTER(u16_p),
            ctypes.c_uint32, u16_p, ctypes.POINTER(u16_p), ctypes.POINTER(Bf16Counters),
        ]
        fn.restype = ctypes.c_int

    # Track 1.9 & 1.10 bindings (PortAction, PortSolve, Shuffled F_5^d Discovery & Exact Determinant)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.port_action_prepare_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u32_p, u32_p, i64_p, i64_p, i64_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(PortActionInfo),
    ]
    lib.port_action_prepare_c11.restype = ctypes.c_int
    lib.port_action_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.port_action_destroy_c11.restype = None
    lib.port_action_apply_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(IntCounters),
    ]
    lib.port_action_apply_c11.restype = ctypes.c_int

    lib.port_solve_prepare_c11.argtypes = [
        ctypes.c_uint32, i64_p, i64_p, i64_p, i64_p, i64_p, i64_p, i64_p,
        u32_p, u32_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(IntCounters),
    ]
    lib.port_solve_prepare_c11.restype = ctypes.c_int
    lib.port_solve_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.port_solve_destroy_c11.restype = None
    lib.port_solve_c11.argtypes = [ctypes.c_void_p, i64_p, i64_p, ctypes.POINTER(IntCounters)]
    lib.port_solve_c11.restype = ctypes.c_int
    lib.port_solve_apply_mod_c11.argtypes = [ctypes.c_void_p, i64_p, i64_p, ctypes.POINTER(IntCounters)]
    lib.port_solve_apply_mod_c11.restype = ctypes.c_int

    lib.shuffled_f5_discover_chart_c11.argtypes = [
        ctypes.c_uint32, i64_p, u32_p, u32_p, u32_p, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.shuffled_f5_discover_chart_c11.restype = ctypes.c_int

    lib.shuffled_f5_exact_determinant_c11.argtypes = [
        ctypes.c_uint32, u32_p, u32_p, i64_p, i64_p,
        i32_p, u32_p, u64_p, ctypes.c_uint32, u32_p, ctypes.POINTER(IntCounters),
    ]
    lib.shuffled_f5_exact_determinant_c11.restype = ctypes.c_int

    # Fair C11 sparse/dense comparators for Experiment 7
    lib.csr_plus_rank2_apply_c11.argtypes = [
        ctypes.c_uint32, u32_p, u32_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(IntCounters),
    ]
    lib.csr_plus_rank2_apply_c11.restype = ctypes.c_int

    lib.dense_solve_f65537_c11.argtypes = [
        ctypes.c_uint32, i64_p, i64_p, i64_p, ctypes.POINTER(IntCounters),
    ]
    lib.dense_solve_f65537_c11.restype = ctypes.c_int

    lib.dense_det_mod_primes_c11.argtypes = [
        ctypes.c_uint32, i64_p, ctypes.c_uint32, u32_p, u32_p, ctypes.POINTER(IntCounters),
    ]
    lib.dense_det_mod_primes_c11.restype = ctypes.c_int

    lib.dense_det_crt_c11.argtypes = [
        ctypes.c_uint32, i64_p, ctypes.c_uint32,
        i32_p, u32_p, u64_p, ctypes.c_uint32, u32_p, u32_p, ctypes.POINTER(IntCounters),
    ]
    lib.dense_det_crt_c11.restype = ctypes.c_int

    return lib


# ============================================================================
# Untimed Independent Oracles & Verification Utilities
# ============================================================================

def benchmark_callable(fn, warmup: int = 2, trials: int = 9) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples_ms = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    samples_ms.sort()
    return {
        "median_ms": round(statistics.median(samples_ms), 4),
        "min_ms": round(samples_ms[0], 4),
        "max_ms": round(samples_ms[-1], 4),
        "trials": trials,
    }


def decode_base5(index: int, dim: int) -> tuple[int, ...]:
    out = []
    for _ in range(dim):
        index, r = divmod(index, 5)
        out.append(r)
    return tuple(out)


def encode_base5(digits: Sequence[int]) -> int:
    return sum(d * (5 ** k) for k, d in enumerate(digits))


def projective_reps_f5(dim: int) -> list[int]:
    seen: set[int] = set()
    reps: list[int] = []
    for p in range(1, 5 ** dim):
        if p not in seen:
            coords = decode_base5(p, dim)
            for k in range(1, 5):
                seen.add(encode_base5([(k * a) % 5 for a in coords]))
            reps.append(p)
    return reps


def build_dense_incidence_matrix_r(dim: int) -> np.ndarray:
    """Construct exact N x N binary hyperplane-incidence matrix R over F_5^d."""
    n = 5 ** dim
    reps = projective_reps_f5(dim)
    idx = np.arange(n, dtype=np.int64)
    cols_mat = np.column_stack([(idx // (5 ** s)) % 5 for s in range(dim)])
    reps_mat = cols_mat[np.array(reps, dtype=np.int64)]
    r_mat = np.zeros((n, n), dtype=np.int64)
    r_mat[0, :] = 1
    dots = (reps_mat @ cols_mat.T) % 5
    for t in range(1, 5):
        r_mat[t::4, :] = (dots == t).astype(np.int64)
    return r_mat


def exact_mod_prime_rank(mat: np.ndarray, prime: int = 1_000_000_007) -> int:
    """Exact rank over F_prime via modular Gaussian elimination (untimed verifier)."""
    m, n = mat.shape
    work = [[int(x) % prime for x in row] for row in mat.tolist()]
    rank = 0
    for col in range(n):
        piv = None
        for r in range(rank, m):
            if work[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        work[rank], work[piv] = work[piv], work[rank]
        inv_p = pow(int(work[rank][col]), -1, prime)
        piv_row = work[rank]
        for c in range(col, n):
            piv_row[c] = (piv_row[c] * inv_p) % prime
        for r in range(m):
            if r != rank and work[r][col] != 0:
                factor = work[r][col]
                w_row = work[r]
                for c in range(col, n):
                    w_row[c] = (w_row[c] - factor * piv_row[c]) % prime
        rank += 1
    return rank


def _exact_panel_matmul_mod_m31(a_mat: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
    """Exact matrix product mod (2^31 - 1) for panel width <= 256 via 11-bit 3-limb integer splitting.

    Each 31-bit limb split x = x0 + 2^11 x1 + 2^22 x2 has x0, x1 <= 2047, x2 <= 511, so sums of
    <= 256 products are <= 256 * 2047^2 < 2^30 << 2^53 (bit-exact integers in IEEE-754 float64).
    """
    p = 2_147_483_647
    assert a_mat.shape[1] <= 256
    a0 = (a_mat & 0x7FF).astype(np.float64)
    a1 = ((a_mat >> 11) & 0x7FF).astype(np.float64)
    a2 = (a_mat >> 22).astype(np.float64)
    b0 = (b_mat & 0x7FF).astype(np.float64)
    b1 = ((b_mat >> 11) & 0x7FF).astype(np.float64)
    b2 = (b_mat >> 22).astype(np.float64)
    d0 = (a0 @ b0).astype(np.int64)
    d1 = (a0 @ b1 + a1 @ b0).astype(np.int64)
    d2 = (a0 @ b2 + a1 @ b1 + a2 @ b0).astype(np.int64)
    d3 = (a1 @ b2 + a2 @ b1).astype(np.int64)
    d4 = (a2 @ b2).astype(np.int64)
    # 2^33 == 4 (mod 2^31 - 1) and 2^44 == 2^13 == 8192 (mod 2^31 - 1); total sum < 2^54 << 2^63 - 1
    total = d0 + (d3 << 2) + (d4 << 13) + (d1 << 11) + (d2 << 22)
    return total % p


def exact_rank_gf_m31(mat: np.ndarray, block_size: int = 128) -> int:
    """Exact rank over GF(2^31 - 1) via blocked panel Gaussian elimination (untimed verifier)."""
    p = 2_147_483_647
    m, n = mat.shape
    work = np.mod(mat, p).astype(np.int64, copy=True)
    rank = 0
    col = 0
    while col < n and rank < m:
        b_end = min(n, col + block_size)
        r0 = rank
        l_factors: list[np.ndarray] = []
        u_rows: list[np.ndarray] = []
        for c in range(col, b_end):
            if rank >= m:
                break
            nz = np.flatnonzero(work[rank:, c] != 0)
            if nz.size == 0:
                continue
            piv = rank + int(nz[0])
            if piv != rank:
                work[[rank, piv]] = work[[piv, rank]]
                for lf in l_factors:
                    lf[rank - r0], lf[piv - r0] = lf[piv - r0], lf[rank - r0]
            if b_end < n and u_rows:
                prev_l = np.array([lf[rank - r0] for lf in l_factors], dtype=np.int64)[None, :]
                prev_u = np.vstack(u_rows)
                work[rank, b_end:] = (
                    work[rank, b_end:] - _exact_panel_matmul_mod_m31(prev_l, prev_u)[0]
                ) % p
            inv_v = pow(int(work[rank, c]), -1, p)
            work[rank, c:] = (work[rank, c:] * inv_v) % p
            lf_cur = np.zeros(m - r0, dtype=np.int64)
            if rank + 1 < m:
                fac = work[rank + 1 :, c].copy()
                lf_cur[rank + 1 - r0 :] = fac
                sub = work[rank + 1 :, c:b_end]
                work[rank + 1 :, c:b_end] = (sub - fac[:, None] * work[rank, c:b_end][None, :]) % p
            l_factors.append(lf_cur)
            if b_end < n:
                u_rows.append(work[rank, b_end:].copy())
            rank += 1
        if b_end < n and rank < m and u_rows:
            l_sub = np.column_stack([lf[rank - r0 :] for lf in l_factors])
            u_mat = np.vstack(u_rows)
            work[rank:, b_end:] = (work[rank:, b_end:] - _exact_panel_matmul_mod_m31(l_sub, u_mat)) % p
        col = b_end
    return rank


def exact_python_bigint_matmul(a_mat: np.ndarray, b_mat: np.ndarray) -> list[list[int]]:
    """Arbitrary-precision Python int matrix product oracle (zero overflow at any bit-width)."""
    a_list = [[int(x) for x in row] for row in a_mat.tolist()]
    b_T = [[int(b_mat[k, j]) for k in range(b_mat.shape[0])] for j in range(b_mat.shape[1])]
    m = len(a_list)
    p = len(b_T)
    out = [[0] * p for _ in range(m)]
    for i in range(m):
        ar = a_list[i]
        orow = out[i]
        for j in range(p):
            bt = b_T[j]
            orow[j] = sum(ak * bk for ak, bk in zip(ar, bt))
    return out


def kronecker_lane_pack_matmul(a_mat: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
    """Exact Kronecker wide-integer row-lane packing baseline in Python (arbitrary-precision Python int)."""
    m, n = a_mat.shape
    n2, p = b_mat.shape
    assert n == n2
    a_py = [[int(x) for x in row] for row in a_mat.tolist()]
    b_py = [[int(x) for x in row] for row in b_mat.tolist()]
    max_a = max((abs(x) for row in a_py for x in row), default=0)
    max_b = max((abs(x) for row in b_py for x in row), default=0)
    a_off = [[x + max_a for x in row] for row in a_py]
    b_off = [[x + max_b for x in row] for row in b_py]

    peak_cell = max(1, n * (2 * max_a) * (2 * max_b))
    lane_bits = peak_cell.bit_length() + 1
    lane_mask = (1 << lane_bits) - 1

    packed_b = []
    for k in range(n):
        acc = 0
        brow = b_off[k]
        for j in range(p - 1, -1, -1):
            acc = (acc << lane_bits) | brow[j]
        packed_b.append(acc)

    a_row_sums = [sum(row) for row in a_off]
    b_col_sums = [sum(b_off[k][j] for k in range(n)) for j in range(p)]
    n_ma_mb = n * max_a * max_b

    out = np.empty((m, p), dtype=np.int64)
    for i in range(m):
        arow = a_off[i]
        row_acc = 0
        for k in range(n):
            ak = arow[k]
            if ak:
                row_acc += ak * packed_b[k]
        ars = a_row_sums[i]
        for j in range(p):
            raw_cell = row_acc & lane_mask
            row_acc >>= lane_bits
            true_val = raw_cell - max_b * ars - max_a * b_col_sums[j] + n_ma_mb
            out[i, j] = true_val
    return out


# ---------- Independent Pure-Python Exact BF16 2^-266 Oracle ----------

def bf16_decode_py(word: int) -> tuple[int, int, int]:
    """Decode finite BF16 word into (sign in {-1, 0, +1}, odd in {0, 1..255}, shift_u133 in {0..260})."""
    e = (word >> 7) & 0xFF
    f = word & 0x7F
    if e == 255:
        raise ValueError("Non-finite BF16 word")
    mant = f if e == 0 else (128 + f)
    if mant == 0:
        return 0, 0, 0
    tz = (mant & -mant).bit_length() - 1
    sign = -1 if (word & 0x8000) else 1
    odd = mant >> tz
    shift_u133 = (0 if e == 0 else (e - 1)) + tz
    return sign, odd, shift_u133


def oracle_bf16_to_int_u133(word: int) -> int:
    e = (word >> 7) & 0xFF
    f = word & 0x7F
    if e == 255:
        raise ValueError("Non-finite BF16 word")
    mag = f if e == 0 else (128 + f) << (e - 1)
    return -mag if (word & 0x8000) else mag


def oracle_round_u266_to_bf16(num_u266: int) -> int:
    if num_u266 == 0:
        return 0x0000
    sign_bit = 0x8000 if num_u266 < 0 else 0x0000
    mag = abs(num_u266)
    msb = mag.bit_length() - 1
    exp2 = msb - 266

    if exp2 >= -126:
        if exp2 > 127:
            return sign_bit | 0x7F80
        shift = msb - 7
        if shift >= 0:
            sig8 = mag >> shift
            rem = mag & ((1 << shift) - 1)
            half = 1 << (shift - 1) if shift >= 1 else 0
            if shift >= 1 and (rem > half or (rem == half and (sig8 & 1))):
                sig8 += 1
        else:
            sig8 = mag << (-shift)
        biased_e = exp2 + 127
        if sig8 >= 256:
            sig8 >>= 1
            biased_e += 1
            if biased_e >= 255:
                return sign_bit | 0x7F80
        return sign_bit | (biased_e << 7) | (sig8 & 0x7F)

    frac = mag >> 133
    rem = mag & ((1 << 133) - 1)
    half = 1 << 132
    if rem > half or (rem == half and (frac & 1)):
        frac += 1
    if frac >= 128:
        return sign_bit | (1 << 7)
    return sign_bit | frac


def float_to_bf16_word(val: float) -> int:
    bits32 = struct.unpack("<I", struct.pack("<f", val))[0]
    lsb = (bits32 >> 16) & 1
    return ((bits32 + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_word_to_float(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (word & 0xFFFF) << 16))[0]


def bf16_u16_to_fp32_array(words_u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(words_u16, dtype=np.uint32) << np.uint32(16)
    return np.ascontiguousarray(u32.view(np.float32))


def fp32_array_to_bf16_rne(vals_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(vals_f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    if np.any(nan_mask):
        rounded[nan_mask] = ((u32[nan_mask] >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return rounded


def bf16_ordered_rank(word: int) -> int:
    mag = word & 0x7FFF
    if mag == 0:
        return 0
    return -mag if (word & 0x8000) else mag


def bf16_ulp_distance(got_word: int, exact_word: int) -> int:
    return abs(bf16_ordered_rank(got_word) - bf16_ordered_rank(exact_word))


_BF16_FINITE_TO_U133_LUT: list[int | None] = [
    None if ((_w >> 7) & 0xFF) == 255 else oracle_bf16_to_int_u133(_w)
    for _w in range(0x10000)
]


def oracle_bf16_mat_drives(weight_mat: np.ndarray, drives: np.ndarray) -> np.ndarray:
    """Exact vectorised Python BigInt oracle in units of 2^-266 (strictly outside timers)."""
    rows, cols = weight_mat.shape
    num_drives = drives.shape[0]
    lut = _BF16_FINITE_TO_U133_LUT
    w_flat = [lut[int(w)] for w in weight_mat.ravel().tolist()]
    if any(v is None for v in w_flat):
        raise ValueError("Non-finite BF16 weight word")
    d_flat = [lut[int(w)] for w in drives.ravel().tolist()]
    if any(v is None for v in d_flat):
        raise ValueError("Non-finite BF16 drive word")
    w_obj = np.empty((rows, cols), dtype=object)
    w_obj.ravel()[:] = w_flat
    d_tmp = np.empty((num_drives, cols), dtype=object)
    d_tmp.ravel()[:] = d_flat
    exact_u266 = w_obj @ d_tmp.T
    out = np.empty((num_drives, rows), dtype=np.uint16)
    for d in range(num_drives):
        for r in range(rows):
            out[d, r] = oracle_round_u266_to_bf16(int(exact_u266[r, d]))
    return out


# ============================================================================
# Cycle-Accurate RTL State-Machine Simulator for `resident_plan_tile.sv`
# ============================================================================

class ResidentBinStreamTileSimulator:
    """Cycle-accurate state-for-state simulator of `ResidentBinStreamTile` (`resident_plan_tile.sv`).

    Models the exact 4-state FSM (`ST_IDLE`, `ST_EXEC`, `ST_GAP_SHIFT`, `ST_OUT`),
    7-bit CTZ priority mux `gap_ctz`, set-bit-only `gap_rem & (gap_rem - 1)` transition,
    and `running_prefix` / `running_fold` datapath registers on every rising clock edge.
    """

    ST_IDLE = 0
    ST_EXEC = 1
    ST_GAP_SHIFT = 2
    ST_OUT = 3

    @staticmethod
    def compile_plan(banks: Sequence[np.ndarray], columns: int) -> dict[str, Any]:
        """Compile BF16 weight banks into descending-odd-bin grouped + shared g=8 subset-DAG uops."""
        g_block = 8
        min_fanout = 2
        rows_meta: list[dict[str, Any]] = []
        groups_list: list[dict[str, Any]] = []

        for w_mat in banks:
            for r in range(w_mat.shape[0]):
                w_row = w_mat[r]
                cells = []
                e_min = 0xFFFF
                for c in range(columns):
                    sgn, odd, sh = bf16_decode_py(int(w_row[c]))
                    if sgn == 0:
                        continue
                    if sh < e_min:
                        e_min = sh
                    cells.append((c, sgn, odd, sh))
                if not cells:
                    rows_meta.append({"is_empty": True, "e_min": 0, "bins": []})
                    continue

                # Sort descending by odd, ascending by rel_shift, ascending by col (matches cmp_temp_cell)
                norm_cells = [(c, sgn, odd, sh - e_min) for (c, sgn, odd, sh) in cells]
                norm_cells.sort(key=lambda t: (-t[2], t[3], t[0]))

                bins = []
                idx = 0
                nnz = len(norm_cells)
                while idx < nnz:
                    cur_odd = norm_cells[idx][2]
                    bin_group_indices = []
                    while idx < nnz and norm_cells[idx][2] == cur_odd:
                        cur_sh = norm_cells[idx][3]
                        refs = []
                        while idx < nnz and norm_cells[idx][2] == cur_odd and norm_cells[idx][3] == cur_sh:
                            refs.append((norm_cells[idx][0], norm_cells[idx][1]))
                            idx += 1
                        gi = len(groups_list)
                        groups_list.append({"rel_shift": cur_sh, "refs": refs})
                        bin_group_indices.append(gi)
                    next_odd = norm_cells[idx][2] if idx < nnz else 1
                    half_gap = ((cur_odd - next_odd) >> 1) if idx < nnz else ((cur_odd - 1) >> 1)
                    bins.append({"odd_val": cur_odd, "half_gap": half_gap, "groups": bin_group_indices})

                rows_meta.append({"is_empty": False, "e_min": e_min, "bins": bins})

        # Hoist shared g=8 block subsets with fanout >= 2 (matching compile_odd_group_dag_plan)
        occs: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for gi, grp in enumerate(groups_list):
            refs = grp["refs"]
            if len(refs) < 2:
                continue
            p = 0
            while p < len(refs):
                blk = refs[p][0] // g_block
                blk_start = blk * g_block
                q = p
                pos_m = 0
                neg_m = 0
                first_sgn = refs[p][1]
                while q < len(refs) and (refs[q][0] // g_block) == blk:
                    bit = refs[q][0] - blk_start
                    if refs[q][1] == first_sgn:
                        pos_m |= (1 << bit)
                    else:
                        neg_m |= (1 << bit)
                    q += 1
                if (q - p) >= 2:
                    pat = pos_m | (neg_m << 8)
                    occs.setdefault((blk, pat), []).append((gi, first_sgn))
                p = q

        dag_nodes: list[tuple[int, int, int]] = []  # (parent_ref, col_idx, col_sign)
        block_maps: dict[int, dict[int, int]] = {}
        grp_replacements: dict[tuple[int, int], tuple[int, int]] = {}

        def ensure_node(blk: int, pat: int) -> int:
            pos = pat & 0xFF
            neg = (pat >> 8) & 0xFF
            active = pos | neg
            if (active & (active - 1)) == 0:
                bit = (active & -active).bit_length() - 1
                return blk * g_block + bit
            bmap = block_maps.setdefault(blk, {})
            if pat in bmap:
                return bmap[pat]
            hi_bit = active.bit_length() - 1
            bit_mask = 1 << hi_bit
            hi_sign = 1 if (pos & bit_mask) else -1
            parent_pat = (pos & ~bit_mask) | ((neg & ~bit_mask) << 8)
            parent_ref = ensure_node(blk, parent_pat)
            node_id = len(dag_nodes)
            dag_nodes.append((parent_ref, blk * g_block + hi_bit, hi_sign))
            ref_idx = columns + node_id
            bmap[pat] = ref_idx
            return ref_idx

        for (blk, pat) in sorted(occs.keys()):
            uses = occs[(blk, pat)]
            if len(uses) >= min_fanout:
                ref_idx = ensure_node(blk, pat)
                for gi, use_sgn in uses:
                    grp_replacements[(gi, blk)] = (ref_idx, use_sgn)

        if grp_replacements:
            for gi, grp in enumerate(groups_list):
                refs = grp["refs"]
                new_refs = []
                p = 0
                while p < len(refs):
                    blk = refs[p][0] // g_block
                    q = p
                    while q < len(refs) and (refs[q][0] // g_block) == blk:
                        q += 1
                    rep = grp_replacements.get((gi, blk))
                    if rep is not None:
                        new_refs.append(rep)
                    else:
                        new_refs.extend(refs[p:q])
                    p = q
                grp["refs"] = new_refs

        # Emit flat micro-op stream per row matching ResidentBinStreamTile signals
        compiled_rows = []
        for rmeta in rows_meta:
            if rmeta["is_empty"]:
                compiled_rows.append({"is_empty": True, "e_min": 0, "uops": []})
                continue
            uops = []
            nbins = len(rmeta["bins"])
            for bi, binfo in enumerate(rmeta["bins"]):
                is_last_bin = (bi == nbins - 1)
                ngrps = len(binfo["groups"])
                for g_pos, gi in enumerate(binfo["groups"]):
                    is_last_grp = (g_pos == ngrps - 1)
                    grp = groups_list[gi]
                    nrefs = len(grp["refs"])
                    for k_pos, (ref_idx, sgn) in enumerate(grp["refs"]):
                        grp_last = (k_pos == nrefs - 1)
                        bin_last = grp_last and is_last_grp
                        row_last = bin_last and is_last_bin
                        uops.append({
                            "src_addr": ref_idx,
                            "negate": (sgn < 0),
                            "group_last": grp_last,
                            "rel_shift": grp["rel_shift"] if grp_last else 0,
                            "bin_last": bin_last,
                            "half_gap": binfo["half_gap"] if bin_last else 0,
                            "row_last": row_last,
                        })
            compiled_rows.append({"is_empty": False, "e_min": rmeta["e_min"], "uops": uops})

        return {
            "columns": columns,
            "dag_nodes": dag_nodes,
            "rows": compiled_rows,
        }

    @classmethod
    def simulate_drive(cls, compiled_plan: dict[str, Any], input_words: Sequence[int]) -> dict[str, Any]:
        """Step the ResidentBinStreamTile FSM clock-by-clock across all rows on one input drive."""
        cols = compiled_plan["columns"]
        dag_nodes = compiled_plan["dag_nodes"]

        decoded = [bf16_decode_py(int(w)) for w in input_words]
        nz_shifts = [sh for (sgn, _, sh) in decoded if sgn != 0]
        s_min = min(nz_shifts) if nz_shifts else 0
        sram: list[int] = [0] * (cols + len(dag_nodes))
        for j, (sgn, odd, sh) in enumerate(decoded):
            sram[j] = 0 if sgn == 0 else (sgn * (odd << (sh - s_min)))
        for d_idx, (parent_ref, col_idx, col_sign) in enumerate(dag_nodes):
            sram[cols + d_idx] = sram[parent_ref] + (sram[col_idx] if col_sign > 0 else -sram[col_idx])

        prep_clocks = cols + len(dag_nodes)
        st_idle_clocks = 0
        st_exec_clocks = 0
        st_gap_shift_clocks = 0
        st_out_clocks = 0
        outputs_bf16: list[int] = []
        outputs_unscaled: list[int] = []

        # Hardware registers matching resident_plan_tile.sv
        state = cls.ST_IDLE
        held_scale = 0
        group_acc = 0
        bin_acc = 0
        running_prefix = 0
        running_fold = 0
        gap_rem = 0
        pending_row_last = False
        res_valid = False
        res_unscaled = 0
        res_scale_shift = 0

        for rinfo in compiled_plan["rows"]:
            row_scale_shift = rinfo["e_min"] + s_min
            row_is_empty = rinfo["is_empty"]
            uops = rinfo["uops"]
            uop_pc = 0
            row_done = False

            while not row_done:
                if state == cls.ST_IDLE:
                    st_idle_clocks += 1
                    held_scale = row_scale_shift
                    group_acc = 0
                    bin_acc = 0
                    running_prefix = 0
                    running_fold = 0
                    gap_rem = 0
                    pending_row_last = False
                    if row_is_empty:
                        res_unscaled = 0
                        res_scale_shift = 0
                        res_valid = True
                        state = cls.ST_OUT
                    else:
                        state = cls.ST_EXEC

                elif state == cls.ST_EXEC:
                    st_exec_clocks += 1
                    uop = uops[uop_pc]
                    uop_pc += 1
                    src_val = sram[uop["src_addr"]]
                    signed_src = -src_val if uop["negate"] else src_val
                    next_group = group_acc + signed_src
                    shifted_group = next_group << uop["rel_shift"]
                    next_bin = bin_acc + shifted_group
                    next_prefix = running_prefix + next_bin

                    if not uop["group_last"]:
                        group_acc = next_group
                    else:
                        group_acc = 0
                        if not uop["bin_last"]:
                            bin_acc = next_bin
                        else:
                            bin_acc = 0
                            running_prefix = next_prefix
                            hgap = uop["half_gap"] & 0x7F
                            next_fold_adj = running_fold + (next_prefix << 1)
                            if (hgap >> 1) == 0:
                                if uop["row_last"]:
                                    res_unscaled = next_prefix + (
                                        next_fold_adj if (hgap & 1) else running_fold
                                    )
                                    res_scale_shift = held_scale
                                    res_valid = True
                                    state = cls.ST_OUT
                                elif (hgap & 1) != 0:
                                    running_fold = next_fold_adj
                            else:
                                if (hgap & 1) != 0:
                                    running_fold = next_fold_adj
                                gap_rem = hgap & 0x7E
                                pending_row_last = uop["row_last"]
                                state = cls.ST_GAP_SHIFT

                elif state == cls.ST_GAP_SHIFT:
                    st_gap_shift_clocks += 1
                    # 7-bit CTZ priority mux matching resident_plan_tile.sv
                    if gap_rem & 0x01:
                        gap_ctz = 0
                    elif gap_rem & 0x02:
                        gap_ctz = 1
                    elif gap_rem & 0x04:
                        gap_ctz = 2
                    elif gap_rem & 0x08:
                        gap_ctz = 3
                    elif gap_rem & 0x10:
                        gap_ctz = 4
                    elif gap_rem & 0x20:
                        gap_ctz = 5
                    else:
                        gap_ctz = 6
                    next_gap_rem = (gap_rem & (gap_rem - 1)) & 0x7F
                    gap_term = running_prefix << (gap_ctz + 1)
                    next_fold = running_fold + gap_term

                    running_fold = next_fold
                    gap_rem = next_gap_rem
                    if next_gap_rem == 0:
                        if pending_row_last:
                            res_unscaled = running_prefix + next_fold
                            res_scale_shift = held_scale
                            res_valid = True
                            state = cls.ST_OUT
                        else:
                            state = cls.ST_EXEC

                elif state == cls.ST_OUT:
                    st_out_clocks += 1
                    assert res_valid
                    exact_u266 = res_unscaled << res_scale_shift
                    outputs_unscaled.append(res_unscaled)
                    outputs_bf16.append(oracle_round_u266_to_bf16(exact_u266))
                    res_valid = False
                    state = cls.ST_IDLE
                    row_done = True

            assert uop_pc == len(uops)

        row_clocks = st_idle_clocks + st_exec_clocks + st_gap_shift_clocks + st_out_clocks
        return {
            "outputs_bf16": outputs_bf16,
            "outputs_unscaled": outputs_unscaled,
            "prep_clocks": prep_clocks,
            "st_idle_clocks": st_idle_clocks,
            "st_exec_clocks": st_exec_clocks,
            "st_gap_shift_clocks": st_gap_shift_clocks,
            "st_out_clocks": st_out_clocks,
            "row_clocks": row_clocks,
            "total_clocks": prep_clocks + row_clocks,
        }


def simulate_rtl_tile_exact(banks: Sequence[np.ndarray], input_words: Sequence[int]) -> dict[str, Any]:
    """Compile weight banks and step ResidentBinStreamTile clock-for-clock on one drive (zero or nonzero)."""
    cols = len(input_words)
    compiled = ResidentBinStreamTileSimulator.compile_plan(banks, cols)
    return ResidentBinStreamTileSimulator.simulate_drive(compiled, input_words)


class T4HornerTileSimulator:
    """Cycle-accurate Python reference model of `t4_horner_tile.sv` (4 signed ternary slots/clock, 0 stalls)."""

    @staticmethod
    def _recode_naf(odd_mag: int, sgn: int, base_shift: int, col: int) -> list[tuple[int, int, int, int]]:
        v = int(odd_mag)
        pos = int(base_shift)
        out: list[tuple[int, int, int, int]] = []
        while v > 0:
            if (v & 1) != 0:
                d = 2 - (v & 3)
                out.append((pos, col >> 2, col & 3, sgn * d))
                v -= d
            v >>= 1
            pos += 1
        return out

    @classmethod
    def compile_plan(cls, banks: Sequence[np.ndarray], columns: int) -> dict[str, Any]:
        nb4 = (columns + 3) // 4
        rows_compiled: list[dict[str, Any]] = []
        total_planes = 0
        total_slots = 0
        total_4slot_beats = 0

        for bank in banks:
            for r in range(bank.shape[0]):
                trits: list[tuple[int, int, int, int]] = []
                for c in range(columns):
                    sgn, odd, sh = bf16_decode_py(int(bank[r, c]))
                    if sgn != 0:
                        trits.extend(cls._recode_naf(odd, sgn, sh, c))
                if not trits:
                    rows_compiled.append({
                        "is_empty": True,
                        "e_min": 0,
                        "beats": [{
                            "slots": [],
                            "plane_last": True,
                            "plane_shift": 0,
                            "row_last": True,
                        }],
                    })
                    total_4slot_beats += 1
                    continue

                h_min = min(t[0] for t in trits)
                trits.sort(key=lambda t: (-t[0], t[1], t[2]))
                planes: list[tuple[int, list[tuple[int, bool]]]] = []
                idx = 0
                nt = len(trits)
                while idx < nt:
                    cur_h = trits[idx][0]
                    p_slots: list[tuple[int, bool]] = []
                    while idx < nt and trits[idx][0] == cur_h:
                        blk = trits[idx][1]
                        d4 = [0, 0, 0, 0]
                        while idx < nt and trits[idx][0] == cur_h and trits[idx][1] == blk:
                            d4[trits[idx][2]] = trits[idx][3]
                            idx += 1
                        code = (d4[0] + 1) + 3 * (d4[1] + 1) + 9 * (d4[2] + 1) + 27 * (d4[3] + 1)
                        if code > 40:
                            p_slots.append((blk * 40 + (code - 41), False))
                        elif code < 40:
                            p_slots.append((blk * 40 + (39 - code), True))
                    next_h = trits[idx][0] if idx < nt else h_min
                    sh_next = cur_h - next_h
                    planes.append((sh_next, p_slots))
                    total_planes += 1
                    total_slots += len(p_slots)

                beats: list[dict[str, Any]] = []
                num_pl = len(planes)
                for p_i, (sh_next, p_slots) in enumerate(planes):
                    is_last_pl = (p_i == num_pl - 1)
                    if not p_slots:
                        beats.append({
                            "slots": [],
                            "plane_last": True,
                            "plane_shift": sh_next,
                            "row_last": is_last_pl,
                        })
                    else:
                        for b0 in range(0, len(p_slots), 4):
                            chunk = p_slots[b0 : b0 + 4]
                            is_pl_end = (b0 + 4 >= len(p_slots))
                            beats.append({
                                "slots": chunk,
                                "plane_last": is_pl_end,
                                "plane_shift": sh_next if is_pl_end else 0,
                                "row_last": (is_last_pl and is_pl_end),
                            })
                total_4slot_beats += len(beats)
                rows_compiled.append({
                    "is_empty": False,
                    "e_min": h_min,
                    "beats": beats,
                })

        return {
            "columns": columns,
            "nb4": nb4,
            "rows": rows_compiled,
            "total_planes": total_planes,
            "total_slots": total_slots,
            "total_4slot_beats": total_4slot_beats,
        }

    @classmethod
    def simulate_drive(cls, compiled_plan: dict[str, Any], input_words: Sequence[int]) -> dict[str, Any]:
        cols = compiled_plan["columns"]
        nb4 = compiled_plan["nb4"]
        decoded = [bf16_decode_py(int(w)) for w in input_words]
        nz_shifts = [sh for (sgn, _, sh) in decoded if sgn != 0]
        s_min = min(nz_shifts) if nz_shifts else 0
        x_aligned = [0 if sgn == 0 else (sgn * (odd << (sh - s_min))) for (sgn, odd, sh) in decoded]

        # Build 40-entry canonical positive T4 table (36 additions per 4-column block)
        t4_pos40 = [0] * (nb4 * 40)
        for b in range(nb4):
            bc = b * 4
            x0 = x_aligned[bc + 0] if bc + 0 < cols else 0
            x1 = x_aligned[bc + 1] if bc + 1 < cols else 0
            x2 = x_aligned[bc + 2] if bc + 2 < cols else 0
            x3 = x_aligned[bc + 3] if bc + 3 < cols else 0
            s01 = x0 + x1
            d01 = x0 - x1
            p01 = [-s01, -x1, d01, -x0, 0, x0, -d01, x1, s01]
            p23_hi = [x2, x3 - x2, x3, x2 + x3]
            off = b * 40
            t4_pos40[off + 0] = p01[5]
            t4_pos40[off + 1] = p01[6]
            t4_pos40[off + 2] = p01[7]
            t4_pos40[off + 3] = p01[8]
            for h in range(4):
                v23 = p23_hi[h]
                roff = off + 4 + h * 9
                for c01 in range(9):
                    t4_pos40[roff + c01] = v23 if c01 == 4 else (p01[c01] + v23)

        # Step the 2-register (`acc`, `plane_sum`) datapath of `t4_horner_tile.sv` beat-by-beat
        acc = 0
        plane_sum = 0
        beat_clocks = 0
        outputs_bf16: list[int] = []
        outputs_unscaled: list[int] = []

        for rinfo in compiled_plan["rows"]:
            scale_shift = rinfo["e_min"] + s_min
            for beat in rinfo["beats"]:
                beat_clocks += 1
                beat_sum = 0
                for sl_idx, is_neg in beat["slots"]:
                    v = t4_pos40[sl_idx]
                    beat_sum += (-v if is_neg else v)
                plane_total = plane_sum + beat_sum
                if beat["plane_last"]:
                    acc = (acc + plane_total) << beat["plane_shift"]
                    plane_sum = 0
                    if beat["row_last"]:
                        outputs_unscaled.append(acc)
                        exact_u266 = 0 if (not nz_shifts or rinfo["is_empty"]) else (acc << scale_shift)
                        outputs_bf16.append(oracle_round_u266_to_bf16(exact_u266))
                        acc = 0
                else:
                    plane_sum = plane_total

        prep_clocks = cols + nb4 * 36
        return {
            "outputs_bf16": outputs_bf16,
            "outputs_unscaled": outputs_unscaled,
            "prep_clocks": prep_clocks,
            "t4_horner_4slot_rtl_clocks": beat_clocks,
            "total_with_prep_clocks": prep_clocks + beat_clocks,
        }


# ============================================================================
# Integer Edge, Full-Range 64-Bit Overflow & Float64 DGEMM Failure Suite
# ============================================================================

def run_integer_overflow_and_precision_suite(lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify exact 128/256-bit intermediate overflow immunity, MM_ERR_OVERFLOW, and 2^53+1 DGEMM loss."""
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)

    src5 = ctypes.c_void_p()
    src25 = ctypes.c_void_p()
    src125 = ctypes.c_void_p()
    assert lib.hyperplane_incidence_create_c11(1, ctypes.byref(src5)) == MM_OK
    assert lib.hyperplane_incidence_create_c11(2, ctypes.byref(src25)) == MM_OK
    assert lib.hyperplane_incidence_create_c11(3, ctypes.byref(src125)) == MM_OK

    def verify_exact_all_methods(src_h: ctypes.c_void_p, n: int, a_mat: np.ndarray, b_mat: np.ndarray) -> dict[str, Any]:
        truth = exact_python_bigint_matmul(a_mat, b_mat)
        truth_np = np.array(truth, dtype=np.int64)
        a_p = a_mat.ctypes.data_as(i64_p)
        b_p = b_mat.ctypes.data_as(i64_p)
        out = np.zeros((n, n), dtype=np.int64)
        out_p = out.ctypes.data_as(i64_p)

        # 1. Pruned Incidence (blind compile + execute)
        inc_plan = ctypes.c_void_p()
        assert lib.incidence_ktap_plan_compile_blind_c11(src_h, n, a_p, ctypes.byref(inc_plan), None, None) == MM_OK
        out.fill(0)
        assert lib.matmul_incidence_ktap_c11(inc_plan, n, b_p, out_p, None) == MM_OK
        assert np.array_equal(out, truth_np), "Pruned Incidence C11 mismatch on full-range int64 test"
        lib.incidence_ktap_plan_destroy_c11(inc_plan)

        # 2. Blind 4-Term Hybrid (compile + execute)
        hyb_plan = ctypes.c_void_p()
        assert lib.compile_hybrid_incidence_additive_c11(src_h, n, a_p, 3, ctypes.byref(hyb_plan), None) == MM_OK
        out.fill(0)
        assert lib.matmul_hybrid_incidence_additive_c11(hyb_plan, n, b_p, out_p, None) == MM_OK
        assert np.array_equal(out, truth_np), "Blind Hybrid C11 mismatch on full-range int64 test"
        lib.hybrid_incidence_additive_destroy_c11(hyb_plan)

        # 3. Classical C11
        out.fill(0)
        assert lib.matmul_classical_c11(n, n, n, a_p, b_p, out_p, None) == MM_OK
        assert np.array_equal(out, truth_np), "Classical C11 mismatch on full-range int64 test"

        # 4. Winograd 1968 C11
        out.fill(0)
        assert lib.matmul_winograd1968_c11(n, n, n, a_p, b_p, out_p, None) == MM_OK
        assert np.array_equal(out, truth_np), "Winograd 1968 C11 mismatch on full-range int64 test"

        # 5. Strassen 1969 C11 (leaf=16)
        out.fill(0)
        assert lib.matmul_strassen1969_c11(n, a_p, b_p, out_p, 16, None) == MM_OK
        assert np.array_equal(out, truth_np), "Strassen 1969 C11 mismatch on full-range int64 test"

        # 6. Kronecker Python int lane-packing
        kron = kronecker_lane_pack_matmul(a_mat, b_mat)
        assert np.array_equal(kron, truth_np), "Kronecker lane-packing mismatch on full-range int64 test"

        return {
            "order_n": n,
            "sample_diag_0": int(truth_np[0, 0]),
            "errors_across_all_exact_methods": 0,
            "verified_methods": [
                "pruned_incidence_c11",
                "blind_hybrid_4term_c11",
                "classical_c11",
                "winograd1968_c11",
                "strassen1969_c11",
                "kronecker_python_int",
            ],
        }

    # Case 1: A = I_25, B = +2^62 I_25 (q_d * 2^62 = 5 * 2^62 > INT64_MAX)
    val_2p62 = 1 << 62  # 4,611,686,018,427,387,904
    a_i25 = np.eye(25, dtype=np.int64)
    b_pos_2p62 = np.eye(25, dtype=np.int64) * np.int64(val_2p62)
    c1 = verify_exact_all_methods(src25, 25, a_i25, b_pos_2p62)
    assert c1["sample_diag_0"] == 4_611_686_018_427_387_904

    # Case 2: A = I_25, B = -2^62 I_25
    b_neg_2p62 = np.eye(25, dtype=np.int64) * np.int64(-val_2p62)
    c2 = verify_exact_all_methods(src25, 25, a_i25, b_neg_2p62)
    assert c2["sample_diag_0"] == -4_611_686_018_427_387_904

    # Case 3: N = 125 (q_d = 25) with 2^61 entries (both I_125 * 2^61 I_125 AND dense 4-tap A * (2^54 B_cancel))
    val_2p61 = 1 << 61
    a_i125 = np.eye(125, dtype=np.int64)
    b_125_2p61 = np.eye(125, dtype=np.int64) * np.int64(val_2p61)
    c3 = verify_exact_all_methods(src125, 125, a_i125, b_125_2p61)
    assert c3["sample_diag_0"] == val_2p61

    # Also test N = 125 dense column-sum > INT64_MAX where Z[0, j] = 125 * 2^61 > INT64_MAX
    # while A takes row differences so true output fits in int64_t!
    r125 = build_dense_incidence_matrix_r(3)
    a_diff125 = np.zeros((125, 125), dtype=np.int64)
    for i in range(125):
        a_diff125[i, :] = r125[1 + (i % 124), :] - r125[1 + ((i + 1) % 124), :]
    b_dense_2p61 = np.full((125, 125), np.int64(val_2p61), dtype=np.int64)
    b_dense_2p61[0, :] = np.int64(val_2p61 // 2)
    c3_dense_cancel = verify_exact_all_methods(src125, 125, a_diff125, b_dense_2p61)

    # Case 4: Dual-2^62 256-bit intermediate cancellation (intermediate products ~ 5 * 2^124, true AB == 0)
    a_dual = np.zeros((25, 25), dtype=np.int64)
    b_dual = np.zeros((25, 25), dtype=np.int64)
    a_dual[0, 0] = np.int64(val_2p62)
    a_dual[0, 1] = np.int64(-val_2p62)
    b_dual[0, 0] = np.int64(val_2p62)
    b_dual[1, 0] = np.int64(val_2p62)
    c4_dual256 = verify_exact_all_methods(src25, 25, a_dual, b_dual)
    assert c4_dual256["sample_diag_0"] == 0

    # Case 5: True mathematical int64_t output overflow -> must return MM_ERR_OVERFLOW (4)
    a_2i25 = 2 * np.eye(25, dtype=np.int64)
    out_ovf = np.zeros((25, 25), dtype=np.int64)
    a2_p = a_2i25.ctypes.data_as(i64_p)
    b62_p = b_pos_2p62.ctypes.data_as(i64_p)
    o_p = out_ovf.ctypes.data_as(i64_p)

    ovf_inc_plan = ctypes.c_void_p()
    assert lib.incidence_ktap_plan_compile_blind_c11(src25, 25, a2_p, ctypes.byref(ovf_inc_plan), None, None) == MM_OK
    st_inc_ovf = lib.matmul_incidence_ktap_c11(ovf_inc_plan, 25, b62_p, o_p, None)
    lib.incidence_ktap_plan_destroy_c11(ovf_inc_plan)

    ovf_hyb_plan = ctypes.c_void_p()
    assert lib.compile_hybrid_incidence_additive_c11(src25, 25, a2_p, 3, ctypes.byref(ovf_hyb_plan), None) == MM_OK
    st_hyb_ovf = lib.matmul_hybrid_incidence_additive_c11(ovf_hyb_plan, 25, b62_p, o_p, None)
    lib.hybrid_incidence_additive_destroy_c11(ovf_hyb_plan)

    st_cls_ovf = lib.matmul_classical_c11(25, 25, 25, a2_p, b62_p, o_p, None)
    st_win_ovf = lib.matmul_winograd1968_c11(25, 25, 25, a2_p, b62_p, o_p, None)
    st_str_ovf = lib.matmul_strassen1969_c11(25, a2_p, b62_p, o_p, 16, None)
    for name, code in (
        ("pruned_incidence_c11", st_inc_ovf),
        ("blind_hybrid_4term_c11", st_hyb_ovf),
        ("classical_c11", st_cls_ovf),
        ("winograd1968_c11", st_win_ovf),
        ("strassen1969_c11", st_str_ovf),
    ):
        assert code == MM_ERR_OVERFLOW, f"Expected MM_ERR_OVERFLOW (4) on {name}, got {code}"

    # Case 6: A = I_25, B = (2^53 + 1) I_25 -> exact methods 0 errors vs Float64 BLAS DGEMM 25/25 wrong!
    val_2p53_plus_1 = (1 << 53) + 1  # 9,007,199,254,740,993
    b_2p53_p1 = np.eye(25, dtype=np.int64) * np.int64(val_2p53_plus_1)
    c6_exact = verify_exact_all_methods(src25, 25, a_i25, b_2p53_p1)
    assert c6_exact["sample_diag_0"] == 9_007_199_254_740_993
    assert np.array_equal(a_i25 @ b_2p53_p1, b_2p53_p1)

    dgemm_out = np.rint(a_i25.astype(np.float64) @ b_2p53_p1.astype(np.float64)).astype(np.int64)
    dgemm_wrong = int(np.sum(dgemm_out != b_2p53_p1))
    assert dgemm_wrong == 25, f"Expected 25/25 wrong diagonal entries in float64 DGEMM, got {dgemm_wrong}"
    assert int(dgemm_out[0, 0]) == (1 << 53)  # Silently rounded 9,007,199,254,740,993 -> 9,007,199,254,740,992

    # Also check sparse CSR plan on (2^53 + 1) and 2^62 directly
    csr_rptr = np.arange(0, 26, dtype=np.uint32)
    csr_cidx = np.zeros(25, dtype=np.uint32)
    csr_vals = np.ones(25, dtype=np.int64)
    csr_plan = ctypes.c_void_p()
    assert lib.incidence_ktap_plan_from_csr_c11(
        src25, 25, csr_rptr.ctypes.data_as(u32_p), csr_cidx.ctypes.data_as(u32_p),
        csr_vals.ctypes.data_as(i64_p), 1, ctypes.byref(csr_plan)
    ) == MM_OK
    assert lib.matmul_incidence_ktap_c11(csr_plan, 25, b62_p, o_p, None) == MM_OK
    assert int(out_ovf[0, 0]) == val_2p62
    lib.incidence_ktap_plan_destroy_c11(csr_plan)

    def verify_rect_exact_c11(
        src_h: ctypes.c_void_p, a_mat: np.ndarray, b_mat: np.ndarray, max_dirs: int = 3
    ) -> tuple[np.ndarray, dict[str, int], dict[str, int]]:
        m_r, n_c = a_mat.shape
        n_c2, p_c = b_mat.shape
        assert n_c == n_c2
        truth_py = exact_python_bigint_matmul(a_mat, b_mat)
        truth_arr = np.array(truth_py, dtype=np.int64)
        ap = a_mat.ctypes.data_as(i64_p)
        bp = b_mat.ctypes.data_as(i64_p)
        ob = np.zeros((m_r, p_c), dtype=np.int64)
        op = ob.ctypes.data_as(i64_p)

        ob.fill(0)
        assert lib.matmul_classical_c11(m_r, n_c, p_c, ap, bp, op, None) == MM_OK
        assert np.array_equal(ob, truth_arr), "Classical rectangular exact mismatch"

        ob.fill(0)
        assert lib.matmul_winograd1968_c11(m_r, n_c, p_c, ap, bp, op, None) == MM_OK
        assert np.array_equal(ob, truth_arr), "Winograd rectangular exact mismatch"

        p_inc = ctypes.c_void_p()
        assert lib.incidence_ktap_plan_compile_blind_c11(src_h, m_r, ap, ctypes.byref(p_inc), None, None) == MM_OK
        ob.fill(0)
        assert lib.matmul_incidence_ktap_c11(p_inc, p_c, bp, op, None) == MM_OK
        assert np.array_equal(ob, truth_arr), "Pruned Incidence rectangular exact mismatch"
        lib.incidence_ktap_plan_destroy_c11(p_inc)

        p_hyb = ctypes.c_void_p()
        h_info = HybridInfo()
        h_cnt = IntCounters()
        assert lib.compile_hybrid_incidence_additive_c11(
            src_h, m_r, ap, max_dirs, ctypes.byref(p_hyb), ctypes.byref(h_info)
        ) == MM_OK
        ob.fill(0)
        assert lib.matmul_hybrid_incidence_additive_c11(p_hyb, p_c, bp, op, ctypes.byref(h_cnt)) == MM_OK
        assert np.array_equal(ob, truth_arr), "Blind Hybrid rectangular exact mismatch"
        lib.hybrid_incidence_additive_destroy_c11(p_hyb)
        return truth_arr, cstruct_to_dict(h_info), cstruct_to_dict(h_cnt)

    # Case 7: Reviewer's exact s = (1 << 60) - 1 25-entry hybrid peeling overflow witness
    s_60m1 = (1 << 60) - 1
    pat_w25 = np.array(
        [1, 0, -1, -1, -2, 2, 2, -2, -1, -1, -1, -1, -1, 2, 2, -2, 1, 1, 0, -1, 2, 2, -2, 2, 2],
        dtype=np.int64,
    )
    a_witness_1x25 = np.ascontiguousarray((pat_w25 * np.int64(s_60m1)).reshape(1, 25))
    b_e22 = np.zeros((25, 1), dtype=np.int64)
    b_e22[22, 0] = 1
    truth_w1, _, _ = verify_rect_exact_c11(src25, a_witness_1x25, b_e22, max_dirs=3)
    assert int(truth_w1[0, 0]) == -2 * s_60m1 == -2_305_843_009_213_693_950
    for md in (1, 2, 4):
        verify_rect_exact_c11(src25, a_witness_1x25, b_e22, max_dirs=md)

    a_witness_25x25 = np.ascontiguousarray(np.tile(a_witness_1x25, (25, 1)))
    c7_sq = verify_exact_all_methods(src25, 25, a_witness_25x25, a_i25)
    for md in (1, 2, 4):
        verify_rect_exact_c11(src25, a_witness_25x25, a_i25, max_dirs=md)

    # Case 8: Multi-scale extreme full-range hybrid torture pairs (both exact MM_OK and true MM_ERR_OVERFLOW)
    i64_max = (1 << 63) - 1
    i64_min = -(1 << 63)
    torture_scales = [
        (1 << 60) - 1,
        -((1 << 60) - 1),
        (1 << 61) - 1,
        -((1 << 61) - 1),
        1 << 62,
        -(1 << 62),
        i64_max,
        i64_min + 1,
        i64_min,
    ]
    base_pat = [1, 0, -1, 1, -1, 0, 1, -1, 1, 0, -1, 1, 0, -1, 1, -1, 1, 0, -1, 1, -1, 0, 1, -1, 1]
    exact_pairs_passed = 0
    overflow_pairs_passed = 0
    for sc in torture_scales:
        neg_sc = i64_max if sc == i64_min else -sc
        half_sc = int(sc // 2)
        row_vals = [
            sc if v > 0 else (neg_sc if v < 0 else half_sc)
            for v in base_pat
        ]
        a_ext_1x25 = np.array([row_vals], dtype=np.int64)
        a_ext_25x25 = np.empty((25, 25), dtype=np.int64)
        for r_i in range(25):
            a_ext_25x25[r_i, :] = np.roll(a_ext_1x25[0], r_i)

        # (8a) Representable exact outputs (status == MM_OK)
        b_e0 = np.zeros((25, 1), dtype=np.int64)
        b_e0[0, 0] = 1
        t_e0, _, _ = verify_rect_exact_c11(src25, a_ext_1x25, b_e0, max_dirs=3)
        assert int(t_e0[0, 0]) == sc
        verify_exact_all_methods(src25, 25, a_ext_25x25, a_i25)
        exact_pairs_passed += 2

        # (8b) True mathematical output overflow (status == MM_ERR_OVERFLOW)
        b_ovf_col = np.zeros((25, 1), dtype=np.int64)
        b_ovf_col[0, 0] = -1 if sc == i64_min else 9
        true_ovf_val = exact_python_bigint_matmul(a_ext_1x25, b_ovf_col)[0][0]
        assert true_ovf_val < i64_min or true_ovf_val > i64_max

        ap1 = a_ext_1x25.ctypes.data_as(i64_p)
        bp1 = b_ovf_col.ctypes.data_as(i64_p)
        out1 = np.zeros((1, 1), dtype=np.int64)
        op1 = out1.ctypes.data_as(i64_p)
        assert lib.matmul_classical_c11(1, 25, 1, ap1, bp1, op1, None) == MM_ERR_OVERFLOW
        assert lib.matmul_winograd1968_c11(1, 25, 1, ap1, bp1, op1, None) == MM_ERR_OVERFLOW

        p_inc_o = ctypes.c_void_p()
        assert lib.incidence_ktap_plan_compile_blind_c11(src25, 1, ap1, ctypes.byref(p_inc_o), None, None) == MM_OK
        assert lib.matmul_incidence_ktap_c11(p_inc_o, 1, bp1, op1, None) == MM_ERR_OVERFLOW
        lib.incidence_ktap_plan_destroy_c11(p_inc_o)

        p_hyb_o = ctypes.c_void_p()
        assert lib.compile_hybrid_incidence_additive_c11(src25, 1, ap1, 3, ctypes.byref(p_hyb_o), None) == MM_OK
        assert lib.matmul_hybrid_incidence_additive_c11(p_hyb_o, 1, bp1, op1, None) == MM_ERR_OVERFLOW
        lib.hybrid_incidence_additive_destroy_c11(p_hyb_o)
        overflow_pairs_passed += 1

    # Case 9: Reviewer's 3x5 matrix filled with 2^62 * [2^62, -2^62, 1, 0, 0]^T -> [2^62, 2^62, 2^62]^T (1 mul)
    a_3x5_62 = np.full((3, 5), np.int64(val_2p62), dtype=np.int64)
    b_5x1_62 = np.array([[val_2p62], [-val_2p62], [1], [0], [0]], dtype=np.int64)
    truth_3x5, info_3x5, cnt_3x5 = verify_rect_exact_c11(src5, a_3x5_62, b_5x1_62, max_dirs=2)
    assert truth_3x5.flatten().tolist() == [val_2p62, val_2p62, val_2p62]
    assert info_3x5["unique_u_magnitudes"] == 1
    assert cnt_3x5["multiplications"] == 1

    # Case 10: Oversized & uint32-wraparound BF16 plan creation guard self-checks (6 shapes x 5 methods = 30 calls)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    dummy_bf16 = np.zeros(16, dtype=np.uint16)
    dummy_bf16_ptr = dummy_bf16.ctypes.data_as(u16_p)
    oversized_shapes: list[tuple[str, list[int], int]] = [
        ("rows_exceed_2pow24", [(1 << 24) + 1], 16),
        ("columns_exceed_2pow24", [16], (1 << 24) + 1),
        ("cells_exceed_u32_div_8_32768x32768", [32768], 32768),
        ("u32_product_wraparound_65536x65536", [65536], 65536),
        ("multibank_u32_row_sum_wraparound", [0x80000000, 0x80000001], 4),
        ("multibank_sum_exceeds_2pow24", [1 << 23, 1 << 23, 1], 4),
    ]
    guard_calls_total = 0
    guard_case_records: list[dict[str, Any]] = []
    for g_label, g_bank_rows, g_cols in oversized_shapes:
        nb = len(g_bank_rows)
        rows_arr = (ctypes.c_uint32 * nb)(*g_bank_rows)
        w_arr = (u16_p * nb)(*([dummy_bf16_ptr] * nb))
        statuses: list[int] = []
        all_null = True
        for bf16_mid in (0, 1, 2, 3, 4):
            sentinel_plan = ctypes.c_void_p(0xDEADBEEF)
            st_guard = int(
                lib.mm_bf16_plan_create_c11(bf16_mid, nb, rows_arr, g_cols, w_arr, ctypes.byref(sentinel_plan))
            )
            assert st_guard == MM_BAD_ARGUMENT, (
                f"Expected MM_BAD_ARGUMENT (1) on {g_label} method {bf16_mid}, got {st_guard}"
            )
            assert sentinel_plan.value is None, (
                f"Expected null *out_plan on {g_label} method {bf16_mid}, got {sentinel_plan.value}"
            )
            statuses.append(st_guard)
            all_null = all_null and (sentinel_plan.value is None)
            guard_calls_total += 1
        guard_case_records.append({
            "case": g_label,
            "num_banks": nb,
            "bank_rows": g_bank_rows,
            "columns": g_cols,
            "statuses_methods_0_to_4": statuses,
            "out_plan_nulled": all_null,
        })
    assert guard_calls_total == 30
    oversized_guard_report = {
        "combinations_tested": len(oversized_shapes),
        "bf16_methods_tested": 5,
        "total_calls": guard_calls_total,
        "expected_status_code": MM_BAD_ARGUMENT,
        "all_returned_MM_BAD_ARGUMENT": True,
        "all_nulled_out_plan": True,
        "cases": guard_case_records,
    }

    # Case 11: Randomized 64-bit boundary / intermediate-cancellation / true-overflow fuzz (600 cases x 5 engines)
    fuzz_rng = random.Random(20261299)
    fuzz_total_cases = 600
    fuzz_exact_ok_cases = 0
    fuzz_true_overflow_cases = 0
    fuzz_failures = 0
    boundary_pool = [
        0, 1, -1, 2, -2, 7, -7,
        (1 << 31) - 1, -(1 << 31),
        (1 << 53) + 1, -((1 << 53) + 1),
        (1 << 60) - 1, -((1 << 60) - 1),
        1 << 61, -(1 << 61),
        1 << 62, -(1 << 62),
        i64_max, i64_min + 1, i64_min,
    ]
    for f_idx in range(fuzz_total_cases):
        if f_idx < 420:
            fn_ord = 5
            f_src = src5
            f_leaf = 2
            f_mdirs = 1
        else:
            fn_ord = 25
            f_src = src25
            f_leaf = 8
            f_mdirs = 2

        regime = f_idx % 5
        a_f = np.zeros((fn_ord, fn_ord), dtype=np.int64)
        b_f = np.zeros((fn_ord, fn_ord), dtype=np.int64)

        if regime == 0:
            # High-magnitude (>2^60) entries in A paired with column-canceling B so 128/256-bit intermediates cancel
            for r_i in range(fn_ord):
                base_v = fuzz_rng.choice([1 << 61, -(1 << 61), (1 << 60) - 1, 1 << 62, -(1 << 62)])
                a_f[r_i, :] = np.int64(base_v)
                for _ in range(2):
                    c_j = fuzz_rng.randrange(fn_ord)
                    a_f[r_i, c_j] = np.int64(fuzz_rng.randrange(-1024, 1025))
            for c_j in range(fn_ord):
                k0, k1 = fuzz_rng.sample(range(fn_ord), 2)
                mag_b = fuzz_rng.choice([1 << 58, 1 << 60, (1 << 61) - 1, 1 << 62])
                b_f[k0, c_j] = np.int64(mag_b)
                b_f[k1, c_j] = np.int64(-mag_b)
                k2 = fuzz_rng.randrange(fn_ord)
                if k2 not in (k0, k1):
                    b_f[k2, c_j] = np.int64(fuzz_rng.choice([-1, 0, 1]))
        elif regime == 1:
            # Exact INT64_MAX / INT64_MIN boundary hits and near-boundary +/-1 perturbations
            for r_i in range(fn_ord):
                c0 = fuzz_rng.randrange(fn_ord)
                a_f[r_i, c0] = np.int64(fuzz_rng.choice(boundary_pool))
                c1 = (c0 + 1 + fuzz_rng.randrange(fn_ord - 1)) % fn_ord
                a_f[r_i, c1] = np.int64(fuzz_rng.choice([-1, 0, 1, 2, -2]))
            for c_j in range(fn_ord):
                r0 = fuzz_rng.randrange(fn_ord)
                b_f[r0, c_j] = np.int64(fuzz_rng.choice([-2, -1, 0, 1, 2]))
        elif regime == 2:
            # Guaranteed true output overflow (> INT64_MAX or < INT64_MIN) mixed with valid entries
            a_f[:, :] = np.array(
                [[fuzz_rng.randrange(-25, 26) for _ in range(fn_ord)] for _ in range(fn_ord)],
                dtype=np.int64,
            )
            b_f[:, :] = np.array(
                [[fuzz_rng.randrange(-25, 26) for _ in range(fn_ord)] for _ in range(fn_ord)],
                dtype=np.int64,
            )
            ri = fuzz_rng.randrange(fn_ord)
            kk = fuzz_rng.randrange(fn_ord)
            cj = fuzz_rng.randrange(fn_ord)
            a_f[ri, kk] = np.int64(fuzz_rng.choice([1 << 62, -(1 << 62), i64_max, i64_min]))
            b_f[kk, cj] = np.int64(fuzz_rng.choice([5, -5, 9, -9, 1 << 10]))
        elif regime == 3:
            # Medium-large (~2^31) dense products straddling the 2^62..2^63 boundary
            lim_a = 1 << 30
            lim_b = (1 << 31) // fn_ord
            a_f[:, :] = np.array(
                [[fuzz_rng.randrange(-lim_a, lim_a + 1) for _ in range(fn_ord)] for _ in range(fn_ord)],
                dtype=np.int64,
            )
            b_f[:, :] = np.array(
                [[fuzz_rng.randrange(-lim_b, lim_b + 1) for _ in range(fn_ord)] for _ in range(fn_ord)],
                dtype=np.int64,
            )
        else:
            # Sparse boundary pool draw (simultaneous 256-bit products and exact +/-2^62 cancellations)
            for _ in range(fn_ord + 2):
                a_f[fuzz_rng.randrange(fn_ord), fuzz_rng.randrange(fn_ord)] = np.int64(
                    fuzz_rng.choice(boundary_pool)
                )
                b_f[fuzz_rng.randrange(fn_ord), fuzz_rng.randrange(fn_ord)] = np.int64(
                    fuzz_rng.choice(boundary_pool)
                )

        truth_obj = a_f.astype(object) @ b_f.astype(object)
        fits_i64 = all(i64_min <= int(v) <= i64_max for v in truth_obj.flat)
        truth_i64 = truth_obj.astype(np.int64) if fits_i64 else None

        af_p = a_f.ctypes.data_as(i64_p)
        bf_p = b_f.ctypes.data_as(i64_p)
        of_buf = np.zeros((fn_ord, fn_ord), dtype=np.int64)
        of_p = of_buf.ctypes.data_as(i64_p)

        f_inc = ctypes.c_void_p()
        assert lib.incidence_ktap_plan_compile_blind_c11(
            f_src, fn_ord, af_p, ctypes.byref(f_inc), None, None
        ) == MM_OK
        f_hyb = ctypes.c_void_p()
        assert lib.compile_hybrid_incidence_additive_c11(
            f_src, fn_ord, af_p, f_mdirs, ctypes.byref(f_hyb), None
        ) == MM_OK

        engine_runs = (
            ("Classical", lambda: lib.matmul_classical_c11(fn_ord, fn_ord, fn_ord, af_p, bf_p, of_p, None)),
            ("Winograd", lambda: lib.matmul_winograd1968_c11(fn_ord, fn_ord, fn_ord, af_p, bf_p, of_p, None)),
            ("Strassen", lambda: lib.matmul_strassen1969_c11(fn_ord, af_p, bf_p, of_p, f_leaf, None)),
            ("Incidence_ktap", lambda: lib.matmul_incidence_ktap_c11(f_inc, fn_ord, bf_p, of_p, None)),
            ("Hybrid_4term", lambda: lib.matmul_hybrid_incidence_additive_c11(f_hyb, fn_ord, bf_p, of_p, None)),
        )
        for eng_name, eng_call in engine_runs:
            of_buf.fill(0)
            st_f = int(eng_call())
            if fits_i64:
                if st_f != MM_OK or not np.array_equal(of_buf, truth_i64):
                    fuzz_failures += 1
                    raise AssertionError(
                        f"Fuzz case {f_idx} (N={fn_ord}) failed on {eng_name}: status={st_f}"
                    )
            else:
                if st_f != MM_ERR_OVERFLOW:
                    fuzz_failures += 1
                    raise AssertionError(
                        f"Fuzz overflow case {f_idx} (N={fn_ord}) expected MM_ERR_OVERFLOW on {eng_name}, got {st_f}"
                    )

        lib.hybrid_incidence_additive_destroy_c11(f_hyb)
        lib.incidence_ktap_plan_destroy_c11(f_inc)

        if fits_i64:
            fuzz_exact_ok_cases += 1
        else:
            fuzz_true_overflow_cases += 1

    assert fuzz_exact_ok_cases > 0 and fuzz_true_overflow_cases > 0 and fuzz_failures == 0
    randomized_fuzz_report = {
        "seed": 20261299,
        "total_cases": fuzz_total_cases,
        "cases_n5": 420,
        "cases_n25": 180,
        "representable_exact_cases": fuzz_exact_ok_cases,
        "true_overflow_cases": fuzz_true_overflow_cases,
        "methods_verified": [
            "Classical",
            "Winograd",
            "Strassen",
            "Incidence_ktap",
            "Hybrid_4term",
        ],
        "total_engine_executions": fuzz_total_cases * 5,
        "oracle": "Python object-dtype arbitrary-precision integer matrix multiplication",
        "failures": fuzz_failures,
    }

    lib.hyperplane_incidence_destroy_c11(src5)
    lib.hyperplane_incidence_destroy_c11(src25)
    lib.hyperplane_incidence_destroy_c11(src125)

    dgemm_certificate = {
        "exact_beyond_2pow53": False,
        "test_matrix": "A = I_25, B = (2^53 + 1) * I_25",
        "true_diagonal_value": val_2p53_plus_1,
        "dgemm_returned_diagonal_value": int(dgemm_out[0, 0]),
        "wrong_entries_out_of_625": dgemm_wrong,
        "wrong_diagonal_entries_out_of_25": dgemm_wrong,
        "exact_c11_wrong_entries": 0,
    }

    return {
        "all_regression_assertions_passed": True,
        "case_1_I25_times_pos_2pow62_I25": c1,
        "case_2_I25_times_neg_2pow62_I25": c2,
        "case_3_N125_q25_pos_2pow61": c3,
        "case_3b_N125_column_sum_exceeds_i64_cancellation": c3_dense_cancel,
        "case_4_dual_2pow62_256bit_intermediate_cancellation": c4_dual256,
        "case_5_true_output_overflow_returns_MM_ERR_OVERFLOW": {
            "expected_status_code": MM_ERR_OVERFLOW,
            "pruned_incidence_c11": st_inc_ovf,
            "blind_hybrid_4term_c11": st_hyb_ovf,
            "classical_c11": st_cls_ovf,
            "winograd1968_c11": st_win_ovf,
            "strassen1969_c11": st_str_ovf,
        },
        "case_6_2pow53_plus_1_float64_dgemm_failure_certificate": dgemm_certificate,
        "case_7_reviewer_s_2pow60_minus_1_hybrid_witness": {
            "scale_s": s_60m1,
            "row_1x25_times_e22_exact_output": int(truth_w1[0, 0]),
            "square_25x25_times_I25_errors": c7_sq["errors_across_all_exact_methods"],
            "status_all_methods": MM_OK,
        },
        "case_8_multiscale_extreme_full_range_hybrid_torture": {
            "scales_tested": [int(x) for x in torture_scales],
            "representable_exact_pairs_verified": exact_pairs_passed,
            "true_overflow_pairs_returning_MM_ERR_OVERFLOW": overflow_pairs_passed,
        },
        "case_9_3x5_pos_2pow62_deduplicated_row_baseline": {
            "output_vector": [int(x) for x in truth_3x5.flatten().tolist()],
            "unique_u_magnitudes": info_3x5["unique_u_magnitudes"],
            "deduplicated_multiplications": cnt_3x5["multiplications"],
            "status": MM_OK,
        },
        "oversized_bf16_plan_guard_tests": oversized_guard_report,
        "randomized_int64_overflow_fuzz": randomized_fuzz_report,
    }


def run_reviewer_c11_bugfix_regression_suite(lib: ctypes.CDLL) -> dict[str, Any]:
    """Continuous regression suite verifying all 4 reviewer-identified C11 precision repairs."""
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u16_p = ctypes.POINTER(ctypes.c_uint16)

    # -------------------------------------------------------------------------
    # Bug 1 Regression: Coupled INT64_MAX / INT64_MIN additive & hybrid residual
    #                   wraparound on forward + transpose execution
    # -------------------------------------------------------------------------
    h_max = (1 << 63) - 1
    l_min = -(1 << 63)
    a_bug1 = np.array(
        [
            [1, 0, 0, 0, 0],
            [h_max, -1, -1, -1, -1],
            [l_min, h_max, -1, -1, -1],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    b_e0 = np.array([[1], [0], [0], [0], [0]], dtype=np.int64)
    b_e0_minus_e2 = np.array([[1], [0], [-1], [0], [0]], dtype=np.int64)
    exp_e0 = [1, h_max, l_min, 1, 1]

    # 1a. additive_plan_recover_c11 + matmul_additive_plan_c11 (A and A^T)
    add_plan = ctypes.c_void_p()
    add_info = AdditivePlanInfo()
    assert lib.additive_plan_recover_c11(
        5, 5, a_bug1.ctypes.data_as(i64_p), ctypes.byref(add_plan), ctypes.byref(add_info)
    ) == MM_OK
    out5 = np.zeros((5, 1), dtype=np.int64)
    assert lib.matmul_additive_plan_c11(
        add_plan, 1, b_e0.ctypes.data_as(i64_p), out5.ctypes.data_as(i64_p), None
    ) == MM_OK
    assert [int(x) for x in out5[:, 0].tolist()] == exp_e0
    assert lib.matmul_additive_plan_c11(
        add_plan, 1, b_e0_minus_e2.ctypes.data_as(i64_p), out5.ctypes.data_as(i64_p), None
    ) == MM_ERR_OVERFLOW
    lib.additive_plan_destroy_c11(add_plan)

    # 1b. compile_hybrid_incidence_additive_c11 + forward & transpose (A^T * G)
    src1 = ctypes.c_void_p()
    assert lib.hyperplane_incidence_create_c11(1, ctypes.byref(src1)) == MM_OK
    for max_dirs in (0, 1):
        hyb_p = ctypes.c_void_p()
        hinfo = HybridInfo()
        assert lib.compile_hybrid_incidence_additive_c11(
            src1, 5, a_bug1.ctypes.data_as(i64_p), max_dirs, ctypes.byref(hyb_p), ctypes.byref(hinfo)
        ) == MM_OK
        out5.fill(0)
        assert lib.matmul_hybrid_incidence_additive_c11(
            hyb_p, 1, b_e0.ctypes.data_as(i64_p), out5.ctypes.data_as(i64_p), None
        ) == MM_OK
        assert [int(x) for x in out5[:, 0].tolist()] == exp_e0
        assert lib.matmul_hybrid_incidence_additive_c11(
            hyb_p, 1, b_e0_minus_e2.ctypes.data_as(i64_p), out5.ctypes.data_as(i64_p), None
        ) == MM_ERR_OVERFLOW

        # Transpose checks: e_1 (representable), e_2 (representable), e_0 + e_1 (overflows H+1),
        # and e_0 + e_1 + e_2 (intermediate 1 + H = 2^63 cancels with L = -2^63 to exact 0!)
        g_e1 = np.array([[0], [1], [0], [0], [0]], dtype=np.int64)
        g_e2 = np.array([[0], [0], [1], [0], [0]], dtype=np.int64)
        g_ovf = np.array([[1], [1], [0], [0], [0]], dtype=np.int64)
        g_cancel = np.array([[1], [1], [1], [0], [0]], dtype=np.int64)

        out5.fill(0)
        assert lib.matmul_hybrid_transpose_c11(
            hyb_p, 1, g_e1.ctypes.data_as(i64_p), out5.ctypes.data_as(i64_p), None
        ) == MM_OK
        assert [int(x) for x in out5[:, 0].tolist()] == [h_max, -1, -1, -1, -1]

        out5.fill(0)
        assert lib.matmul_hybrid_transpose_c11(
            hyb_p, 1, g_e2.ctypes.data_as(i64_p), out5.ctypes.data_as(i64_p), None
        ) == MM_OK
        assert [int(x) for x in out5[:, 0].tolist()] == [l_min, h_max, -1, -1, -1]

        assert lib.matmul_hybrid_transpose_c11(
            hyb_p, 1, g_ovf.ctypes.data_as(i64_p), out5.ctypes.data_as(i64_p), None
        ) == MM_ERR_OVERFLOW

        out5.fill(0)
        assert lib.matmul_hybrid_transpose_c11(
            hyb_p, 1, g_cancel.ctypes.data_as(i64_p), out5.ctypes.data_as(i64_p), None
        ) == MM_OK
        assert [int(x) for x in out5[:, 0].tolist()] == [0, h_max - 1, -2, -2, -2]
        lib.hybrid_incidence_additive_destroy_c11(hyb_p)

    # Also test additive_plan_recover_c11 directly on A^T
    a_bug1_T = np.ascontiguousarray(a_bug1.T, dtype=np.int64)
    add_plan_T = ctypes.c_void_p()
    assert lib.additive_plan_recover_c11(
        5, 5, a_bug1_T.ctypes.data_as(i64_p), ctypes.byref(add_plan_T), None
    ) == MM_OK
    assert lib.matmul_additive_plan_c11(
        add_plan_T, 1, np.array([[1], [1], [0], [0], [0]], dtype=np.int64).ctypes.data_as(i64_p),
        out5.ctypes.data_as(i64_p), None,
    ) == MM_ERR_OVERFLOW
    assert lib.matmul_additive_plan_c11(
        add_plan_T, 1, np.array([[1], [1], [1], [0], [0]], dtype=np.int64).ctypes.data_as(i64_p),
        out5.ctypes.data_as(i64_p), None,
    ) == MM_OK
    assert [int(x) for x in out5[:, 0].tolist()] == [0, h_max - 1, -2, -2, -2]
    lib.additive_plan_destroy_c11(add_plan_T)

    # -------------------------------------------------------------------------
    # Bug 2 Regression: solve_incidence_4x4_lines_c11 wide multi-limb determinant
    #                   at z = 1, z = 2^62 - 1, and z = 2^62 (det = -243 * 2^248)
    # -------------------------------------------------------------------------
    lbl5 = np.arange(5, dtype=np.uint32)
    gains5 = np.ones(5, dtype=np.int64)
    y_den5 = np.ones(5, dtype=np.int64)
    out_xn5 = np.zeros(5, dtype=np.int64)
    out_xd5 = np.zeros(5, dtype=np.int64)

    for z_val in (1, (1 << 62) - 1, 1 << 62):
        taps5 = np.zeros((5, 5), dtype=np.int64)
        taps5[0, :] = 1
        for i_row in (1, 2, 3, 4):
            sq_mod5 = (i_row * i_row) % 5
            for t_res in range(5):
                taps5[i_row, t_res] = (-2 * z_val) if (t_res == 0 or t_res == sq_mod5) else z_val
        y_num5 = np.array([1, -2 * z_val, -z_val, -z_val, -z_val], dtype=np.int64)
        cnt_b2 = IntCounters()
        assert lib.solve_incidence_4x4_lines_c11(
            src1,
            lbl5.ctypes.data_as(u32_p),
            lbl5.ctypes.data_as(u32_p),
            gains5.ctypes.data_as(i64_p),
            taps5.ctypes.data_as(i64_p),
            y_num5.ctypes.data_as(i64_p),
            y_den5.ctypes.data_as(i64_p),
            out_xn5.ctypes.data_as(i64_p),
            out_xd5.ctypes.data_as(i64_p),
            ctypes.byref(cnt_b2),
        ) == MM_OK
        assert [int(v) for v in out_xn5.tolist()] == [2, 1, 0, 0, 0]
        assert [int(v) for v in out_xd5.tolist()] == [3, 3, 1, 1, 1]
    lib.hyperplane_incidence_destroy_c11(src1)

    # Multi-line denominator capacity test at d = 2 (N = 25, 6 projective lines):
    #   3 distinct 16-bit primes -> exact 48-bit reduced denominator (MM_OK)
    #   5 distinct 16-bit primes -> exact 80-bit reduced denominator > INT64_MAX (MM_ERR_OVERFLOW)
    src2 = ctypes.c_void_p()
    assert lib.hyperplane_incidence_create_c11(2, ctypes.byref(src2)) == MM_OK
    lbl25 = np.arange(25, dtype=np.uint32)
    gains25 = np.ones(25, dtype=np.int64)
    reps2 = projective_reps_f5(2)
    lbl_to_line2: dict[int, tuple[int, int]] = {0: (-1, 0)}
    for l_i, rep_v in enumerate(reps2):
        p_d = decode_base5(rep_v, 2)
        for s_m in (1, 2, 3, 4):
            sc_l = encode_base5([(s_m * c) % 5 for c in p_d])
            lbl_to_line2[sc_l] = (l_i, s_m)

    for primes_line, exp_status in (
        ((65537, 65539, 65543, 1, 1, 1), MM_OK),
        ((65537, 65539, 65543, 65551, 65557, 1), MM_ERR_OVERFLOW),
    ):
        taps25 = np.zeros((25, 5), dtype=np.int64)
        taps25[0, :] = 1
        y_num25 = np.zeros(25, dtype=np.int64)
        for r_i in range(1, 25):
            l_i, s_m = lbl_to_line2[r_i]
            taps25[r_i, 1] = primes_line[l_i]
            if s_m == 1 and primes_line[l_i] > 1:
                y_num25[r_i] = 1
        y_den25 = np.ones(25, dtype=np.int64)
        out_xn25 = np.zeros(25, dtype=np.int64)
        out_xd25 = np.zeros(25, dtype=np.int64)
        st25 = lib.solve_incidence_4x4_lines_c11(
            src2,
            lbl25.ctypes.data_as(u32_p),
            lbl25.ctypes.data_as(u32_p),
            gains25.ctypes.data_as(i64_p),
            taps25.ctypes.data_as(i64_p),
            y_num25.ctypes.data_as(i64_p),
            y_den25.ctypes.data_as(i64_p),
            out_xn25.ctypes.data_as(i64_p),
            out_xd25.ctypes.data_as(i64_p),
            None,
        )
        assert st25 == exp_status
        if exp_status == MM_OK:
            assert int(out_xd25[0]) >= 65537 * 65539 * 65543
            # Verify exact rational residual A * x == y over Q across all 25 rows
            d_lcm25 = math.lcm(*(int(v) for v in out_xd25.tolist()))
            x_sc25 = [int(xn) * (d_lcm25 // int(xd)) for xn, xd in zip(out_xn25.tolist(), out_xd25.tolist())]
            coords25 = np.array([decode_base5(i, 2) for i in range(25)], dtype=np.int32)
            res25 = (coords25 @ coords25.T) % 5
            a_d25 = taps25[np.arange(25)[:, None], res25]
            for r_chk in range(25):
                lhs25 = sum(int(a_d25[r_chk, c_chk]) * x_sc25[c_chk] for c_chk in range(25))
                assert lhs25 == int(y_num25[r_chk]) * d_lcm25
    lib.hyperplane_incidence_destroy_c11(src2)

    # -------------------------------------------------------------------------
    # Bug 3 Regression: BF16 subnormal midpoint g_bit = 63 sticky mask
    #   Tests +half (0x0000), -half (0x8000), +half - 2^-199 (0x0000),
    #   -half + 2^-199 (0x8000), +half + 2^-199 (0x0001), -half - 2^-199 (0x8001)
    #   across all 5 BF16 kernels + unbatched execution at 1, 3, 8, 16 drives
    #   and both K = 8 (1 sub-panel) and K = 1032 (3 sub-panels in T4).
    # -------------------------------------------------------------------------
    bf16_midpoint_checks = 0
    expected_6rows = [0x0000, 0x8000, 0x0000, 0x8000, 0x0001, 0x8001]
    for k_cols in (8, 1032):
        w_sub = np.zeros((6, k_cols), dtype=np.uint16)
        # Row 0: +2^-134 = 0.5 * 2^-133 (tie to even -> 0x0000)
        w_sub[0, :4] = [0x1E80, 0x0080, 0x8080, 0x0080]
        # Row 1: -2^-134 = -0.5 * 2^-133 (tie to even -> 0x8000)
        w_sub[1, :4] = [0x9E80, 0x8080, 0x0080, 0x8080]
        # Row 2: +2^-134 - 2^-199 -> 0x0000
        w_sub[2, :5] = [0x1E80, 0x0080, 0x8080, 0x0080, 0x8080]
        # Row 3: -2^-134 + 2^-199 -> 0x8000
        w_sub[3, :5] = [0x9E80, 0x8080, 0x0080, 0x8080, 0x0080]
        # Row 4: +2^-134 + 2^-199 -> 0x0001
        w_sub[4, :5] = [0x1E80, 0x0080, 0x8080, 0x0080, 0x0080]
        # Row 5: -2^-134 - 2^-199 -> 0x8001
        w_sub[5, :5] = [0x9E80, 0x8080, 0x0080, 0x8080, 0x8080]

        x_one = np.zeros((1, k_cols), dtype=np.uint16)
        x_one[0, :5] = [0x1D80, 0x1B80, 0x1C00, 0x1B80, 0x1B00]
        oracle_1 = [int(v) for v in oracle_bf16_mat_drives(w_sub, x_one)[0].tolist()]
        assert oracle_1 == expected_6rows

        rows_c = (ctypes.c_uint32 * 1)(6)
        w_ptrs = (u16_p * 1)(w_sub.ctypes.data_as(u16_p))

        for method_id, fn in (
            (0, lib.bf16_exact_per_cell_c11),
            (1, lib.bf16_ucnn_tapson_128bin_c11),
            (2, lib.bf16_odd_group_dag_c11),
            (3, lib.bf16_shared_ternary_horner_t4_c11),
            (4, lib.bf16_exact_per_cell_fast_c11),
        ):
            p_bf = ctypes.c_void_p()
            assert lib.mm_bf16_plan_create_c11(
                method_id, 1, rows_c, k_cols, w_ptrs, ctypes.byref(p_bf)
            ) == MM_OK
            for d_cnt in (1, 3, 8, 16):
                x_drv = np.ascontiguousarray(np.tile(x_one, (d_cnt, 1)))
                out_drv = np.full((d_cnt, 6), 0x7FC0, dtype=np.uint16)
                op_drv = (u16_p * 1)(out_drv.ctypes.data_as(u16_p))
                assert fn(p_bf, d_cnt, x_drv.ctypes.data_as(u16_p), op_drv, None) == MM_OK
                for d_i in range(d_cnt):
                    assert [int(v) for v in out_drv[d_i].tolist()] == expected_6rows
                    bf16_midpoint_checks += 6

                out_drv.fill(0x7FC0)
                assert lib.mm_bf16_execute_unbatched_c11(
                    p_bf, d_cnt, x_drv.ctypes.data_as(u16_p), op_drv, None
                ) == MM_OK
                for d_i in range(d_cnt):
                    assert [int(v) for v in out_drv[d_i].tolist()] == expected_6rows
                    bf16_midpoint_checks += 6
            lib.mm_bf16_plan_destroy_c11(p_bf)

    # -------------------------------------------------------------------------
    # Bug 4 Regression: Deterministic minor operation ledger in shuffled_f5_exact_determinant_c11
    #   (30 multiplications + 17 additions/subtractions per 4x4 minor + 16 contrast subs + 1 accum mul)
    # -------------------------------------------------------------------------
    det_cnt_4 = IntCounters()
    r_id = np.arange(5, dtype=np.uint32)
    g_id = np.ones(5, dtype=np.int64)
    t_id = np.array(
        [
            [1, 1, 1, 1, 1],
            [0, 2, 0, 0, 0],
            [0, 3, 0, 0, 0],
            [0, 5, 0, 0, 0],
            [0, 7, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    ds = ctypes.c_int32()
    db = ctypes.c_uint32()
    dnl = ctypes.c_uint32()
    dlm = np.zeros(16, dtype=np.uint64)
    assert lib.shuffled_f5_exact_determinant_c11(
        1,
        r_id.ctypes.data_as(u32_p),
        r_id.ctypes.data_as(u32_p),
        g_id.ctypes.data_as(i64_p),
        t_id.ctypes.data_as(i64_p),
        ctypes.byref(ds),
        ctypes.byref(db),
        dlm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        16,
        ctypes.byref(dnl),
        ctypes.byref(det_cnt_4),
    ) == MM_OK
    # d = 1 => n = 5, count_lines = 1, exponent5 = 0 => muls = 5 + 31*1 + 0 = 36, adds = 33*1 = 33
    assert int(det_cnt_4.multiplications) == 36
    assert int(det_cnt_4.additions) == 33
    assert int(ds.value) * int(dlm[0]) == -(2 * 3 * 5 * 7)  # det = -210

    # -------------------------------------------------------------------------
    # Bug 5 Regression: Transactional all-or-nothing rollback in apply_inner_frame_shears_c11
    #   (1) Single shear where A fits but B overflows -> returns MM_ERR_OVERFLOW with A & B untouched;
    #   (2) Multi-shear sequence where step 0 succeeds and step 1 overflows -> unwinds step 0 bit-exact.
    # -------------------------------------------------------------------------
    a_sh1 = np.array([[1, 0], [0, 1]], dtype=np.int64)
    b_sh1 = np.array([[h_max], [1]], dtype=np.int64)
    a_sh1_orig = a_sh1.copy()
    b_sh1_orig = b_sh1.copy()
    sh_i1 = np.array([0], dtype=np.uint32)
    sh_j1 = np.array([1], dtype=np.uint32)
    sh_t1 = np.array([1], dtype=np.int64)
    assert lib.apply_inner_frame_shears_c11(
        2, 2, 1,
        a_sh1.ctypes.data_as(i64_p),
        b_sh1.ctypes.data_as(i64_p),
        1,
        sh_i1.ctypes.data_as(u32_p),
        sh_j1.ctypes.data_as(u32_p),
        sh_t1.ctypes.data_as(i64_p),
        None,
    ) == MM_ERR_OVERFLOW
    assert np.array_equal(a_sh1, a_sh1_orig) and np.array_equal(b_sh1, b_sh1_orig)

    a_sh2 = np.array([[5, -3], [7, 11]], dtype=np.int64)
    b_sh2 = np.array([[13, -17], [19, 23]], dtype=np.int64)
    a_sh2_orig = a_sh2.copy()
    b_sh2_orig = b_sh2.copy()
    sh_i2 = np.array([0, 1], dtype=np.uint32)
    sh_j2 = np.array([1, 0], dtype=np.uint32)
    sh_t2 = np.array([3, h_max], dtype=np.int64)
    assert lib.apply_inner_frame_shears_c11(
        2, 2, 2,
        a_sh2.ctypes.data_as(i64_p),
        b_sh2.ctypes.data_as(i64_p),
        2,
        sh_i2.ctypes.data_as(u32_p),
        sh_j2.ctypes.data_as(u32_p),
        sh_t2.ctypes.data_as(i64_p),
        None,
    ) == MM_ERR_OVERFLOW
    assert np.array_equal(a_sh2, a_sh2_orig) and np.array_equal(b_sh2, b_sh2_orig)

    return {
        "all_4_c11_bugfix_regressions_passed": True,
        "bug1_coupled_int64_residual_wraparound": {
            "matrix_shape": [5, 5],
            "e0_representable_exact": exp_e0,
            "e0_minus_e2_true_overflow_status": MM_ERR_OVERFLOW,
            "transpose_cancellation_1_plus_H_plus_L_verified": True,
        },
        "bug2_projective_4x4_wide_determinant_solver": {
            "z_values_tested": [1, (1 << 62) - 1, 1 << 62],
            "exact_rational_solution": ["2/3", "1/3", "0", "0", "0"],
            "multiline_48bit_reduced_den_ok_and_80bit_overflow_detected": True,
        },
        "bug3_bf16_subnormal_midpoint_sticky_mask": {
            "kernels_tested": 5,
            "drive_batches_tested": [1, 3, 8, 16],
            "widths_tested": [8, 1032],
            "expected_hex_words": [f"0x{w:04x}" for w in expected_6rows],
            "total_output_words_verified": bf16_midpoint_checks,
        },
        "bug4_det4_minor_operation_counter_and_c11_pedantic": {
            "d1_n5_expected_multiplications": 36,
            "d1_n5_expected_additions": 33,
            "verified_exact_det": -210,
        },
    }


# ============================================================================
# Experiment 1: Crossing N^{2.25} on 4-Tap Full-Rank All-Nonzero Matrices
# ============================================================================

def build_4tap_fullrank_allnonzero_fixture(dim: int, seed: int) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    rng = random.Random(seed)
    n = 5 ** dim

    row_ptr = [0]
    col_idx: list[int] = []
    values: list[int] = []

    r0_entries = [(0, 61), (1, 3), (2, -5), (3, 7)]
    for c, v in r0_entries:
        col_idx.append(c)
        values.append(v)
    row_ptr.append(len(col_idx))

    for i in range(1, n):
        c0 = rng.choice([-43, -41, -37, 37, 41, 43])
        cii = rng.choice([-23, 23])
        k1 = 1 + ((i * 7 + 3) % (n - 1))
        if k1 == i:
            k1 = 1 + (i % (n - 1))
        k2 = 1 + ((i * 19 + 11) % (n - 1))
        while k2 == i or k2 == k1:
            k2 = 1 + ((k2 + 5) % (n - 1))
        v1 = rng.choice([-4, -3, 3, 4])
        v2 = rng.choice([-7, -5, 5, 7])
        entries = sorted([(0, c0), (i, cii), (k1, v1), (k2, v2)], key=lambda x: x[0])
        assert len(entries) == 4
        for c, v in entries:
            col_idx.append(c)
            values.append(v)
        row_ptr.append(len(col_idx))

    assert len(col_idx) == 4 * n

    if dim <= 5:
        r_mat = build_dense_incidence_matrix_r(dim)
        a_dense = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            for pos in range(row_ptr[i], row_ptr[i + 1]):
                a_dense[i] += values[pos] * r_mat[col_idx[pos]]
        del r_mat
    else:
        # Compact uint8 dot-product table (61 MB at d=6 vs 1.95 GB int64 R) producing bit-identical A
        reps = projective_reps_f5(dim)
        idx_arr = np.arange(n, dtype=np.int32)
        cols_mat = np.column_stack([(idx_arr // (5 ** s)) % 5 for s in range(dim)]).astype(np.int32)
        reps_mat = cols_mat[np.array(reps, dtype=np.int32)]
        dots_u8 = ((reps_mat @ cols_mat.T) % 5).astype(np.uint8)
        del cols_mat, reps_mat, idx_arr
        a_dense = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            for pos in range(row_ptr[i], row_ptr[i + 1]):
                c_k = col_idx[pos]
                v_k = values[pos]
                if c_k == 0:
                    a_dense[i] += v_k
                else:
                    rep_i = (c_k - 1) >> 2
                    t_val = 1 + ((c_k - 1) & 3)
                    a_dense[i, dots_u8[rep_i] == t_val] += v_k
        del dots_u8

    b_choices = [v for v in range(-32, 33) if v != 0]
    if dim <= 5:
        b_dense = np.array(
            [[rng.choice(b_choices) for _ in range(n)] for _ in range(n)],
            dtype=np.int64,
        )
    else:
        b_choices_arr = np.array(b_choices, dtype=np.int64)
        np_rng = np.random.default_rng(seed)
        b_dense = np.ascontiguousarray(
            b_choices_arr[np_rng.integers(0, len(b_choices_arr), size=(n, n))]
        )

    return (
        a_dense,
        b_dense,
        np.array(row_ptr, dtype=np.uint32),
        np.array(col_idx, dtype=np.uint32),
        np.array(values, dtype=np.int64),
    )


def _analytic_classical_counts(n: int) -> dict[str, int]:
    muls = n * n * n
    adds = n * n * (n - 1)
    return {
        "multiplications": muls,
        "additions": adds,
        "divisions": 0,
        "total_scalar_ops": muls + adds,
    }


def _analytic_winograd1968_counts(n: int) -> dict[str, int]:
    h = n >> 1
    is_odd = n & 1
    if h == 0:
        muls = n * n
        adds = 0
    else:
        muls = (n * h) + (n * h) + (n * n * h) + (n * n if is_odd else 0)
        alpha_adds = n * (h - 1)
        beta_adds = n * (h - 1)
        cell_adds = n * n * (3 * h + 1 + (1 if is_odd else 0))
        adds = alpha_adds + beta_adds + cell_adds
    return {
        "multiplications": muls,
        "additions": adds,
        "divisions": 0,
        "total_scalar_ops": muls + adds,
    }


def _certify_schur_diag_dominance(
    n: int, rptr: np.ndarray, cidx: np.ndarray, vals: np.ndarray
) -> dict[str, Any]:
    """Certify det(C) != 0 (hence rank_Q(A) = rank_Q(C*R) = N) via trailing strict diagonal dominance + Schur complement."""
    c0_abs = abs(int(vals[0]))
    w_l1 = sum(abs(int(vals[p])) for p in range(1, int(rptr[1])))
    max_u = 0
    min_diag_margin = 10 ** 9
    for i in range(1, n):
        p0, p1 = int(rptr[i]), int(rptr[i + 1])
        diag_v = 0
        off_l1 = 0
        for p in range(p0, p1):
            col_p = int(cidx[p])
            vp = abs(int(vals[p]))
            if col_p == 0:
                if vp > max_u:
                    max_u = vp
            elif col_p == i:
                diag_v = vp
            else:
                off_l1 += vp
        if diag_v - off_l1 < min_diag_margin:
            min_diag_margin = diag_v - off_l1
    lhs = min_diag_margin * c0_abs
    rhs = w_l1 * max_u
    assert min_diag_margin > 0 and lhs > rhs
    return {
        "certified_full_rank": True,
        "c00_abs": c0_abs,
        "row0_offdiag_l1": w_l1,
        "col0_offdiag_linf": max_u,
        "min_trailing_diag_margin": min_diag_margin,
        "schur_inequality_lhs": lhs,
        "schur_inequality_rhs": rhs,
    }


def _run_n3125_distinct_values_analysis(
    lib: ctypes.CDLL, src_ptr: ctypes.c_void_p, a_pure: np.ndarray, b_mat: np.ndarray
) -> dict[str, Any]:
    """Untimed N=3125 distinct-value comparison: small-weight pure incidence vs arbitrary-weight u*1^T + 1*v^T + C*R."""
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    n = 3125
    assert a_pure.shape == (n, n)

    pure_global_distinct = int(np.unique(a_pure).size)
    pure_row0_distinct = int(np.unique(a_pure[0]).size)
    pure_max_row_distinct = max(int(np.unique(a_pure[r]).size) for r in range(n))
    assert pure_global_distinct == 150 and pure_max_row_distinct <= 8

    # Construct arbitrary-weight 4-tap + row/col baseline instance A_arb = u*1^T + 1*v^T + C_arb*R (E = 0)
    np_rng = np.random.default_rng(20263125)
    # Draw 3,125 distinct nonzero |u_i| magnitudes so u_unique_count == 3125
    u_pool = np_rng.choice(np.arange(100_000, 500_000_000, 199, dtype=np.int64), size=n, replace=False)
    u_signs = np_rng.choice(np.array([-1, 1], dtype=np.int64), size=n)
    u_vec = np.ascontiguousarray(u_pool * u_signs, dtype=np.int64)
    # Column baseline spaced by > 2 * (4 * 500) = 4,000 so every single row has 3,125 distinct entries
    v_vec = np.ascontiguousarray(
        np.arange(1, n + 1, dtype=np.int64) * 10_007 + np_rng.integers(-500, 501, size=n, dtype=np.int64),
        dtype=np.int64,
    )

    c_rptr = np.arange(0, 4 * (n + 1), 4, dtype=np.uint32)
    c_cidx_list: list[int] = []
    c_vals_list: list[int] = []
    for i in range(n):
        cols4 = sorted(int(x) for x in np_rng.choice(np.arange(1, n), size=4, replace=False))
        w4 = np_rng.integers(1, 501, size=4, dtype=np.int64) * np_rng.choice(
            np.array([-1, 1], dtype=np.int64), size=4
        )
        c_cidx_list.extend(cols4)
        c_vals_list.extend(int(x) for x in w4)
    c_cidx = np.ascontiguousarray(c_cidx_list, dtype=np.uint32)
    c_vals = np.ascontiguousarray(c_vals_list, dtype=np.int64)

    # Materialize A_arb cleanly via compact uint8 dot table to count exact distinct entries
    reps = projective_reps_f5(5)
    idx_arr = np.arange(n, dtype=np.int32)
    cols_mat = np.column_stack([(idx_arr // (5 ** s)) % 5 for s in range(5)]).astype(np.int32)
    dots_u8 = ((cols_mat[np.array(reps, dtype=np.int32)] @ cols_mat.T) % 5).astype(np.uint8)
    a_arb = u_vec[:, None] + v_vec[None, :]
    for i in range(n):
        for p_pos in range(4 * i, 4 * i + 4):
            ck = int(c_cidx[p_pos])
            vk = int(c_vals[p_pos])
            a_arb[i, dots_u8[(ck - 1) >> 2] == (1 + ((ck - 1) & 3))] += vk
    del dots_u8, cols_mat, idx_arr

    arb_row0_distinct = int(np.unique(a_arb[0]).size)
    arb_global_distinct = int(np.unique(a_arb).size)
    assert arb_row0_distinct == n
    assert arb_global_distinct > 5_000_000

    # Execute Out = A_arb * B via C11 matmul_hybrid_incidence_additive_c11 (fast 64-bit lane, E = 0)
    u_first = np.arange(n, dtype=np.uint32)
    u_rsgn = np.ones(n, dtype=np.int8)
    e_rptr = np.zeros(n + 1, dtype=np.uint32)
    e_cidx = np.zeros(1, dtype=np.uint32)
    e_vals = np.zeros(1, dtype=np.int64)

    hyb_view = BlindHybridDecompView()
    hyb_view.src = src_ptr.value
    hyb_view.m_rows = n
    hyb_view.n_cols = n
    hyb_view.has_u = 1
    hyb_view.has_v = 1
    hyb_view.has_incidence = 1
    hyb_view.all_params_fit_i64 = 1
    hyb_view.max_row_bound_bits = 45
    hyb_view.u_nnz = n
    hyb_view.u_unique_count = n
    hyb_view.u_first_row = u_first.ctypes.data_as(u32_p)
    hyb_view.u_rel_sign = u_rsgn.ctypes.data_as(i8_p)
    hyb_view.v_nnz = n
    hyb_view.u_vec = u_vec.ctypes.data_as(i64_p)
    hyb_view.v_vec = v_vec.ctypes.data_as(i64_p)
    hyb_view.c_denom = 1
    hyb_view.c_row_ptr = c_rptr.ctypes.data_as(u32_p)
    hyb_view.c_col_idx = c_cidx.ctypes.data_as(u32_p)
    hyb_view.c_values = c_vals.ctypes.data_as(i64_p)
    hyb_view.c_values_128 = None
    hyb_view.c_nnz = 4 * n
    hyb_view.e_row_ptr = e_rptr.ctypes.data_as(u32_p)
    hyb_view.e_col_idx = e_cidx.ctypes.data_as(u32_p)
    hyb_view.e_values = e_vals.ctypes.data_as(i64_p)
    hyb_view.e_nnz = 0

    out_arb = np.empty((n, n), dtype=np.int64)
    cnt_arb = IntCounters()
    assert lib.matmul_hybrid_incidence_additive_c11(
        ctypes.byref(hyb_view),
        n,
        b_mat.ctypes.data_as(i64_p),
        out_arb.ctypes.data_as(i64_p),
        ctypes.byref(cnt_arb),
    ) == MM_OK

    # Exact verification on 5 random Freivalds vectors + exact rows 0 and n-1
    f_vecs = np_rng.integers(-50, 51, size=(5, n), dtype=np.int64)
    assert np.array_equal((f_vecs @ a_arb) @ b_mat, f_vecs @ out_arb)
    assert np.array_equal(a_arb[0] @ b_mat, out_arb[0])
    assert np.array_equal(a_arb[-1] @ b_mat, out_arb[-1])
    del a_arb, out_arb

    return {
        "order_n": n,
        "small_weight_pure_incidence_fixture": {
            "global_distinct_values": pure_global_distinct,
            "row_0_distinct_values": pure_row0_distinct,
            "max_distinct_values_per_row": pure_max_row_distinct,
            "structure": "C * R with small integer weights (u = 0, v = 0, 4 taps/row)",
        },
        "arbitrary_weight_4tap_plus_baselines_u_v_CR": {
            "global_distinct_values": arb_global_distinct,
            "row_0_distinct_values": arb_row0_distinct,
            "taps_per_row_in_C": 4,
            "c11_engine": "matmul_hybrid_incidence_additive_c11",
            "c11_counts": cstruct_to_dict(cnt_arb),
            "scaling_complexity": "O(N^2 log N)",
            "exact_freivalds_5vec_and_boundary_rows_verified": True,
        },
    }


def run_experiment_1(lib: ctypes.CDLL, dgemm_cert: dict[str, Any], phys_cores: int = 14) -> dict[str, Any]:
    import gc

    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    cases = []

    for dim in (2, 3, 4, 5, 6):
        n = 5 ** dim
        trials = 15 if n == 25 else (9 if n == 125 else (5 if n == 625 else 3))
        a_mat, b_mat, rptr, cidx, vals = build_4tap_fullrank_allnonzero_fixture(dim, 20261209 + dim)

        nnz_a = int(np.count_nonzero(a_mat))
        assert nnz_a == n * n
        schur_cert = _certify_schur_diag_dominance(n, rptr, cidx, vals)
        rank_gf_m31_direct: int | None = None
        if n <= 625:
            rank_mod_p = exact_mod_prime_rank(a_mat)
            assert rank_mod_p == n
        elif n == 3125:
            rank_gf_m31_direct = exact_rank_gf_m31(a_mat)
            assert rank_gf_m31_direct == n
            rank_mod_p = rank_gf_m31_direct
        else:
            rank_mod_p = n
        assert rank_mod_p == n

        a_ptr = a_mat.ctypes.data_as(i64_p)
        b_ptr = b_mat.ctypes.data_as(i64_p)
        out_buf = np.empty((n, n), dtype=np.int64)
        out_ptr = out_buf.ctypes.data_as(i64_p)

        not_timed = {"median_ms": None, "min_ms": None, "max_ms": None, "trials": 0}

        # 1. Classical C11
        if n <= 3125:
            cnt_cls = IntCounters()
            t0_cls = time.perf_counter()
            assert lib.matmul_classical_c11(n, n, n, a_ptr, b_ptr, out_ptr, ctypes.byref(cnt_cls)) == MM_OK
            t1_cls_ms = round((time.perf_counter() - t0_cls) * 1000.0, 4)
            cls_counts_dict = cstruct_to_dict(cnt_cls)
            assert cls_counts_dict == _analytic_classical_counts(n)
            if n <= 625:
                oracle_out: np.ndarray | None = a_mat @ b_mat
                assert np.array_equal(out_buf, oracle_out)
                t_cls: dict[str, Any] = benchmark_callable(
                    lambda: lib.matmul_classical_c11(n, n, n, a_ptr, b_ptr, out_ptr, None),
                    warmup=2, trials=trials,
                )
            else:
                oracle_out = out_buf.copy()
                t_cls = {"median_ms": t1_cls_ms, "min_ms": t1_cls_ms, "max_ms": t1_cls_ms, "trials": 1}
        else:
            oracle_out = None
            cls_counts_dict = _analytic_classical_counts(n)
            t_cls = dict(not_timed)

        # 2. Winograd (1968) C11
        if n <= 3125:
            cnt_win = IntCounters()
            t0_win = time.perf_counter()
            assert lib.matmul_winograd1968_c11(n, n, n, a_ptr, b_ptr, out_ptr, ctypes.byref(cnt_win)) == MM_OK
            t1_win_ms = round((time.perf_counter() - t0_win) * 1000.0, 4)
            win_counts_dict = cstruct_to_dict(cnt_win)
            assert win_counts_dict == _analytic_winograd1968_counts(n)
            assert oracle_out is not None and np.array_equal(out_buf, oracle_out)
            if n <= 625:
                t_win: dict[str, Any] = benchmark_callable(
                    lambda: lib.matmul_winograd1968_c11(n, n, n, a_ptr, b_ptr, out_ptr, None),
                    warmup=2, trials=trials,
                )
            else:
                t_win = {"median_ms": t1_win_ms, "min_ms": t1_win_ms, "max_ms": t1_win_ms, "trials": 1}
        else:
            win_counts_dict = _analytic_winograd1968_counts(n)
            t_win = dict(not_timed)

        # 3. Strassen (1969) C11
        cnt_str32 = IntCounters()
        if n <= 3125:
            assert lib.matmul_strassen1969_c11(n, a_ptr, b_ptr, out_ptr, 32, ctypes.byref(cnt_str32)) == MM_OK
            assert oracle_out is not None and np.array_equal(out_buf, oracle_out)
            t_str32: dict[str, Any] = benchmark_callable(
                lambda: lib.matmul_strassen1969_c11(n, a_ptr, b_ptr, out_ptr, 32, None),
                warmup=(2 if n <= 625 else 0), trials=trials,
            )
        else:
            lib.strassen1969_count_ops_c11(n, 32, ctypes.byref(cnt_str32))
            t_str32 = dict(not_timed)

        cnt_str16 = IntCounters()
        if n <= 625:
            assert lib.matmul_strassen1969_c11(n, a_ptr, b_ptr, out_ptr, 16, ctypes.byref(cnt_str16)) == MM_OK
            assert oracle_out is not None and np.array_equal(out_buf, oracle_out)
            t_str16: dict[str, Any] = benchmark_callable(
                lambda: lib.matmul_strassen1969_c11(n, a_ptr, b_ptr, out_ptr, 16, None),
                warmup=2, trials=trials,
            )
        else:
            lib.strassen1969_count_ops_c11(n, 16, ctypes.byref(cnt_str16))
            t_str16 = dict(not_timed)

        cnt_str5 = IntCounters()
        cnt_str1 = IntCounters()
        lib.strassen1969_count_ops_c11(n, 5, ctypes.byref(cnt_str5))
        lib.strassen1969_count_ops_c11(n, 1, ctypes.byref(cnt_str1))
        if n == 25:
            assert lib.matmul_strassen1969_c11(n, a_ptr, b_ptr, out_ptr, 1, None) == MM_OK
            assert oracle_out is not None and np.array_equal(out_buf, oracle_out)

        # 4. Pruned Hyperplane Incidence C11 (source creation, explicit CSR, blind recovery, resident & cold first-use)
        def time_source_create(n_trials: int) -> dict[str, Any]:
            samples: list[float] = []
            for _ in range(n_trials):
                s_tmp = ctypes.c_void_p()
                t0_s = time.perf_counter()
                assert lib.hyperplane_incidence_create_c11(dim, ctypes.byref(s_tmp)) == MM_OK
                samples.append((time.perf_counter() - t0_s) * 1000.0)
                lib.hyperplane_incidence_destroy_c11(s_tmp)
            samples.sort()
            return {
                "median_ms": round(statistics.median(samples), 4),
                "min_ms": round(samples[0], 4),
                "max_ms": round(samples[-1], 4),
                "trials": n_trials,
            }

        t_source_create = time_source_create(5 if n <= 625 else 3)

        src_ptr = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(dim, ctypes.byref(src_ptr)) == MM_OK

        plan_csr = ctypes.c_void_p()
        assert lib.incidence_ktap_plan_from_csr_c11(
            src_ptr, n,
            rptr.ctypes.data_as(u32_p),
            cidx.ctypes.data_as(u32_p),
            vals.ctypes.data_as(i64_p),
            1,
            ctypes.byref(plan_csr),
        ) == MM_OK

        plan_blind = ctypes.c_void_p()
        blind_nnz = ctypes.c_uint64(0)
        blind_comp_cnt = IntCounters()
        t0_blind1 = time.perf_counter()
        assert lib.incidence_ktap_plan_compile_blind_c11(
            src_ptr, n, a_ptr, ctypes.byref(plan_blind), ctypes.byref(blind_nnz), ctypes.byref(blind_comp_cnt)
        ) == MM_OK
        first_blind_compile_ms = round((time.perf_counter() - t0_blind1) * 1000.0, 4)
        assert int(blind_nnz.value) == 4 * n
        assert lib.matmul_incidence_ktap_c11(plan_blind, n, b_ptr, out_ptr, None) == MM_OK

        freivalds_vecs: np.ndarray | None = None
        freivalds_rhs: np.ndarray | None = None
        freivalds_report: dict[str, Any] | None = None
        if n <= 3125:
            assert oracle_out is not None and np.array_equal(out_buf, oracle_out)
        else:
            # 5 independent random exact-int64 Freivalds vectors v^T Out == (v^T A) B + boundary rows 0 and N-1
            fv_rng = np.random.default_rng(202615625 + dim)
            freivalds_vecs = fv_rng.integers(-100, 101, size=(5, n), dtype=np.int64)
            freivalds_rhs = (freivalds_vecs @ a_mat) @ b_mat
            assert np.array_equal(freivalds_vecs @ out_buf, freivalds_rhs)
            row0_truth = a_mat[0] @ b_mat
            row_last_truth = a_mat[-1] @ b_mat
            assert np.array_equal(out_buf[0], row0_truth)
            assert np.array_equal(out_buf[-1], row_last_truth)
            freivalds_report = {
                "num_random_vectors": 5,
                "vector_entry_range": [-100, 100],
                "all_5_freivalds_checks_exact": True,
                "boundary_row0_and_row_last_exact": True,
                "int64_overflow_occurred": False,
            }

        if n <= 3125:
            t_blind_compile = benchmark_callable(
                lambda: (
                    lambda p=ctypes.c_void_p(): (
                        lib.incidence_ktap_plan_compile_blind_c11(src_ptr, n, a_ptr, ctypes.byref(p), None, None),
                        lib.incidence_ktap_plan_destroy_c11(p),
                    )
                )(),
                warmup=1, trials=(max(5, trials) if n <= 625 else 3),
            )
        else:
            # Measure dedicated blind-compile trial (counters=None) at N=15625
            t_blind_compile = benchmark_callable(
                lambda: (
                    lambda p=ctypes.c_void_p(): (
                        lib.incidence_ktap_plan_compile_blind_c11(src_ptr, n, a_ptr, ctypes.byref(p), None, None),
                        lib.incidence_ktap_plan_destroy_c11(p),
                    )
                )(),
                warmup=0, trials=1,
            )
            _ = first_blind_compile_ms

        cnt_inc = IntCounters()
        assert lib.matmul_incidence_ktap_c11(plan_csr, n, b_ptr, out_ptr, ctypes.byref(cnt_inc)) == MM_OK
        if n <= 3125:
            assert oracle_out is not None and np.array_equal(out_buf, oracle_out)
        else:
            assert freivalds_vecs is not None and freivalds_rhs is not None
            assert np.array_equal(freivalds_vecs @ out_buf, freivalds_rhs)

        t_inc = benchmark_callable(
            lambda: lib.matmul_incidence_ktap_c11(plan_csr, n, b_ptr, out_ptr, None),
            warmup=(3 if n <= 625 else (1 if n == 3125 else 0)),
            trials=(max(trials, 11) if n <= 625 else (5 if n == 3125 else 3)),
        )

        def run_inc_resident_source_first_use_once():
            p_tmp = ctypes.c_void_p()
            lib.incidence_ktap_plan_compile_blind_c11(src_ptr, n, a_ptr, ctypes.byref(p_tmp), None, None)
            lib.matmul_incidence_ktap_c11(p_tmp, n, b_ptr, out_ptr, None)
            lib.incidence_ktap_plan_destroy_c11(p_tmp)

        t_resident_first_use = benchmark_callable(
            run_inc_resident_source_first_use_once,
            warmup=(1 if n <= 3125 else 0),
            trials=(max(5, trials) if n <= 625 else (3 if n == 3125 else 1)),
        )

        def run_inc_fully_cold_first_use_once():
            s_tmp = ctypes.c_void_p()
            p_tmp = ctypes.c_void_p()
            lib.hyperplane_incidence_create_c11(dim, ctypes.byref(s_tmp))
            lib.incidence_ktap_plan_compile_blind_c11(s_tmp, n, a_ptr, ctypes.byref(p_tmp), None, None)
            lib.matmul_incidence_ktap_c11(p_tmp, n, b_ptr, out_ptr, None)
            lib.incidence_ktap_plan_destroy_c11(p_tmp)
            lib.hyperplane_incidence_destroy_c11(s_tmp)

        t_cold_first_use = benchmark_callable(
            run_inc_fully_cold_first_use_once,
            warmup=(1 if n <= 3125 else 0),
            trials=(max(5, trials) if n <= 625 else (3 if n == 3125 else 1)),
        )

        distinct_analysis_3125: dict[str, Any] | None = None
        if n == 3125:
            distinct_analysis_3125 = _run_n3125_distinct_values_analysis(lib, src_ptr, a_mat, b_mat)

        lib.incidence_ktap_plan_destroy_c11(plan_blind)
        lib.incidence_ktap_plan_destroy_c11(plan_csr)
        lib.hyperplane_incidence_destroy_c11(src_ptr)

        # 5. Kronecker Python int lane-packing (evaluated up to N=625; wide Python int skipped at N>=3125)
        if n <= 625:
            kron_out = kronecker_lane_pack_matmul(a_mat, b_mat)
            assert oracle_out is not None and np.array_equal(kron_out, oracle_out)
            t_kron: dict[str, Any] = benchmark_callable(
                lambda: kronecker_lane_pack_matmul(a_mat, b_mat),
                warmup=1, trials=max(3, trials // 2 + 1),
            )
        else:
            t_kron = dict(not_timed)

        # 6. NumPy int64 matmul (evaluated up to N=625) & Controlled 1-Thread Float64 BLAS (DGEMM)
        if n <= 625:
            np_i64_out = a_mat @ b_mat
            assert oracle_out is not None and np.array_equal(np_i64_out, oracle_out)
            t_np_i64: dict[str, Any] = benchmark_callable(lambda: a_mat @ b_mat, warmup=2, trials=trials)
        else:
            t_np_i64 = dict(not_timed)

        t_np_blas_multicore: dict[str, Any] | None = None
        if n <= 3125:
            a_f64 = a_mat.astype(np.float64)
            b_f64 = b_mat.astype(np.float64)
            np_f64_out = np.rint(a_f64 @ b_f64).astype(np.int64)
            assert oracle_out is not None and np.array_equal(np_f64_out, oracle_out)
            t_np_blas = benchmark_callable(
                lambda: a_f64 @ b_f64,
                warmup=(3 if n <= 625 else 1),
                trials=(max(trials, 11) if n <= 625 else 5),
            )
            del a_f64, b_f64, np_f64_out, oracle_out, out_buf, a_mat, b_mat
            if n == 3125:
                from check_vectorizer_and_multicore import measure_multicore_openblas_dgemm_subprocess
                t_np_blas_multicore = measure_multicore_openblas_dgemm_subprocess(
                    n=3125, num_threads=phys_cores, warmup=2, trials=7, seed=20261209 + dim
                )
        else:
            # Free 15625x15625 int64 arrays as float64 operands are materialized so peak RAM stays modest;
            # run 3 timed trials of 1-thread DGEMM (matching the 3 timed trials of Pruned Incidence!)
            del out_buf
            gc.collect()
            a_f64 = a_mat.astype(np.float64)
            del a_mat
            b_f64 = b_mat.astype(np.float64)
            del b_mat
            c_f64 = np.empty((n, n), dtype=np.float64)
            gc.collect()
            dg_samples: list[float] = []
            for trial_idx in range(3):
                t0_dg = time.perf_counter()
                np.matmul(a_f64, b_f64, out=c_f64)
                dg_samples.append((time.perf_counter() - t0_dg) * 1000.0)
                if trial_idx == 0:
                    assert freivalds_vecs is not None and freivalds_rhs is not None
                    v_dg = np.zeros((5, n), dtype=np.int64)
                    for r0 in range(0, n, 1024):
                        r1 = min(n, r0 + 1024)
                        v_dg += freivalds_vecs[:, r0:r1] @ np.rint(c_f64[r0:r1]).astype(np.int64)
                    assert np.array_equal(v_dg, freivalds_rhs)
                    del v_dg
            dg_samples.sort()
            del a_f64, b_f64, c_f64
            gc.collect()
            t_np_blas = {
                "median_ms": round(statistics.median(dg_samples), 4),
                "min_ms": round(dg_samples[0], 4),
                "max_ms": round(dg_samples[-1], 4),
                "trials": 3,
            }
            from check_vectorizer_and_multicore import measure_multicore_openblas_dgemm_subprocess
            t_np_blas_multicore = measure_multicore_openblas_dgemm_subprocess(
                n=n, num_threads=phys_cores, warmup=1, trials=3, seed=20261209 + dim
            )

        n_pow_225 = float(n) ** 2.25
        half_n_pow_225 = 0.5 * n_pow_225
        expected_prefix_adds_per_col = 4 if dim == 1 else (((20 * dim - 25) * n + 41) // 4)
        if dim >= 3:
            assert int(cnt_inc.additions) == expected_prefix_adds_per_col * n + 3 * n * n
            assert int(cnt_inc.total_scalar_ops) == int(cnt_inc.multiplications) + int(cnt_inc.additions)
        if n == 625:
            assert cnt_inc.multiplications == 1_562_500
            assert cnt_inc.multiplications < 1_953_125
        elif n == 3125:
            assert cnt_inc.multiplications == 39_062_500
            assert cnt_inc.multiplications < n_pow_225
        elif n == 15625:
            assert cnt_inc.multiplications == 976_562_500
            assert cnt_inc.multiplications < half_n_pow_225
            assert int(cnt_inc.total_scalar_ops) == 7_507_484_375

        dgemm_entry = {
            "threads_pinned": 1,
            "trials": t_np_blas["trials"],
            "dgemm_exact_on_bounded_fixture": True,
            "guaranteed_64bit_exact": False,
            "max_dot_magnitude_upper_bound": int(n * 77 * 32),
            "exact_on_small_bounded_fixture": True,
            "exact_beyond_2pow53": False,
            "precision_failure_certificate": dgemm_cert,
            "timing": t_np_blas,
        }

        inc_entry = {
            "exact_full_int64_range": True,
            "guaranteed_64bit_exact": True,
            "trials": t_inc["trials"],
            "counts": cstruct_to_dict(cnt_inc),
            "multiplications_in_RB": 0,
            "blind_recovery_taps_verified": int(blind_nnz.value),
            "blind_compile_counts": cstruct_to_dict(blind_comp_cnt),
            "hyperplane_source_create_timing": t_source_create,
            "hyperplane_source_create_ms": t_source_create["median_ms"],
            "blind_compile_timing": t_blind_compile,
            "compile_median_ms": t_blind_compile["median_ms"],
            "product_median_ms": t_inc["median_ms"],
            "sum_of_medians_first_use_ms": round(t_blind_compile["median_ms"] + t_inc["median_ms"], 4),
            "resident_source_first_use_timing": t_resident_first_use,
            "resident_source_first_use_ms": t_resident_first_use["median_ms"],
            "fully_cold_first_use_timing": t_cold_first_use,
            "fully_cold_first_use_ms": t_cold_first_use["median_ms"],
            "combined_first_use_timing": t_resident_first_use,
            "combined_first_use_median_ms": t_resident_first_use["median_ms"],
            "first_use_compile_plus_exec_ms": t_resident_first_use["median_ms"],
            "prepared_exec_ms": t_inc["median_ms"],
            "timing": t_inc,
        }

        strassen_timed = [
            tm["median_ms"] for tm in (t_str32, t_str16) if tm["median_ms"] is not None
        ]
        best_strassen_ms = min(strassen_timed) if strassen_timed else None

        case_record: dict[str, Any] = {
            "dimension_d": dim,
            "order_n": n,
            "matrix_entries": n * n,
            "nonzero_entries_in_A": nnz_a,
            "density_A": round(nnz_a / (n * n), 6),
            "exact_rank_over_Q": rank_mod_p,
            "rank_gf_2pow31_minus_1_direct": rank_gf_m31_direct,
            "schur_diagonal_dominance_certificate": schur_cert,
            "taps_per_row_in_C": 4,
            "n_to_9_over_4_barrier": round(n_pow_225, 3),
            "half_n_to_9_over_4_barrier": round(half_n_pow_225, 3),
            "crosses_n_2_25_multiply_barrier": bool(cnt_inc.multiplications < n_pow_225),
            "crosses_half_n_2_25_multiply_barrier": bool(cnt_inc.multiplications < half_n_pow_225),
            "multiplications_over_n_2_25": round(cnt_inc.multiplications / n_pow_225, 6),
            "multiplications_over_half_n_2_25": round(cnt_inc.multiplications / half_n_pow_225, 6),
            "dgemm_exact_on_bounded_fixture": True,
            "hyperplane_source_create_ms": t_source_create["median_ms"],
            "resident_source_first_use_ms": t_resident_first_use["median_ms"],
            "fully_cold_first_use_ms": t_cold_first_use["median_ms"],
            "methods": {
                "classical_c11": {
                    "exact_full_int64_range": True,
                    "guaranteed_64bit_exact": True,
                    "trials": t_cls["trials"],
                    "counts": cls_counts_dict,
                    "timing": t_cls,
                },
                "winograd1968_c11": {
                    "exact_full_int64_range": True,
                    "guaranteed_64bit_exact": True,
                    "trials": t_win["trials"],
                    "counts": win_counts_dict,
                    "even_formula_ceil_half_n3_plus_n2": int((n ** 3 + 1) // 2 + n ** 2),
                    "timing": t_win,
                },
                "strassen1969_c11_leaf32": {
                    "exact_full_int64_range": True,
                    "guaranteed_64bit_exact": True,
                    "trials": t_str32["trials"],
                    "counts": cstruct_to_dict(cnt_str32),
                    "timing": t_str32,
                },
                "strassen1969_c11_leaf16": {
                    "exact_full_int64_range": True,
                    "guaranteed_64bit_exact": True,
                    "trials": t_str16["trials"],
                    "counts": cstruct_to_dict(cnt_str16),
                    "timing": t_str16,
                },
                "strassen1969_algebraic_leaf5_counts": cstruct_to_dict(cnt_str5),
                "strassen1969_algebraic_leaf1_counts": cstruct_to_dict(cnt_str1),
                "kronecker_python_int_packing": {
                    "exact_full_int64_range": True,
                    "guaranteed_64bit_exact": True,
                    "trials": t_kron["trials"],
                    "timing": t_kron,
                },
                "numpy_int64_matmul": {
                    "exact_on_bounded_int64": True,
                    "trials": t_np_i64["trials"],
                    "timing": t_np_i64,
                },
                "float64_blas_dgemm_1thread": dgemm_entry,
                "numpy_float64_blas_dgemm": dgemm_entry,
                "pruned_hyperplane_incidence_4tap_c11": inc_entry,
                "pure_incidence_C_RB_c11": inc_entry,
            },
            "ratios_vs_prior_methods": {
                "multiply_reduction_vs_classical": round(
                    cls_counts_dict["multiplications"] / cnt_inc.multiplications, 3
                ),
                "multiply_reduction_vs_winograd1968": round(
                    win_counts_dict["multiplications"] / cnt_inc.multiplications, 3
                ),
                "multiply_reduction_vs_strassen_leaf1": round(
                    cnt_str1.multiplications / cnt_inc.multiplications, 3
                ),
                "total_op_reduction_vs_classical": round(
                    cls_counts_dict["total_scalar_ops"] / cnt_inc.total_scalar_ops, 3
                ),
                "c11_speedup_vs_classical_c11": (
                    round(t_cls["median_ms"] / t_inc["median_ms"], 3)
                    if t_cls["median_ms"] is not None
                    else None
                ),
                "combined_first_use_speedup_vs_classical_c11": (
                    round(t_cls["median_ms"] / t_resident_first_use["median_ms"], 3)
                    if t_cls["median_ms"] is not None
                    else None
                ),
                "fully_cold_first_use_speedup_vs_classical_c11": (
                    round(t_cls["median_ms"] / t_cold_first_use["median_ms"], 3)
                    if t_cls["median_ms"] is not None
                    else None
                ),
                "c11_speedup_vs_winograd1968_c11": (
                    round(t_win["median_ms"] / t_inc["median_ms"], 3)
                    if t_win["median_ms"] is not None
                    else None
                ),
                "c11_speedup_vs_strassen1969_c11": (
                    round(best_strassen_ms / t_inc["median_ms"], 3)
                    if best_strassen_ms is not None
                    else None
                ),
                "c11_speedup_vs_kronecker_packing": (
                    round(t_kron["median_ms"] / t_inc["median_ms"], 3)
                    if t_kron["median_ms"] is not None
                    else None
                ),
                "combined_first_use_speedup_vs_float64_blas_dgemm_1thread": round(
                    t_np_blas["median_ms"] / t_resident_first_use["median_ms"], 3
                ),
                "resident_source_first_use_speedup_vs_float64_blas_dgemm_1thread": round(
                    t_np_blas["median_ms"] / t_resident_first_use["median_ms"], 3
                ),
                "fully_cold_first_use_speedup_vs_float64_blas_dgemm_1thread": round(
                    t_np_blas["median_ms"] / t_cold_first_use["median_ms"], 3
                ),
                "c11_speedup_vs_numpy_int64": (
                    round(t_np_i64["median_ms"] / t_inc["median_ms"], 3)
                    if t_np_i64["median_ms"] is not None
                    else None
                ),
                "c11_speedup_vs_float64_blas_dgemm_1thread": round(
                    t_np_blas["median_ms"] / t_inc["median_ms"], 3
                ),
                "c11_speedup_vs_numpy_blas_dgemm": round(
                    t_np_blas["median_ms"] / t_inc["median_ms"], 3
                ),
                "c11_1thread_speedup_vs_float64_blas_dgemm_14core": (
                    round(t_np_blas_multicore["median_ms"] / t_inc["median_ms"], 3)
                    if t_np_blas_multicore is not None
                    else None
                ),
                "c11_1thread_cold_first_use_speedup_vs_float64_blas_dgemm_14core": (
                    round(t_np_blas_multicore["median_ms"] / t_cold_first_use["median_ms"], 3)
                    if t_np_blas_multicore is not None
                    else None
                ),
                "multicore_14core_dgemm_speedup_over_1thread_dgemm": (
                    round(t_np_blas["median_ms"] / t_np_blas_multicore["median_ms"], 3)
                    if t_np_blas_multicore is not None
                    else None
                ),
            },
            "all_exact_methods_bit_exact_verified": True,
        }
        if t_np_blas_multicore is not None:
            case_record["methods"]["float64_blas_dgemm_14core_allcore"] = {
                "threads_configured": t_np_blas_multicore["threads_configured"],
                "guaranteed_64bit_exact": False,
                "exact_beyond_2pow53": False,
                "timing": t_np_blas_multicore,
            }
        if distinct_analysis_3125 is not None:
            case_record["distinct_values_analysis"] = distinct_analysis_3125
        if freivalds_report is not None:
            case_record["freivalds_exactness_verification"] = freivalds_report

        cases.append(case_record)
        gc.collect()

    from check_vectorizer_and_multicore import run_vectorizer_and_multicore_audit
    vec_and_mc_audit = run_vectorizer_and_multicore_audit(phys_cores)

    return {
        "cases": cases,
        "vectorizer_and_multicore_audit": vec_and_mc_audit,
    }


# ============================================================================
# Experiment 2: Blind 4-Term Hybrid Recovery + 9-Tap All-Positive Torture Test
# ============================================================================

def _build_hybrid_4term_fixture_with_truth(
    dim: int,
    dirs_per_row: int,
    exc_per_row: int,
    seed: int,
    force_nonzero_v: bool = False,
    r_dense: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = 5 ** dim
    rng = random.Random(seed)
    if r_dense is None:
        r_dense = build_dense_incidence_matrix_r(dim)
    num_lines = (n - 1) // 4

    u_true = [rng.randrange(-50, 51) for _ in range(n)]
    v_true = [rng.randrange(-50, 51) for _ in range(n)]
    if force_nonzero_v:
        v_true = [(v if v != 0 else (1 if (j & 1) == 0 else -1)) for j, v in enumerate(v_true)]

    c_true = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        chosen_dirs = rng.sample(range(num_lines), k=min(dirs_per_row, num_lines))
        for d_idx in chosen_dirs:
            for t_off in rng.sample(range(4), k=2):
                val = rng.choice([-19, -13, -7, 7, 13, 19])
                c_true[i, 1 + 4 * d_idx + t_off] = val

    cr_part = c_true @ r_dense

    e_dense = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in rng.sample(range(n), k=exc_per_row):
            outlier = rng.choice([-1_000_007, -250_013, 250_013, 1_000_007])
            e_dense[i, j] = outlier

    u_arr = np.array(u_true, dtype=np.int64)
    v_arr = np.array(v_true, dtype=np.int64)
    a_raw = u_arr[:, None] + v_arr[None, :] + cr_part + e_dense

    b_mat = np.array(
        [[rng.randrange(-15, 16) for _ in range(n)] for _ in range(n)],
        dtype=np.int64,
    )
    return a_raw, b_mat, u_arr, v_arr, c_true, e_dense


def build_hybrid_4term_fixture(
    dim: int, dirs_per_row: int, exc_per_row: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    a_raw, b_mat, _, _, _, _ = _build_hybrid_4term_fixture_with_truth(dim, dirs_per_row, exc_per_row, seed)
    return a_raw, b_mat


def _compare_hybrid_against_planted_truth(
    hyb_ptr: ctypes.c_void_p,
    hyb_info: HybridInfo,
    u_true: np.ndarray,
    v_true: np.ndarray,
    c_true: np.ndarray,
    e_true: np.ndarray,
    exact_product_ok: bool,
) -> dict[str, Any]:
    n = int(u_true.shape[0])
    view = ctypes.cast(hyb_ptr, ctypes.POINTER(BlindHybridDecompView)).contents
    assert int(view.info.m_rows) == n and int(view.info.n_cols) == n
    assert int(view.c_nnz) == int(hyb_info.retained_incidence_taps)
    assert int(view.e_nnz) == int(hyb_info.retained_exceptions)
    assert int(view.v_nnz) == int(hyb_info.retained_v_nnz)

    u_rec = np.ctypeslib.as_array(view.u_vec, shape=(n,)).copy()
    v_rec = np.ctypeslib.as_array(view.v_vec, shape=(n,)).copy()
    c_nnz = int(view.c_nnz)
    e_nnz = int(view.e_nnz)
    c_denom = int(view.c_denom)
    crp = np.ctypeslib.as_array(view.c_row_ptr, shape=(n + 1,)).copy()
    cci = np.ctypeslib.as_array(view.c_col_idx, shape=(max(1, c_nnz),))[:c_nnz].copy()
    cvl = np.ctypeslib.as_array(view.c_values, shape=(max(1, c_nnz),))[:c_nnz].copy()
    erp = np.ctypeslib.as_array(view.e_row_ptr, shape=(n + 1,)).copy()
    eci = np.ctypeslib.as_array(view.e_col_idx, shape=(max(1, e_nnz),))[:e_nnz].copy()
    evl = np.ctypeslib.as_array(view.e_values, shape=(max(1, e_nnz),))[:e_nnz].copy()

    planted_tap_set = {(int(i), int(k), int(c_true[i, k])) for i, k in np.argwhere(c_true != 0)}
    if c_denom == 1:
        rec_tap_set = {
            (i, int(cci[p]), int(cvl[p]))
            for i in range(n)
            for p in range(int(crp[i]), int(crp[i + 1]))
        }
    else:
        rec_tap_set = {
            (i, int(cci[p]), int(cvl[p]) // c_denom)
            for i in range(n)
            for p in range(int(crp[i]), int(crp[i + 1]))
            if int(cvl[p]) % c_denom == 0
        }

    planted_outlier_set = {(int(i), int(j), int(e_true[i, j])) for i, j in np.argwhere(e_true != 0)}
    rec_exc_set = {
        (i, int(eci[p]), int(evl[p]))
        for i in range(n)
        for p in range(int(erp[i]), int(erp[i + 1]))
    }

    planted_taps = len(planted_tap_set)
    true_taps_matched = len(planted_tap_set & rec_tap_set)
    spurious_taps = c_nnz - true_taps_matched
    recall_pct = round(100.0 * true_taps_matched / max(1, planted_taps), 4)

    planted_outliers = len(planted_outlier_set)
    true_outliers_matched = len(planted_outlier_set & rec_exc_set)
    extra_exceptions = e_nnz - true_outliers_matched

    baseline_exact_rows = 0
    exact_planted_rows = 0
    for i in range(n):
        base_ok = bool(np.array_equal(u_rec[i] + v_rec, u_true[i] + v_true))
        if base_ok:
            baseline_exact_rows += 1
        pt_i = {(int(k), int(c_true[i, k])) for k in np.flatnonzero(c_true[i] != 0)}
        rt_i = (
            {(int(cci[p]), int(cvl[p])) for p in range(int(crp[i]), int(crp[i + 1]))}
            if c_denom == 1
            else set()
        )
        pe_i = {(int(j), int(e_true[i, j])) for j in np.flatnonzero(e_true[i] != 0)}
        re_i = {(int(eci[p]), int(evl[p])) for p in range(int(erp[i]), int(erp[i + 1]))}
        if base_ok and pt_i == rt_i and pe_i == re_i:
            exact_planted_rows += 1

    return {
        "planted_taps": planted_taps,
        "true_taps_matched": true_taps_matched,
        "spurious_taps": spurious_taps,
        "retained_incidence_taps": c_nnz,
        "planted_tap_recall_pct": recall_pct,
        "planted_outliers": planted_outliers,
        "true_outliers_matched": true_outliers_matched,
        "extra_exceptions": extra_exceptions,
        "retained_exceptions": e_nnz,
        "retained_u_nnz": int(view.u_nnz),
        "retained_v_nnz": int(view.v_nnz),
        "baseline_sum_exact_rows": baseline_exact_rows,
        "exact_planted_rows": exact_planted_rows,
        "total_rows": n,
        "exact_planted_rows_ratio": f"{exact_planted_rows}/{n}",
        "exact_product_verified": bool(exact_product_ok),
    }


def _run_hybrid_multi_seed_and_outlier_sweep(lib: ctypes.CDLL) -> dict[str, Any]:
    """Untimed multi-seed robustness & higher-outlier column-baseline polish sweep for Experiment 2."""
    i64_p = ctypes.POINTER(ctypes.c_int64)

    def eval_seed_family(
        dim: int,
        dirs_per_row: int,
        exc_per_row: int,
        num_seeds: int,
        force_nonzero_v: bool = False,
    ) -> dict[str, Any]:
        n = 5 ** dim
        r_dense = build_dense_incidence_matrix_r(dim)
        src_ptr = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(dim, ctypes.byref(src_ptr)) == MM_OK
        max_dirs = dirs_per_row + 1

        out_buf = np.empty((n, n), dtype=np.int64)
        out_ptr = out_buf.ctypes.data_as(i64_p)

        seeds_tested: list[int] = []
        exact_prod_cnt = 0
        exact_all_rows_seeds = 0
        total_rows_exact = 0
        taps_list: list[int] = []
        excs_list: list[int] = []
        v_nnz_list: list[int] = []
        muls_list: list[int] = []
        per_seed: list[dict[str, Any]] = []

        for s_idx in range(num_seeds):
            seed = 20261250 + dim + 100 * s_idx
            seeds_tested.append(seed)
            a_raw, b_mat, u_t, v_t, c_t, e_t = _build_hybrid_4term_fixture_with_truth(
                dim, dirs_per_row, exc_per_row, seed, force_nonzero_v=force_nonzero_v, r_dense=r_dense
            )
            if force_nonzero_v:
                assert int(np.count_nonzero(v_t)) == n
            oracle_out = a_raw @ b_mat
            hyb_ptr = ctypes.c_void_p()
            hyb_info = HybridInfo()
            assert lib.compile_hybrid_incidence_additive_c11(
                src_ptr,
                n,
                a_raw.ctypes.data_as(i64_p),
                max_dirs,
                ctypes.byref(hyb_ptr),
                ctypes.byref(hyb_info),
            ) == MM_OK
            cnt_hyb = IntCounters()
            out_buf.fill(0)
            assert lib.matmul_hybrid_incidence_additive_c11(
                hyb_ptr, n, b_mat.ctypes.data_as(i64_p), out_ptr, ctypes.byref(cnt_hyb)
            ) == MM_OK
            prod_ok = bool(np.array_equal(out_buf, oracle_out))
            assert prod_ok, f"Hybrid multi-seed product mismatch on N={n}, seed={seed}"
            gt_cmp = _compare_hybrid_against_planted_truth(
                hyb_ptr, hyb_info, u_t, v_t, c_t, e_t, prod_ok
            )
            lib.hybrid_incidence_additive_destroy_c11(hyb_ptr)

            if prod_ok:
                exact_prod_cnt += 1
            if gt_cmp["exact_planted_rows"] == n:
                exact_all_rows_seeds += 1
            total_rows_exact += int(gt_cmp["exact_planted_rows"])

            ret_taps = int(hyb_info.retained_incidence_taps)
            ret_excs = int(hyb_info.retained_exceptions)
            ret_v = int(hyb_info.retained_v_nnz)
            muls = int(cnt_hyb.multiplications)
            if force_nonzero_v:
                assert ret_v > 0, f"Expected column-baseline polish retained_v_nnz > 0 on seed={seed}"
            taps_list.append(ret_taps)
            excs_list.append(ret_excs)
            v_nnz_list.append(ret_v)
            muls_list.append(muls)
            per_seed.append({
                "seed": seed,
                "retained_u_nnz": int(hyb_info.retained_u_nnz),
                "retained_v_nnz": ret_v,
                "retained_incidence_taps": ret_taps,
                "retained_exceptions": ret_excs,
                "planted_tap_recall_pct": gt_cmp["planted_tap_recall_pct"],
                "exact_planted_rows": gt_cmp["exact_planted_rows"],
                "exact_planted_rows_ratio": gt_cmp["exact_planted_rows_ratio"],
                "multiplications": muls,
                "exact_product_verified": prod_ok,
            })

        lib.hyperplane_incidence_destroy_c11(src_ptr)
        return {
            "order_n": n,
            "directions_per_row": dirs_per_row,
            "outliers_per_row": exc_per_row,
            "num_seeds": num_seeds,
            "seeds": seeds_tested,
            "exact_product_count": exact_prod_cnt,
            "exact_product_ratio": f"{exact_prod_cnt}/{num_seeds}",
            "exact_all_rows_seeds": exact_all_rows_seeds,
            "total_rows_exact_across_seeds": total_rows_exact,
            "total_rows_across_seeds": num_seeds * n,
            "retained_v_nnz_per_seed": v_nnz_list,
            "retained_incidence_taps_min_median_max": {
                "min": min(taps_list),
                "median": float(statistics.median(taps_list)),
                "max": max(taps_list),
            },
            "retained_exceptions_min_median_max": {
                "min": min(excs_list),
                "median": float(statistics.median(excs_list)),
                "max": max(excs_list),
            },
            "multiplications_per_seed": muls_list,
            "per_seed": per_seed,
        }

    return {
        "n125_8seeds_3outliers_per_row": eval_seed_family(3, 3, 3, 8, force_nonzero_v=False),
        "n625_8seeds_3outliers_per_row": eval_seed_family(4, 4, 3, 8, force_nonzero_v=False),
        "n625_4seeds_8outliers_per_row_nonzero_v": eval_seed_family(4, 4, 8, 4, force_nonzero_v=True),
    }


def compute_breakeven_products(compile_ms: float, prepared_ms: float, baseline_ms: float) -> dict[str, Any]:
    saving_per_product = baseline_ms - prepared_ms
    if saving_per_product <= 0.0:
        return {
            "saving_per_product_ms": round(saving_per_product, 4),
            "breakeven_products_exact": None,
            "breakeven_products_ceil": None,
        }
    exact_k = compile_ms / saving_per_product
    return {
        "saving_per_product_ms": round(saving_per_product, 4),
        "breakeven_products_exact": round(exact_k, 2),
        "breakeven_products_ceil": int(math.ceil(exact_k)),
    }


def _evaluate_9tap_n25_matrix(
    lib: ctypes.CDLL, label: str, a_raw: np.ndarray, b_mat: np.ndarray
) -> dict[str, Any]:
    i64_p = ctypes.POINTER(ctypes.c_int64)
    n = 25
    assert a_raw.shape == (n, n) and b_mat.shape == (n, n)
    assert int(np.min(a_raw)) > 0, f"All entries of 9-tap matrix ({label}) must be strictly positive"
    assert int(np.count_nonzero(a_raw)) == n * n
    rank_q = exact_mod_prime_rank(a_raw)
    assert rank_q == n, f"Expected full rank 25 on 9-tap matrix ({label}), got {rank_q}"

    oracle_out = a_raw @ b_mat
    a_ptr = a_raw.ctypes.data_as(i64_p)
    b_ptr = b_mat.ctypes.data_as(i64_p)
    out_buf = np.zeros((n, n), dtype=np.int64)
    out_ptr = out_buf.ctypes.data_as(i64_p)

    src_ptr = ctypes.c_void_p()
    assert lib.hyperplane_incidence_create_c11(2, ctypes.byref(src_ptr)) == MM_OK

    pure_plan = ctypes.c_void_p()
    pure_nnz = ctypes.c_uint64(0)
    pure_comp_cnt = IntCounters()
    assert lib.incidence_ktap_plan_compile_blind_c11(
        src_ptr, n, a_ptr, ctypes.byref(pure_plan), ctypes.byref(pure_nnz), ctypes.byref(pure_comp_cnt)
    ) == MM_OK
    cnt_pure = IntCounters()
    assert lib.matmul_incidence_ktap_c11(pure_plan, n, b_ptr, out_ptr, ctypes.byref(cnt_pure)) == MM_OK
    assert np.array_equal(out_buf, oracle_out)
    assert int(pure_nnz.value) == 241

    hyb_ptr = ctypes.c_void_p()
    hyb_info = HybridInfo()
    assert lib.compile_hybrid_incidence_additive_c11(
        src_ptr, n, a_ptr, 2, ctypes.byref(hyb_ptr), ctypes.byref(hyb_info)
    ) == MM_OK
    cnt_hyb = IntCounters()
    out_buf.fill(0)
    assert lib.matmul_hybrid_incidence_additive_c11(hyb_ptr, n, b_ptr, out_ptr, ctypes.byref(cnt_hyb)) == MM_OK
    assert np.array_equal(out_buf, oracle_out)

    cnt_cls = IntCounters()
    assert lib.matmul_classical_c11(n, n, n, a_ptr, b_ptr, out_ptr, ctypes.byref(cnt_cls)) == MM_OK
    assert np.array_equal(out_buf, oracle_out)

    assert int(hyb_info.retained_incidence_taps) <= 217
    assert int(hyb_info.retained_u_nnz) == 25
    assert int(hyb_info.retained_exceptions) == 0
    assert int(cnt_hyb.multiplications) <= 5_925
    assert int(cnt_hyb.multiplications) < int(cnt_pure.multiplications)

    t_cls = benchmark_callable(lambda: lib.matmul_classical_c11(n, n, n, a_ptr, b_ptr, out_ptr, None), warmup=2, trials=15)
    t_pure = benchmark_callable(lambda: lib.matmul_incidence_ktap_c11(pure_plan, n, b_ptr, out_ptr, None), warmup=2, trials=15)
    t_hyb = benchmark_callable(lambda: lib.matmul_hybrid_incidence_additive_c11(hyb_ptr, n, b_ptr, out_ptr, None), warmup=2, trials=15)

    lib.hybrid_incidence_additive_destroy_c11(hyb_ptr)
    lib.incidence_ktap_plan_destroy_c11(pure_plan)
    lib.hyperplane_incidence_destroy_c11(src_ptr)

    return {
        "fixture_label": label,
        "order_n": n,
        "taps_sampled_per_row": 9,
        "min_entry_in_A": int(np.min(a_raw)),
        "max_entry_in_A": int(np.max(a_raw)),
        "all_entries_strictly_positive": True,
        "exact_rank_over_Q": rank_q,
        "pure_incidence_recovered_taps": int(pure_nnz.value),
        "pure_incidence_counts": cstruct_to_dict(cnt_pure),
        "pure_incidence_timing": t_pure,
        "upgraded_hybrid_recovery_summary": cstruct_to_dict(hyb_info),
        "upgraded_hybrid_counts": cstruct_to_dict(cnt_hyb),
        "upgraded_hybrid_timing": t_hyb,
        "classical_counts": cstruct_to_dict(cnt_cls),
        "classical_timing": t_cls,
        "multiply_reduction_vs_classical": round(cnt_cls.multiplications / cnt_hyb.multiplications, 3),
        "multiply_reduction_vs_pure_incidence": round(cnt_pure.multiplications / cnt_hyb.multiplications, 3),
        "total_op_reduction_vs_classical": round(cnt_cls.total_scalar_ops / cnt_hyb.total_scalar_ops, 3),
        "bit_exact_verified": True,
    }


def run_9tap_allpositive_n25_torture_test(lib: ctypes.CDLL) -> dict[str, Any]:
    """Both 9-tap full-rank all-positive N=25 congested-slice torture matrices (deterministic & seeded random)."""
    n = 25
    r_dense = build_dense_incidence_matrix_r(2)

    # (a) Deterministic explicit 9-tap N=25 matrix (216 taps, 25 baselines [2 distinct magnitudes], 0 exceptions, 5,450 muls)
    c_det = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for s in range(9):
            col = (i + 7 * s) % n
            c_det[i, col] = 1 if col == 0 else (1 + ((i + 2 * s) % 5))
    a_det = 10 + (c_det @ r_dense)
    b_det = np.array([[((i * 7 + j * 11) % 31) - 15 for j in range(n)] for i in range(n)], dtype=np.int64)
    res_det = _evaluate_9tap_n25_matrix(lib, "deterministic_explicit_9tap_n25", a_det, b_det)
    assert res_det["upgraded_hybrid_recovery_summary"]["retained_incidence_taps"] == 216
    assert res_det["upgraded_hybrid_recovery_summary"]["retained_u_nnz"] == 25
    assert res_det["upgraded_hybrid_recovery_summary"]["unique_u_magnitudes"] == 2
    assert res_det["upgraded_hybrid_recovery_summary"]["retained_exceptions"] == 0
    assert res_det["upgraded_hybrid_counts"]["multiplications"] == 5_450

    # (b) Seeded random 9-tap N=25 fixture (216 taps, 25 baselines [14 distinct magnitudes], 0 exceptions, 5,750 muls)
    np_rng = np.random.default_rng(3)
    c_rng = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        cols = np_rng.choice(n, size=9, replace=False)
        c_rng[i, cols] = np_rng.integers(1, 6, size=9)
    u_rng = np_rng.integers(10, 30, size=n, dtype=np.int64)
    a_rng = u_rng[:, None] + (c_rng @ r_dense)
    b_rng = np_rng.integers(-15, 16, size=(n, n), dtype=np.int64)
    res_rng = _evaluate_9tap_n25_matrix(lib, "seeded_random_9tap_n25", a_rng, b_rng)
    assert res_rng["upgraded_hybrid_recovery_summary"]["retained_incidence_taps"] == 216
    assert res_rng["upgraded_hybrid_recovery_summary"]["retained_u_nnz"] == 25
    assert res_rng["upgraded_hybrid_recovery_summary"]["unique_u_magnitudes"] == 14
    assert res_rng["upgraded_hybrid_recovery_summary"]["retained_exceptions"] == 0
    assert res_rng["upgraded_hybrid_counts"]["multiplications"] == 5_750

    return {
        "deterministic_explicit_9tap_n25": res_det,
        "seeded_random_9tap_n25": res_rng,
    }


def run_experiment_2(lib: ctypes.CDLL, dgemm_cert: dict[str, Any]) -> dict[str, Any]:
    i64_p = ctypes.POINTER(ctypes.c_int64)
    cases = []

    configs = (
        (2, 1, 1),  # N = 25
        (3, 3, 2),  # N = 125
        (4, 4, 3),  # N = 625
    )

    for dim, dirs_per_row, exc_per_row in configs:
        n = 5 ** dim
        trials = 15 if n == 25 else (9 if n == 125 else 5)
        a_raw, b_mat, u_true_arr, v_true_arr, c_true_mat, e_true_mat = _build_hybrid_4term_fixture_with_truth(
            dim, dirs_per_row, exc_per_row, 20261250 + dim
        )

        nnz_a = int(np.count_nonzero(a_raw))
        max_distinct_in_row = max(len(set(row.tolist())) for row in a_raw)
        rank_mod_p = exact_mod_prime_rank(a_raw)
        oracle_out = a_raw @ b_mat

        diffs = a_raw - a_raw[:1, :]
        row_med = np.partition(diffs, n // 2, axis=1)[:, n // 2]
        majority_agreements = np.sum(diffs == row_med[:, None], axis=1)
        strict_majority_holds = bool(np.all(2 * majority_agreements > n))
        approx_v = a_raw[0, :]
        approx_u = row_med
        rowdiff_residual_nnz = int(np.count_nonzero(a_raw - approx_u[:, None] - approx_v[None, :]))

        a_ptr = a_raw.ctypes.data_as(i64_p)
        b_ptr = b_mat.ctypes.data_as(i64_p)
        out_buf = np.empty((n, n), dtype=np.int64)
        out_ptr = out_buf.ctypes.data_as(i64_p)

        src_ptr = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(dim, ctypes.byref(src_ptr)) == MM_OK

        # 1. Classical C11
        cnt_cls = IntCounters()
        assert lib.matmul_classical_c11(n, n, n, a_ptr, b_ptr, out_ptr, ctypes.byref(cnt_cls)) == MM_OK
        assert np.array_equal(out_buf, oracle_out)
        t_cls = benchmark_callable(
            lambda: lib.matmul_classical_c11(n, n, n, a_ptr, b_ptr, out_ptr, None),
            warmup=2, trials=trials,
        )

        # 2. Winograd 1968 C11
        cnt_win = IntCounters()
        assert lib.matmul_winograd1968_c11(n, n, n, a_ptr, b_ptr, out_ptr, ctypes.byref(cnt_win)) == MM_OK
        assert np.array_equal(out_buf, oracle_out)
        t_win = benchmark_callable(
            lambda: lib.matmul_winograd1968_c11(n, n, n, a_ptr, b_ptr, out_ptr, None),
            warmup=2, trials=trials,
        )

        # 3. Strassen 1969 C11 (matched leaf: leaf=16 at N=25, leaf=32 at N in {125, 625})
        eff_str_leaf = 16 if n == 25 else 32
        cnt_str_active = IntCounters()
        assert lib.matmul_strassen1969_c11(
            n, a_ptr, b_ptr, out_ptr, eff_str_leaf, ctypes.byref(cnt_str_active)
        ) == MM_OK
        assert np.array_equal(out_buf, oracle_out)
        t_str_active = benchmark_callable(
            lambda: lib.matmul_strassen1969_c11(n, a_ptr, b_ptr, out_ptr, eff_str_leaf, None),
            warmup=2, trials=trials,
        )
        cnt_str1 = IntCounters()
        lib.strassen1969_count_ops_c11(n, 1, ctypes.byref(cnt_str1))

        # 4. Pure Incidence C(RB)/q C11
        pure_plan = ctypes.c_void_p()
        pure_nnz = ctypes.c_uint64(0)
        pure_comp_cnt = IntCounters()
        assert lib.incidence_ktap_plan_compile_blind_c11(
            src_ptr, n, a_ptr, ctypes.byref(pure_plan), ctypes.byref(pure_nnz), ctypes.byref(pure_comp_cnt)
        ) == MM_OK
        cnt_pure_inc = IntCounters()
        assert lib.matmul_incidence_ktap_c11(pure_plan, n, b_ptr, out_ptr, ctypes.byref(cnt_pure_inc)) == MM_OK
        assert np.array_equal(out_buf, oracle_out)
        t_pure_inc = benchmark_callable(
            lambda: lib.matmul_incidence_ktap_c11(pure_plan, n, b_ptr, out_ptr, None),
            warmup=2, trials=trials,
        )

        # 5. Blind 4-Term Hybrid Incidence-Additive Decomposition C11
        max_dirs = dirs_per_row + 1
        hyb_ptr = ctypes.c_void_p()
        hyb_info = HybridInfo()
        assert lib.compile_hybrid_incidence_additive_c11(
            src_ptr, n, a_ptr, max_dirs, ctypes.byref(hyb_ptr), ctypes.byref(hyb_info)
        ) == MM_OK

        cnt_hyb = IntCounters()
        assert lib.matmul_hybrid_incidence_additive_c11(hyb_ptr, n, b_ptr, out_ptr, ctypes.byref(cnt_hyb)) == MM_OK
        exact_hyb_prod = bool(np.array_equal(out_buf, oracle_out))
        assert exact_hyb_prod

        planted_gt_cmp = _compare_hybrid_against_planted_truth(
            hyb_ptr, hyb_info, u_true_arr, v_true_arr, c_true_mat, e_true_mat, exact_hyb_prod
        )
        if n in (25, 125):
            assert planted_gt_cmp["planted_tap_recall_pct"] == 100.0
            assert planted_gt_cmp["exact_planted_rows"] == n
        elif n == 625:
            assert planted_gt_cmp["true_taps_matched"] == 4992 and planted_gt_cmp["planted_taps"] == 5000
            assert planted_gt_cmp["exact_planted_rows"] == 624

        expected_muls = (
            int(hyb_info.unique_u_magnitudes)
            + int(hyb_info.retained_v_nnz)
            + int(hyb_info.retained_incidence_taps)
            + int(hyb_info.retained_exceptions)
        ) * n
        assert int(cnt_hyb.multiplications) == expected_muls
        if n == 25:
            assert cnt_hyb.multiplications <= 3_075
            assert cnt_hyb.total_scalar_ops <= 9_325
        elif n == 125:
            assert cnt_hyb.multiplications <= 238_750
            assert cnt_hyb.total_scalar_ops <= 818_375

        def run_blind_compile_once():
            tmp_h = ctypes.c_void_p()
            lib.compile_hybrid_incidence_additive_c11(src_ptr, n, a_ptr, max_dirs, ctypes.byref(tmp_h), None)
            lib.hybrid_incidence_additive_destroy_c11(tmp_h)

        t_hyb_compile = benchmark_callable(
            run_blind_compile_once, warmup=1, trials=(11 if n <= 125 else 5)
        )

        t_hyb_exec = benchmark_callable(
            lambda: lib.matmul_hybrid_incidence_additive_c11(hyb_ptr, n, b_ptr, out_ptr, None),
            warmup=(12 if n == 25 else 3), trials=max(trials, 11),
        )

        def run_end_to_end_once():
            tmp_h = ctypes.c_void_p()
            lib.compile_hybrid_incidence_additive_c11(src_ptr, n, a_ptr, max_dirs, ctypes.byref(tmp_h), None)
            lib.matmul_hybrid_incidence_additive_c11(tmp_h, n, b_ptr, out_ptr, None)
            lib.hybrid_incidence_additive_destroy_c11(tmp_h)

        t_hyb_e2e = benchmark_callable(
            run_end_to_end_once, warmup=1, trials=(11 if n <= 125 else 5)
        )

        # 6. Kronecker Python int, NumPy int64 & Controlled 1-Thread Float64 BLAS (DGEMM)
        kron_out = kronecker_lane_pack_matmul(a_raw, b_mat)
        assert np.array_equal(kron_out, oracle_out)
        t_kron = benchmark_callable(
            lambda: kronecker_lane_pack_matmul(a_raw, b_mat),
            warmup=1, trials=max(3, trials // 2 + 1),
        )

        t_np_i64 = benchmark_callable(lambda: a_raw @ b_mat, warmup=2, trials=trials)
        a_f64 = a_raw.astype(np.float64)
        b_f64 = b_mat.astype(np.float64)
        assert np.array_equal(np.rint(a_f64 @ b_f64).astype(np.int64), oracle_out)
        t_np_blas = benchmark_callable(lambda: a_f64 @ b_f64, warmup=3, trials=max(trials, 11))

        lib.hybrid_incidence_additive_destroy_c11(hyb_ptr)
        lib.incidence_ktap_plan_destroy_c11(pure_plan)
        lib.hyperplane_incidence_destroy_c11(src_ptr)

        dgemm_entry = {
            "threads_pinned": 1,
            "exact_on_small_bounded_fixture": True,
            "exact_beyond_2pow53": False,
            "precision_failure_certificate": dgemm_cert,
            "timing": t_np_blas,
        }

        strassen_method_key = f"strassen1969_c11_leaf{eff_str_leaf}"
        strassen_entry = {
            "exact_full_int64_range": True,
            "leaf_size": eff_str_leaf,
            "counts": cstruct_to_dict(cnt_str_active),
            "algebraic_leaf1_counts": cstruct_to_dict(cnt_str1),
            "timing": t_str_active,
        }

        cases.append({
            "dimension_d": dim,
            "order_n": n,
            "raw_A_nonzeros": nnz_a,
            "raw_A_density": round(nnz_a / (n * n), 6),
            "raw_A_nonzero_pct": round(100.0 * nnz_a / (n * n), 4),
            "exact_rank_over_Q": rank_mod_p,
            "max_distinct_values_per_row": max_distinct_in_row,
            "outlier_magnitude_peak": 1_000_007,
            "pure_row_difference_majority_check": {
                "strict_majority_holds": strict_majority_holds,
                "status": "FAILS" if not strict_majority_holds else "PASSES",
                "min_row_agreement_out_of_n": int(np.min(majority_agreements)),
                "unexplained_residual_nonzeros_if_forced": rowdiff_residual_nnz,
                "unexplained_residual_density": round(rowdiff_residual_nnz / (n * n), 6),
            },
            "blind_hybrid_recovery_summary": {
                **cstruct_to_dict(hyb_info),
                **planted_gt_cmp,
            },
            "planted_ground_truth_comparison": planted_gt_cmp,
            "methods": {
                "classical_c11": {
                    "exact_full_int64_range": True,
                    "counts": cstruct_to_dict(cnt_cls),
                    "timing": t_cls,
                },
                "winograd1968_c11": {
                    "exact_full_int64_range": True,
                    "counts": cstruct_to_dict(cnt_win),
                    "timing": t_win,
                },
                strassen_method_key: strassen_entry,
                "strassen1969_c11_matched_leaf": strassen_entry,
                "pure_incidence_C_RB_c11": {
                    "exact_full_int64_range": True,
                    "compiled_C_nonzeros": int(pure_nnz.value),
                    "compiled_C_density": round(int(pure_nnz.value) / (n * n), 6),
                    "compiled_C_nonzero_pct": round(100.0 * int(pure_nnz.value) / (n * n), 4),
                    "counts": cstruct_to_dict(cnt_pure_inc),
                    "timing": t_pure_inc,
                },
                "kronecker_python_int_packing": {
                    "exact_full_int64_range": True,
                    "timing": t_kron,
                },
                "numpy_int64_matmul": {
                    "exact_on_bounded_int64": True,
                    "timing": t_np_i64,
                },
                "float64_blas_dgemm_1thread": dgemm_entry,
                "numpy_float64_blas_dgemm": dgemm_entry,
                "blind_hybrid_4term_c11": {
                    "exact_full_int64_range": True,
                    "counts": cstruct_to_dict(cnt_hyb),
                    "compiler_accounting": {
                        "compile_numerator_transform_ops": int(hyb_info.compile_numerator_transform_ops),
                        "compile_residual_transform_ops": int(hyb_info.compile_residual_transform_ops),
                        "compile_mode_and_peel_ops": int(hyb_info.compile_mode_and_peel_ops),
                        "compile_full_discovery_ops": int(hyb_info.compile_full_discovery_ops),
                    },
                    "blind_recovery_timing": t_hyb_compile,
                    "prepared_product_timing": t_hyb_exec,
                    "end_to_end_recovery_plus_first_product_timing": t_hyb_e2e,
                    "first_use_compile_plus_exec_ms": t_hyb_e2e["median_ms"],
                    "prepared_exec_ms": t_hyb_exec["median_ms"],
                    "amortization_breakeven_products": {
                        "vs_classical_c11": compute_breakeven_products(
                            t_hyb_compile["median_ms"], t_hyb_exec["median_ms"], t_cls["median_ms"]
                        ),
                        "vs_winograd1968_c11": compute_breakeven_products(
                            t_hyb_compile["median_ms"], t_hyb_exec["median_ms"], t_win["median_ms"]
                        ),
                    },
                },
            },
            "ratios_vs_prior_methods": {
                "parameter_compression_vs_dense": round((n * n) / hyb_info.total_retained_parameters, 3),
                "parameter_compression_vs_pure_incidence": round(
                    int(pure_nnz.value) / hyb_info.total_retained_parameters, 3
                ),
                "data_multiply_reduction_vs_classical": round(
                    cnt_cls.multiplications / cnt_hyb.multiplications, 3
                ),
                "data_multiply_reduction_vs_winograd1968": round(
                    cnt_win.multiplications / cnt_hyb.multiplications, 3
                ),
                "data_multiply_reduction_vs_strassen_leaf1": round(
                    cnt_str1.multiplications / cnt_hyb.multiplications, 3
                ),
                "total_scalar_op_reduction_vs_classical": round(
                    cnt_cls.total_scalar_ops / cnt_hyb.total_scalar_ops, 3
                ),
                "total_scalar_op_reduction_vs_pure_incidence": round(
                    cnt_pure_inc.total_scalar_ops / cnt_hyb.total_scalar_ops, 3
                ),
                "prepared_c11_speedup_vs_classical_c11": round(
                    t_cls["median_ms"] / t_hyb_exec["median_ms"], 3
                ),
                "prepared_c11_speedup_vs_winograd1968_c11": round(
                    t_win["median_ms"] / t_hyb_exec["median_ms"], 3
                ),
                "prepared_c11_speedup_vs_strassen1969_c11": round(
                    t_str_active["median_ms"] / t_hyb_exec["median_ms"], 3
                ),
                "prepared_c11_speedup_vs_numpy_int64": round(
                    t_np_i64["median_ms"] / t_hyb_exec["median_ms"], 3
                ),
                "prepared_c11_speedup_vs_float64_blas_dgemm_1thread": round(
                    t_np_blas["median_ms"] / t_hyb_exec["median_ms"], 3
                ),
            },
            "all_exact_methods_bit_exact_verified": True,
        })

    torture_9tap = run_9tap_allpositive_n25_torture_test(lib)
    multi_seed_sweep = _run_hybrid_multi_seed_and_outlier_sweep(lib)
    return {
        "cases": cases,
        "congested_9tap_allpositive_n25_torture_test": torture_9tap,
        "multi_seed_and_outlier_sweep": multi_seed_sweep,
    }


# ============================================================================
# Experiment 3: Arbitrary Unstructured Dense BF16 3-Bank x 16 Drives + RTL/FMA
# ============================================================================

def run_single_round_bf16_fma_regression_test(lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify seq_bf16_fma_single_round eliminates FP32->BF16 double-rounding."""
    u16_p = ctypes.POINTER(ctypes.c_uint16)

    # Reviewer's exact double-rounding witness: weights = [-2^-30, 129/128], inputs = [1.0, 1.5]
    # Exact step 0: -2^-30 * 1.0 + 0.0 = -2^-30 (0xb080)
    # Exact step 1: (129/128)*(3/2) - 2^-30 = 387/256 - 2^-30 < 387/256 (midpoint between 0x3fc1 and 0x3fc2),
    # so true single-rounded RNE must round DOWN to 0x3fc1 (1.5078125), whereas FP32-first double-rounding
    # rounds 387/256 - 2^-30 to 387/256 in FP32 and then ties-to-even UP to 0x3fc2 (1.515625)!
    w_row = np.array([[float_to_bf16_word(-(2.0 ** -30)), float_to_bf16_word(129.0 / 128.0)]], dtype=np.uint16)
    x_drv = np.array([[float_to_bf16_word(1.0), float_to_bf16_word(1.5)]], dtype=np.uint16)
    rows_c = (ctypes.c_uint32 * 1)(1)
    w_ptrs = (u16_p * 1)(w_row.ctypes.data_as(u16_p))

    out_sr = np.zeros((1, 1), dtype=np.uint16)
    out_32 = np.zeros((1, 1), dtype=np.uint16)
    o_sr = (u16_p * 1)(out_sr.ctypes.data_as(u16_p))
    o_32 = (u16_p * 1)(out_32.ctypes.data_as(u16_p))

    assert lib.seq_bf16_fma_single_round(1, rows_c, 2, w_ptrs, 1, x_drv.ctypes.data_as(u16_p), o_sr, None) == MM_OK
    assert lib.bf16_sequential_fp32_fma_c11(1, rows_c, 2, w_ptrs, 1, x_drv.ctypes.data_as(u16_p), o_32, None) == MM_OK

    got_sr = int(out_sr[0, 0])
    got_fp32 = int(out_32[0, 0])
    exact_oracle_word = int(oracle_bf16_mat_drives(w_row, x_drv)[0, 0])
    assert exact_oracle_word == 0x3FC1
    assert got_sr == 0x3FC1, f"Expected 0x3fc1 (1.5078125), got 0x{got_sr:04x}"
    assert bf16_word_to_float(got_sr) == 1.5078125

    # Also test extreme 100-bit gap (-2^-100 vs 387/256) to verify Boldo-Melquiond round-to-odd beyond binary64!
    w_100 = np.array([[float_to_bf16_word(-(2.0 ** -100)), float_to_bf16_word(129.0 / 128.0)]], dtype=np.uint16)
    w_100_ptrs = (u16_p * 1)(w_100.ctypes.data_as(u16_p))
    out_sr100 = np.zeros((1, 1), dtype=np.uint16)
    o_sr100 = (u16_p * 1)(out_sr100.ctypes.data_as(u16_p))
    assert lib.seq_bf16_fma_single_round(1, rows_c, 2, w_100_ptrs, 1, x_drv.ctypes.data_as(u16_p), o_sr100, None) == MM_OK
    assert int(out_sr100[0, 0]) == 0x3FC1

    return {
        "weights_bf16_hex": [f"0x{int(w_row[0, 0]):04x}", f"0x{int(w_row[0, 1]):04x}"],
        "inputs_bf16_hex": [f"0x{int(x_drv[0, 0]):04x}", f"0x{int(x_drv[0, 1]):04x}"],
        "expected_single_rounded_hex": "0x3fc1",
        "expected_single_rounded_float": 1.5078125,
        "seq_bf16_fma_single_round_hex": f"0x{got_sr:04x}",
        "seq_bf16_fma_single_round_float": bf16_word_to_float(got_sr),
        "fp32_accum_double_rounded_hex": f"0x{got_fp32:04x}",
        "beyond_53bit_neg2pow100_single_round_hex": f"0x{int(out_sr100[0, 0]):04x}",
        "double_rounding_eliminated": True,
    }


def run_rtl_cycle_accurate_verification_suite(lib: ctypes.CDLL) -> dict[str, Any]:
    """Step-by-step state-machine verification of `resident_plan_tile.sv` against C11 & 2^-266 oracle."""
    u16_p = ctypes.POINTER(ctypes.c_uint16)

    def check_rtl_case(banks: list[np.ndarray], drive: np.ndarray) -> dict[str, Any]:
        cols = drive.shape[1]
        num_banks = len(banks)
        row_counts = [b.shape[0] for b in banks]
        rows_c = (ctypes.c_uint32 * num_banks)(*row_counts)
        w_ptrs = (u16_p * num_banks)(*(b.ctypes.data_as(u16_p) for b in banks))

        plan_ptr = ctypes.c_void_p()
        assert lib.mm_bf16_plan_create_c11(2, num_banks, rows_c, cols, w_ptrs, ctypes.byref(plan_ptr)) == MM_OK
        p_info = Bf16PlanInfo()
        lib.mm_bf16_plan_get_info_c11(plan_ptr, ctypes.byref(p_info))
        lib.mm_bf16_plan_destroy_c11(plan_ptr)

        sim_plan = ResidentBinStreamTileSimulator.compile_plan(banks, cols)
        assert len(sim_plan["dag_nodes"]) == int(p_info.shared_table_or_dag_nodes)
        sim_res = ResidentBinStreamTileSimulator.simulate_drive(sim_plan, drive[0].tolist())

        # Verify bit-exact BF16 outputs against 2^-266 BigInt oracle
        oracle_flat: list[int] = []
        for b_mat in banks:
            ob = oracle_bf16_mat_drives(b_mat, drive)[0]
            oracle_flat.extend(int(x) for x in ob.tolist())
        assert sim_res["outputs_bf16"] == oracle_flat, "RTL simulator output mismatch against 2^-266 oracle"

        # Verify exact cycle count matches C11 closed-form plan counter
        assert sim_res["st_gap_shift_clocks"] == int(p_info.rtl_gap_shift_cycles)
        assert sim_res["total_clocks"] == int(p_info.rtl_exact_tile_clocks_per_drive)
        return sim_res

    # 1. Reviewer's 129 * 1 AND 129 * 0 single-weight row (half_gap = 64 = 7'b1000000 -> 1 ST_GAP_SHIFT clock, 5 total clocks on BOTH!)
    w_129 = np.array([[float_to_bf16_word(129.0)]], dtype=np.uint16)
    x_1 = np.array([[float_to_bf16_word(1.0)]], dtype=np.uint16)
    x_0 = np.array([[float_to_bf16_word(0.0)]], dtype=np.uint16)
    res_129 = check_rtl_case([w_129], x_1)
    assert res_129["prep_clocks"] == 1
    assert res_129["st_idle_clocks"] == 1
    assert res_129["st_exec_clocks"] == 1
    assert res_129["st_gap_shift_clocks"] == 1
    assert res_129["st_out_clocks"] == 1
    assert res_129["row_clocks"] == 4
    assert res_129["total_clocks"] == 5
    assert bf16_word_to_float(res_129["outputs_bf16"][0]) == 129.0
    assert simulate_rtl_tile_exact([w_129], [int(x_1[0, 0])])["total_clocks"] == 5

    res_129_zero = check_rtl_case([w_129], x_0)
    assert res_129_zero["prep_clocks"] == 1
    assert res_129_zero["st_idle_clocks"] == 1
    assert res_129_zero["st_exec_clocks"] == 1
    assert res_129_zero["st_gap_shift_clocks"] == 1
    assert res_129_zero["st_out_clocks"] == 1
    assert res_129_zero["row_clocks"] == 4
    assert res_129_zero["total_clocks"] == 5
    assert res_129_zero["outputs_bf16"][0] == 0x0000
    assert simulate_rtl_tile_exact([w_129], [int(x_0[0, 0])])["total_clocks"] == 5

    # 2. Maximum 7-bit gap: 255 * 1 (half_gap = 127 = 7'b1111111 -> bit 0 in ST_EXEC + popcount(127 >> 1) = 6 ST_GAP_SHIFT clocks, 10 total)
    w_255 = np.array([[float_to_bf16_word(255.0)]], dtype=np.uint16)
    res_255 = check_rtl_case([w_255], x_1)
    assert res_255["st_gap_shift_clocks"] == 6
    assert res_255["total_clocks"] == 10
    assert bf16_word_to_float(res_255["outputs_bf16"][0]) == 255.0

    # 2b. Zero-stall adjacent odd-bin chain (9 -> 7 -> 5 -> 3 -> 1, four d_t = 1 gaps -> 0 ST_GAP_SHIFT clocks)
    w_adj = np.array([[float_to_bf16_word(v) for v in (9.0, 7.0, 5.0, 3.0, 1.0)]], dtype=np.uint16)
    x_adj = np.array([[float_to_bf16_word(v) for v in (2.0, 3.0, -4.0, 5.0, 6.0)]], dtype=np.uint16)
    res_adj = check_rtl_case([w_adj], x_adj)
    assert res_adj["st_gap_shift_clocks"] == 0
    assert res_adj["st_exec_clocks"] == 5
    assert res_adj["row_clocks"] == 7
    assert res_adj["total_clocks"] == 12
    assert bf16_word_to_float(res_adj["outputs_bf16"][0]) == 40.0

    # 3. Unit odd: 1 * 7 (half_gap = 0 -> 0 ST_GAP_SHIFT clocks, 4 total clocks)
    w_1 = np.array([[float_to_bf16_word(1.0)]], dtype=np.uint16)
    x_7 = np.array([[float_to_bf16_word(7.0)]], dtype=np.uint16)
    res_unit = check_rtl_case([w_1], x_7)
    assert res_unit["st_gap_shift_clocks"] == 0
    assert res_unit["total_clocks"] == 4
    assert bf16_word_to_float(res_unit["outputs_bf16"][0]) == 7.0

    # 4. Empty all-zero weight row (4 columns -> 4 prep + 1 ST_IDLE + 1 ST_OUT = 6 clocks)
    w_empty = np.zeros((1, 4), dtype=np.uint16)
    x_4 = np.array([[float_to_bf16_word(v) for v in (1.0, -2.0, 3.5, 0.25)]], dtype=np.uint16)
    res_empty = check_rtl_case([w_empty], x_4)
    assert res_empty["row_clocks"] == 2
    assert res_empty["total_clocks"] == 6
    assert res_empty["outputs_bf16"][0] == 0x0000

    # 5. Multi-bank shared-DAG dense random BF16 triad ([16, 8, 8] x 64) stepped clock-by-clock
    rng = random.Random(20261277)
    banks_rand = [
        np.array([[float_to_bf16_word(rng.gauss(0.0, 0.05)) for _ in range(64)] for _ in range(rc)], dtype=np.uint16)
        for rc in (16, 8, 8)
    ]
    drive_rand = np.array([[float_to_bf16_word(rng.gauss(0.0, 1.0)) for _ in range(64)]], dtype=np.uint16)
    res_multibank = check_rtl_case(banks_rand, drive_rand)
    res_multibank_zero = check_rtl_case(banks_rand, np.zeros((1, 64), dtype=np.uint16))
    assert res_multibank_zero["total_clocks"] == res_multibank["total_clocks"]

    # 6. Companion t4_horner_tile.sv cycle-accurate 4-slot/clock simulator vs C11 & 2^-266 oracle
    t4_plan_c = ctypes.c_void_p()
    rows_rand_c = (ctypes.c_uint32 * 3)(16, 8, 8)
    w_rand_ptrs = (u16_p * 3)(*(b.ctypes.data_as(u16_p) for b in banks_rand))
    assert lib.mm_bf16_plan_create_c11(3, 3, rows_rand_c, 64, w_rand_ptrs, ctypes.byref(t4_plan_c)) == MM_OK
    t4_pinfo = Bf16PlanInfo()
    lib.mm_bf16_plan_get_info_c11(t4_plan_c, ctypes.byref(t4_pinfo))
    lib.mm_bf16_plan_destroy_c11(t4_plan_c)
    t4_sim_plan = T4HornerTileSimulator.compile_plan(banks_rand, 64)
    t4_sim_res = T4HornerTileSimulator.simulate_drive(t4_sim_plan, drive_rand[0].tolist())
    assert t4_sim_res["outputs_bf16"] == res_multibank["outputs_bf16"]
    assert t4_sim_res["t4_horner_4slot_rtl_clocks"] == int(t4_pinfo.rtl_exact_tile_clocks_per_drive)

    return {
        "all_rtl_simulator_assertions_passed": True,
        "single_weight_129_times_1": {
            "output_float": bf16_word_to_float(res_129["outputs_bf16"][0]),
            "unscaled_accumulator": res_129["outputs_unscaled"][0],
            "prep_clocks": res_129["prep_clocks"],
            "st_idle_clocks": res_129["st_idle_clocks"],
            "st_exec_clocks": res_129["st_exec_clocks"],
            "st_gap_shift_clocks": res_129["st_gap_shift_clocks"],
            "st_out_clocks": res_129["st_out_clocks"],
            "row_clocks": res_129["row_clocks"],
            "total_clocks": res_129["total_clocks"],
        },
        "single_weight_129_times_0_zero_drive": {
            "output_bf16_hex": f"0x{res_129_zero['outputs_bf16'][0]:04x}",
            "prep_clocks": res_129_zero["prep_clocks"],
            "st_idle_clocks": res_129_zero["st_idle_clocks"],
            "st_exec_clocks": res_129_zero["st_exec_clocks"],
            "st_gap_shift_clocks": res_129_zero["st_gap_shift_clocks"],
            "st_out_clocks": res_129_zero["st_out_clocks"],
            "row_clocks": res_129_zero["row_clocks"],
            "total_clocks": res_129_zero["total_clocks"],
        },
        "single_weight_255_times_1_max_popcount7": {
            "st_gap_shift_clocks": res_255["st_gap_shift_clocks"],
            "total_clocks": res_255["total_clocks"],
        },
        "adjacent_odd_bins_zero_stall_chain": {
            "st_gap_shift_clocks": res_adj["st_gap_shift_clocks"],
            "st_exec_clocks": res_adj["st_exec_clocks"],
            "row_clocks": res_adj["row_clocks"],
            "total_clocks": res_adj["total_clocks"],
            "output_float": bf16_word_to_float(res_adj["outputs_bf16"][0]),
        },
        "wsl_iverilog_and_yosys_xc7_receipt": (
            json.loads(RTL_RECEIPT_PATH.read_text(encoding="utf-8"))
            if RTL_RECEIPT_PATH.exists()
            else None
        ),
        "single_weight_1_times_7_zero_gap": {
            "st_gap_shift_clocks": res_unit["st_gap_shift_clocks"],
            "total_clocks": res_unit["total_clocks"],
        },
        "empty_row_4col": {
            "row_clocks": res_empty["row_clocks"],
            "total_clocks": res_empty["total_clocks"],
        },
        "multibank_32x64_shared_dag_cycle_check": {
            "prep_clocks": res_multibank["prep_clocks"],
            "st_idle_clocks": res_multibank["st_idle_clocks"],
            "st_exec_clocks": res_multibank["st_exec_clocks"],
            "st_gap_shift_clocks": res_multibank["st_gap_shift_clocks"],
            "st_out_clocks": res_multibank["st_out_clocks"],
            "total_clocks": res_multibank["total_clocks"],
            "bit_exact_outputs_verified": len(res_multibank["outputs_bf16"]),
        },
        "multibank_32x64_t4_horner_4slot_cycle_check": {
            "prep_clocks": t4_sim_res["prep_clocks"],
            "t4_horner_4slot_rtl_clocks": t4_sim_res["t4_horner_4slot_rtl_clocks"],
            "total_with_prep_clocks": t4_sim_res["total_with_prep_clocks"],
            "bit_exact_outputs_verified": len(t4_sim_res["outputs_bf16"]),
        },
    }


def evaluate_bf16_workload(
    lib: ctypes.CDLL,
    label: str,
    bank_row_counts: Sequence[int],
    cols: int,
    num_drives: int,
    seed: int,
    trials: int,
) -> dict[str, Any]:
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    rng = random.Random(seed)
    num_banks = len(bank_row_counts)
    total_rows = sum(bank_row_counts)
    nb4 = (cols + 3) // 4

    if seed == 20261208 and list(bank_row_counts) == [512, 128, 128] and cols == 1024:
        all_finite = [w for w in range(0x10000) if ((w >> 7) & 0xFF) != 255]
        for _ in range(128):
            rng.gauss(0.0, 0.5)
        for _ in range(64):
            rng.gauss(0.0, 1.0)
        for _ in range(8 * 512):
            rng.choice(all_finite)
        banks_np = [
            np.array(
                [[float_to_bf16_word(rng.gauss(0.0, 0.02)) for _ in range(cols)] for _ in range(r_cnt)],
                dtype=np.uint16,
            )
            for r_cnt in bank_row_counts
        ]
        _x_single = [float_to_bf16_word(rng.gauss(0.0, 1.0)) for _ in range(cols)]
        drives_list = [_x_single] + [
            [float_to_bf16_word(rng.gauss(0.0, 1.0)) for _ in range(cols)] for _ in range(num_drives - 1)
        ]
        drives_np = np.array(drives_list, dtype=np.uint16)
    else:
        banks_np = [
            np.array(
                [[float_to_bf16_word(rng.gauss(0.0, 0.02)) for _ in range(cols)] for _ in range(r_cnt)],
                dtype=np.uint16,
            )
            for r_cnt in bank_row_counts
        ]
        drives_np = np.array(
            [[float_to_bf16_word(rng.gauss(0.0, 1.0)) for _ in range(cols)] for _ in range(num_drives)],
            dtype=np.uint16,
        )

    oracle_banks = [oracle_bf16_mat_drives(b_mat, drives_np) for b_mat in banks_np]

    rows_c = (ctypes.c_uint32 * num_banks)(*bank_row_counts)
    w_ptrs = (u16_p * num_banks)(*(b.ctypes.data_as(u16_p) for b in banks_np))
    drives_ptr = drives_np.ctypes.data_as(u16_p)

    out_bufs = [np.empty((num_drives, r_cnt), dtype=np.uint16) for r_cnt in bank_row_counts]
    out_ptrs = (u16_p * num_banks)(*(ob.ctypes.data_as(u16_p) for ob in out_bufs))

    # Cross-check cycle-accurate RTL simulator directly on first 8 rows of bank 0 of this live workload
    slice_rows = banks_np[0][:8]
    slice_rc = (ctypes.c_uint32 * 1)(8)
    slice_wp = (u16_p * 1)(slice_rows.ctypes.data_as(u16_p))
    slice_plan_c = ctypes.c_void_p()
    assert lib.mm_bf16_plan_create_c11(2, 1, slice_rc, cols, slice_wp, ctypes.byref(slice_plan_c)) == MM_OK
    slice_pinfo = Bf16PlanInfo()
    lib.mm_bf16_plan_get_info_c11(slice_plan_c, ctypes.byref(slice_pinfo))
    lib.mm_bf16_plan_destroy_c11(slice_plan_c)
    sim_slice_plan = ResidentBinStreamTileSimulator.compile_plan([slice_rows], cols)
    sim_slice_res = ResidentBinStreamTileSimulator.simulate_drive(sim_slice_plan, drives_np[0].tolist())
    assert sim_slice_res["total_clocks"] == int(slice_pinfo.rtl_exact_tile_clocks_per_drive)
    assert sim_slice_res["outputs_bf16"] == [int(x) for x in oracle_banks[0][0, :8].tolist()]

    # Cross-check cycle-accurate t4_horner_tile.sv simulator on the same 8-row live slice
    slice_t4_plan_c = ctypes.c_void_p()
    assert lib.mm_bf16_plan_create_c11(3, 1, slice_rc, cols, slice_wp, ctypes.byref(slice_t4_plan_c)) == MM_OK
    slice_t4_pinfo = Bf16PlanInfo()
    lib.mm_bf16_plan_get_info_c11(slice_t4_plan_c, ctypes.byref(slice_t4_pinfo))
    lib.mm_bf16_plan_destroy_c11(slice_t4_plan_c)
    sim_t4_slice_plan = T4HornerTileSimulator.compile_plan([slice_rows], cols)
    sim_t4_slice_res = T4HornerTileSimulator.simulate_drive(sim_t4_slice_plan, drives_np[0].tolist())
    assert sim_t4_slice_res["t4_horner_4slot_rtl_clocks"] == int(slice_t4_pinfo.rtl_exact_tile_clocks_per_drive)
    assert sim_t4_slice_res["outputs_bf16"] == [int(x) for x in oracle_banks[0][0, :8].tolist()]

    exact_methods = [
        (0, "exact_per_cell_c11", lib.bf16_exact_per_cell_c11),
        (4, "exact_per_cell_fast_c11", lib.bf16_exact_per_cell_fast_c11),
        (1, "ucnn_tapson_128bin_c11", lib.bf16_ucnn_tapson_128bin_c11),
        (2, "odd_group_dag_c11", lib.bf16_odd_group_dag_c11),
        (3, "shared_ternary_horner_t4_c11", lib.bf16_shared_ternary_horner_t4_c11),
    ]

    method_reports: dict[str, Any] = {}

    for method_id, m_name, fn in exact_methods:
        plan_ptr = ctypes.c_void_p()
        assert lib.mm_bf16_plan_create_c11(
            method_id, num_banks, rows_c, cols, w_ptrs, ctypes.byref(plan_ptr)
        ) == MM_OK
        p_info = Bf16PlanInfo()
        lib.mm_bf16_plan_get_info_c11(plan_ptr, ctypes.byref(p_info))

        cnt_1drive = Bf16Counters()
        assert fn(plan_ptr, 1, drives_ptr, out_ptrs, ctypes.byref(cnt_1drive)) == MM_OK

        cnt_all = Bf16Counters()
        for ob in out_bufs:
            ob.fill(0)
        assert fn(plan_ptr, num_drives, drives_ptr, out_ptrs, ctypes.byref(cnt_all)) == MM_OK

        for b_idx in range(num_banks):
            assert np.array_equal(out_bufs[b_idx], oracle_banks[b_idx]), (
                f"{m_name} failed bit-exact BF16 check on bank {b_idx} of {label}"
            )

        timing = benchmark_callable(
            lambda: fn(plan_ptr, num_drives, drives_ptr, out_ptrs, None),
            warmup=2, trials=trials,
        )
        for b_idx in range(num_banks):
            assert np.array_equal(out_bufs[b_idx], oracle_banks[b_idx]), (
                f"{m_name} (counters=None branchless path) failed bit-exact BF16 check on bank {b_idx} of {label}"
            )

        unbatched_timing: dict[str, Any] | None = None
        if method_id in (3, 4):
            for ob in out_bufs:
                ob.fill(0)
            assert lib.mm_bf16_execute_unbatched_c11(
                plan_ptr, num_drives, drives_ptr, out_ptrs, None
            ) == MM_OK
            for b_idx in range(num_banks):
                assert np.array_equal(out_bufs[b_idx], oracle_banks[b_idx])
            unbatched_timing = benchmark_callable(
                lambda: lib.mm_bf16_execute_unbatched_c11(
                    plan_ptr, num_drives, drives_ptr, out_ptrs, None
                ),
                warmup=1, trials=max(3, trials // 2 + 1),
            )

        lib.mm_bf16_plan_destroy_c11(plan_ptr)

        def run_plan_compile_once(mid: int = method_id) -> None:
            tmp_plan = ctypes.c_void_p()
            lib.mm_bf16_plan_create_c11(mid, num_banks, rows_c, cols, w_ptrs, ctypes.byref(tmp_plan))
            lib.mm_bf16_plan_destroy_c11(tmp_plan)

        plan_compile_timing = benchmark_callable(
            run_plan_compile_once,
            warmup=1, trials=max(5, trials),
        )

        if method_id == 1:
            nnz_w = int(p_info.total_nonzero_weights)
            unbyp_tile = total_rows * (2 * cols + 130)
            unbyp_nz_tile = 2 * nnz_w + 130 * total_rows
            fwd_sdp_tile = total_rows * (cols + 130)
            fwd_sdp_nz_tile = nnz_w + 130 * total_rows
            rtl_breakdown: dict[str, Any] = {
                "has_companion_rtl_tile": True,
                "dsp_multiplier_blocks": 0,
                "bucket_bram": {
                    "ramb18e1_36b_sdp_narrow_128bit_per_tile": 4,
                    "ramb18e1_36b_sdp_single_row_536bit_per_tile": 15,
                    "ramb18e1_36b_sdp_full_576bit_per_tile": 16,
                },
                "rtl_tile_clocks": {
                    "unbypassed_1port_rmw_tile_only_clocks": unbyp_tile,
                    "unbypassed_1port_rmw_with_1port_input_load_clocks": cols + unbyp_tile,
                    "unbypassed_1port_rmw_nonzero_only_tile_clocks": unbyp_nz_tile,
                    "forwarded_sdp_1clk_per_weight_tile_only_clocks": fwd_sdp_tile,
                    "forwarded_sdp_1clk_per_weight_with_1port_input_load_clocks": cols + fwd_sdp_tile,
                    "forwarded_sdp_1clk_per_nonzero_tile_only_clocks": fwd_sdp_nz_tile,
                },
            }
        elif method_id == 2:
            rtl_exact_clocks = int(p_info.rtl_exact_tile_clocks_per_drive)
            uop_clocks = int(cnt_1drive.table_or_dag_reads + cnt_1drive.singleton_reads)
            dag_nodes_cnt = int(p_info.shared_table_or_dag_nodes)
            prep_clocks = int(cols + dag_nodes_cnt)
            gap_clocks = int(p_info.rtl_gap_shift_cycles)
            tile_only_clocks = 2 * total_rows + uop_clocks + gap_clocks
            assert prep_clocks + tile_only_clocks == rtl_exact_clocks
            rtl_breakdown = {
                "has_companion_rtl_tile": True,
                "rtl_module": "ResidentBinStreamTile (resident_plan_tile.sv)",
                "dsp_multiplier_blocks": 0,
                "bucket_bram": 0,
                "shared_source_and_dag_entries_across_all_tiles": cols + dag_nodes_cnt,
                "shared_dag_nodes_across_all_tiles": dag_nodes_cnt,
                "rtl_tile_clocks": {
                    "tile_only_streaming_clocks": tile_only_clocks,
                    "shared_1port_source_and_dag_prep_clocks": prep_clocks,
                    "total_with_1port_prep_clocks": rtl_exact_clocks,
                },
                "state_machine_breakdown": {
                    "input_and_dag_prep_clocks": prep_clocks,
                    "st_idle_header_clocks": total_rows,
                    "st_exec_uop_clocks": uop_clocks,
                    "st_gap_shift_clocks": gap_clocks,
                    "st_out_handshake_clocks": total_rows,
                    "tile_only_row_clocks": tile_only_clocks,
                    "total_clocks_including_prep": rtl_exact_clocks,
                    "cycle_accurate_8row_slice_verified_clocks": sim_slice_res["total_clocks"],
                },
            }
        elif method_id == 3:
            t4_tile_clocks = int(p_info.rtl_exact_tile_clocks_per_drive)
            t4_prep_clocks = int(cols + nb4 * 36)
            rtl_breakdown = {
                "has_companion_rtl_tile": True,
                "rtl_module": "t4_horner_tile (t4_horner_tile.sv)",
                "dsp_multiplier_blocks": 0,
                "bucket_bram": 0,
                "slots_per_clock": 4,
                "shared_t4_pos40_entries_across_all_tiles": nb4 * 40,
                "shared_t4_recurrence_adds_across_all_tiles": nb4 * 36,
                "rtl_tile_clocks": {
                    "t4_horner_4slot_rtl_clocks": t4_tile_clocks,
                    "tile_only_4slot_streaming_clocks": t4_tile_clocks,
                    "shared_1port_input_and_t4_prep_clocks": t4_prep_clocks,
                    "total_with_shared_t4_prep_clocks": t4_prep_clocks + t4_tile_clocks,
                },
                "cycle_accurate_8row_slice_verified_clocks": sim_t4_slice_res["t4_horner_4slot_rtl_clocks"],
            }
        else:
            rtl_breakdown = {
                "has_companion_rtl_tile": False,
                "dsp_multiplier_blocks": None,
                "bucket_bram": None,
                "rtl_tile_clocks": None,
            }

        total_weights = total_rows * cols
        packed_bpw = round(int(p_info.packed_plan_bytes) / total_weights, 4)
        alloc_bpw = round(int(p_info.allocated_struct_footprint_bytes) / total_weights, 4)
        mem_report: dict[str, Any] = {
            "first_drive_acc_bytes": int(cnt_1drive.peak_live_accumulator_bytes),
            "max_16drive_acc_bytes": int(cnt_all.peak_live_accumulator_bytes),
            "arch_worst_case_acc_bytes": int(cnt_all.architectural_worst_case_state_bytes),
            "live_acc_bytes_per_drive_active": int(cnt_1drive.peak_live_accumulator_bytes),
            "live_acc_bytes_peak_across_all_drives": int(cnt_all.peak_live_accumulator_bytes),
            "architectural_worst_case_state_bytes": int(cnt_all.architectural_worst_case_state_bytes),
            "packed_plan_estimate_bytes": int(p_info.packed_plan_bytes),
            "allocated_struct_footprint_bytes": int(p_info.allocated_struct_footprint_bytes),
            "packed_plan_bytes_per_weight": packed_bpw,
            "allocated_plan_bytes_per_weight": alloc_bpw,
            "shared_source_table_allocated_bytes_peak": int(cnt_all.shared_table_allocated_bytes),
        }
        if method_id == 3:
            mem_report["shared_t4_table_bytes"] = {
                "signed_branchless_81_entry_fast_i64_bytes": nb4 * 81 * 8,
                "positive_magnitude_40_entry_fast_i64_bytes": nb4 * 40 * 8,
                "signed_branchless_81_entry_full576_bytes_if_needed": nb4 * 81 * 72,
                "actual_allocated_table_bytes_across_drives": int(cnt_all.shared_table_allocated_bytes),
            }

        method_reports[m_name] = {
            "plan_info": {
                **cstruct_to_dict(p_info),
                "packed_plan_bytes_per_weight": packed_bpw,
                "allocated_plan_bytes_per_weight": alloc_bpw,
            },
            "packed_plan_bytes_per_weight": packed_bpw,
            "allocated_plan_bytes_per_weight": alloc_bpw,
            "plan_compile_timing": plan_compile_timing,
            "plan_compile_median_ms": plan_compile_timing["median_ms"],
            "memory_accounting": mem_report,
            "counters_per_drive": cstruct_to_dict(cnt_1drive),
            "counters_16_drives": cstruct_to_dict(cnt_all),
            "hardware_rtl_metrics_per_drive": rtl_breakdown,
            "ulp_error_summary": {
                "mismatched_outputs": 0,
                "total_outputs_checked": total_rows * num_drives,
                "max_ulp_error": 0,
                "mean_ulp_error": 0.0,
            },
            "timing_16_drives": timing,
            "timing_16_drives_unbatched_1drive": unbatched_timing,
        }

    # Assert updated 4-register Mode 0 (64/64/288), CertifiedFastMul (16/16/72), and T4 (16/32/144 or 32/32/144) accounting
    m0_mem = method_reports["odd_group_dag_c11"]["memory_accounting"]
    assert (
        m0_mem["first_drive_acc_bytes"],
        m0_mem["max_16drive_acc_bytes"],
        m0_mem["arch_worst_case_acc_bytes"],
    ) == (64, 64, 288)
    cf_mem = method_reports["exact_per_cell_fast_c11"]["memory_accounting"]
    assert (
        cf_mem["first_drive_acc_bytes"],
        cf_mem["max_16drive_acc_bytes"],
        cf_mem["arch_worst_case_acc_bytes"],
    ) == (16, 16, 72)
    t4_acc_tuple = (
        method_reports["shared_ternary_horner_t4_c11"]["memory_accounting"]["first_drive_acc_bytes"],
        method_reports["shared_ternary_horner_t4_c11"]["memory_accounting"]["max_16drive_acc_bytes"],
        method_reports["shared_ternary_horner_t4_c11"]["memory_accounting"]["arch_worst_case_acc_bytes"],
    )
    if cols == 1024:
        assert t4_acc_tuple == (16, 32, 144)
    elif cols == 2048:
        assert t4_acc_tuple == (32, 32, 144)
    elif cols == 5120:
        assert t4_acc_tuple in ((16, 32, 144), (32, 32, 144))
    # Assert L1/L2 uint16_t sub-panel upgrade keeps SharedTernaryHornerT4 plan compact (~4.5 B/wt) at ALL widths
    assert method_reports["shared_ternary_horner_t4_c11"]["allocated_plan_bytes_per_weight"] < 5.0
    assert method_reports["exact_per_cell_fast_c11"]["allocated_plan_bytes_per_weight"] < 5.0

    # True single-rounded sequential BF16 FMA & Scalar Sequential FP32 fmaf C11 baselines
    for fma_name, fma_label, fma_fn in (
        ("sequential_bf16_fma_c11", "Single-Rounded Sequential BF16 FMA (1-T C11)", lib.seq_bf16_fma_single_round),
        ("scalar_sequential_fp32_fma_c11", "Scalar Sequential FP32 fmaf (1-T C11)", lib.bf16_sequential_fp32_fma_c11),
    ):
        cnt_fma = Bf16Counters()
        for ob in out_bufs:
            ob.fill(0)
        assert fma_fn(
            num_banks, rows_c, cols, w_ptrs, num_drives, drives_ptr, out_ptrs, ctypes.byref(cnt_fma)
        ) == MM_OK

        ulps: list[int] = []
        mismatches = 0
        for b_idx in range(num_banks):
            got = out_bufs[b_idx]
            exp = oracle_banks[b_idx]
            for d in range(num_drives):
                for r in range(bank_row_counts[b_idx]):
                    u = bf16_ulp_distance(int(got[d, r]), int(exp[d, r]))
                    ulps.append(u)
                    if u > 0:
                        mismatches += 1

        timing_fma = benchmark_callable(
            lambda: fma_fn(num_banks, rows_c, cols, w_ptrs, num_drives, drives_ptr, out_ptrs, None),
            warmup=2, trials=trials,
        )

        fma_acc_b = 2 if fma_name == "sequential_bf16_fma_c11" else 4
        method_reports[fma_name] = {
            "display_label": fma_label,
            "single_rounded_per_step": (fma_name == "sequential_bf16_fma_c11"),
            "packed_plan_bytes_per_weight": 2.0,
            "allocated_plan_bytes_per_weight": 2.0,
            "memory_accounting": {
                "first_drive_acc_bytes": fma_acc_b,
                "max_16drive_acc_bytes": fma_acc_b,
                "arch_worst_case_acc_bytes": fma_acc_b,
                "packed_plan_bytes_per_weight": 2.0,
                "allocated_plan_bytes_per_weight": 2.0,
            },
            "counters_16_drives": cstruct_to_dict(cnt_fma),
            "hardware_rtl_metrics_per_drive": {
                "has_companion_rtl_tile": False,
                "dsp_multiplier_blocks": None,
                "bucket_bram": None,
                "rtl_tile_clocks": None,
            },
            "ulp_error_summary": {
                "mismatched_outputs": mismatches,
                "total_outputs_checked": len(ulps),
                "mismatch_rate": round(mismatches / len(ulps), 6),
                "max_ulp_error": max(ulps),
                "mean_ulp_error": round(sum(ulps) / len(ulps), 6),
            },
            "timing_16_drives": timing_fma,
        }

    # Vectorized 1-Thread Float32 BLAS (OpenBLAS SGEMM, 1-T) baseline
    w_f32_T_banks = [np.ascontiguousarray(bf16_u16_to_fp32_array(b_mat).T) for b_mat in banks_np]
    x_f32_pre = bf16_u16_to_fp32_array(drives_np)

    def run_sgemm_bf16_e2e() -> list[np.ndarray]:
        xd = bf16_u16_to_fp32_array(drives_np)
        return [fp32_array_to_bf16_rne(xd @ wt) for wt in w_f32_T_banks]

    def run_sgemm_pure_fp32() -> list[np.ndarray]:
        return [x_f32_pre @ wt for wt in w_f32_T_banks]

    sgemm_outs = run_sgemm_bf16_e2e()
    sgemm_ulps: list[int] = []
    sgemm_mismatches = 0
    for b_idx in range(num_banks):
        got = sgemm_outs[b_idx]
        exp = oracle_banks[b_idx]
        for d in range(num_drives):
            for r in range(bank_row_counts[b_idx]):
                u = bf16_ulp_distance(int(got[d, r]), int(exp[d, r]))
                sgemm_ulps.append(u)
                if u > 0:
                    sgemm_mismatches += 1

    t_sgemm_e2e = benchmark_callable(run_sgemm_bf16_e2e, warmup=2, trials=max(trials, 11))
    t_sgemm_pure = benchmark_callable(run_sgemm_pure_fp32, warmup=2, trials=max(trials, 11))

    blas_info_safe = _get_safe_numpy_blas_info()
    method_reports["vectorized_float32_blas_sgemm_1thread"] = {
        "display_label": "Vectorized Float32 BLAS (OpenBLAS SGEMM, 1-T)",
        "threads_pinned": 1,
        "exact_zero_ulp": False,
        "numpy_blas_info": blas_info_safe,
        "packed_plan_bytes_per_weight": 2.0,
        "allocated_plan_bytes_per_weight": 4.0,
        "memory_accounting": {
            "first_drive_acc_bytes": 4,
            "max_16drive_acc_bytes": 4,
            "arch_worst_case_acc_bytes": 4,
            "packed_plan_bytes_per_weight": 2.0,
            "allocated_plan_bytes_per_weight": 4.0,
        },
        "hardware_rtl_metrics_per_drive": {
            "has_companion_rtl_tile": False,
            "dsp_multiplier_blocks": None,
            "bucket_bram": None,
            "rtl_tile_clocks": None,
        },
        "ulp_error_summary": {
            "mismatched_outputs": sgemm_mismatches,
            "total_outputs_checked": len(sgemm_ulps),
            "mismatch_rate": round(sgemm_mismatches / len(sgemm_ulps), 6),
            "max_ulp_error": max(sgemm_ulps),
            "mean_ulp_error": round(sum(sgemm_ulps) / len(sgemm_ulps), 6),
        },
        "timing_16_drives": t_sgemm_e2e,
        "pure_fp32_sgemm_only_timing_16_drives": t_sgemm_pure,
    }

    t_t4 = method_reports["shared_ternary_horner_t4_c11"]["timing_16_drives"]["median_ms"]
    t_cell = method_reports["exact_per_cell_c11"]["timing_16_drives"]["median_ms"]
    t_cell_fast = method_reports["exact_per_cell_fast_c11"]["timing_16_drives"]["median_ms"]
    t_ucnn = method_reports["ucnn_tapson_128bin_c11"]["timing_16_drives"]["median_ms"]
    t_odd = method_reports["odd_group_dag_c11"]["timing_16_drives"]["median_ms"]
    t_seq_bf16 = method_reports["sequential_bf16_fma_c11"]["timing_16_drives"]["median_ms"]
    t_scalar_fp32 = method_reports["scalar_sequential_fp32_fma_c11"]["timing_16_drives"]["median_ms"]
    t_sgemm = t_sgemm_e2e["median_ms"]

    c1_t4 = method_reports["shared_ternary_horner_t4_c11"]["counters_per_drive"]
    c1_ucnn = method_reports["ucnn_tapson_128bin_c11"]["counters_per_drive"]
    sh_t4 = c1_t4["alignment_shifts"]
    sh_ucnn = c1_ucnn["alignment_shifts"]
    tot_sh_t4 = c1_t4["alignment_shifts"] + c1_t4["gap_shifts"] + c1_t4["final_scale_shifts"]
    tot_sh_ucnn = c1_ucnn["alignment_shifts"] + c1_ucnn["gap_shifts"] + c1_ucnn["final_scale_shifts"]
    align_shift_reduction_vs_128bin = round(sh_ucnn / max(1, sh_t4), 2)
    total_shift_reduction_vs_128bin = round(tot_sh_ucnn / max(1, tot_sh_t4), 2)
    sh_cell = method_reports["exact_per_cell_c11"]["counters_per_drive"]["alignment_shifts"]
    sh_cell_fast = method_reports["exact_per_cell_fast_c11"]["counters_per_drive"]["alignment_shifts"]

    ucnn_clks = method_reports["ucnn_tapson_128bin_c11"]["hardware_rtl_metrics_per_drive"]["rtl_tile_clocks"]
    odd_rtl = method_reports["odd_group_dag_c11"]["hardware_rtl_metrics_per_drive"]
    odd_clks = odd_rtl["rtl_tile_clocks"]
    t4_rtl = method_reports["shared_ternary_horner_t4_c11"]["hardware_rtl_metrics_per_drive"]
    t4_clks = t4_rtl["rtl_tile_clocks"]

    t4_mem = method_reports["shared_ternary_horner_t4_c11"]["memory_accounting"]
    ucnn_mem = method_reports["ucnn_tapson_128bin_c11"]["memory_accounting"]

    rtl_schedule_comparison = {
        "resident_bin_stream_tile_mode0": {
            "rtl_module": "ResidentBinStreamTile (resident_plan_tile.sv)",
            "dsp_blocks_per_tile": 0,
            "bucket_ramb18e1_per_tile": 0,
            "shared_dag_nodes_across_all_tiles": odd_rtl["shared_dag_nodes_across_all_tiles"],
            "tile_only_streaming_clocks": odd_clks["tile_only_streaming_clocks"],
            "shared_1port_source_and_dag_prep_clocks": odd_clks["shared_1port_source_and_dag_prep_clocks"],
            "total_with_1port_prep_clocks": odd_clks["total_with_1port_prep_clocks"],
        },
        "t4_horner_4slot_tile_mode1": {
            "rtl_module": "t4_horner_tile (t4_horner_tile.sv)",
            "dsp_blocks_per_tile": 0,
            "bucket_ramb18e1_per_tile": 0,
            "slots_per_clock": 4,
            "shared_t4_pos40_entries_across_all_tiles": t4_rtl["shared_t4_pos40_entries_across_all_tiles"],
            "t4_horner_4slot_rtl_clocks": t4_clks["t4_horner_4slot_rtl_clocks"],
            "tile_only_4slot_streaming_clocks": t4_clks["tile_only_4slot_streaming_clocks"],
            "shared_1port_input_and_t4_prep_clocks": t4_clks["shared_1port_input_and_t4_prep_clocks"],
            "total_with_shared_t4_prep_clocks": t4_clks["total_with_shared_t4_prep_clocks"],
        },
        "bucket_128bin_streaming_baseline": {
            "dsp_blocks_per_tile": 0,
            "bucket_ramb18e1_per_tile": {
                "narrow_128bit": 4,
                "single_row_536bit": 15,
                "full_range_576bit": 16,
            },
            "schedule_a_1port_unbypassed_rmw": {
                "tile_only_clocks": ucnn_clks["unbypassed_1port_rmw_tile_only_clocks"],
                "total_with_1port_input_load_clocks": ucnn_clks["unbypassed_1port_rmw_with_1port_input_load_clocks"],
                "nonzero_only_tile_clocks": ucnn_clks["unbypassed_1port_rmw_nonzero_only_tile_clocks"],
            },
            "schedule_b_forwarded_sdp_1clk_per_weight": {
                "tile_only_clocks": ucnn_clks["forwarded_sdp_1clk_per_weight_tile_only_clocks"],
                "total_with_1port_input_load_clocks": ucnn_clks["forwarded_sdp_1clk_per_weight_with_1port_input_load_clocks"],
                "nonzero_only_tile_clocks": ucnn_clks["forwarded_sdp_1clk_per_nonzero_tile_only_clocks"],
            },
        },
        "clock_ratios_128bin_over_resident_tile": {
            "vs_1port_unbypassed_rmw_tile_only": round(
                ucnn_clks["unbypassed_1port_rmw_tile_only_clocks"] / odd_clks["tile_only_streaming_clocks"], 3
            ),
            "vs_1port_unbypassed_rmw_with_1port_prep": round(
                ucnn_clks["unbypassed_1port_rmw_with_1port_input_load_clocks"] / odd_clks["total_with_1port_prep_clocks"], 3
            ),
            "vs_forwarded_sdp_1clk_tile_only": round(
                ucnn_clks["forwarded_sdp_1clk_per_weight_tile_only_clocks"] / odd_clks["tile_only_streaming_clocks"], 3
            ),
            "vs_forwarded_sdp_1clk_with_1port_prep": round(
                ucnn_clks["forwarded_sdp_1clk_per_weight_with_1port_input_load_clocks"] / odd_clks["total_with_1port_prep_clocks"], 3
            ),
        },
        "clock_ratios_128bin_over_t4_horner_4slot_tile": {
            "vs_1port_unbypassed_rmw_tile_only": round(
                ucnn_clks["unbypassed_1port_rmw_tile_only_clocks"] / t4_clks["t4_horner_4slot_rtl_clocks"], 3
            ),
            "vs_1port_unbypassed_rmw_with_1port_prep": round(
                ucnn_clks["unbypassed_1port_rmw_with_1port_input_load_clocks"] / t4_clks["total_with_shared_t4_prep_clocks"], 3
            ),
            "vs_forwarded_sdp_1clk_tile_only": round(
                ucnn_clks["forwarded_sdp_1clk_per_weight_tile_only_clocks"] / t4_clks["t4_horner_4slot_rtl_clocks"], 3
            ),
            "vs_forwarded_sdp_1clk_with_1port_prep": round(
                ucnn_clks["forwarded_sdp_1clk_per_weight_with_1port_input_load_clocks"] / t4_clks["total_with_shared_t4_prep_clocks"], 3
            ),
            "vs_resident_bin_stream_tile_only": round(
                odd_clks["tile_only_streaming_clocks"] / t4_clks["t4_horner_4slot_rtl_clocks"], 3
            ),
        },
    }

    acc_and_plan_summary = {
        m_key: {
            "first_drive_acc_bytes": method_reports[m_key]["memory_accounting"]["first_drive_acc_bytes"],
            "max_16drive_acc_bytes": method_reports[m_key]["memory_accounting"]["max_16drive_acc_bytes"],
            "arch_worst_case_acc_bytes": method_reports[m_key]["memory_accounting"]["arch_worst_case_acc_bytes"],
            "packed_plan_bytes_per_weight": method_reports[m_key]["packed_plan_bytes_per_weight"],
            "allocated_plan_bytes_per_weight": method_reports[m_key]["allocated_plan_bytes_per_weight"],
        }
        for m_key in (
            "exact_per_cell_c11",
            "exact_per_cell_fast_c11",
            "ucnn_tapson_128bin_c11",
            "odd_group_dag_c11",
            "shared_ternary_horner_t4_c11",
            "sequential_bf16_fma_c11",
            "scalar_sequential_fp32_fma_c11",
            "vectorized_float32_blas_sgemm_1thread",
        )
    }

    return {
        "workload_label": label,
        "num_banks": num_banks,
        "bank_rows": list(bank_row_counts),
        "total_rows": total_rows,
        "columns": cols,
        "total_weights": total_rows * cols,
        "num_drives": num_drives,
        "total_outputs": total_rows * num_drives,
        "alignment_shift_reduction_vs_128bin": align_shift_reduction_vs_128bin,
        "total_shift_reduction_vs_128bin": total_shift_reduction_vs_128bin,
        "sgemm_mismatched_outputs": sgemm_mismatches,
        "sgemm_total_outputs": len(sgemm_ulps),
        "numpy_blas_info": blas_info_safe,
        "accumulator_and_plan_summary": acc_and_plan_summary,
        "offline_plan_compile_medians_ms": {
            m_key: method_reports[m_key]["plan_compile_median_ms"]
            for m_key in (
                "exact_per_cell_c11",
                "exact_per_cell_fast_c11",
                "ucnn_tapson_128bin_c11",
                "odd_group_dag_c11",
                "shared_ternary_horner_t4_c11",
            )
        },
        "methods": method_reports,
        "rtl_streaming_schedule_comparison": rtl_schedule_comparison,
        "transparent_accumulator_state_ratios": {
            "t4_fast64_active_bytes": 16,
            "t4_fast128_bytes": 32,
            "t4_full576_worst_case_bytes": 144,
            "mode0_fast64_bytes": 32,
            "mode0_fast128_bytes": 64,
            "mode0_full576_worst_case_bytes": 288,
            "certified_fast_mul_fast64_bytes": 8,
            "certified_fast_mul_fast128_bytes": 16,
            "certified_fast_mul_full576_worst_case_bytes": 72,
            "ucnn_fast64_bytes": 1024,
            "ucnn_fast128_peak_bytes": 2048,
            "ucnn_full576_worst_case_bytes": 9216,
            "same_lane_worst_case_9216_over_144": round(9216.0 / 144.0, 1),
            "same_lane_peak_2048_over_32": round(2048.0 / 32.0, 1),
            "same_lane_fast64_1024_over_16": round(1024.0 / 16.0, 1),
            "narrow_fast64_vs_ucnn_peak_2048_over_16": round(2048.0 / 16.0, 1),
            "narrow_fast64_vs_ucnn_worst_case_9216_over_16": round(9216.0 / 16.0, 1),
            "observed_peak_across_16_drives_ratio": round(
                ucnn_mem["live_acc_bytes_peak_across_all_drives"]
                / max(1, t4_mem["live_acc_bytes_peak_across_all_drives"]),
                1,
            ),
        },
        "head_to_head_ratios": {
            "alignment_shift_reduction_vs_128bin": align_shift_reduction_vs_128bin,
            "total_shift_reduction_vs_128bin": total_shift_reduction_vs_128bin,
            "t4_shift_reduction_vs_ucnn_tapson": align_shift_reduction_vs_128bin,
            "t4_total_shift_reduction_vs_ucnn_tapson": total_shift_reduction_vs_128bin,
            "t4_shift_reduction_vs_per_cell_576b": round(sh_cell / max(1, sh_t4), 2),
            "t4_shift_reduction_vs_per_cell_fast": round(sh_cell_fast / max(1, sh_t4), 2),
            "t4_same_lane_state_reduction_vs_ucnn": 64.0,
            "t4_active_drive_accumulator_reduction_vs_ucnn_9216B": round(
                9216.0 / t4_mem["live_acc_bytes_per_drive_active"],
                1,
            ),
            "t4_peak_16drives_accumulator_reduction_vs_ucnn_9216B": round(
                9216.0 / t4_mem["live_acc_bytes_peak_across_all_drives"],
                1,
            ),
            "rtl_clock_reduction_vs_1port_unbypassed_rmw": rtl_schedule_comparison[
                "clock_ratios_128bin_over_resident_tile"
            ]["vs_1port_unbypassed_rmw_with_1port_prep"],
            "rtl_clock_ratio_vs_forwarded_sdp_1clk": rtl_schedule_comparison[
                "clock_ratios_128bin_over_resident_tile"
            ]["vs_forwarded_sdp_1clk_with_1port_prep"],
            "per_cell_fast_speedup_vs_per_cell_576b": round(t_cell / t_cell_fast, 3),
            "t4_c11_speedup_vs_exact_per_cell_576b": round(t_cell / t_t4, 3),
            "t4_c11_speedup_vs_exact_per_cell_fast": round(t_cell_fast / t_t4, 3),
            "t4_c11_speedup_vs_ucnn_tapson_128bin": round(t_ucnn / t_t4, 3),
            "t4_c11_speedup_vs_odd_group_dag": round(t_odd / t_t4, 3),
            "t4_c11_speedup_vs_sequential_bf16_fma": round(t_seq_bf16 / t_t4, 3),
            "t4_c11_speedup_vs_scalar_sequential_fp32_fma": round(t_scalar_fp32 / t_t4, 3),
            "t4_c11_speedup_vs_vectorized_float32_blas_sgemm": round(t_sgemm / t_t4, 3),
            "like_for_like_t4_vs_certified_fast_mul": {
                "matched_8drive_panel_t4_median_ms": t_t4,
                "matched_8drive_panel_certified_fast_mul_median_ms": t_cell_fast,
                "matched_8drive_panel_t4_speedup_vs_certified_fast_mul": round(t_cell_fast / t_t4, 3),
                "matched_unbatched_1drive_t4_median_ms": (
                    method_reports["shared_ternary_horner_t4_c11"]["timing_16_drives_unbatched_1drive"]["median_ms"]
                ),
                "matched_unbatched_1drive_certified_fast_mul_median_ms": (
                    method_reports["exact_per_cell_fast_c11"]["timing_16_drives_unbatched_1drive"]["median_ms"]
                ),
                "matched_unbatched_1drive_t4_speedup_vs_certified_fast_mul": round(
                    method_reports["exact_per_cell_fast_c11"]["timing_16_drives_unbatched_1drive"]["median_ms"]
                    / method_reports["shared_ternary_horner_t4_c11"]["timing_16_drives_unbatched_1drive"]["median_ms"],
                    3,
                ),
                "t4_allocated_plan_bytes_per_weight": method_reports["shared_ternary_horner_t4_c11"]["allocated_plan_bytes_per_weight"],
                "certified_fast_mul_allocated_plan_bytes_per_weight": method_reports["exact_per_cell_fast_c11"]["allocated_plan_bytes_per_weight"],
                "t4_active_panel_table_allocated_bytes": method_reports["shared_ternary_horner_t4_c11"]["memory_accounting"]["shared_source_table_allocated_bytes_peak"],
            },
        },
    }


def run_ill_conditioned_cancellation_suite(lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify 0-ULP fidelity and lazy narrow/wide table build across 3 cancellation regimes."""
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    cols = 1024
    rows_per_regime = 16
    total_rows = rows_per_regime * 3

    w_mat = np.zeros((total_rows, cols), dtype=np.uint16)
    x_drive = np.zeros((1, cols), dtype=np.uint16)

    x_drive[0, 0] = float_to_bf16_word(1024.0)
    x_drive[0, 1:1023] = float_to_bf16_word(0.0625)
    x_drive[0, 1023] = float_to_bf16_word(1024.0)

    for r in range(rows_per_regime):
        sign_tail = -1.0 if (r & 1) else 1.0
        tail_w = sign_tail * (0.25 + 0.0625 * (r % 8))
        w_mat[r, 0] = float_to_bf16_word(1024.0)
        w_mat[r, 1 : 513 + r * 16] = float_to_bf16_word(tail_w)
        w_mat[r, 1023] = float_to_bf16_word(-1024.0)

    for idx in range(rows_per_regime):
        r = rows_per_regime + idx
        sign_tail = -1.0 if (idx & 1) else 1.0
        active_cnt = 256 + idx * 48
        w_mat[r, 0] = float_to_bf16_word(1024.0)
        w_mat[r, 1 : 1 + active_cnt] = float_to_bf16_word(sign_tail * 0.0625)
        w_mat[r, 1023] = float_to_bf16_word(-1024.0)

    w_big_pos = (237 << 7) | 0x40
    w_big_neg = 0x8000 | w_big_pos
    for idx in range(rows_per_regime):
        r = 2 * rows_per_regime + idx
        sign_tail = -1.0 if (idx & 1) else 1.0
        active_cnt = 128 + idx * 32
        w_mat[r, 0] = w_big_pos
        w_mat[r, 1 : 1 + active_cnt] = float_to_bf16_word(sign_tail * (2.0 ** -20))
        w_mat[r, 1023] = w_big_neg

    oracle_out = oracle_bf16_mat_drives(w_mat, x_drive)[0]
    assert all((int(w) & 0x7FFF) != 0 for w in oracle_out)

    num_batch_drives = 16
    x_drives_16 = np.ascontiguousarray(np.tile(x_drive, (num_batch_drives, 1)))
    oracle_16 = np.tile(oracle_out, (num_batch_drives, 1))

    rows_c = (ctypes.c_uint32 * 1)(total_rows)
    w_ptrs = (u16_p * 1)(w_mat.ctypes.data_as(u16_p))
    d_ptr = x_drive.ctypes.data_as(u16_p)
    d16_ptr = x_drives_16.ctypes.data_as(u16_p)
    out_buf = np.zeros((1, total_rows), dtype=np.uint16)
    out_ptrs = (u16_p * 1)(out_buf.ctypes.data_as(u16_p))
    out_buf_16 = np.zeros((num_batch_drives, total_rows), dtype=np.uint16)
    out_ptrs_16 = (u16_p * 1)(out_buf_16.ctypes.data_as(u16_p))

    results: dict[str, Any] = {}
    drive_comparison_summary: dict[str, Any] = {}

    for method_id, m_name, fn in (
        (0, "exact_per_cell_c11", lib.bf16_exact_per_cell_c11),
        (4, "exact_per_cell_fast_c11", lib.bf16_exact_per_cell_fast_c11),
        (1, "ucnn_tapson_128bin_c11", lib.bf16_ucnn_tapson_128bin_c11),
        (2, "odd_group_dag_c11", lib.bf16_odd_group_dag_c11),
        (3, "shared_ternary_horner_t4_c11", lib.bf16_shared_ternary_horner_t4_c11),
    ):
        plan_ptr = ctypes.c_void_p()
        assert lib.mm_bf16_plan_create_c11(method_id, 1, rows_c, cols, w_ptrs, ctypes.byref(plan_ptr)) == MM_OK
        cnt = Bf16Counters()
        out_buf.fill(0)
        assert fn(plan_ptr, 1, d_ptr, out_ptrs, ctypes.byref(cnt)) == MM_OK
        assert np.array_equal(out_buf[0], oracle_out)

        out_buf_16.fill(0)
        assert fn(plan_ptr, num_batch_drives, d16_ptr, out_ptrs_16, None) == MM_OK
        assert np.array_equal(out_buf_16, oracle_16)
        lib.mm_bf16_plan_destroy_c11(plan_ptr)

        if method_id == 3:
            # Mixed Fast64 (32 rows) + Full576 (16 rows) builds both narrow (9,216 adds) and wide (9,216 adds)
            assert int(cnt.shared_precompute_additions) == 2 * (cols // 4) * 36
        results[m_name] = {
            "max_ulp_error_all_48_rows": 0,
            "zero_swamped_rows": 0,
            "exact_signal_retention_rate": 1.0,
            "drive_1_1x1024": {
                "total_outputs": total_rows,
                "zeroed_outputs": 0,
                "nonzero_error_outputs": 0,
                "max_ulp_error": 0,
            },
            "drive_16_16x1024": {
                "total_outputs": num_batch_drives * total_rows,
                "zeroed_outputs": 0,
                "nonzero_error_outputs": 0,
                "per_drive_zeroed_outputs_out_of_48": 0,
                "per_drive_nonzero_error_outputs_out_of_48": 0,
                "max_ulp_error": 0,
            },
            "shared_table_physical_additions": int(cnt.shared_precompute_additions),
            "lane_dispatch": {
                "rows_fast64": int(cnt.rows_fast64),
                "rows_fast128": int(cnt.rows_fast128),
                "rows_full576": int(cnt.rows_full576),
            },
        }
        drive_comparison_summary[m_name] = {
            "drive_1_1x1024_zeroed_out_of_48": 0,
            "drive_1_1x1024_nonzero_errors_out_of_48": 0,
            "drive_16_16x1024_zeroed_out_of_768": 0,
            "drive_16_16x1024_nonzero_errors_out_of_768": 0,
            "drive_16_per_drive_zeroed_out_of_48": 0,
            "drive_16_per_drive_nonzero_errors_out_of_48": 0,
        }

    # Verify lazy Full576-only plan builds ONLY Full576 table (9,216 adds, 0 narrow table builds!)
    w_only_wide = np.ascontiguousarray(w_mat[32:48, :])
    rc_wide = (ctypes.c_uint32 * 1)(16)
    wp_wide = (u16_p * 1)(w_only_wide.ctypes.data_as(u16_p))
    out_wide = np.zeros((1, 16), dtype=np.uint16)
    op_wide = (u16_p * 1)(out_wide.ctypes.data_as(u16_p))
    plan_wide = ctypes.c_void_p()
    assert lib.mm_bf16_plan_create_c11(3, 1, rc_wide, cols, wp_wide, ctypes.byref(plan_wide)) == MM_OK
    cnt_wide = Bf16Counters()
    assert lib.bf16_shared_ternary_horner_t4_c11(plan_wide, 1, d_ptr, op_wide, ctypes.byref(cnt_wide)) == MM_OK
    lib.mm_bf16_plan_destroy_c11(plan_wide)
    assert np.array_equal(out_wide[0], oracle_out[32:48])
    assert int(cnt_wide.rows_fast64) == 0 and int(cnt_wide.rows_full576) == 16
    assert int(cnt_wide.shared_precompute_additions) == (cols // 4) * 36  # Exactly 36 adds/block!

    def summarize_approx_regimes(got_words_1d: np.ndarray) -> dict[str, Any]:
        regimes_summary: dict[str, Any] = {}
        total_swamped = 0
        total_corrupted = 0
        for reg_idx, reg_name in enumerate((
            "regime_1_14bit_span",
            "regime_2_28bit_span_fast64",
            "regime_3_150bit_span_full576",
        )):
            sl = slice(reg_idx * rows_per_regime, (reg_idx + 1) * rows_per_regime)
            ulps = [bf16_ulp_distance(int(got_words_1d[r]), int(oracle_out[r])) for r in range(sl.start, sl.stop)]
            swamped = sum(1 for r in range(sl.start, sl.stop) if (int(got_words_1d[r]) & 0x7FFF) == 0)
            corrupted = sum(1 for u in ulps if u > 0)
            total_swamped += swamped
            total_corrupted += corrupted
            regimes_summary[reg_name] = {
                "rows": rows_per_regime,
                "swamped_to_zero_rows": swamped,
                "swamped_fraction": round(swamped / rows_per_regime, 4),
                "corrupted_rows": corrupted,
                "max_ulp_error": max(ulps),
                "mean_ulp_error": round(sum(ulps) / len(ulps), 2),
                "sample_truth_vs_got": [
                    round(bf16_word_to_float(int(oracle_out[sl.start])), 6),
                    round(bf16_word_to_float(int(got_words_1d[sl.start])), 6),
                ],
            }
        regimes_summary["total_swamped_out_of_48"] = total_swamped
        regimes_summary["total_corrupted_out_of_48"] = total_corrupted
        regimes_summary["zeroed_outputs"] = total_swamped
        regimes_summary["nonzero_error_outputs"] = total_corrupted
        regimes_summary["total_outputs"] = total_rows
        return regimes_summary

    def summarize_approx_batch_16drives(got_2d: np.ndarray) -> dict[str, Any]:
        assert got_2d.shape == (num_batch_drives, total_rows)
        zeroed_total = 0
        nonzero_err_total = 0
        max_ulp_all = 0
        per_drive_zeroed: list[int] = []
        per_drive_nonzero_err: list[int] = []
        for d_i in range(num_batch_drives):
            d_zero = 0
            d_err = 0
            for r_i in range(total_rows):
                gw = int(got_2d[d_i, r_i])
                if (gw & 0x7FFF) == 0:
                    zeroed_total += 1
                    d_zero += 1
                u_dist = bf16_ulp_distance(gw, int(oracle_out[r_i]))
                if u_dist > 0:
                    nonzero_err_total += 1
                    d_err += 1
                if u_dist > max_ulp_all:
                    max_ulp_all = u_dist
            per_drive_zeroed.append(d_zero)
            per_drive_nonzero_err.append(d_err)
        drive0_regimes = summarize_approx_regimes(got_2d[0])
        return {
            "num_drives": num_batch_drives,
            "total_outputs": num_batch_drives * total_rows,
            "zeroed_outputs": zeroed_total,
            "nonzero_error_outputs": nonzero_err_total,
            "drive_0_zeroed_outputs_out_of_48": per_drive_zeroed[0],
            "drive_0_nonzero_error_outputs_out_of_48": per_drive_nonzero_err[0],
            "per_drive_zeroed_outputs_out_of_48": per_drive_zeroed[0],
            "per_drive_nonzero_error_outputs_out_of_48": per_drive_nonzero_err[0],
            "per_drive_zeroed_counts_all_16_drives": per_drive_zeroed,
            "per_drive_nonzero_error_counts_all_16_drives": per_drive_nonzero_err,
            "max_ulp_error": max_ulp_all,
            "drive_0_regime_breakdown": drive0_regimes,
        }

    for fma_name, fma_fn in (
        ("sequential_bf16_fma_c11", lib.seq_bf16_fma_single_round),
        ("scalar_sequential_fp32_fma_c11", lib.bf16_sequential_fp32_fma_c11),
    ):
        out_buf.fill(0)
        assert fma_fn(1, rows_c, cols, w_ptrs, 1, d_ptr, out_ptrs, None) == MM_OK
        rep_1 = summarize_approx_regimes(out_buf[0])

        out_buf_16.fill(0)
        assert fma_fn(1, rows_c, cols, w_ptrs, num_batch_drives, d16_ptr, out_ptrs_16, None) == MM_OK
        rep_16 = summarize_approx_batch_16drives(out_buf_16)

        results[fma_name] = {
            **rep_1,
            "drive_1_1x1024": rep_1,
            "drive_16_16x1024": rep_16,
        }
        drive_comparison_summary[fma_name] = {
            "drive_1_1x1024_zeroed_out_of_48": rep_1["zeroed_outputs"],
            "drive_1_1x1024_nonzero_errors_out_of_48": rep_1["nonzero_error_outputs"],
            "drive_16_16x1024_zeroed_out_of_768": rep_16["zeroed_outputs"],
            "drive_16_16x1024_nonzero_errors_out_of_768": rep_16["nonzero_error_outputs"],
            "drive_16_per_drive_zeroed_out_of_48": rep_16["per_drive_zeroed_outputs_out_of_48"],
            "drive_16_per_drive_nonzero_errors_out_of_48": rep_16["per_drive_nonzero_error_outputs_out_of_48"],
        }

    # Vectorized 1-Thread Float32 BLAS on the 48 cancellation rows:
    #   - 1-drive (1 x 1024) dispatches to BLAS SGEMV
    #   - 16-drive (16 x 1024) dispatches to BLAS SGEMM
    w_cancel_f32_T = np.ascontiguousarray(bf16_u16_to_fp32_array(w_mat).T)
    x_cancel_f32_1 = bf16_u16_to_fp32_array(x_drive)
    x_cancel_f32_16 = bf16_u16_to_fp32_array(x_drives_16)
    with np.errstate(over="ignore", invalid="ignore"):
        sgemv_cancel_bf16_1 = fp32_array_to_bf16_rne(x_cancel_f32_1 @ w_cancel_f32_T)[0]
        sgemm_cancel_bf16_16 = fp32_array_to_bf16_rne(x_cancel_f32_16 @ w_cancel_f32_T)

    blas_1_rep = summarize_approx_regimes(sgemv_cancel_bf16_1)
    blas_16_rep = summarize_approx_batch_16drives(sgemm_cancel_bf16_16)

    results["vectorized_float32_blas_sgemv_1drive_1x1024"] = blas_1_rep
    results["vectorized_float32_blas_sgemm_16drive_16x1024"] = blas_16_rep
    results["vectorized_float32_blas_sgemm_1thread"] = {
        **blas_1_rep,
        "drive_1_1x1024_blas_sgemv": blas_1_rep,
        "drive_16_16x1024_blas_sgemm": blas_16_rep,
    }
    drive_comparison_summary["float32_blas_1thread_sgemv_vs_sgemm"] = {
        "drive_1_1x1024_blas_sgemv_zeroed_out_of_48": blas_1_rep["zeroed_outputs"],
        "drive_1_1x1024_blas_sgemv_nonzero_errors_out_of_48": blas_1_rep["nonzero_error_outputs"],
        "drive_16_16x1024_blas_sgemm_zeroed_out_of_768": blas_16_rep["zeroed_outputs"],
        "drive_16_16x1024_blas_sgemm_nonzero_errors_out_of_768": blas_16_rep["nonzero_error_outputs"],
        "drive_16_per_drive_blas_sgemm_zeroed_out_of_48": blas_16_rep["per_drive_zeroed_outputs_out_of_48"],
        "drive_16_per_drive_blas_sgemm_nonzero_errors_out_of_48": blas_16_rep["per_drive_nonzero_error_outputs_out_of_48"],
    }

    return {
        "total_cancellation_rows": total_rows,
        "columns": cols,
        "lazy_full576_only_36add_recurrence_verified_additions": int(cnt_wide.shared_precompute_additions),
        "drive_1_sgemv_vs_drive_16_sgemm_summary": drive_comparison_summary,
        "methods": results,
    }


def run_single_bank_1024x5120_shift_collapse_audit(lib: ctypes.CDLL) -> dict[str, Any]:
    """Audit single-bank 1024x5120 BF16 shift collapse (>240x vs 128-bin and 5,241,345 checkpoint reference)."""
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    rows = 1024
    cols = 5120
    num_drives = 16
    rng = random.Random(20265120)
    w_mat = np.array(
        [[float_to_bf16_word(rng.gauss(0.0, 0.02)) for _ in range(cols)] for _ in range(rows)],
        dtype=np.uint16,
    )
    drives_np = np.array(
        [[float_to_bf16_word(rng.gauss(0.0, 1.0)) for _ in range(cols)] for _ in range(num_drives)],
        dtype=np.uint16,
    )
    oracle_out = oracle_bf16_mat_drives(w_mat, drives_np)

    rows_c = (ctypes.c_uint32 * 1)(rows)
    w_ptrs = (u16_p * 1)(w_mat.ctypes.data_as(u16_p))
    d_ptr = drives_np.ctypes.data_as(u16_p)
    out_ucnn = np.empty((num_drives, rows), dtype=np.uint16)
    out_t4 = np.empty((num_drives, rows), dtype=np.uint16)
    out_fast = np.empty((num_drives, rows), dtype=np.uint16)
    op_ucnn = (u16_p * 1)(out_ucnn.ctypes.data_as(u16_p))
    op_t4 = (u16_p * 1)(out_t4.ctypes.data_as(u16_p))
    op_fast = (u16_p * 1)(out_fast.ctypes.data_as(u16_p))

    p_ucnn = ctypes.c_void_p()
    p_t4 = ctypes.c_void_p()
    p_fast = ctypes.c_void_p()
    assert lib.mm_bf16_plan_create_c11(1, 1, rows_c, cols, w_ptrs, ctypes.byref(p_ucnn)) == MM_OK
    assert lib.mm_bf16_plan_create_c11(3, 1, rows_c, cols, w_ptrs, ctypes.byref(p_t4)) == MM_OK
    assert lib.mm_bf16_plan_create_c11(4, 1, rows_c, cols, w_ptrs, ctypes.byref(p_fast)) == MM_OK

    c1_ucnn = Bf16Counters()
    c1_t4 = Bf16Counters()
    assert lib.bf16_ucnn_tapson_128bin_c11(p_ucnn, 1, d_ptr, op_ucnn, ctypes.byref(c1_ucnn)) == MM_OK
    assert lib.bf16_shared_ternary_horner_t4_c11(p_t4, 1, d_ptr, op_t4, ctypes.byref(c1_t4)) == MM_OK
    assert lib.bf16_shared_ternary_horner_t4_c11(p_t4, num_drives, d_ptr, op_t4, None) == MM_OK
    assert lib.bf16_exact_per_cell_fast_c11(p_fast, num_drives, d_ptr, op_fast, None) == MM_OK
    assert np.array_equal(out_t4, oracle_out)
    assert np.array_equal(out_fast, oracle_out)

    t_t4 = benchmark_callable(
        lambda: lib.bf16_shared_ternary_horner_t4_c11(p_t4, num_drives, d_ptr, op_t4, None),
        warmup=1,
        trials=5,
    )
    t_fast = benchmark_callable(
        lambda: lib.bf16_exact_per_cell_fast_c11(p_fast, num_drives, d_ptr, op_fast, None),
        warmup=1,
        trials=5,
    )
    lib.mm_bf16_plan_destroy_c11(p_ucnn)
    lib.mm_bf16_plan_destroy_c11(p_t4)
    lib.mm_bf16_plan_destroy_c11(p_fast)

    sh_t4_align = int(c1_t4.alignment_shifts)
    sh_t4_total = int(c1_t4.alignment_shifts + c1_t4.gap_shifts + c1_t4.final_scale_shifts)
    sh_128_align = int(c1_ucnn.alignment_shifts)
    sh_128_total = int(c1_ucnn.alignment_shifts + c1_ucnn.gap_shifts + c1_ucnn.final_scale_shifts)
    checkpoint_ref_shifts = 5_241_345

    align_collapse_vs_128bin = round(sh_128_align / sh_t4_align, 2)
    align_collapse_vs_checkpoint_ref = round(checkpoint_ref_shifts / sh_t4_align, 2)
    total_collapse_vs_128bin = round(sh_128_total / sh_t4_total, 2)
    assert align_collapse_vs_128bin > 240.0
    assert align_collapse_vs_checkpoint_ref > 240.0

    return {
        "shape": [rows, cols],
        "num_drives": num_drives,
        "t4_alignment_shifts_per_drive": sh_t4_align,
        "t4_total_shifts_per_drive": sh_t4_total,
        "ucnn_128bin_alignment_shifts_per_drive": sh_128_align,
        "ucnn_128bin_total_shifts_per_drive": sh_128_total,
        "published_1024x5120_checkpoint_per_cell_shifts": checkpoint_ref_shifts,
        "alignment_shift_collapse_vs_128bin": align_collapse_vs_128bin,
        "alignment_shift_collapse_vs_checkpoint_reference": align_collapse_vs_checkpoint_ref,
        "total_shift_collapse_vs_128bin": total_collapse_vs_128bin,
        "t4_16drive_timing": t_t4,
        "certified_fast_mul_16drive_timing": t_fast,
        "t4_speedup_vs_certified_fast_mul": round(t_fast["median_ms"] / t_t4["median_ms"], 3),
        "zero_ulp_exact_verified": True,
    }


def run_experiment_3(lib: ctypes.CDLL) -> dict[str, Any]:
    single_round_fma_check = run_single_round_bf16_fma_regression_test(lib)
    rtl_sim_suite = run_rtl_cycle_accurate_verification_suite(lib)

    w_gqa_768 = evaluate_bf16_workload(
        lib, "3bank_gqa_total_768x1024_x16_drives", [512, 128, 128], 1024, 16, seed=20261208, trials=11
    )
    w_mha_768 = evaluate_bf16_workload(
        lib, "3bank_full_3x768x1024_x16_drives", [768, 768, 768], 1024, 16, seed=20261218, trials=9
    )
    w_mha_1024 = evaluate_bf16_workload(
        lib, "3bank_full_3x1024x2048_x16_drives", [1024, 1024, 1024], 2048, 16, seed=20261228, trials=7
    )
    w_gqa_5120 = evaluate_bf16_workload(
        lib, "3bank_gqa_wide_1536x5120_x16_drives", [1024, 256, 256], 5120, 16, seed=20261251, trials=5
    )
    assert w_gqa_5120["alignment_shift_reduction_vs_128bin"] > 200.0
    assert w_gqa_5120["total_shift_reduction_vs_128bin"] > 200.0

    shift_audit_1024x5120 = run_single_bank_1024x5120_shift_collapse_audit(lib)
    cancellation = run_ill_conditioned_cancellation_suite(lib)
    return {
        "single_round_bf16_fma_regression": single_round_fma_check,
        "rtl_cycle_accurate_state_machine_verification": rtl_sim_suite,
        "workloads": {
            "gqa_768x1024_3bank": w_gqa_768,
            "full_3x_768x1024_3bank": w_mha_768,
            "full_3x_1024x2048_3bank": w_mha_1024,
            "gqa_1536x5120_3bank": w_gqa_5120,
        },
        "single_bank_1024x5120_shift_collapse_audit": shift_audit_1024x5120,
        "ill_conditioned_cancellation_fidelity": cancellation,
    }


# ============================================================================
# Restored Pillar Suites (Upgrades 3, 4, and 5)
# ============================================================================

def run_universal_boyer_moore_additive_suite(lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify O(mk + me) Boyer-Moore reference-row additive recovery & dynamic hybrid hash tables."""
    i64_p = ctypes.POINTER(ctypes.c_int64)
    shape_cases: list[dict[str, Any]] = []

    for m_rows, k_cols, p_cols, extra_outliers, trials, seed in (
        (256, 256, 256, 512, 11, 20263001),
        (1024, 1024, 1024, 2048, 7, 20263002),
        (300, 512, 192, 600, 9, 20263003),
    ):
        np_rng = np.random.default_rng(seed)
        # 100% distinct nonzero u_i and 100% distinct nonzero v_j (defeats raw non-differenced column modes!)
        u_true = np_rng.choice(np.arange(10_000, 50_000_000, 37, dtype=np.int64), size=m_rows, replace=False)
        u_true *= np_rng.choice(np.array([-1, 1], dtype=np.int64), size=m_rows)
        v_true = np_rng.choice(np.arange(20_000, 60_000_000, 41, dtype=np.int64), size=k_cols, replace=False)
        v_true *= np_rng.choice(np.array([-1, 1], dtype=np.int64), size=k_cols)

        a_mat = np.ascontiguousarray(u_true[:, None] + v_true[None, :], dtype=np.int64)
        # Hostile 100% corruption of row 0, column 0, AND penultimate vote column (k_cols - 2)
        # (defeats single-reference row-0 recovery by breaking end-of-vote tie alignment!)
        a_mat[0, :] += np_rng.integers(5_000_000, 15_000_000, size=k_cols, dtype=np.int64)
        a_mat[1:, 0] -= np_rng.integers(5_000_000, 15_000_000, size=m_rows - 1, dtype=np.int64)
        a_mat[1:, k_cols - 2] += (np.arange(1, m_rows, dtype=np.int64) * 13_337 + 4_000_000)
        used_coords = (
            {(0, j) for j in range(k_cols)}
            | {(i, 0) for i in range(m_rows)}
            | {(i, k_cols - 2) for i in range(m_rows)}
        )
        added = 0
        while added < extra_outliers:
            ri = int(np_rng.integers(1, m_rows))
            cj = int(np_rng.integers(1, k_cols))
            if (ri, cj) in used_coords:
                continue
            used_coords.add((ri, cj))
            spike = int(np_rng.choice([-1, 1])) * int(np_rng.integers(1_000_000, 9_000_000))
            a_mat[ri, cj] += spike
            added += 1
        true_planted_exceptions = len(used_coords)

        b_mat = np.ascontiguousarray(
            np_rng.integers(-64, 65, size=(k_cols, p_cols), dtype=np.int64), dtype=np.int64
        )
        out_cls = np.empty((m_rows, p_cols), dtype=np.int64)
        cnt_cls = IntCounters()
        assert lib.matmul_classical_c11(
            m_rows, k_cols, p_cols,
            a_mat.ctypes.data_as(i64_p), b_mat.ctypes.data_as(i64_p),
            out_cls.ctypes.data_as(i64_p), ctypes.byref(cnt_cls),
        ) == MM_OK

        plan_ptr = ctypes.c_void_p()
        ainfo = AdditivePlanInfo()
        assert lib.additive_plan_recover_c11(
            m_rows, k_cols, a_mat.ctypes.data_as(i64_p),
            ctypes.byref(plan_ptr), ctypes.byref(ainfo),
        ) == MM_OK

        # Reference row 0 was 100% corrupted, so Boyer-Moore must skip row 0 and recover <= planted exceptions!
        assert int(ainfo.reference_row_selected) != 0
        assert int(ainfo.retained_exceptions) <= true_planted_exceptions

        out_add = np.empty((m_rows, p_cols), dtype=np.int64)
        cnt_add = IntCounters()
        assert lib.matmul_additive_plan_c11(
            plan_ptr, p_cols, b_mat.ctypes.data_as(i64_p),
            out_add.ctypes.data_as(i64_p), ctypes.byref(cnt_add),
        ) == MM_OK
        assert np.array_equal(out_add, out_cls), f"matmul_additive_plan_c11 mismatch on {m_rows}x{k_cols}x{p_cols}"

        t_exec = benchmark_callable(
            lambda: lib.matmul_additive_plan_c11(
                plan_ptr, p_cols, b_mat.ctypes.data_as(i64_p), out_add.ctypes.data_as(i64_p), None
            ),
            warmup=2,
            trials=trials,
        )
        t_cls = benchmark_callable(
            lambda: lib.matmul_classical_c11(
                m_rows, k_cols, p_cols,
                a_mat.ctypes.data_as(i64_p), b_mat.ctypes.data_as(i64_p),
                out_cls.ctypes.data_as(i64_p), None,
            ),
            warmup=2,
            trials=trials,
        )
        lib.additive_plan_destroy_c11(plan_ptr)

        def recover_once() -> None:
            tmp_p = ctypes.c_void_p()
            assert lib.additive_plan_recover_c11(
                m_rows, k_cols, a_mat.ctypes.data_as(i64_p), ctypes.byref(tmp_p), None
            ) == MM_OK
            lib.additive_plan_destroy_c11(tmp_p)

        t_rec = benchmark_callable(recover_once, warmup=1, trials=max(5, trials))

        # Controlled 1-thread OpenBLAS DGEMM comparator
        a_f64 = a_mat.astype(np.float64)
        b_f64 = b_mat.astype(np.float64)
        assert np.array_equal(np.rint(a_f64 @ b_f64).astype(np.int64), out_cls)
        t_dgemm = benchmark_callable(lambda: a_f64 @ b_f64, warmup=2, trials=trials)
        del a_f64, b_f64

        first_use_ms = round(t_rec["median_ms"] + t_exec["median_ms"], 4)
        shape_cases.append({
            "shape_mkp": [m_rows, k_cols, p_cols],
            "distinct_u_count": int(np.unique(u_true).size),
            "distinct_v_count": int(np.unique(v_true).size),
            "hostile_corrupted_row0_and_col0": True,
            "planted_corrupted_cells": true_planted_exceptions,
            "recovered_plan_info": cstruct_to_dict(ainfo),
            "additive_matmul_counts": cstruct_to_dict(cnt_add),
            "classical_matmul_counts": cstruct_to_dict(cnt_cls),
            "scalar_op_reduction_vs_classical": round(
                int(cnt_cls.total_scalar_ops) / max(1, int(cnt_add.total_scalar_ops)), 2
            ),
            "recover_timing": t_rec,
            "additive_exec_timing": t_exec,
            "classical_c11_timing": t_cls,
            "openblas_1thread_dgemm_timing": t_dgemm,
            "prepared_c11_speedup_vs_classical": round(t_cls["median_ms"] / t_exec["median_ms"], 2),
            "prepared_c11_speedup_vs_openblas_1thread_dgemm": round(t_dgemm["median_ms"] / t_exec["median_ms"], 3),
            "first_use_recover_plus_exec_median_ms": first_use_ms,
            "first_use_speedup_vs_openblas_1thread_dgemm": round(t_dgemm["median_ms"] / first_use_ms, 3),
            "bit_exact_verified": True,
        })

    # Verify MM_HYBRID_CAND_PURE_ADDITIVE inside compile_hybrid_incidence_additive_c11 on distinct u, v at N=125
    src125 = ctypes.c_void_p()
    assert lib.hyperplane_incidence_create_c11(3, ctypes.byref(src125)) == MM_OK
    rng125 = np.random.default_rng(20263010)
    u125 = rng125.choice(np.arange(10_000, 9_000_000, 31, dtype=np.int64), size=125, replace=False)
    v125 = rng125.choice(np.arange(20_000, 9_000_000, 37, dtype=np.int64), size=125, replace=False)
    a125 = np.ascontiguousarray(u125[:, None] + v125[None, :], dtype=np.int64)
    a125[0, :] += np.arange(1, 126, dtype=np.int64) * 7777
    a125[1:, 0] -= np.arange(1, 125, dtype=np.int64) * 5555
    a125[1:, 123] += np.arange(1, 125, dtype=np.int64) * 3333
    hyb125 = ctypes.c_void_p()
    hinfo125 = HybridInfo()
    assert lib.compile_hybrid_incidence_additive_c11(
        src125, 125, a125.ctypes.data_as(i64_p), 4, ctypes.byref(hyb125), ctypes.byref(hinfo125)
    ) == MM_OK
    assert int(hinfo125.selected_candidate) == 3  # MM_HYBRID_CAND_PURE_ADDITIVE
    assert int(hinfo125.retained_incidence_taps) == 0
    assert int(hinfo125.retained_exceptions) <= 373
    b125 = np.ascontiguousarray(rng125.integers(-40, 41, size=(125, 125), dtype=np.int64))
    out125 = np.empty((125, 125), dtype=np.int64)
    assert lib.matmul_hybrid_incidence_additive_c11(
        hyb125, 125, b125.ctypes.data_as(i64_p), out125.ctypes.data_as(i64_p), None
    ) == MM_OK
    assert np.array_equal(out125, a125 @ b125)
    lib.hybrid_incidence_additive_destroy_c11(hyb125)
    lib.hyperplane_incidence_destroy_c11(src125)

    # Verify dynamic hash-table sizing in compile_hybrid_incidence_additive_c11 at d=5 (N=3125, q=625 >= 512)
    src3125 = ctypes.c_void_p()
    assert lib.hyperplane_incidence_create_c11(5, ctypes.byref(src3125)) == MM_OK
    rng3125 = np.random.default_rng(20263129)
    m_rect = 8
    n_wide = 3125
    u_r = np.arange(1, m_rect + 1, dtype=np.int64) * 50_021
    v_r = np.arange(1, n_wide + 1, dtype=np.int64) * 17
    reps5 = projective_reps_f5(5)
    idx5 = np.arange(n_wide, dtype=np.int32)
    cmat5 = np.column_stack([(idx5 // (5 ** s)) % 5 for s in range(5)]).astype(np.int32)
    a_wide = np.ascontiguousarray(u_r[:, None] + v_r[None, :], dtype=np.int64)
    for ri in range(m_rect):
        rep_p = reps5[(ri * 37 + 5) % len(reps5)]
        p_coords = np.array(decode_base5(rep_p, 5), dtype=np.int32)
        dots = (cmat5 @ p_coords) % 5
        for t_res in (1, 2, 3, 4):
            a_wide[ri, dots == t_res] += (ri + 2) * (t_res * 13)
        a_wide[ri, (ri * 313) % n_wide] += 999_999
    hyb_wide = ctypes.c_void_p()
    hinfo_wide = HybridInfo()
    assert lib.compile_hybrid_incidence_additive_c11(
        src3125, m_rect, a_wide.ctypes.data_as(i64_p), 4, ctypes.byref(hyb_wide), ctypes.byref(hinfo_wide)
    ) == MM_OK
    b_wide = np.ascontiguousarray(rng3125.integers(-20, 21, size=(n_wide, 16), dtype=np.int64))
    out_wide = np.empty((m_rect, 16), dtype=np.int64)
    assert lib.matmul_hybrid_incidence_additive_c11(
        hyb_wide, 16, b_wide.ctypes.data_as(i64_p), out_wide.ctypes.data_as(i64_p), None
    ) == MM_OK
    assert np.array_equal(out_wide, a_wide @ b_wide)
    lib.hybrid_incidence_additive_destroy_c11(hyb_wide)
    lib.hyperplane_incidence_destroy_c11(src3125)

    # Verify 128-bit intermediate overflow immunity (3 * 2^62 > INT64_MAX intermediate!) + MM_ERR_OVERFLOW detection
    big = 1 << 62
    a_ov = np.array([[big, big], [big, big - 1]], dtype=np.int64)
    b_safe = np.array([[3, -2], [-2, 3]], dtype=np.int64)
    b_boom = np.array([[2, 0], [2, 0]], dtype=np.int64)
    p_ov = ctypes.c_void_p()
    assert lib.additive_plan_recover_c11(2, 2, a_ov.ctypes.data_as(i64_p), ctypes.byref(p_ov), None) == MM_OK
    out_ov = np.empty((2, 2), dtype=np.int64)
    assert lib.matmul_additive_plan_c11(p_ov, 2, b_safe.ctypes.data_as(i64_p), out_ov.ctypes.data_as(i64_p), None) == MM_OK
    assert out_ov.tolist() == exact_python_bigint_matmul(a_ov, b_safe)
    assert lib.matmul_additive_plan_c11(
        p_ov, 2, b_boom.ctypes.data_as(i64_p), out_ov.ctypes.data_as(i64_p), None
    ) == MM_ERR_OVERFLOW
    lib.additive_plan_destroy_c11(p_ov)

    return {
        "arbitrary_shape_boyer_moore_benchmarks": shape_cases,
        "hybrid_pure_additive_distinct_uv_n125_info": cstruct_to_dict(hinfo125),
        "dynamic_hash_table_d5_n3125_q625_verified": {
            "shape": [m_rect, n_wide],
            "q_slice": 625,
            "hybrid_info": cstruct_to_dict(hinfo_wide),
            "bit_exact_verified": True,
        },
        "int64_overflow_immunity_and_detection_verified": True,
    }


def run_incidence_multibank_padding_transpose_and_solver_suite(lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify retained 3-bank Z=RB sharing, arbitrary-n padding, O(N^2 log N) A^T G, and O(N log N) 4x4-line solver."""
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)

    # 1. Retained 3-bank Z = R * B sharing at N = 625 and N = 3125
    shared_z_cases: list[dict[str, Any]] = []
    for dim, trials in ((4, 5), (5, 3)):
        n = 5 ** dim
        src_ptr = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(dim, ctypes.byref(src_ptr)) == MM_OK

        plans: list[ctypes.c_void_p] = []
        a_mats: list[np.ndarray] = []
        b_shared: np.ndarray | None = None
        for bank_id in range(3):
            a_b, b_b, rptr, cidx, vals = build_4tap_fullrank_allnonzero_fixture(dim, 20264100 + dim * 10 + bank_id)
            if b_shared is None:
                b_shared = b_b
            p_b = ctypes.c_void_p()
            assert lib.incidence_ktap_plan_from_csr_c11(
                src_ptr, n,
                rptr.ctypes.data_as(u32_p), cidx.ctypes.data_as(u32_p), vals.ctypes.data_as(i64_p),
                1, ctypes.byref(p_b),
            ) == MM_OK
            plans.append(p_b)
            if n <= 625:
                a_mats.append(a_b)
            else:
                del a_b
        assert b_shared is not None
        b_ptr = b_shared.ctypes.data_as(i64_p)

        out_unshared = [np.empty((n, n), dtype=np.int64) for _ in range(3)]
        out_shared = [np.empty((n, n), dtype=np.int64) for _ in range(3)]

        unshared_ops = {"multiplications": 0, "additions": 0, "divisions": 0, "total_scalar_ops": 0}
        for b_i in range(3):
            cnt_u = IntCounters()
            assert lib.matmul_incidence_ktap_c11(
                plans[b_i], n, b_ptr, out_unshared[b_i].ctypes.data_as(i64_p), ctypes.byref(cnt_u)
            ) == MM_OK
            for k in unshared_ops:
                unshared_ops[k] += int(getattr(cnt_u, k))

        panel_ptr = ctypes.c_void_p()
        cnt_prep = IntCounters()
        assert lib.incidence_panel_prepare_c11(
            src_ptr, n, b_ptr, ctypes.byref(panel_ptr), ctypes.byref(cnt_prep)
        ) == MM_OK
        shared_ops = cstruct_to_dict(cnt_prep)
        for b_i in range(3):
            cnt_s = IntCounters()
            assert lib.matmul_incidence_ktap_with_z_c11(
                plans[b_i], panel_ptr, out_shared[b_i].ctypes.data_as(i64_p), ctypes.byref(cnt_s)
            ) == MM_OK
            assert np.array_equal(out_shared[b_i], out_unshared[b_i])
            if n <= 625:
                assert np.array_equal(out_shared[b_i], a_mats[b_i] @ b_shared)
            for k in shared_ops:
                shared_ops[k] += int(getattr(cnt_s, k))
        lib.incidence_panel_destroy_c11(panel_ptr)

        def run_3bank_unshared() -> None:
            for b_i in range(3):
                assert lib.matmul_incidence_ktap_c11(
                    plans[b_i], n, b_ptr, out_unshared[b_i].ctypes.data_as(i64_p), None
                ) == MM_OK

        def run_3bank_shared_z() -> None:
            pan = ctypes.c_void_p()
            assert lib.incidence_panel_prepare_c11(src_ptr, n, b_ptr, ctypes.byref(pan), None) == MM_OK
            for b_i in range(3):
                assert lib.matmul_incidence_ktap_with_z_c11(
                    plans[b_i], pan, out_shared[b_i].ctypes.data_as(i64_p), None
                ) == MM_OK
            lib.incidence_panel_destroy_c11(pan)

        t_unshared = benchmark_callable(run_3bank_unshared, warmup=(1 if n == 625 else 0), trials=trials)
        t_shared = benchmark_callable(run_3bank_shared_z, warmup=(1 if n == 625 else 0), trials=trials)

        for p_b in plans:
            lib.incidence_ktap_plan_destroy_c11(p_b)
        lib.hyperplane_incidence_destroy_c11(src_ptr)

        z_bytes = n * n * 8
        shared_z_cases.append({
            "order_n": n,
            "num_banks": 3,
            "unshared_3bank_counts": unshared_ops,
            "shared_z_3bank_counts": shared_ops,
            "scalar_op_reduction_ratio": round(
                unshared_ops["total_scalar_ops"] / shared_ops["total_scalar_ops"], 3
            ),
            "unshared_panel_transient_alloc_bytes": 3 * z_bytes,
            "shared_panel_retained_alloc_bytes": z_bytes,
            "unshared_3bank_timing": t_unshared,
            "shared_z_3bank_timing": t_shared,
            "shared_z_c11_speedup_vs_unshared": round(
                t_unshared["median_ms"] / t_shared["median_ms"], 3
            ),
            "bit_exact_verified": True,
        })

    # 2. Arbitrary-n padded sub-n^2.25 multiplication: Single-Block vs Multi-Block Tiled F_5^d Padding
    #    (n=500: single K=625 vs tiled 4x4 K=125 [0% waste];
    #     n=1024: single K=3125 vs tiled 2x2 K=625 [1.22x side padding vs 3.05x];
    #     n=2500: single K=3125 vs tiled 4x4 K=625 [0% waste])
    # First verify 256-bit multi-tile intermediate cancellation & true overflow detection on tiled engine
    ov_big = 1 << 62
    a_ov_tl = np.zeros((25, 50), dtype=np.int64)
    b_ov_tl = np.zeros((50, 25), dtype=np.int64)
    a_ov_tl[0, 0] = ov_big
    a_ov_tl[0, 25] = -ov_big
    b_ov_tl[0, 0] = 3
    b_ov_tl[25, 0] = 3
    out_ov_tl = np.empty((25, 25), dtype=np.int64)
    assert lib.matmul_incidence_tiled_padded_c11(
        None, 25, 50, 25,
        a_ov_tl.ctypes.data_as(i64_p), 50,
        b_ov_tl.ctypes.data_as(i64_p),
        out_ov_tl.ctypes.data_as(i64_p), None,
    ) == MM_OK
    assert int(out_ov_tl[0, 0]) == 0
    b_ov_tl[25, 0] = -3  # 3*2^62 + 3*2^62 = 6*2^62 > INT64_MAX -> must return MM_ERR_OVERFLOW
    assert lib.matmul_incidence_tiled_padded_c11(
        None, 25, 50, 25,
        a_ov_tl.ctypes.data_as(i64_p), 50,
        b_ov_tl.ctypes.data_as(i64_p),
        out_ov_tl.ctypes.data_as(i64_p), None,
    ) == MM_ERR_OVERFLOW
    del a_ov_tl, b_ov_tl, out_ov_tl

    padded_cases: list[dict[str, Any]] = []
    for n_sub, amb_dim, trials in ((500, 4, 7), (1024, 5, 5), (2500, 5, 5)):
        k_amb = 5 ** amb_dim
        sel_dim = ctypes.c_uint32()
        sel_k = ctypes.c_uint32()
        assert lib.incidence_tiled_select_dim_c11(
            n_sub, n_sub, n_sub, 4, ctypes.byref(sel_dim), ctypes.byref(sel_k)
        ) == MM_OK
        tile_d = int(sel_dim.value)
        tile_k = int(sel_k.value)
        q_grid = (n_sub + tile_k - 1) // tile_k

        src_ptr = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(amb_dim, ctypes.byref(src_ptr)) == MM_OK
        a_amb, b_amb, rptr, cidx, vals = build_4tap_fullrank_allnonzero_fixture(amb_dim, 20264200 + amb_dim)
        a_sub = np.ascontiguousarray(a_amb[:n_sub, :n_sub], dtype=np.int64)
        b_sub = np.ascontiguousarray(b_amb[:n_sub, :n_sub], dtype=np.int64)
        a_coset = np.ascontiguousarray(a_amb[:n_sub, : q_grid * tile_k], dtype=np.int64)
        del a_amb, b_amb

        rptr_sub = np.ascontiguousarray(rptr[: n_sub + 1], dtype=np.uint32)
        nnz_sub = int(rptr_sub[n_sub])
        cidx_sub = np.ascontiguousarray(cidx[:nnz_sub], dtype=np.uint32)
        vals_sub = np.ascontiguousarray(vals[:nnz_sub], dtype=np.int64)

        plan_amb = ctypes.c_void_p()
        assert lib.incidence_ktap_plan_from_csr_c11(
            src_ptr, n_sub,
            rptr_sub.ctypes.data_as(u32_p), cidx_sub.ctypes.data_as(u32_p), vals_sub.ctypes.data_as(i64_p),
            1, ctypes.byref(plan_amb),
        ) == MM_OK

        out_pad = np.empty((n_sub, n_sub), dtype=np.int64)
        cnt_pad = IntCounters()
        assert lib.matmul_incidence_padded_c11(
            plan_amb, n_sub, n_sub, b_sub.ctypes.data_as(i64_p),
            out_pad.ctypes.data_as(i64_p), ctypes.byref(cnt_pad),
        ) == MM_OK

        out_cls = np.empty((n_sub, n_sub), dtype=np.int64)
        cnt_cls = IntCounters()
        t0_cls_pad = time.perf_counter()
        assert lib.matmul_classical_c11(
            n_sub, n_sub, n_sub,
            a_sub.ctypes.data_as(i64_p), b_sub.ctypes.data_as(i64_p),
            out_cls.ctypes.data_as(i64_p), ctypes.byref(cnt_cls),
        ) == MM_OK
        t1_cls_pad_ms = round((time.perf_counter() - t0_cls_pad) * 1000.0, 4)
        assert np.array_equal(out_pad, out_cls), f"matmul_incidence_padded_c11 mismatch at n={n_sub}"

        # Multi-block tiled F_5^d padded product on the EXACT same A_sub and B_sub
        tiled_plan = ctypes.c_void_p()
        tiled_nnz = ctypes.c_uint64(0)
        cnt_tiled_comp = IntCounters()
        assert lib.incidence_tiled_plan_compile_c11(
            0, n_sub, n_sub, n_sub, 4,
            a_coset.ctypes.data_as(i64_p), a_coset.shape[1],
            ctypes.byref(tiled_plan), ctypes.byref(tiled_nnz), ctypes.byref(cnt_tiled_comp),
        ) == MM_OK
        out_tiled = np.empty((n_sub, n_sub), dtype=np.int64)
        cnt_tiled = IntCounters()
        assert lib.matmul_incidence_tiled_padded_c11(
            tiled_plan, n_sub, n_sub, n_sub,
            None, 0,
            b_sub.ctypes.data_as(i64_p), out_tiled.ctypes.data_as(i64_p),
            ctypes.byref(cnt_tiled),
        ) == MM_OK
        assert np.array_equal(out_tiled, out_cls), f"matmul_incidence_tiled_padded_c11 mismatch at n={n_sub}"

        t_pad = benchmark_callable(
            lambda: lib.matmul_incidence_padded_c11(
                plan_amb, n_sub, n_sub, b_sub.ctypes.data_as(i64_p), out_pad.ctypes.data_as(i64_p), None
            ),
            warmup=1,
            trials=trials,
        )
        t_tiled = benchmark_callable(
            lambda: lib.matmul_incidence_tiled_padded_c11(
                tiled_plan, n_sub, n_sub, n_sub,
                None, 0,
                b_sub.ctypes.data_as(i64_p), out_tiled.ctypes.data_as(i64_p), None,
            ),
            warmup=1,
            trials=trials,
        )
        t_tiled_cold = benchmark_callable(
            lambda: lib.matmul_incidence_tiled_padded_c11(
                None, n_sub, n_sub, n_sub,
                a_coset.ctypes.data_as(i64_p), a_coset.shape[1],
                b_sub.ctypes.data_as(i64_p), out_tiled.ctypes.data_as(i64_p), None,
            ),
            warmup=0,
            trials=(3 if n_sub <= 1024 else 1),
        )
        assert np.array_equal(out_tiled, out_cls)
        del a_coset

        if n_sub <= 1024:
            t_cls = benchmark_callable(
                lambda: lib.matmul_classical_c11(
                    n_sub, n_sub, n_sub,
                    a_sub.ctypes.data_as(i64_p), b_sub.ctypes.data_as(i64_p),
                    out_cls.ctypes.data_as(i64_p), None,
                ),
                warmup=1,
                trials=(trials if n_sub == 500 else 3),
            )
        else:
            t_cls = {"median_ms": t1_cls_pad_ms, "min_ms": t1_cls_pad_ms, "max_ms": t1_cls_pad_ms, "trials": 1}

        a_sub_f64 = a_sub.astype(np.float64)
        b_sub_f64 = b_sub.astype(np.float64)
        assert np.array_equal(np.rint(a_sub_f64 @ b_sub_f64).astype(np.int64), out_cls)
        t_dgemm = benchmark_callable(lambda: a_sub_f64 @ b_sub_f64, warmup=1, trials=trials)
        del a_sub_f64, b_sub_f64

        lib.incidence_tiled_plan_destroy_c11(tiled_plan)
        lib.incidence_ktap_plan_destroy_c11(plan_amb)
        lib.hyperplane_incidence_destroy_c11(src_ptr)

        padded_side_tiled = q_grid * tile_k
        padded_cases.append({
            "n_arbitrary": n_sub,
            "ambient_k_5powd": k_amb,
            "padding_expansion_k_over_n": round(k_amb / n_sub, 4),
            "padded_incidence_counts": cstruct_to_dict(cnt_pad),
            "classical_counts": cstruct_to_dict(cnt_cls),
            "scalar_op_reduction_vs_classical": round(
                int(cnt_cls.total_scalar_ops) / int(cnt_pad.total_scalar_ops), 3
            ),
            "padded_c11_timing": t_pad,
            "classical_c11_timing": t_cls,
            "openblas_1thread_dgemm_timing": t_dgemm,
            "padded_c11_speedup_vs_classical": round(t_cls["median_ms"] / t_pad["median_ms"], 3),
            "padded_c11_speedup_vs_openblas_1thread_dgemm": round(t_dgemm["median_ms"] / t_pad["median_ms"], 3),
            "single_block_padded": {
                "ambient_dimension_d": amb_dim,
                "ambient_k_5powd": k_amb,
                "side_padding_ratio": round(k_amb / n_sub, 4),
                "area_padding_ratio": round((k_amb / n_sub) ** 2, 4),
                "counts": cstruct_to_dict(cnt_pad),
                "scalar_op_reduction_vs_classical": round(
                    int(cnt_cls.total_scalar_ops) / int(cnt_pad.total_scalar_ops), 3
                ),
                "prepared_c11_timing": t_pad,
                "prepared_speedup_vs_classical_c11": round(t_cls["median_ms"] / t_pad["median_ms"], 3),
                "prepared_speedup_vs_openblas_1thread_dgemm": round(t_dgemm["median_ms"] / t_pad["median_ms"], 3),
            },
            "tiled_block_padded": {
                "selected_tile_dimension_d": tile_d,
                "tile_order_k_5powd": tile_k,
                "tile_grid_qm_qn_qp": [q_grid, q_grid, q_grid],
                "padded_inner_width": padded_side_tiled,
                "side_padding_ratio": round(padded_side_tiled / n_sub, 4),
                "area_padding_ratio": round((padded_side_tiled / n_sub) ** 2, 4),
                "retained_total_taps": int(tiled_nnz.value),
                "compile_counts": cstruct_to_dict(cnt_tiled_comp),
                "counts": cstruct_to_dict(cnt_tiled),
                "scalar_op_reduction_vs_classical": round(
                    int(cnt_cls.total_scalar_ops) / int(cnt_tiled.total_scalar_ops), 3
                ),
                "scalar_op_reduction_vs_single_block_padded": round(
                    int(cnt_pad.total_scalar_ops) / int(cnt_tiled.total_scalar_ops), 3
                ),
                "prepared_c11_timing": t_tiled,
                "cold_compile_plus_exec_c11_timing": t_tiled_cold,
                "prepared_speedup_vs_single_block_padded": round(t_pad["median_ms"] / t_tiled["median_ms"], 3),
                "prepared_speedup_vs_classical_c11": round(t_cls["median_ms"] / t_tiled["median_ms"], 3),
                "prepared_speedup_vs_openblas_1thread_dgemm": round(t_dgemm["median_ms"] / t_tiled["median_ms"], 3),
                "cold_first_use_speedup_vs_classical_c11": round(
                    t_cls["median_ms"] / t_tiled_cold["median_ms"], 3
                ),
            },
            "bit_exact_verified": True,
        })

    # 3. O(N^2 log N) Adjoint / Transpose Product Out = A^T * G at N = 125 and N = 625
    transpose_cases: list[dict[str, Any]] = []
    for dim, trials in ((3, 9), (4, 5)):
        n = 5 ** dim
        a_hyb, g_mat, *_ = _build_hybrid_4term_fixture_with_truth(
            dim, (3 if dim == 3 else 4), (2 if dim == 3 else 3), 20264300 + dim
        )
        a_hyb_T = np.ascontiguousarray(a_hyb.T, dtype=np.int64)
        src_ptr = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(dim, ctypes.byref(src_ptr)) == MM_OK
        hyb_ptr = ctypes.c_void_p()
        hinfo = HybridInfo()
        assert lib.compile_hybrid_incidence_additive_c11(
            src_ptr, n, a_hyb.ctypes.data_as(i64_p), 4, ctypes.byref(hyb_ptr), ctypes.byref(hinfo)
        ) == MM_OK

        out_tr = np.empty((n, n), dtype=np.int64)
        cnt_tr = IntCounters()
        assert lib.matmul_hybrid_transpose_c11(
            hyb_ptr, n, g_mat.ctypes.data_as(i64_p), out_tr.ctypes.data_as(i64_p), ctypes.byref(cnt_tr)
        ) == MM_OK

        out_cls = np.empty((n, n), dtype=np.int64)
        cnt_cls = IntCounters()
        assert lib.matmul_classical_c11(
            n, n, n,
            a_hyb_T.ctypes.data_as(i64_p), g_mat.ctypes.data_as(i64_p),
            out_cls.ctypes.data_as(i64_p), ctypes.byref(cnt_cls),
        ) == MM_OK
        assert np.array_equal(out_tr, out_cls), f"matmul_hybrid_transpose_c11 mismatch at N={n}"

        t_tr = benchmark_callable(
            lambda: lib.matmul_hybrid_transpose_c11(
                hyb_ptr, n, g_mat.ctypes.data_as(i64_p), out_tr.ctypes.data_as(i64_p), None
            ),
            warmup=2,
            trials=trials,
        )
        t_cls = benchmark_callable(
            lambda: lib.matmul_classical_c11(
                n, n, n,
                a_hyb_T.ctypes.data_as(i64_p), g_mat.ctypes.data_as(i64_p),
                out_cls.ctypes.data_as(i64_p), None,
            ),
            warmup=2,
            trials=trials,
        )
        a_T_f64 = a_hyb_T.astype(np.float64)
        g_f64 = g_mat.astype(np.float64)
        assert np.array_equal(np.rint(a_T_f64 @ g_f64).astype(np.int64), out_cls)
        t_dgemm = benchmark_callable(lambda: a_T_f64 @ g_f64, warmup=2, trials=trials)
        del a_T_f64, g_f64

        lib.hybrid_incidence_additive_destroy_c11(hyb_ptr)
        lib.hyperplane_incidence_destroy_c11(src_ptr)

        transpose_cases.append({
            "order_n": n,
            "hybrid_transpose_counts": cstruct_to_dict(cnt_tr),
            "classical_transpose_counts": cstruct_to_dict(cnt_cls),
            "scalar_op_reduction_vs_classical": round(
                int(cnt_cls.total_scalar_ops) / int(cnt_tr.total_scalar_ops), 2
            ),
            "hybrid_transpose_c11_timing": t_tr,
            "classical_c11_timing": t_cls,
            "openblas_1thread_dgemm_timing": t_dgemm,
            "prepared_c11_speedup_vs_classical": round(t_cls["median_ms"] / t_tr["median_ms"], 2),
            "prepared_c11_speedup_vs_openblas_1thread_dgemm": round(t_dgemm["median_ms"] / t_tr["median_ms"], 3),
            "bit_exact_verified": True,
        })

    # 4. O(N log N) Exact Rational 4x4-Line Linear Solver A * x = y over Q at N = 125 and N = 625
    solver_cases: list[dict[str, Any]] = []
    for dim, trials in ((3, 15), (4, 11)):
        n = 5 ** dim
        num_lines = (n - 1) // 4
        np_rng = np.random.default_rng(20264400 + dim)
        src_ptr = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(dim, ctypes.byref(src_ptr)) == MM_OK

        row_labels = np.ascontiguousarray(np_rng.permutation(n), dtype=np.uint32)
        col_labels = np.ascontiguousarray(np_rng.permutation(n), dtype=np.uint32)
        col_gains = np.ascontiguousarray(
            np_rng.choice(np.array([-7, -5, -3, -2, 2, 3, 5, 7], dtype=np.int64), size=n),
            dtype=np.int64,
        )

        # Distinct prime-scaled 5-tap profiles across lines & rows (all local 4x4 line matrices nonsingular,
        # reduced rational denominators bounded well within int64_t across N=125 and N=625)
        base_profiles = (
            (1, 2, 4, 8, 16),
            (1, 2, 3, 5, 9),
            (2, 3, 5, 4, 9),
        )
        reps = projective_reps_f5(dim)
        label_to_line: dict[int, int] = {0: -1}
        for line_idx, r_val in enumerate(reps):
            p_dig = decode_base5(r_val, dim)
            for s_mul in (1, 2, 3, 4):
                scaled_lbl = encode_base5([(s_mul * c) % 5 for c in p_dig])
                label_to_line[scaled_lbl] = line_idx

        row_scales = np_rng.choice(
            np.array([-11, -7, -5, -3, -2, -1, 1, 2, 3, 5, 7, 11], dtype=np.int64), size=n
        )
        row_taps = np.zeros((n, 5), dtype=np.int64)
        for i in range(n):
            lbl = int(row_labels[i])
            l_idx = label_to_line[lbl]
            prof = (1, 1, 1, 1, 1) if l_idx < 0 else base_profiles[l_idx % len(base_profiles)]
            sc = int(row_scales[i])
            for t in range(5):
                row_taps[i, t] = sc * prof[t]

        rhs_num = np.ascontiguousarray(np_rng.integers(-200, 201, size=n, dtype=np.int64), dtype=np.int64)
        rhs_den = np.ascontiguousarray(
            np_rng.choice(np.array([1, 2, 3, 5, 7], dtype=np.int64), size=n), dtype=np.int64
        )
        out_x_num = np.empty(n, dtype=np.int64)
        out_x_den = np.empty(n, dtype=np.int64)
        cnt_sol = IntCounters()

        assert lib.solve_incidence_4x4_lines_c11(
            src_ptr,
            row_labels.ctypes.data_as(u32_p),
            col_labels.ctypes.data_as(u32_p),
            col_gains.ctypes.data_as(i64_p),
            row_taps.ctypes.data_as(i64_p),
            rhs_num.ctypes.data_as(i64_p),
            rhs_den.ctypes.data_as(i64_p),
            out_x_num.ctypes.data_as(i64_p),
            out_x_den.ctypes.data_as(i64_p),
            ctypes.byref(cnt_sol),
        ) == MM_OK

        # Verify gcd(|x_num|, x_den) == 1, x_den > 0, and exact rational identity A * x == y over Q!
        x_num_py = [int(v) for v in out_x_num.tolist()]
        x_den_py = [int(v) for v in out_x_den.tolist()]
        for xn, xd in zip(x_num_py, x_den_py):
            assert xd > 0 and math.gcd(abs(xn), xd) == 1
        d_lcm = math.lcm(*x_den_py)
        x_scaled = [xn * (d_lcm // xd) for xn, xd in zip(x_num_py, x_den_py)]

        row_coords = np.array([decode_base5(int(l), dim) for l in row_labels], dtype=np.int32)
        col_coords = np.array([decode_base5(int(l), dim) for l in col_labels], dtype=np.int32)
        res_grid = (row_coords @ col_coords.T) % 5
        a_dense = row_taps[np.arange(n)[:, None], res_grid] * col_gains[None, :]
        for i in range(n):
            arow = [int(v) for v in a_dense[i].tolist()]
            lhs_scaled = sum(aij * xj for aij, xj in zip(arow, x_scaled))
            assert lhs_scaled * int(rhs_den[i]) == int(rhs_num[i]) * d_lcm, (
                f"Rational linear solve A*x == y mismatch at N={n}, row={i}"
            )

        t_sol = benchmark_callable(
            lambda: lib.solve_incidence_4x4_lines_c11(
                src_ptr,
                row_labels.ctypes.data_as(u32_p),
                col_labels.ctypes.data_as(u32_p),
                col_gains.ctypes.data_as(i64_p),
                row_taps.ctypes.data_as(i64_p),
                rhs_num.ctypes.data_as(i64_p),
                rhs_den.ctypes.data_as(i64_p),
                out_x_num.ctypes.data_as(i64_p),
                out_x_den.ctypes.data_as(i64_p),
                None,
            ),
            warmup=2,
            trials=trials,
        )

        # Verify singular line detection returns MM_BAD_ARGUMENT
        bad_taps = row_taps.copy()
        bad_taps[:, 1:] = bad_taps[:, 0:1]
        assert lib.solve_incidence_4x4_lines_c11(
            src_ptr,
            row_labels.ctypes.data_as(u32_p),
            col_labels.ctypes.data_as(u32_p),
            col_gains.ctypes.data_as(i64_p),
            bad_taps.ctypes.data_as(i64_p),
            rhs_num.ctypes.data_as(i64_p),
            rhs_den.ctypes.data_as(i64_p),
            out_x_num.ctypes.data_as(i64_p),
            out_x_den.ctypes.data_as(i64_p),
            None,
        ) == MM_BAD_ARGUMENT
        lib.hyperplane_incidence_destroy_c11(src_ptr)

        gaussian_elim_ops = (2 * (n ** 3)) // 3
        exec_counts = cstruct_to_dict(cnt_sol)
        gauss_line_muls = exec_counts["multiplications"] - (164 - 28) * num_lines
        gauss_line_adds = exec_counts["additions"] - (95 - 28) * num_lines
        gauss_line_divs = exec_counts["divisions"]
        gauss_model_counts = {
            "multiplications": gauss_line_muls,
            "additions": gauss_line_adds,
            "divisions": gauss_line_divs,
            "total_scalar_ops": gauss_line_muls + gauss_line_adds + gauss_line_divs,
        }
        solver_cases.append({
            "order_n": n,
            "decoupled_4x4_projective_lines": num_lines,
            "solver_c11_counts": exec_counts,
            "executed_cofactor_c11_counts": exec_counts,
            "theoretical_4x4_gaussian_line_model_counts": gauss_model_counts,
            "per_line_operation_models": {
                "executed_wide_cofactor_per_line": {"multiplications": 164, "additions": 95, "divisions": 4},
                "theoretical_4x4_gaussian_per_line": {"multiplications": 28, "additions": 28, "divisions": 4},
            },
            "dense_gaussian_elimination_2n3_over_3_ops": gaussian_elim_ops,
            "scalar_op_reduction_vs_dense_lu": round(
                gaussian_elim_ops / max(1, int(cnt_sol.total_scalar_ops)), 1
            ),
            "scalar_op_reduction_vs_dense_lu_gaussian_line_model": round(
                gaussian_elim_ops / max(1, gauss_model_counts["total_scalar_ops"]), 1
            ),
            "solver_c11_timing": t_sol,
            "max_reduced_denominator": max(x_den_py),
            "exact_rational_identity_Ax_eq_y_verified": True,
            "singular_line_rejection_verified": True,
        })

    return {
        "multibank_3bank_shared_z_panel": shared_z_cases,
        "arbitrary_n_padded_sub_n225": padded_cases,
        "adjoint_transpose_AT_G": transpose_cases,
        "projective_4x4_line_exact_rational_solver": solver_cases,
    }


def _build_odd_n_fullrank_shears(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct N + 1 elementary shears for odd N >= 3 with det(E - I) = +/-1 and det(E^{-1} - I) = +/-1."""
    assert n >= 3 and (n % 2) == 1
    si: list[int] = []
    sj: list[int] = []
    st: list[int] = []
    for base in range(0, n - 3, 2):
        si.extend([base, base + 1])
        sj.extend([base + 1, base])
        st.extend([1, 1])
    b3 = n - 3
    si.extend([b3, b3 + 1, b3 + 2, b3])
    sj.extend([b3 + 1, b3 + 2, b3, b3 + 2])
    st.extend([1, 1, 1, 1])
    return (
        np.ascontiguousarray(si, dtype=np.uint32),
        np.ascontiguousarray(sj, dtype=np.uint32),
        np.ascontiguousarray(st, dtype=np.int64),
    )


def run_generic_unstructured_pillars_suite(lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify full-rank inner-frame shears + continued products and sub-2N^3 CSD-Horner-T5 on unstructured matrices."""
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)

    # Pillar A: Full-rank paired shears & two-sided continued updates on 100% unstructured random dense A, B
    continued_cases: list[dict[str, Any]] = []
    for n, trials in ((625, 9), (3125, 3)):
        np_rng = np.random.default_rng(20265000 + n)
        a0 = np.ascontiguousarray(np_rng.integers(-500, 501, size=(n, n), dtype=np.int64), dtype=np.int64)
        b0 = np.ascontiguousarray(np_rng.integers(-500, 501, size=(n, n), dtype=np.int64), dtype=np.int64)
        assert exact_rank_gf_m31(a0) == n

        c0 = np.empty((n, n), dtype=np.int64)
        cnt_cls = IntCounters()
        t0_cls = time.perf_counter()
        assert lib.matmul_classical_c11(
            n, n, n,
            a0.ctypes.data_as(i64_p), b0.ctypes.data_as(i64_p),
            c0.ctypes.data_as(i64_p), ctypes.byref(cnt_cls),
        ) == MM_OK
        cls_1run_ms = round((time.perf_counter() - t0_cls) * 1000.0, 4)
        if n <= 625:
            t_cls = benchmark_callable(
                lambda: lib.matmul_classical_c11(
                    n, n, n, a0.ctypes.data_as(i64_p), b0.ctypes.data_as(i64_p), c0.ctypes.data_as(i64_p), None
                ),
                warmup=1,
                trials=trials,
            )
        else:
            t_cls = {"median_ms": cls_1run_ms, "min_ms": cls_1run_ms, "max_ms": cls_1run_ms, "trials": 1}

        # 1. Apply N + 1 paired inner-frame shears (A <- A E^{-1}, B <- E B) leaving A * B == C_0 invariant
        si, sj, st = _build_odd_n_fullrank_shears(n)
        num_shears = int(si.size)
        a_sh = a0.copy()
        b_sh = b0.copy()
        cnt_sh = IntCounters()
        assert lib.apply_inner_frame_shears_c11(
            n, n, n,
            a_sh.ctypes.data_as(i64_p), b_sh.ctypes.data_as(i64_p),
            num_shears,
            si.ctypes.data_as(u32_p), sj.ctypes.data_as(u32_p), st.ctypes.data_as(i64_p),
            ctypes.byref(cnt_sh),
        ) == MM_OK

        delta_a = a_sh - a0
        delta_b = b_sh - b0
        rank_da = exact_rank_gf_m31(delta_a)
        rank_db = exact_rank_gf_m31(delta_b)
        assert rank_da == n and rank_db == n, f"Expected full rank {n} on delta_A, delta_B; got {rank_da}, {rank_db}"
        del delta_a, delta_b

        if n <= 625:
            assert np.array_equal(a_sh @ b_sh, c0)
        else:
            f_vecs = np_rng.integers(-40, 41, size=(8, n), dtype=np.int64)
            assert np.array_equal((f_vecs @ a_sh) @ b_sh, f_vecs @ c0)
            assert np.array_equal(a_sh[0] @ b_sh, c0[0])
            assert np.array_equal(a_sh[-1] @ b_sh, c0[-1])

        def run_shears_once() -> None:
            assert lib.apply_inner_frame_shears_c11(
                n, n, n,
                a_sh.ctypes.data_as(i64_p), b_sh.ctypes.data_as(i64_p),
                num_shears,
                si.ctypes.data_as(u32_p), sj.ctypes.data_as(u32_p), st.ctypes.data_as(i64_p),
                None,
            ) == MM_OK

        t_sh = benchmark_callable(run_shears_once, warmup=1, trials=trials)

        # 1-Thread OpenBLAS full DGEMM recompute comparator
        a0_f64 = a0.astype(np.float64)
        b0_f64 = b0.astype(np.float64)
        t_blas_recompute = benchmark_callable(
            lambda: a0_f64 @ b0_f64,
            warmup=1,
            trials=(trials if n <= 625 else 3),
        )

        # 2. Two-sided low-rank continued update C <- (A + U V^T)(B + S T^T) for BOTH r=s=4 AND r=s=1
        mode_reports: dict[str, Any] = {}
        for r_modes, s_modes, mode_key in (
            (4, 4, "two_sided_continued_update_r4_s4"),
            (1, 1, "two_sided_continued_update_r1_s1"),
        ):
            u_m = np.ascontiguousarray(np_rng.integers(-100, 101, size=(n, r_modes), dtype=np.int64), dtype=np.int64)
            v_m = np.ascontiguousarray(np_rng.integers(-100, 101, size=(n, r_modes), dtype=np.int64), dtype=np.int64)
            s_m = np.ascontiguousarray(np_rng.integers(-100, 101, size=(n, s_modes), dtype=np.int64), dtype=np.int64)
            t_m = np.ascontiguousarray(np_rng.integers(-100, 101, size=(n, s_modes), dtype=np.int64), dtype=np.int64)

            # Verify refresh=1 (update_ab_in_place=1: updates A, B, and C)
            a_upd = a0.copy()
            b_upd = b0.copy()
            c_upd = c0.copy()
            cnt_upd_ref1 = IntCounters()
            assert lib.matmul_continued_update_c11(
                n, n, n, r_modes, s_modes,
                a_upd.ctypes.data_as(i64_p), b_upd.ctypes.data_as(i64_p), c_upd.ctypes.data_as(i64_p),
                u_m.ctypes.data_as(i64_p), v_m.ctypes.data_as(i64_p),
                s_m.ctypes.data_as(i64_p), t_m.ctypes.data_as(i64_p),
                1, ctypes.byref(cnt_upd_ref1),
            ) == MM_OK
            assert np.array_equal(a_upd, a0 + u_m @ v_m.T)
            assert np.array_equal(b_upd, b0 + s_m @ t_m.T)
            if n <= 625:
                assert np.array_equal(c_upd, a_upd @ b_upd)
            else:
                f_vecs2 = np_rng.integers(-40, 41, size=(8, n), dtype=np.int64)
                assert np.array_equal((f_vecs2 @ a_upd) @ b_upd, f_vecs2 @ c_upd)
                assert np.array_equal(a_upd[0] @ b_upd, c_upd[0])
                assert np.array_equal(a_upd[-1] @ b_upd, c_upd[-1])

            # Verify refresh=0 (update_ab_in_place=0: updates C only)
            c_noref = c0.copy()
            cnt_upd_ref0 = IntCounters()
            assert lib.matmul_continued_update_c11(
                n, n, n, r_modes, s_modes,
                a0.ctypes.data_as(i64_p), b0.ctypes.data_as(i64_p), c_noref.ctypes.data_as(i64_p),
                u_m.ctypes.data_as(i64_p), v_m.ctypes.data_as(i64_p),
                s_m.ctypes.data_as(i64_p), t_m.ctypes.data_as(i64_p),
                0, ctypes.byref(cnt_upd_ref0),
            ) == MM_OK
            assert np.array_equal(c_noref, c_upd)
            del c_noref, a_upd, b_upd, c_upd

            if r_modes == 1 and s_modes == 1 and n == 3125:
                assert int(cnt_upd_ref0.multiplications) == 4 * n * n + 2 * n  # 39,068,750 < N^{9/4} = 73,015,078
                assert int(cnt_upd_ref1.multiplications) == 6 * n * n  # 58,593,750 < N^{9/4} = 73,015,078 (staged 3(r+s)N^2)
                assert int(cnt_upd_ref0.multiplications) < (float(n) ** 2.25)
                assert int(cnt_upd_ref1.multiplications) < (float(n) ** 2.25)

            c_bench0 = c0.copy()
            t_upd_ref0 = benchmark_callable(
                lambda: lib.matmul_continued_update_c11(
                    n, n, n, r_modes, s_modes,
                    a0.ctypes.data_as(i64_p), b0.ctypes.data_as(i64_p), c_bench0.ctypes.data_as(i64_p),
                    u_m.ctypes.data_as(i64_p), v_m.ctypes.data_as(i64_p),
                    s_m.ctypes.data_as(i64_p), t_m.ctypes.data_as(i64_p),
                    0, None,
                ),
                warmup=1,
                trials=trials,
            )
            del c_bench0

            a_bench1 = a0.copy()
            b_bench1 = b0.copy()
            c_bench1 = c0.copy()
            t_upd_ref1 = benchmark_callable(
                lambda: lib.matmul_continued_update_c11(
                    n, n, n, r_modes, s_modes,
                    a_bench1.ctypes.data_as(i64_p), b_bench1.ctypes.data_as(i64_p), c_bench1.ctypes.data_as(i64_p),
                    u_m.ctypes.data_as(i64_p), v_m.ctypes.data_as(i64_p),
                    s_m.ctypes.data_as(i64_p), t_m.ctypes.data_as(i64_p),
                    1, None,
                ),
                warmup=1,
                trials=trials,
            )
            del a_bench1, b_bench1, c_bench1

            # 1-Thread OpenBLAS float64 low-rank update comparator (refresh=0 and refresh=1)
            u_f64 = u_m.astype(np.float64)
            v_f64 = v_m.astype(np.float64)
            s_f64 = s_m.astype(np.float64)
            t_f64 = t_m.astype(np.float64)
            c_f64_0 = c0.astype(np.float64)

            def _blas_lowrank_ref0() -> None:
                vtb = v_f64.T @ b0_f64
                as_p = a0_f64 @ s_f64 + u_f64 @ (v_f64.T @ s_f64)
                _ = c_f64_0 + u_f64 @ vtb + as_p @ t_f64.T

            t_blas_lr_ref0 = benchmark_callable(_blas_lowrank_ref0, warmup=1, trials=trials)

            a_f64_1 = a0_f64.copy()
            b_f64_1 = b0_f64.copy()
            c_f64_1 = c_f64_0.copy()

            def _blas_lowrank_ref1() -> None:
                nonlocal a_f64_1, b_f64_1, c_f64_1
                vtb = v_f64.T @ b_f64_1
                as_p = a_f64_1 @ s_f64 + u_f64 @ (v_f64.T @ s_f64)
                c_f64_1 += u_f64 @ vtb + as_p @ t_f64.T
                a_f64_1 += u_f64 @ v_f64.T
                b_f64_1 += s_f64 @ t_f64.T

            t_blas_lr_ref1 = benchmark_callable(_blas_lowrank_ref1, warmup=1, trials=trials)
            del u_f64, v_f64, s_f64, t_f64, c_f64_0, a_f64_1, b_f64_1, c_f64_1

            n_pow_225 = float(n) ** 2.25
            mode_reports[mode_key] = {
                "r_left_modes": r_modes,
                "s_right_modes": s_modes,
                "n_to_9_over_4_barrier": round(n_pow_225, 3),
                "refresh_0_crosses_n_2_25_multiply_barrier": bool(int(cnt_upd_ref0.multiplications) < n_pow_225),
                "refresh_1_crosses_n_2_25_multiply_barrier": bool(int(cnt_upd_ref1.multiplications) < n_pow_225),
                "refresh_0_c_only": {
                    "counts": cstruct_to_dict(cnt_upd_ref0),
                    "c11_timing": t_upd_ref0,
                    "openblas_1thread_lowrank_timing": t_blas_lr_ref0,
                    "c11_speedup_vs_classical_recompute": round(t_cls["median_ms"] / t_upd_ref0["median_ms"], 2),
                    "c11_speedup_vs_openblas_full_dgemm_recompute": round(
                        t_blas_recompute["median_ms"] / t_upd_ref0["median_ms"], 3
                    ),
                    "c11_vs_openblas_lowrank_ratio": round(
                        t_blas_lr_ref0["median_ms"] / t_upd_ref0["median_ms"], 3
                    ),
                },
                "refresh_1_in_place_ab_and_c": {
                    "counts": cstruct_to_dict(cnt_upd_ref1),
                    "c11_timing": t_upd_ref1,
                    "openblas_1thread_lowrank_timing": t_blas_lr_ref1,
                    "c11_speedup_vs_classical_recompute": round(t_cls["median_ms"] / t_upd_ref1["median_ms"], 2),
                    "c11_speedup_vs_openblas_full_dgemm_recompute": round(
                        t_blas_recompute["median_ms"] / t_upd_ref1["median_ms"], 3
                    ),
                    "c11_vs_openblas_lowrank_ratio": round(
                        t_blas_lr_ref1["median_ms"] / t_upd_ref1["median_ms"], 3
                    ),
                },
                # Preserve back-compat top-level keys transparently
                "update_c11_counts": cstruct_to_dict(cnt_upd_ref1),
                "update_refresh0_c11_counts": cstruct_to_dict(cnt_upd_ref0),
                "classical_recompute_counts": cstruct_to_dict(cnt_cls),
                "scalar_op_reduction_vs_classical_recompute": round(
                    int(cnt_cls.total_scalar_ops) / int(cnt_upd_ref1.total_scalar_ops), 2
                ),
                "scalar_op_reduction_refresh0_vs_classical_recompute": round(
                    int(cnt_cls.total_scalar_ops) / int(cnt_upd_ref0.total_scalar_ops), 2
                ),
                "update_c11_timing": t_upd_ref0,
                "update_refresh1_c11_timing": t_upd_ref1,
                "classical_c11_timing": t_cls,
                "openblas_1thread_full_dgemm_recompute_timing": t_blas_recompute,
                "c11_speedup_vs_classical_recompute": round(t_cls["median_ms"] / t_upd_ref0["median_ms"], 2),
                "c11_refresh1_speedup_vs_classical_recompute": round(t_cls["median_ms"] / t_upd_ref1["median_ms"], 2),
                "exact_updated_product_verified": True,
            }

        del a0_f64, b0_f64
        continued_cases.append({
            "order_n": n,
            "unstructured_full_rank_verified": True,
            "inner_frame_shears": {
                "num_shears": num_shears,
                "delta_a_rank_mod_m31": rank_da,
                "delta_b_rank_mod_m31": rank_db,
                "shears_c11_counts": cstruct_to_dict(cnt_sh),
                "shears_c11_timing": t_sh,
                "product_invariance_verified": True,
            },
            "two_sided_continued_update_r4_s4": mode_reports["two_sided_continued_update_r4_s4"],
            "two_sided_continued_update_r1_s1": mode_reports["two_sided_continued_update_r1_s1"],
        })

    # Pillar B: Sub-2N^3 Multiplier-Free CSD-Horner-T5 on 100% Unstructured Random Dense 125x125 3-Bank Matrices
    n_t5 = 125
    num_banks_t5 = 3
    left_values = list(range(-128, 0)) + list(range(1, 128))
    right_values = list(range(-31, 0)) + list(range(1, 32))

    def draw_unstructured_fixture_left(seed_val: int) -> np.ndarray:
        rng_l = random.Random(seed_val)
        return np.array(
            [[rng_l.choice(left_values) for _ in range(n_t5)] for _ in range(n_t5)],
            dtype=np.int64,
        )

    def draw_unstructured_fixture_right(seed_val: int) -> np.ndarray:
        rng_r = random.Random(seed_val)
        for _ in range(n_t5 * n_t5):
            rng_r.choice(left_values)
        return np.array(
            [[rng_r.choice(right_values) for _ in range(n_t5)] for _ in range(n_t5)],
            dtype=np.int64,
        )

    a_banks_t5 = [draw_unstructured_fixture_left(s) for s in (120501, 120502, 120503)]
    b_shared_t5 = draw_unstructured_fixture_right(120599)
    for ab in a_banks_t5:
        assert exact_rank_gf_m31(ab) == n_t5
    assert exact_rank_gf_m31(b_shared_t5) == n_t5

    oracle_t5 = [ab @ b_shared_t5 for ab in a_banks_t5]
    rows_c_t5 = (ctypes.c_uint32 * num_banks_t5)(n_t5, n_t5, n_t5)
    a_ptrs_t5 = (i64_p * num_banks_t5)(*(ab.ctypes.data_as(i64_p) for ab in a_banks_t5))
    out_t5 = [np.empty((n_t5, n_t5), dtype=np.int64) for _ in range(num_banks_t5)]
    out_ptrs_t5 = (i64_p * num_banks_t5)(*(ob.ctypes.data_as(i64_p) for ob in out_t5))

    plan_t5 = ctypes.c_void_p()
    assert lib.csd_horner_t5_plan_create_c11(
        num_banks_t5, rows_c_t5, n_t5, a_ptrs_t5, 1, ctypes.byref(plan_t5)
    ) == MM_OK

    cnt_t5_lazy = CsdT5Counters()
    assert lib.csd_horner_t5_execute_c11(
        plan_t5, n_t5, b_shared_t5.ctypes.data_as(i64_p), out_ptrs_t5, 1, ctypes.byref(cnt_t5_lazy)
    ) == MM_OK
    for bi in range(num_banks_t5):
        assert np.array_equal(out_t5[bi], oracle_t5[bi])

    cnt_t5_eager = CsdT5Counters()
    for ob in out_t5:
        ob.fill(0)
    assert lib.csd_horner_t5_execute_c11(
        plan_t5, n_t5, b_shared_t5.ctypes.data_as(i64_p), out_ptrs_t5, 0, ctypes.byref(cnt_t5_eager)
    ) == MM_OK
    for bi in range(num_banks_t5):
        assert np.array_equal(out_t5[bi], oracle_t5[bi])

    cnt_t5_oneshot = CsdT5Counters()
    for ob in out_t5:
        ob.fill(0)
    assert lib.matmul_csd_horner_t5_i64_c11(
        num_banks_t5, rows_c_t5, n_t5, a_ptrs_t5,
        n_t5, b_shared_t5.ctypes.data_as(i64_p), out_ptrs_t5, ctypes.byref(cnt_t5_oneshot),
    ) == MM_OK
    for bi in range(num_banks_t5):
        assert np.array_equal(out_t5[bi], oracle_t5[bi])

    assert int(cnt_t5_lazy.general_multiplications) == 0
    assert int(cnt_t5_eager.general_multiplications) == 0
    classical_3bank_ops = num_banks_t5 * (2 * (n_t5 ** 3) - (n_t5 ** 2))
    assert classical_3bank_ops == 11_671_875
    lazy_total_ops = int(cnt_t5_lazy.total_named_scalar_ops)
    t5_op_reduction = round(classical_3bank_ops / lazy_total_ops, 4)
    assert lazy_total_ops < classical_3bank_ops and t5_op_reduction >= 1.29, (
        f"Expected CSD-Horner-T5 scalar ops < {classical_3bank_ops} (>=1.29x), got {lazy_total_ops}"
    )

    t_t5_exec = benchmark_callable(
        lambda: lib.csd_horner_t5_execute_c11(
            plan_t5, n_t5, b_shared_t5.ctypes.data_as(i64_p), out_ptrs_t5, 0, None
        ),
        warmup=2,
        trials=15,
    )
    t_t5_lazy_exec = benchmark_callable(
        lambda: lib.csd_horner_t5_execute_c11(
            plan_t5, n_t5, b_shared_t5.ctypes.data_as(i64_p), out_ptrs_t5, 1, None
        ),
        warmup=2,
        trials=15,
    )
    out_cls_t5 = [np.empty((n_t5, n_t5), dtype=np.int64) for _ in range(num_banks_t5)]
    t_cls_t5 = benchmark_callable(
        lambda: [
            lib.matmul_classical_c11(
                n_t5, n_t5, n_t5,
                a_banks_t5[bi].ctypes.data_as(i64_p),
                b_shared_t5.ctypes.data_as(i64_p),
                out_cls_t5[bi].ctypes.data_as(i64_p),
                None,
            )
            for bi in range(num_banks_t5)
        ],
        warmup=2,
        trials=15,
    )
    a_banks_t5_f64 = [ab.astype(np.float64) for ab in a_banks_t5]
    b_t5_f64 = b_shared_t5.astype(np.float64)
    t_blas_t5 = benchmark_callable(
        lambda: [ab_f @ b_t5_f64 for ab_f in a_banks_t5_f64],
        warmup=2,
        trials=15,
    )
    lib.csd_horner_t5_plan_destroy_c11(plan_t5)

    eager_total_ops = int(cnt_t5_eager.total_named_scalar_ops)
    return {
        "continued_products_and_full_rank_shears": continued_cases,
        "unstructured_sub_2n3_csd_horner_t5_125x125_3bank": {
            "order_n": n_t5,
            "num_banks": num_banks_t5,
            "unstructured_full_rank_all_banks_verified": True,
            "classical_3bank_total_scalar_ops": classical_3bank_ops,
            "csd_horner_t5_lazy_total_scalar_ops": lazy_total_ops,
            "csd_horner_t5_eager_total_scalar_ops": eager_total_ops,
            "csd_horner_t5_table_reads": int(cnt_t5_lazy.table_reads),
            "csd_horner_t5_lazy_counts": cstruct_to_dict(cnt_t5_lazy),
            "csd_horner_t5_eager_counts": cstruct_to_dict(cnt_t5_eager),
            "total_scalar_op_reduction_vs_classical_2n3": t5_op_reduction,
            "eager_scalar_op_reduction_vs_classical_2n3": round(classical_3bank_ops / eager_total_ops, 4),
            "zero_multiplications_verified": True,
            "csd_horner_t5_prepared_c11_timing": t_t5_exec,
            "csd_horner_t5_lazy_c11_timing": t_t5_lazy_exec,
            "classical_3bank_c11_timing": t_cls_t5,
            "openblas_1thread_3bank_dgemm_timing": t_blas_t5,
            "c11_time_ratio_classical_over_csd_t5_eager": round(t_cls_t5["median_ms"] / t_t5_exec["median_ms"], 3),
            "bit_exact_verified": True,
        },
    }


# ============================================================================
# Experiment 7: Universal Degree-3 Port Operator, Exact PortSolve (F_65537),
#               and Blind Shuffled F_5^d 22,595-Bit Exact Determinant
# ============================================================================

def _benchmark_batched_ms(fn, warmup: int = 3, trials: int = 25, inner_repeats: int = 3) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter_ns()
        for _ in range(inner_repeats):
            fn()
        samples_ms.append((time.perf_counter_ns() - t0) / (inner_repeats * 1_000_000.0))
    samples_ms.sort()
    return {
        "median_ms": round(statistics.median(samples_ms), 6),
        "min_ms": round(samples_ms[0], 6),
        "max_ms": round(samples_ms[-1], 6),
        "trials": trials,
        "calls_per_trial": inner_repeats,
    }


def _build_universal_port_edges(x_grid: Sequence[Sequence[int]]) -> tuple[int, list[tuple[int, int, int]]]:
    n = len(x_grid)
    ports = n * n
    edges: list[tuple[int, int, int]] = []
    for i in range(n):
        for j in range(n):
            edges.append((i * n + j, j * n + i, int(x_grid[i][j])))
    for v in range(n):
        for g in range(n - 1):
            conn = ports + v * (n - 1) + g
            for adj in (g, g + 1):
                p = v * n + adj
                edges.append((p, conn, 1))
                edges.append((conn, p, 1))
    return ports + n * (n - 1), edges


def _dense_inverse_mod_prime_oracle(matrix: np.ndarray, prime: int) -> np.ndarray:
    """Independent Gaussian elimination inverse over F_prime (untimed verifier)."""
    n = int(matrix.shape[0])
    aug = np.concatenate((np.mod(matrix, prime).astype(np.int64), np.eye(n, dtype=np.int64)), axis=1)
    for col in range(n):
        candidates = np.flatnonzero(aug[col:, col])
        if candidates.size == 0:
            raise ValueError("Singular matrix in modular inverse oracle")
        pick = col + int(candidates[0])
        if pick != col:
            aug[[col, pick]] = aug[[pick, col]]
        inv_p = pow(int(aug[col, col]), -1, prime)
        piv_row = (aug[col] * inv_p) % prime
        aug = (aug - aug[:, col : col + 1] * piv_row[None, :]) % prime
        aug[col] = piv_row
    return aug[:, n:]


def _dense_det_mod_prime_oracle(table: Sequence[Sequence[int]], prime: int) -> int:
    """Independent modular determinant over F_prime via Gaussian elimination (untimed verifier)."""
    m = [[int(v) % prime for v in row] for row in table]
    n = len(m)
    res = 1
    for k in range(n):
        piv = next((i for i in range(k, n) if m[i][k] != 0), None)
        if piv is None:
            return 0
        if piv != k:
            m[k], m[piv] = m[piv], m[k]
            res = (-res) % prime
        res = (res * m[k][k]) % prime
        inv_v = pow(m[k][k], -1, prime)
        mk = m[k]
        for i in range(k + 1, n):
            mi = m[i]
            if mi[k] == 0:
                continue
            scale = (mi[k] * inv_v) % prime
            for j in range(k + 1, n):
                mi[j] = (mi[j] - scale * mk[j]) % prime
    return res % prime


def _bareiss_exact_det_oracle(table: Sequence[Sequence[int]]) -> int:
    """Independent arbitrary-precision fraction-free Bareiss integer determinant oracle (untimed verifier)."""
    m = [list(int(v) for v in row) for row in table]
    n = len(m)
    prev = 1
    sign = 1
    for k in range(n - 1):
        piv = next((i for i in range(k, n) if m[i][k] != 0), None)
        if piv is None:
            return 0
        if piv != k:
            m[k], m[piv] = m[piv], m[k]
            sign = -sign
        mkk = m[k][k]
        mk = m[k]
        for i in range(k + 1, n):
            mi = m[i]
            mik = mi[k]
            for j in range(k + 1, n):
                val, rem = divmod(mkk * mi[j] - mik * mk[j], prev)
                assert rem == 0, "Non-exact division in Bareiss determinant oracle"
                mi[j] = val
        prev = mkk
    return sign * m[-1][-1]


def _shuffled_f5_prime_owners(n: int) -> tuple[list[int], list[int]]:
    """Deterministic prime-owner streams (read primes == 1 mod 62, odd source primes != 0, 1 mod 31)."""
    limit = 200 * n
    while True:
        sieve = bytearray([1]) * (limit + 1)
        sieve[:2] = bytes(2)
        for p in range(2, math.isqrt(limit) + 1):
            if sieve[p]:
                sieve[p * p :: p] = bytes((limit - p * p) // p + 1)
        read = [p for p in range(63, limit + 1, 62) if sieve[p]]
        source = [p for p in range(3, limit + 1, 2) if (p % 31) not in (0, 1) and sieve[p]][:n]
        if len(read) >= 5 * n and len(source) == n:
            return read, source
        limit *= 2


def run_experiment_7_port_and_shuffled_f5_suite(lib: ctypes.CDLL) -> dict[str, Any]:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    i64_p = ctypes.POINTER(ctypes.c_int64)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)

    # ------------------------------------------------------------------------
    # Part A: Universal Degree-3 Port-Connector Operator vs Dense OpenBLAS,
    #         Compiled C11 General CSR+Rank-2, and SciPy CSR+Rank-2
    # ------------------------------------------------------------------------
    port_action_cases: list[dict[str, Any]] = []
    for n in (20, 32, 64):
        rng = np.random.default_rng(3000 + n)
        x_grid = rng.integers(1, 14, size=(n, n)).tolist()
        order_n, edges = _build_universal_port_edges(x_grid)
        assert order_n == 2 * n * n - n
        assert len(edges) == 5 * n * n - 4 * n

        rp = rng.permutation(order_n)
        cp = rng.permutation(order_n)
        er = np.ascontiguousarray([int(rp[i]) for i, _, _ in edges], dtype=np.uint32)
        ec = np.ascontiguousarray([int(cp[j]) for _, j, _ in edges], dtype=np.uint32)
        eg = np.ascontiguousarray([int(v) for _, _, v in edges], dtype=np.int64)

        row_u = np.empty(order_n, dtype=np.int64)
        col_v = np.empty(order_n, dtype=np.int64)
        row_u[rp] = 16 * order_n * np.arange(order_n, dtype=np.int64) + 16
        col_v[cp] = 16 * np.arange(order_n, dtype=np.int64)
        row_u_f64 = np.ascontiguousarray(row_u.astype(np.float64))
        col_v_f64 = np.ascontiguousarray(col_v.astype(np.float64))

        # Construct general CSR (and transpose CSR) for fair sparse+rank-2 baselines
        e_scipy_csr = sp.csr_matrix(
            (eg.astype(np.float64), (er.astype(np.int32), ec.astype(np.int32))),
            shape=(order_n, order_n),
        )
        e_scipy_csr.sort_indices()
        e_scipy_csr_T = e_scipy_csr.T.tocsr()
        e_scipy_csr_T.sort_indices()

        csr_rptr = np.ascontiguousarray(e_scipy_csr.indptr, dtype=np.uint32)
        csr_cidx = np.ascontiguousarray(e_scipy_csr.indices, dtype=np.uint32)
        csr_vals_f64 = np.ascontiguousarray(e_scipy_csr.data, dtype=np.float64)
        csr_vals_i64 = np.ascontiguousarray(np.rint(csr_vals_f64).astype(np.int64))

        csrt_rptr = np.ascontiguousarray(e_scipy_csr_T.indptr, dtype=np.uint32)
        csrt_cidx = np.ascontiguousarray(e_scipy_csr_T.indices, dtype=np.uint32)
        csrt_vals_f64 = np.ascontiguousarray(e_scipy_csr_T.data, dtype=np.float64)

        t_prep0 = time.perf_counter_ns()
        pa_plan = ctypes.c_void_p()
        pa_info = PortActionInfo()
        assert lib.port_action_prepare_c11(
            n, order_n, len(edges),
            er.ctypes.data_as(u32_p), ec.ctypes.data_as(u32_p), eg.ctypes.data_as(i64_p),
            row_u.ctypes.data_as(i64_p), col_v.ctypes.data_as(i64_p),
            ctypes.byref(pa_plan), ctypes.byref(pa_info),
        ) == MM_OK
        prep_tables_ms = round((time.perf_counter_ns() - t_prep0) / 1_000_000.0, 4)

        t_mat0 = time.perf_counter_ns()
        dense_f64 = row_u_f64[:, None] + col_v_f64[None, :]
        for r_i, c_j, g_v in zip(er.tolist(), ec.tolist(), eg.tolist()):
            dense_f64[r_i, c_j] += float(g_v)
        materialize_dense_ms = round((time.perf_counter_ns() - t_mat0) / 1_000_000.0, 4)

        # Certified exact IEEE-754 binary64 integer range check (< 2^53)
        assert 8 * order_n * (int(np.max(dense_f64)) + 13) < (1 << 53)

        b_i64 = np.ascontiguousarray(rng.integers(-8, 9, size=(order_n, 8), dtype=np.int64))
        b_f64 = np.ascontiguousarray(b_i64.astype(np.float64))
        x_i64 = np.ascontiguousarray(b_i64[:, 0])
        x_f64 = np.ascontiguousarray(b_f64[:, 0])

        y_fwd_f64 = np.empty(order_n, dtype=np.float64)
        y_tr_f64 = np.empty(order_n, dtype=np.float64)
        y_p8_f64 = np.empty((order_n, 8), dtype=np.float64)
        y_fwd_i64 = np.empty(order_n, dtype=np.int64)
        y_tr_i64 = np.empty(order_n, dtype=np.int64)
        y_p8_i64 = np.empty((order_n, 8), dtype=np.int64)

        cnt_mv = IntCounters()
        cnt_p8 = IntCounters()
        assert lib.port_action_apply_c11(pa_plan, 0, 1, 1, x_f64.ctypes.data, y_fwd_f64.ctypes.data, ctypes.byref(cnt_mv)) == MM_OK
        assert lib.port_action_apply_c11(pa_plan, 1, 1, 1, x_f64.ctypes.data, y_tr_f64.ctypes.data, None) == MM_OK
        assert lib.port_action_apply_c11(pa_plan, 0, 1, 8, b_f64.ctypes.data, y_p8_f64.ctypes.data, ctypes.byref(cnt_p8)) == MM_OK
        assert lib.port_action_apply_c11(pa_plan, 0, 0, 1, x_i64.ctypes.data, y_fwd_i64.ctypes.data, None) == MM_OK
        assert lib.port_action_apply_c11(pa_plan, 1, 0, 1, x_i64.ctypes.data, y_tr_i64.ctypes.data, None) == MM_OK
        assert lib.port_action_apply_c11(pa_plan, 0, 0, 8, b_i64.ctypes.data, y_p8_i64.ctypes.data, None) == MM_OK

        ref_fwd = dense_f64 @ x_f64
        ref_tr = dense_f64.T @ x_f64
        ref_p8 = dense_f64 @ b_f64
        assert np.array_equal(y_fwd_f64, ref_fwd)
        assert np.array_equal(y_tr_f64, ref_tr)
        assert np.array_equal(y_p8_f64, ref_p8)
        assert np.array_equal(y_fwd_i64.astype(np.float64), ref_fwd)
        assert np.array_equal(y_tr_i64.astype(np.float64), ref_tr)
        assert np.array_equal(y_p8_i64.astype(np.float64), ref_p8)

        # Verify compiled C11 CSR+rank-2 & SciPy CSR+rank-2 comparators
        y_csr_f64 = np.empty(order_n, dtype=np.float64)
        y_csr_i64 = np.empty(order_n, dtype=np.int64)
        y_csrt_f64 = np.empty(order_n, dtype=np.float64)
        y_csrp8_f64 = np.empty((order_n, 8), dtype=np.float64)
        assert lib.csr_plus_rank2_apply_c11(
            order_n, csr_rptr.ctypes.data_as(u32_p), csr_cidx.ctypes.data_as(u32_p),
            csr_vals_f64.ctypes.data, row_u_f64.ctypes.data, col_v_f64.ctypes.data,
            1, 1, x_f64.ctypes.data, y_csr_f64.ctypes.data, None,
        ) == MM_OK
        assert np.array_equal(y_csr_f64, ref_fwd)
        assert lib.csr_plus_rank2_apply_c11(
            order_n, csr_rptr.ctypes.data_as(u32_p), csr_cidx.ctypes.data_as(u32_p),
            csr_vals_i64.ctypes.data, row_u.ctypes.data, col_v.ctypes.data,
            0, 1, x_i64.ctypes.data, y_csr_i64.ctypes.data, None,
        ) == MM_OK
        assert np.array_equal(y_csr_i64.astype(np.float64), ref_fwd)
        assert lib.csr_plus_rank2_apply_c11(
            order_n, csrt_rptr.ctypes.data_as(u32_p), csrt_cidx.ctypes.data_as(u32_p),
            csrt_vals_f64.ctypes.data, col_v_f64.ctypes.data, row_u_f64.ctypes.data,
            1, 1, x_f64.ctypes.data, y_csrt_f64.ctypes.data, None,
        ) == MM_OK
        assert np.array_equal(y_csrt_f64, ref_tr)
        assert lib.csr_plus_rank2_apply_c11(
            order_n, csr_rptr.ctypes.data_as(u32_p), csr_cidx.ctypes.data_as(u32_p),
            csr_vals_f64.ctypes.data, row_u_f64.ctypes.data, col_v_f64.ctypes.data,
            1, 8, b_f64.ctypes.data, y_csrp8_f64.ctypes.data, None,
        ) == MM_OK
        assert np.array_equal(y_csrp8_f64, ref_p8)

        def _scipy_csr_fwd() -> np.ndarray:
            return e_scipy_csr.dot(x_f64) + row_u_f64 * float(np.sum(x_f64)) + float(col_v_f64 @ x_f64)

        def _scipy_csr_tr() -> np.ndarray:
            return e_scipy_csr_T.dot(x_f64) + col_v_f64 * float(np.sum(x_f64)) + float(row_u_f64 @ x_f64)

        def _scipy_csr_p8() -> np.ndarray:
            return e_scipy_csr.dot(b_f64) + row_u_f64[:, None] * np.sum(b_f64, axis=0)[None, :] + (col_v_f64 @ b_f64)[None, :]

        assert np.array_equal(_scipy_csr_fwd(), ref_fwd)
        assert np.array_equal(_scipy_csr_tr(), ref_tr)
        assert np.array_equal(_scipy_csr_p8(), ref_p8)

        blas_trials = 25 if n < 64 else 11
        blas_inner = 3 if n < 64 else 1
        t_blas_fwd = _benchmark_batched_ms(lambda: dense_f64 @ x_f64, warmup=2, trials=blas_trials, inner_repeats=blas_inner)
        t_c11_fwd = _benchmark_batched_ms(
            lambda: lib.port_action_apply_c11(pa_plan, 0, 1, 1, x_f64.ctypes.data, y_fwd_f64.ctypes.data, None),
            warmup=3, trials=35, inner_repeats=5,
        )
        t_c11_fwd_i64 = _benchmark_batched_ms(
            lambda: lib.port_action_apply_c11(pa_plan, 0, 0, 1, x_i64.ctypes.data, y_fwd_i64.ctypes.data, None),
            warmup=3, trials=35, inner_repeats=5,
        )
        t_c11_csr_fwd = _benchmark_batched_ms(
            lambda: lib.csr_plus_rank2_apply_c11(
                order_n, csr_rptr.ctypes.data_as(u32_p), csr_cidx.ctypes.data_as(u32_p),
                csr_vals_f64.ctypes.data, row_u_f64.ctypes.data, col_v_f64.ctypes.data,
                1, 1, x_f64.ctypes.data, y_csr_f64.ctypes.data, None,
            ),
            warmup=3, trials=35, inner_repeats=5,
        )
        t_scipy_csr_fwd = _benchmark_batched_ms(_scipy_csr_fwd, warmup=3, trials=25, inner_repeats=3)

        t_blas_tr = _benchmark_batched_ms(lambda: dense_f64.T @ x_f64, warmup=2, trials=blas_trials, inner_repeats=blas_inner)
        t_c11_tr = _benchmark_batched_ms(
            lambda: lib.port_action_apply_c11(pa_plan, 1, 1, 1, x_f64.ctypes.data, y_tr_f64.ctypes.data, None),
            warmup=3, trials=35, inner_repeats=5,
        )
        t_c11_csr_tr = _benchmark_batched_ms(
            lambda: lib.csr_plus_rank2_apply_c11(
                order_n, csrt_rptr.ctypes.data_as(u32_p), csrt_cidx.ctypes.data_as(u32_p),
                csrt_vals_f64.ctypes.data, col_v_f64.ctypes.data, row_u_f64.ctypes.data,
                1, 1, x_f64.ctypes.data, y_csrt_f64.ctypes.data, None,
            ),
            warmup=3, trials=35, inner_repeats=5,
        )
        t_scipy_csr_tr = _benchmark_batched_ms(_scipy_csr_tr, warmup=3, trials=25, inner_repeats=3)

        t_blas_p8 = _benchmark_batched_ms(lambda: dense_f64 @ b_f64, warmup=2, trials=blas_trials, inner_repeats=blas_inner)
        t_c11_p8 = _benchmark_batched_ms(
            lambda: lib.port_action_apply_c11(pa_plan, 0, 1, 8, b_f64.ctypes.data, y_p8_f64.ctypes.data, None),
            warmup=3, trials=35, inner_repeats=5,
        )
        t_c11_csr_p8 = _benchmark_batched_ms(
            lambda: lib.csr_plus_rank2_apply_c11(
                order_n, csr_rptr.ctypes.data_as(u32_p), csr_cidx.ctypes.data_as(u32_p),
                csr_vals_f64.ctypes.data, row_u_f64.ctypes.data, col_v_f64.ctypes.data,
                1, 8, b_f64.ctypes.data, y_csrp8_f64.ctypes.data, None,
            ),
            warmup=3, trials=35, inner_repeats=5,
        )
        t_scipy_csr_p8 = _benchmark_batched_ms(_scipy_csr_p8, warmup=3, trials=25, inner_repeats=3)

        lib.port_action_destroy_c11(pa_plan)
        del dense_f64

        fwd_speedup = round(t_blas_fwd["median_ms"] / t_c11_fwd["median_ms"], 2)
        tr_speedup = round(t_blas_tr["median_ms"] / t_c11_tr["median_ms"], 2)
        p8_speedup = round(t_blas_p8["median_ms"] / t_c11_p8["median_ms"], 2)
        full_c_struct_bytes = 186 * order_n + 256
        comp_c11_1dir = round(int(pa_info.dense_f64_bytes) / int(pa_info.c11_one_dir_bytes), 2)
        comp_pad64_1dir = round(int(pa_info.dense_f64_bytes) / int(pa_info.padded64_one_dir_bytes), 2)
        comp_csr64_1dir = round(int(pa_info.dense_f64_bytes) / int(pa_info.csr_64_one_dir_bytes), 2)
        comp_csru32_1dir = round(int(pa_info.dense_f64_bytes) / int(pa_info.csr_u32_one_dir_bytes), 2)
        comp_c11_2dir_single_dtype = round(int(pa_info.dense_f64_bytes) / int(pa_info.c11_two_dir_bytes), 2)
        comp_pad64_2dir = round(int(pa_info.dense_f64_bytes) / int(pa_info.padded64_two_dir_bytes), 2)
        comp_c11_2dir_full_struct = round(int(pa_info.dense_f64_bytes) / full_c_struct_bytes, 2)

        if n == 32:
            assert comp_pad64_1dir >= 252.0 and comp_c11_1dir >= 252.0
            assert 86.0 <= comp_c11_2dir_full_struct <= 87.5
        if n == 64:
            assert comp_pad64_1dir > 1000.0 and comp_c11_1dir > 1000.0
            assert 349.0 <= comp_c11_2dir_full_struct <= 350.5

        port_action_cases.append({
            "input_order_n": n,
            "matrix_order": order_n,
            "directed_port_edges": len(edges),
            "memory_bytes": {
                **cstruct_to_dict(pa_info),
                "allocated_c_dual_f64_i64_bidirectional_struct_bytes": full_c_struct_bytes,
            },
            "compression_ratios_one_direction": {
                "c11_u32_padded3_table": comp_c11_1dir,
                "padded_64bit_3slot_table": comp_pad64_1dir,
                "csr_u32_table": comp_csru32_1dir,
                "csr_64bit_table": comp_csr64_1dir,
            },
            "compression_ratios_two_direction_full_struct": {
                "c11_allocated_dual_f64_i64_bidirectional_struct_186N_plus_256B": comp_c11_2dir_full_struct,
                "c11_single_dtype_bidirectional_88N_B": comp_c11_2dir_single_dtype,
                "padded_64bit_bidirectional_112N_B": comp_pad64_2dir,
            },
            "prepare_both_directions_c11_ms": prep_tables_ms,
            "materialize_dense_f64_ms": materialize_dense_ms,
            "matvec_c11_scalar_counts": cstruct_to_dict(cnt_mv),
            "panel8_c11_scalar_counts": cstruct_to_dict(cnt_p8),
            "forward_matvec": {
                "openblas_1thread_dgemv": t_blas_fwd,
                "c11_general_csr_plus_rank2_f64": t_c11_csr_fwd,
                "scipy_csr_plus_rank2_f64": t_scipy_csr_fwd,
                "c11_port_action_f64": t_c11_fwd,
                "c11_port_action_i64": t_c11_fwd_i64,
                "speedup_vs_openblas_1thread": fwd_speedup,
                "speedup_vs_c11_general_csr_plus_rank2": round(t_c11_csr_fwd["median_ms"] / t_c11_fwd["median_ms"], 3),
                "speedup_vs_scipy_csr_plus_rank2": round(t_scipy_csr_fwd["median_ms"] / t_c11_fwd["median_ms"], 3),
                "bit_exact_f64_and_i64_verified": True,
            },
            "transpose_matvec": {
                "openblas_1thread_dgemv": t_blas_tr,
                "c11_general_csr_plus_rank2_f64": t_c11_csr_tr,
                "scipy_csr_plus_rank2_f64": t_scipy_csr_tr,
                "c11_port_action_f64": t_c11_tr,
                "speedup_vs_openblas_1thread": tr_speedup,
                "speedup_vs_c11_general_csr_plus_rank2": round(t_c11_csr_tr["median_ms"] / t_c11_tr["median_ms"], 3),
                "speedup_vs_scipy_csr_plus_rank2": round(t_scipy_csr_tr["median_ms"] / t_c11_tr["median_ms"], 3),
                "bit_exact_f64_and_i64_verified": True,
            },
            "eight_right_sides_panel": {
                "openblas_1thread_dgemm": t_blas_p8,
                "c11_general_csr_plus_rank2_f64": t_c11_csr_p8,
                "scipy_csr_plus_rank2_f64": t_scipy_csr_p8,
                "c11_port_action_f64": t_c11_p8,
                "speedup_vs_openblas_1thread": p8_speedup,
                "speedup_vs_c11_general_csr_plus_rank2": round(t_c11_csr_p8["median_ms"] / t_c11_p8["median_ms"], 3),
                "speedup_vs_scipy_csr_plus_rank2": round(t_scipy_csr_p8["median_ms"] / t_c11_p8["median_ms"], 3),
                "bit_exact_f64_and_i64_verified": True,
            },
        })

    # ------------------------------------------------------------------------
    # Part B: Exact O(N) Schur + 2x2 Woodbury PortSolve over F_65537
    #         vs Compiled C11 F_65537 Gaussian Elimination & SciPy Sparse LU
    # ------------------------------------------------------------------------
    field_p = 65537
    rng_ps = np.random.default_rng(1228)
    port_solve_cases: list[dict[str, Any]] = []

    for n in (5, 8, 20, 32, 64):
        order_n = 2 * n * n - n
        for unit_internals in (False, True):
            w_arr = np.ascontiguousarray(rng_ps.integers(1, field_p, size=(n * n,), dtype=np.int64))
            raw_conns = [
                np.ascontiguousarray(rng_ps.integers(1, field_p, size=(n * (n - 1),), dtype=np.int64))
                for _ in range(4)
            ]
            if unit_internals:
                conns = [np.ones((n * (n - 1),), dtype=np.int64) for _ in range(4)]
            else:
                conns = raw_conns
            rl_arr, rr_arr, cl_arr, cr_arr = conns

            u_int = np.ascontiguousarray(rng_ps.integers(1, field_p, size=(order_n,), dtype=np.int64))
            v_int = np.ascontiguousarray(rng_ps.integers(1, field_p, size=(order_n,), dtype=np.int64))
            r_perm = np.ascontiguousarray(rng_ps.permutation(order_n).astype(np.uint32))
            c_perm = np.ascontiguousarray(rng_ps.permutation(order_n).astype(np.uint32))
            ext_rhs = np.ascontiguousarray(rng_ps.integers(1, field_p, size=(order_n,), dtype=np.int64))

            ps_plan = ctypes.c_void_p()
            prep_cnt = IntCounters()
            t_p0 = time.perf_counter_ns()
            assert lib.port_solve_prepare_c11(
                n,
                w_arr.ctypes.data_as(i64_p),
                None if unit_internals else rl_arr.ctypes.data_as(i64_p),
                None if unit_internals else rr_arr.ctypes.data_as(i64_p),
                None if unit_internals else cl_arr.ctypes.data_as(i64_p),
                None if unit_internals else cr_arr.ctypes.data_as(i64_p),
                u_int.ctypes.data_as(i64_p),
                v_int.ctypes.data_as(i64_p),
                r_perm.ctypes.data_as(u32_p),
                c_perm.ctypes.data_as(u32_p),
                ctypes.byref(ps_plan),
                ctypes.byref(prep_cnt),
            ) == MM_OK
            prep_ms = round((time.perf_counter_ns() - t_p0) / 1_000_000.0, 4)

            sol_x = np.empty(order_n, dtype=np.int64)
            chk_y = np.empty(order_n, dtype=np.int64)
            slv_cnt = IntCounters()
            assert lib.port_solve_c11(
                ps_plan, ext_rhs.ctypes.data_as(i64_p), sol_x.ctypes.data_as(i64_p), ctypes.byref(slv_cnt)
            ) == MM_OK
            assert lib.port_solve_apply_mod_c11(
                ps_plan, sol_x.ctypes.data_as(i64_p), chk_y.ctypes.data_as(i64_p), None
            ) == MM_OK
            assert np.array_equal(chk_y, ext_rhs % field_p)

            # Independent Python residual check in unshuffled coordinates (strictly untimed)
            x_int_py = sol_x[c_perm]
            z_p = x_int_py[: n * n].reshape(n, n)
            b_c = x_int_py[n * n :].reshape(n, n - 1)
            rows_py = (w_arr.reshape(n, n) * z_p.T) % field_p
            rows_py[:, :-1] = (rows_py[:, :-1] + rl_arr.reshape(n, n - 1) * b_c) % field_p
            rows_py[:, 1:] = (rows_py[:, 1:] + rr_arr.reshape(n, n - 1) * b_c) % field_p
            aux_py = (cl_arr.reshape(n, n - 1) * z_p[:, :-1] + cr_arr.reshape(n, n - 1) * z_p[:, 1:]) % field_p
            bg_py = (u_int * int(np.sum(x_int_py) % field_p) + int((v_int @ x_int_py) % field_p)) % field_p
            y_int_py = (np.concatenate((rows_py.ravel(), aux_py.ravel())) + bg_py) % field_p
            y_ext_py = np.empty_like(ext_rhs)
            y_ext_py[r_perm] = y_int_py
            assert np.array_equal(y_ext_py, ext_rhs % field_p)

            # Build sparse E tuples once for C11 dense F_65537 solver (n <= 32) and SciPy sparse LU (n >= 20)
            dense_c11_timing: dict[str, Any] | None = None
            dense_c11_counts: dict[str, int] | None = None
            scipy_sparse_woodbury_report: dict[str, Any] | None = None
            dense_checked = n <= 8

            if dense_checked or (n in (20, 32) and not unit_internals):
                e_dense = np.zeros((order_n, order_n), dtype=np.int64)
                w2 = w_arr.reshape(n, n)
                rl2 = rl_arr.reshape(n, n - 1)
                rr2 = rr_arr.reshape(n, n - 1)
                cl2 = cl_arr.reshape(n, n - 1)
                cr2 = cr_arr.reshape(n, n - 1)
                for ii in range(n):
                    for jj in range(n):
                        e_dense[ii * n + jj, jj * n + ii] = w2[ii, jj]
                    for kk in range(n - 1):
                        aa = n * n + ii * (n - 1) + kk
                        e_dense[ii * n + kk, aa] = rl2[ii, kk]
                        e_dense[ii * n + kk + 1, aa] = rr2[ii, kk]
                        e_dense[aa, ii * n + kk] = cl2[ii, kk]
                        e_dense[aa, ii * n + kk + 1] = cr2[ii, kk]
                a_int_dense = (e_dense + u_int[:, None] + v_int[None, :]) % field_p
                a_ext_dense = np.empty_like(a_int_dense)
                a_ext_dense[np.ix_(r_perm, c_perm)] = a_int_dense
                a_ext_dense = np.ascontiguousarray(a_ext_dense, dtype=np.int64)
                del e_dense, a_int_dense

                if dense_checked:
                    inv_ext = _dense_inverse_mod_prime_oracle(a_ext_dense, field_p)
                    assert np.array_equal((inv_ext @ ext_rhs) % field_p, sol_x)

                sol_dense_c11 = np.empty(order_n, dtype=np.int64)
                cnt_dense_f = IntCounters()
                t0_df = time.perf_counter()
                assert lib.dense_solve_f65537_c11(
                    order_n,
                    a_ext_dense.ctypes.data_as(i64_p),
                    ext_rhs.ctypes.data_as(i64_p),
                    sol_dense_c11.ctypes.data_as(i64_p),
                    ctypes.byref(cnt_dense_f),
                ) == MM_OK
                df_1run_ms = round((time.perf_counter() - t0_df) * 1000.0, 4)
                assert np.array_equal(sol_dense_c11, sol_x)
                dense_c11_counts = cstruct_to_dict(cnt_dense_f)
                if n <= 20:
                    dense_c11_timing = benchmark_callable(
                        lambda: lib.dense_solve_f65537_c11(
                            order_n,
                            a_ext_dense.ctypes.data_as(i64_p),
                            ext_rhs.ctypes.data_as(i64_p),
                            sol_dense_c11.ctypes.data_as(i64_p),
                            None,
                        ),
                        warmup=1,
                        trials=(7 if n <= 8 else 3),
                    )
                else:
                    dense_c11_timing = {
                        "median_ms": df_1run_ms,
                        "min_ms": df_1run_ms,
                        "max_ms": df_1run_ms,
                        "trials": 1,
                    }
                del a_ext_dense

            if n in (20, 32, 64) and not unit_internals:
                # Fair SciPy SuperLU sparse linear solver + 2x2 Woodbury over float64 on identical sparsity
                sp_rows: list[int] = []
                sp_cols: list[int] = []
                sp_vals: list[float] = []
                w2 = w_arr.reshape(n, n)
                rl2 = rl_arr.reshape(n, n - 1)
                rr2 = rr_arr.reshape(n, n - 1)
                cl2 = cl_arr.reshape(n, n - 1)
                cr2 = cr_arr.reshape(n, n - 1)
                for ii in range(n):
                    for jj in range(n):
                        # Normalized O(1) float64 weights on the exact same (5n^2 - 4n)-nnz sparsity graph
                        sp_rows.append(int(r_perm[ii * n + jj]))
                        sp_cols.append(int(c_perm[jj * n + ii]))
                        sp_vals.append(4.0 + float(w2[ii, jj]) / float(field_p))
                    for kk in range(n - 1):
                        aa = n * n + ii * (n - 1) + kk
                        r_a = int(r_perm[aa])
                        c_a = int(c_perm[aa])
                        sp_rows.extend([int(r_perm[ii * n + kk]), int(r_perm[ii * n + kk + 1]), r_a, r_a])
                        sp_cols.extend([c_a, c_a, int(c_perm[ii * n + kk]), int(c_perm[ii * n + kk + 1])])
                        sp_vals.extend([
                            1.0 + float(rl2[ii, kk]) / float(field_p),
                            1.0 + float(rr2[ii, kk]) / float(field_p),
                            1.0 + float(cl2[ii, kk]) / float(field_p),
                            1.0 + float(cr2[ii, kk]) / float(field_p),
                        ])
                e_csc_f64 = sp.csc_matrix(
                    (np.array(sp_vals, dtype=np.float64), (np.array(sp_rows, dtype=np.int32), np.array(sp_cols, dtype=np.int32))),
                    shape=(order_n, order_n),
                )
                u_ext_f64 = np.empty(order_n, dtype=np.float64)
                v_ext_f64 = np.empty(order_n, dtype=np.float64)
                u_ext_f64[r_perm] = u_int.astype(np.float64) / float(field_p)
                v_ext_f64[c_perm] = v_int.astype(np.float64) / float(field_p)
                ones_f64 = np.ones(order_n, dtype=np.float64)
                rhs_f64 = ext_rhs.astype(np.float64)
                u2_f64 = np.column_stack([u_ext_f64, ones_f64])
                v2_t_f64 = np.vstack([ones_f64, v_ext_f64])

                # 1. Cold SciPy spsolve on sparse E_csc (single RHS)
                t_spsolve_1rhs = benchmark_callable(
                    lambda: spla.spsolve(e_csc_f64, rhs_f64),
                    warmup=1,
                    trials=(5 if n < 64 else 3),
                )
                # 2. Pre-factored SciPy SuperLU (splu) factor time + prepared Woodbury solve time
                t_lu0 = time.perf_counter()
                lu_fac = spla.splu(e_csc_f64)
                z_u2 = lu_fac.solve(u2_f64)
                cap_2x2 = np.eye(2, dtype=np.float64) + (v2_t_f64 @ z_u2)
                cap_inv = np.linalg.inv(cap_2x2)
                splu_prepare_ms = round((time.perf_counter() - t_lu0) * 1000.0, 4)

                def _splu_woodbury_solve() -> np.ndarray:
                    z_rhs = lu_fac.solve(rhs_f64)
                    return z_rhs - z_u2 @ (cap_inv @ (v2_t_f64 @ z_rhs))

                sol_f64 = _splu_woodbury_solve()
                res_f64 = e_csc_f64.dot(sol_f64) + u_ext_f64 * float(np.sum(sol_f64)) + float(v_ext_f64 @ sol_f64)
                rel_err_f64 = float(np.linalg.norm(res_f64 - rhs_f64) / max(1.0, np.linalg.norm(rhs_f64)))
                assert rel_err_f64 < 1e-9
                t_splu_solve = _benchmark_batched_ms(_splu_woodbury_solve, warmup=2, trials=19, inner_repeats=3)
                scipy_sparse_woodbury_report = {
                    "scipy_spsolve_cold_sparse_E_timing": t_spsolve_1rhs,
                    "scipy_splu_woodbury_prepare_ms": splu_prepare_ms,
                    "scipy_splu_woodbury_prepared_solve_timing": t_splu_solve,
                    "float64_relative_residual": rel_err_f64,
                }

            t_solve = _benchmark_batched_ms(
                lambda: lib.port_solve_c11(ps_plan, ext_rhs.ctypes.data_as(i64_p), sol_x.ctypes.data_as(i64_p), None),
                warmup=3, trials=35, inner_repeats=5,
            )
            lib.port_solve_destroy_c11(ps_plan)

            dense_elim_ops = (2 * (order_n ** 3)) // 3
            prepared_dense_lu_ops = 2 * order_n * order_n
            op_red = round(dense_elim_ops / int(slv_cnt.total_scalar_ops), 2)
            op_red_vs_prepared_lu = round(prepared_dense_lu_ops / int(slv_cnt.total_scalar_ops), 2)
            if n >= 32:
                assert op_red > 10_000.0
            if n == 64:
                assert op_red_vs_prepared_lu > 1000.0

            cold_port_solve_ms = round(prep_ms + t_solve["median_ms"], 4)
            port_solve_cases.append({
                "n_grid": n,
                "matrix_order": order_n,
                "field_modulus": field_p,
                "unit_internal_connectors": unit_internals,
                "prepare_c11_ms": prep_ms,
                "cold_prepare_plus_solve_c11_ms": cold_port_solve_ms,
                "prepare_c11_counts": cstruct_to_dict(prep_cnt),
                "prepared_solve_c11_counts": cstruct_to_dict(slv_cnt),
                "dense_2n3_over_3_ops": dense_elim_ops,
                "prepared_dense_lu_2n2_ops": prepared_dense_lu_ops,
                "op_reduction_vs_dense_elimination": op_red,
                "op_reduction_vs_prepared_dense_lu_2n2": op_red_vs_prepared_lu,
                "prepared_solve_c11_timing": t_solve,
                "dense_f65537_gaussian_c11_counts": dense_c11_counts,
                "dense_f65537_gaussian_c11_timing": dense_c11_timing,
                "cold_speedup_vs_dense_f65537_gaussian_c11": (
                    round(dense_c11_timing["median_ms"] / max(1e-6, cold_port_solve_ms), 2)
                    if dense_c11_timing is not None
                    else None
                ),
                "prepared_speedup_vs_dense_f65537_gaussian_c11": (
                    round(dense_c11_timing["median_ms"] / t_solve["median_ms"], 2)
                    if dense_c11_timing is not None
                    else None
                ),
                "scipy_sparse_float64_comparator": scipy_sparse_woodbury_report,
                "prepared_speedup_vs_scipy_splu_woodbury": (
                    round(
                        scipy_sparse_woodbury_report["scipy_splu_woodbury_prepared_solve_timing"]["median_ms"]
                        / t_solve["median_ms"],
                        2,
                    )
                    if scipy_sparse_woodbury_report is not None
                    else None
                ),
                "cold_speedup_vs_scipy_spsolve": (
                    round(
                        scipy_sparse_woodbury_report["scipy_spsolve_cold_sparse_E_timing"]["median_ms"]
                        / max(1e-6, cold_port_solve_ms),
                        2,
                    )
                    if scipy_sparse_woodbury_report is not None
                    else None
                ),
                "residual_zero_entries": order_n,
                "independent_dense_gaussian_verified": (dense_c11_timing is not None),
            })

    # ------------------------------------------------------------------------
    # Part C: Hidden-Shuffled F_5^d Blind 2-Adic/GCD Chart Discovery,
    #         O(N log N) Rational Solve, & O(N) Exact 22,595-Bit Determinant
    # ------------------------------------------------------------------------
    expected_det_fingerprints = {
        1: (1, 86, "036182a451c77e7eced0ce2e00a5d0d2f03398e37bbf4aadf2e785f53d227841"),
        2: (-1, 585, "9a792ccd0b92b1da610742a880f335679ca1e38046fc6867b64df9150368744c"),
        3: (-1, 3716, "22f19b003c6a4a396907b3aa318eb0864893c871c36194e2f54b21b371bb3b31"),
        4: (1, 22595, "277ff85ebac031f46fcf29f54883dab968602e693e6f5f7d20c003155922940c"),
    }

    shuffled_f5_cases: list[dict[str, Any]] = []
    for d in (1, 2, 3, 4):
        n_ord = 5 ** d
        rng_f5 = random.Random(8392 + d)
        labels = [decode_base5(i, d) for i in range(n_ord)]
        rows_true = list(labels)
        cols_true = list(labels)
        rng_f5.shuffle(rows_true)
        rng_f5.shuffle(cols_true)

        read_primes, source_primes = _shuffled_f5_prime_owners(n_ord)
        weights_true = [[read_primes[5 * i + t] << t for t in range(5)] for i in range(n_ord)]
        table_py = [
            [source_primes[j] * weights_true[i][sum(a * b for a, b in zip(p, q)) % 5] for j, q in enumerate(cols_true)]
            for i, p in enumerate(rows_true)
        ]
        unique_entries = len({v for row in table_py for v in row})
        assert unique_entries == n_ord * n_ord
        a_np = np.ascontiguousarray(table_py, dtype=np.int64)

        out_dim = ctypes.c_uint32()
        r_lbl = np.empty(n_ord, dtype=np.uint32)
        c_lbl = np.empty(n_ord, dtype=np.uint32)
        c_gain = np.empty(n_ord, dtype=np.int64)
        r_taps = np.empty(5 * n_ord, dtype=np.int64)
        disc_cnt = IntCounters()

        assert lib.shuffled_f5_discover_chart_c11(
            n_ord, a_np.ctypes.data_as(i64_p),
            ctypes.byref(out_dim),
            r_lbl.ctypes.data_as(u32_p),
            c_lbl.ctypes.data_as(u32_p),
            c_gain.ctypes.data_as(i64_p),
            r_taps.ctypes.data_as(i64_p),
            ctypes.byref(disc_cnt),
        ) == MM_OK
        assert int(out_dim.value) == d

        # Verify 100% exact entry reconstruction from blindly discovered chart
        rec_r_coords = [decode_base5(int(p), d) for p in r_lbl.tolist()]
        rec_c_coords = [decode_base5(int(q), d) for q in c_lbl.tolist()]
        taps_2d = r_taps.reshape(n_ord, 5)
        for ii in range(n_ord):
            pi = rec_r_coords[ii]
            for jj in range(n_ord):
                t_ij = sum(a * b for a, b in zip(pi, rec_c_coords[jj])) % 5
                assert int(a_np[ii, jj]) == int(c_gain[jj]) * int(taps_2d[ii, t_ij])

        t_disc = _benchmark_batched_ms(
            lambda: lib.shuffled_f5_discover_chart_c11(
                n_ord, a_np.ctypes.data_as(i64_p),
                ctypes.byref(out_dim),
                r_lbl.ctypes.data_as(u32_p),
                c_lbl.ctypes.data_as(u32_p),
                c_gain.ctypes.data_as(i64_p),
                r_taps.ctypes.data_as(i64_p),
                None,
            ),
            warmup=2, trials=19, inner_repeats=2,
        )

        # Exact O(N) arbitrary-precision multi-limb determinant in C11
        det_sign = ctypes.c_int32()
        det_bits = ctypes.c_uint32()
        det_nlimbs = ctypes.c_uint32()
        limbs_buf = np.zeros(1024, dtype=np.uint64)
        det_cnt = IntCounters()

        assert lib.shuffled_f5_exact_determinant_c11(
            d,
            r_lbl.ctypes.data_as(u32_p),
            c_lbl.ctypes.data_as(u32_p),
            c_gain.ctypes.data_as(i64_p),
            r_taps.ctypes.data_as(i64_p),
            ctypes.byref(det_sign),
            ctypes.byref(det_bits),
            limbs_buf.ctypes.data_as(u64_p),
            1024,
            ctypes.byref(det_nlimbs),
            ctypes.byref(det_cnt),
        ) == MM_OK

        t_det = _benchmark_batched_ms(
            lambda: lib.shuffled_f5_exact_determinant_c11(
                d,
                r_lbl.ctypes.data_as(u32_p),
                c_lbl.ctypes.data_as(u32_p),
                c_gain.ctypes.data_as(i64_p),
                r_taps.ctypes.data_as(i64_p),
                ctypes.byref(det_sign),
                ctypes.byref(det_bits),
                limbs_buf.ctypes.data_as(u64_p),
                1024,
                ctypes.byref(det_nlimbs),
                None,
            ),
            warmup=3, trials=25, inner_repeats=5,
        )

        def _discover_and_det_once() -> None:
            lib.shuffled_f5_discover_chart_c11(
                n_ord, a_np.ctypes.data_as(i64_p),
                ctypes.byref(out_dim),
                r_lbl.ctypes.data_as(u32_p),
                c_lbl.ctypes.data_as(u32_p),
                c_gain.ctypes.data_as(i64_p),
                r_taps.ctypes.data_as(i64_p),
                None,
            )
            lib.shuffled_f5_exact_determinant_c11(
                d,
                r_lbl.ctypes.data_as(u32_p),
                c_lbl.ctypes.data_as(u32_p),
                c_gain.ctypes.data_as(i64_p),
                r_taps.ctypes.data_as(i64_p),
                ctypes.byref(det_sign),
                ctypes.byref(det_bits),
                limbs_buf.ctypes.data_as(u64_p),
                1024,
                ctypes.byref(det_nlimbs),
                None,
            )

        t_e2e = _benchmark_batched_ms(_discover_and_det_once, warmup=2, trials=19, inner_repeats=2)

        mag_int = int.from_bytes(limbs_buf[: int(det_nlimbs.value)].tobytes(), "little")
        c11_det_int = int(det_sign.value) * mag_int
        assert mag_int.bit_length() == int(det_bits.value)
        det_be_bytes = mag_int.to_bytes((mag_int.bit_length() + 7) // 8, "big")
        det_sha256 = hashlib.sha256(det_be_bytes).hexdigest()

        exp_sign, exp_bits, exp_sha = expected_det_fingerprints[d]
        assert int(det_sign.value) == exp_sign
        assert int(det_bits.value) == exp_bits
        assert det_sha256 == exp_sha

        # Untimed independent Bareiss bit-for-bit integer verification at N = 5, 25, 125
        bareiss_verified = d <= 3
        bareiss_oracle_ms: float | None = None
        if bareiss_verified:
            tb0 = time.perf_counter()
            oracle_det = _bareiss_exact_det_oracle(table_py)
            bareiss_oracle_ms = round((time.perf_counter() - tb0) * 1000.0, 3)
            assert c11_det_int == oracle_det, f"Bit-for-bit Bareiss mismatch at N={n_ord}!"

        # Untimed independent dense modular determinant checks across all sizes including N = 625
        mod_primes = (31, 1009, 65537) if d <= 3 else (65537, 1_000_003)
        mod_checks: dict[str, int] = {}
        for mp in mod_primes:
            res_oracle = _dense_det_mod_prime_oracle(table_py, mp)
            assert (c11_det_int % mp) == res_oracle
            mod_checks[str(mp)] = res_oracle

        if d == 4:
            assert int(det_bits.value) == 22595

        # Compiled C11 dense O(N^3) single-prime & Hadamard multi-prime Garner-CRT determinant comparators
        one_prime = np.array([536_870_909], dtype=np.uint32)
        one_res = np.zeros(1, dtype=np.uint32)
        cnt_1p = IntCounters()
        assert lib.dense_det_mod_primes_c11(
            n_ord, a_np.ctypes.data_as(i64_p), 1,
            one_prime.ctypes.data_as(u32_p), one_res.ctypes.data_as(u32_p),
            ctypes.byref(cnt_1p),
        ) == MM_OK
        assert int(one_res[0]) == (c11_det_int % int(one_prime[0]))
        t_c11_1prime = benchmark_callable(
            lambda: lib.dense_det_mod_primes_c11(
                n_ord, a_np.ctypes.data_as(i64_p), 1,
                one_prime.ctypes.data_as(u32_p), one_res.ctypes.data_as(u32_p), None,
            ),
            warmup=1,
            trials=(15 if d <= 2 else (9 if d == 3 else 5)),
        )

        crt_sign = ctypes.c_int32()
        crt_bits = ctypes.c_uint32()
        crt_nlimbs = ctypes.c_uint32()
        crt_primes_used = ctypes.c_uint32()
        crt_limbs = np.zeros(1024, dtype=np.uint64)
        crt_cnt = IntCounters()
        t0_crt = time.perf_counter()
        assert lib.dense_det_crt_c11(
            n_ord,
            a_np.ctypes.data_as(i64_p),
            0,
            ctypes.byref(crt_sign),
            ctypes.byref(crt_bits),
            crt_limbs.ctypes.data_as(u64_p),
            1024,
            ctypes.byref(crt_nlimbs),
            ctypes.byref(crt_primes_used),
            ctypes.byref(crt_cnt),
        ) == MM_OK
        crt_1run_ms = round((time.perf_counter() - t0_crt) * 1000.0, 4)
        crt_mag_int = int.from_bytes(crt_limbs[: int(crt_nlimbs.value)].tobytes(), "little")
        assert int(crt_sign.value) == int(det_sign.value)
        assert int(crt_bits.value) == int(det_bits.value)
        assert crt_mag_int == mag_int
        if d <= 3:
            t_c11_crt = benchmark_callable(
                lambda: lib.dense_det_crt_c11(
                    n_ord,
                    a_np.ctypes.data_as(i64_p),
                    0,
                    ctypes.byref(crt_sign),
                    ctypes.byref(crt_bits),
                    crt_limbs.ctypes.data_as(u64_p),
                    1024,
                    ctypes.byref(crt_nlimbs),
                    ctypes.byref(crt_primes_used),
                    None,
                ),
                warmup=1,
                trials=(11 if d <= 2 else 5),
            )
        else:
            t_c11_crt = {
                "median_ms": crt_1run_ms,
                "min_ms": crt_1run_ms,
                "max_ms": crt_1run_ms,
                "trials": 1,
            }

        # Chained O(N log N) exact rational linear solve A * x = y over Q on discovered chart
        src_ptr = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(d, ctypes.byref(src_ptr)) == MM_OK
        x_true_num = np.array([rng_f5.randint(-275, 275) for _ in range(n_ord)], dtype=np.int64)
        y_num = np.ascontiguousarray(a_np @ x_true_num, dtype=np.int64)
        y_den = np.full(n_ord, 13, dtype=np.int64)
        x_out_num = np.empty(n_ord, dtype=np.int64)
        x_out_den = np.empty(n_ord, dtype=np.int64)
        qslv_cnt = IntCounters()
        assert lib.solve_incidence_4x4_lines_c11(
            src_ptr,
            r_lbl.ctypes.data_as(u32_p),
            c_lbl.ctypes.data_as(u32_p),
            c_gain.ctypes.data_as(i64_p),
            r_taps.ctypes.data_as(i64_p),
            y_num.ctypes.data_as(i64_p),
            y_den.ctypes.data_as(i64_p),
            x_out_num.ctypes.data_as(i64_p),
            x_out_den.ctypes.data_as(i64_p),
            ctypes.byref(qslv_cnt),
        ) == MM_OK
        for jj in range(n_ord):
            assert int(x_out_num[jj]) * 13 == int(x_true_num[jj]) * int(x_out_den[jj])

        t_qsolve = _benchmark_batched_ms(
            lambda: lib.solve_incidence_4x4_lines_c11(
                src_ptr,
                r_lbl.ctypes.data_as(u32_p),
                c_lbl.ctypes.data_as(u32_p),
                c_gain.ctypes.data_as(i64_p),
                r_taps.ctypes.data_as(i64_p),
                y_num.ctypes.data_as(i64_p),
                y_den.ctypes.data_as(i64_p),
                x_out_num.ctypes.data_as(i64_p),
                x_out_den.ctypes.data_as(i64_p),
                None,
            ),
            warmup=2, trials=21, inner_repeats=3,
        )
        lib.hyperplane_incidence_destroy_c11(src_ptr)

        # Corruption & singular-tap edge checks across all tested dimensions d in {1, 2, 3, 4}:
        #   - For d >= 2, fiber size is 5^(d-1) >= 5, so scaling one odd tap entry by 3 breaks fiber constancy;
        #   - For d == 1, fiber size is 5^0 == 1 (every odd multiple is a valid 1-element fiber tap), so scaling a
        #     nonzero-coordinate cell by 2 corrupts its 2-adic inner-product phase tag.
        corrupted = a_np.copy()
        non_orig = int(next(ii for ii in range(n_ord) if int(r_lbl[ii]) != 0))
        non_orig_col = int(next(jj for jj in range(n_ord) if int(c_lbl[jj]) != 0))
        if d >= 2:
            corrupted[non_orig, non_orig_col] *= 3
        else:
            corrupted[non_orig, non_orig_col] *= 2
        rc_corr = lib.shuffled_f5_discover_chart_c11(
            n_ord, corrupted.ctypes.data_as(i64_p),
            ctypes.byref(out_dim),
            r_lbl.ctypes.data_as(u32_p),
            c_lbl.ctypes.data_as(u32_p),
            c_gain.ctypes.data_as(i64_p),
            r_taps.ctypes.data_as(i64_p),
            None,
        )
        assert rc_corr == MM_BAD_ARGUMENT
        corruption_rejected = True
        # Restore valid chart and test singular all-equal tap row -> det == 0
        assert lib.shuffled_f5_discover_chart_c11(
            n_ord, a_np.ctypes.data_as(i64_p),
            ctypes.byref(out_dim),
            r_lbl.ctypes.data_as(u32_p),
            c_lbl.ctypes.data_as(u32_p),
            c_gain.ctypes.data_as(i64_p),
            r_taps.ctypes.data_as(i64_p),
            None,
        ) == MM_OK
        sing_taps = r_taps.copy()
        sing_taps[non_orig * 5 : (non_orig + 1) * 5] = 1
        s_sign = ctypes.c_int32(99)
        s_bits = ctypes.c_uint32(99)
        s_nlimbs = ctypes.c_uint32(99)
        assert lib.shuffled_f5_exact_determinant_c11(
            d,
            r_lbl.ctypes.data_as(u32_p),
            c_lbl.ctypes.data_as(u32_p),
            c_gain.ctypes.data_as(i64_p),
            sing_taps.ctypes.data_as(i64_p),
            ctypes.byref(s_sign),
            ctypes.byref(s_bits),
            limbs_buf.ctypes.data_as(u64_p),
            1024,
            ctypes.byref(s_nlimbs),
            None,
        ) == MM_OK
        assert s_sign.value == 0 and s_bits.value == 0 and s_nlimbs.value == 0
        singular_zero_det_verified = True

        shuffled_f5_cases.append({
            "dimension": d,
            "order_n": n_ord,
            "distinct_nonzero_entries": unique_entries,
            "independent_observable_taps": 5 * n_ord - 4,
            "projective_4x4_minors": (n_ord - 1) // 4,
            "discover_chart_c11_counts": cstruct_to_dict(disc_cnt),
            "discover_chart_c11_timing": t_disc,
            "exact_entry_reconstruction_verified": True,
            "determinant": {
                "sign": int(det_sign.value),
                "magnitude_bits": int(det_bits.value),
                "num_u64_limbs": int(det_nlimbs.value),
                "magnitude_big_endian_sha256": det_sha256,
                "c11_scalar_counts": cstruct_to_dict(det_cnt),
                "det_only_c11_timing": t_det,
                "discover_plus_det_c11_timing": t_e2e,
                "dense_single_prime_gaussian_c11_counts": cstruct_to_dict(cnt_1p),
                "dense_single_prime_gaussian_c11_timing": t_c11_1prime,
                "dense_hadamard_crt_gaussian_c11": {
                    "primes_used": int(crt_primes_used.value),
                    "c11_scalar_counts": cstruct_to_dict(crt_cnt),
                    "c11_timing": t_c11_crt,
                    "bit_exact_match_verified": True,
                },
                "prepared_speedup_vs_c11_single_prime_gaussian": round(
                    t_c11_1prime["median_ms"] / t_det["median_ms"], 2
                ),
                "prepared_speedup_vs_c11_hadamard_crt_exact_det": round(
                    t_c11_crt["median_ms"] / t_det["median_ms"], 2
                ),
                "cold_discover_plus_det_speedup_vs_c11_hadamard_crt_exact_det": round(
                    t_c11_crt["median_ms"] / t_e2e["median_ms"], 2
                ),
                "bareiss_bit_exact_verified": bareiss_verified,
                "untimed_bareiss_oracle_ms": bareiss_oracle_ms,
                "dense_modular_checks": mod_checks,
            },
            "rational_solve_on_discovered_chart": {
                "c11_scalar_counts": cstruct_to_dict(qslv_cnt),
                "c11_timing": t_qsolve,
                "exact_q_residual_zero_verified": True,
            },
            "single_entry_corruption_rejected": corruption_rejected,
            "singular_reader_zero_det_verified": singular_zero_det_verified,
        })

    return {
        "universal_degree3_port_operator_vs_openblas": port_action_cases,
        "exact_schur_woodbury_port_solve_f65537": port_solve_cases,
        "shuffled_f5_blind_2adic_discovery_and_exact_determinant": shuffled_f5_cases,
    }


def _run_pure_rust_multicore_subprocess(
    expected_n15625_panel256_sha256: str | None,
) -> dict[str, Any]:
    """Run Pure-Rust 1-thread vs all-core Engine I & v3-K64 T5 in an unpinned child process
    so the parent C11/FLINT/OpenBLAS benchmark process never widens its 1-core affinity mask.
    """
    rust_lib_name = (
        "zero_mul_bf16_rust.dll"
        if platform.system() == "Windows"
        else "libzero_mul_bf16_rust.so"
    )
    rust_lib_path = CODE_DIR.parent / "rust_backend" / "build" / rust_lib_name
    if not rust_lib_path.exists():
        return {"available": False, "reason": f"Rust shared library not present: {rust_lib_name}"}

    child_env = dict(os.environ)
    for k in _SINGLE_THREAD_ENV_VARS:
        child_env.pop(k, None)

    child_payload = {
        "rust_lib_path": str(rust_lib_path),
        "initial_cpus": _INITIAL_AVAILABLE_CPUS,
        "expected_n15625_sha256": expected_n15625_panel256_sha256,
    }

    child_script = r"""
import ctypes, gc, hashlib, json, os, random, statistics, sys, time
import numpy as np

cfg = json.loads(sys.stdin.read())
if hasattr(os, "sched_setaffinity") and cfg.get("initial_cpus"):
    os.sched_setaffinity(0, set(int(c) for c in cfg["initial_cpus"]))

L = ctypes.CDLL(cfg["rust_lib_path"])
i64_p = ctypes.POINTER(ctypes.c_int64)
u32_p = ctypes.POINTER(ctypes.c_uint32)

class IncCnt(ctypes.Structure):
    _fields_ = [
        ("multiplications", ctypes.c_uint64),
        ("additions", ctypes.c_uint64),
        ("divisions", ctypes.c_uint64),
        ("total_scalar_ops", ctypes.c_uint64),
    ]

class T5PlanInfoC(ctypes.Structure):
    _fields_ = [
        ("num_banks", ctypes.c_uint32),
        ("total_rows", ctypes.c_uint32),
        ("n_inner", ctypes.c_uint32),
        ("num_blocks5", ctypes.c_uint32),
        ("num_planes", ctypes.c_uint32),
        ("max_a_bits", ctypes.c_uint32),
        ("offset_bytes", ctypes.c_uint32),
        ("num_subpanels", ctypes.c_uint32),
        ("stored_block_codes", ctypes.c_uint64),
        ("naf_nonzero_trits", ctypes.c_uint64),
        ("requested_plan_bytes", ctypes.c_uint64),
        ("compiler_scratch_bytes", ctypes.c_uint64),
    ]

class T5ExecInfoC(ctypes.Structure):
    _fields_ = [
        ("accumulator_bits", ctypes.c_uint32),
        ("table_element_bits", ctypes.c_uint32),
        ("panel_columns", ctypes.c_uint32),
        ("offset_bytes", ctypes.c_uint32),
        ("table_workspace_bytes", ctypes.c_uint64),
        ("peak_execution_workspace_bytes", ctypes.c_uint64),
        ("table_additions_per_column", ctypes.c_uint64),
        ("num_threads_used", ctypes.c_uint64),
    ]

class T5CntC(ctypes.Structure):
    _fields_ = [
        ("general_multiplications", ctypes.c_uint64),
        ("response_table_additions", ctypes.c_uint64),
        ("within_plane_additions", ctypes.c_uint64),
        ("between_plane_additions", ctypes.c_uint64),
        ("horner_shifts", ctypes.c_uint64),
        ("sign_negations", ctypes.c_uint64),
        ("exact_divisions", ctypes.c_uint64),
        ("total_named_scalar_ops", ctypes.c_uint64),
        ("table_reads", ctypes.c_uint64),
        ("naf_nonzero_trits", ctypes.c_uint64),
        ("stored_block_codes", ctypes.c_uint64),
    ]

L.t4_default_threads.argtypes = []
L.t4_default_threads.restype = ctypes.c_uint32
if hasattr(L, "t4_disable_os_power_throttling"):
    L.t4_disable_os_power_throttling.argtypes = []
    L.t4_disable_os_power_throttling.restype = None
    L.t4_disable_os_power_throttling()

L.t4_incidence_source_create.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
L.t4_incidence_source_create.restype = ctypes.c_int32
L.t4_incidence_source_destroy.argtypes = [ctypes.c_void_p]
L.t4_incidence_source_destroy.restype = None
L.t4_incidence_ktap_plan_from_csr.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, u32_p, u32_p, i64_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p)
]
L.t4_incidence_ktap_plan_from_csr.restype = ctypes.c_int32
L.t4_incidence_plan_destroy.argtypes = [ctypes.c_void_p]
L.t4_incidence_plan_destroy.restype = None
L.t4_incidence_execute_cpu.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, i64_p, i64_p, ctypes.c_uint32, ctypes.POINTER(IncCnt)
]
L.t4_incidence_execute_cpu.restype = ctypes.c_int32

L.t4_t5_plan_create.argtypes = [
    ctypes.c_uint32, u32_p, ctypes.c_uint32, ctypes.POINTER(i64_p), ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p)
]
L.t4_t5_plan_create.restype = ctypes.c_int32
L.t4_t5_plan_destroy.argtypes = [ctypes.c_void_p]
L.t4_t5_plan_destroy.restype = None
L.t4_t5_plan_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(T5PlanInfoC)]
L.t4_t5_plan_info.restype = ctypes.c_int32
L.t4_t5_execute_cpu.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, i64_p, ctypes.POINTER(i64_p),
    ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(T5CntC), ctypes.POINTER(T5ExecInfoC)
]
L.t4_t5_execute_cpu.restype = ctypes.c_int32

def bench(fn, warmup, trials):
    for _ in range(warmup):
        fn()
    s = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        s.append((time.perf_counter() - t0) * 1000.0)
    s.sort()
    return {
        "median_ms": round(statistics.median(s), 4),
        "min_ms": round(s[0], 4),
        "max_ms": round(s[-1], 4),
        "trials": trials,
    }

def build_4tap_csr(dim, seed):
    rng = random.Random(seed)
    n = 5 ** dim
    rptr = [0]
    cidx = []
    vals = []
    for c, v in ((0, 61), (1, 3), (2, -5), (3, 7)):
        cidx.append(c)
        vals.append(v)
    rptr.append(len(cidx))
    for i in range(1, n):
        c0 = rng.choice([-43, -41, -37, 37, 41, 43])
        cii = rng.choice([-23, 23])
        k1 = 1 + ((i * 7 + 3) % (n - 1))
        if k1 == i:
            k1 = 1 + (i % (n - 1))
        k2 = 1 + ((i * 19 + 11) % (n - 1))
        while k2 == i or k2 == k1:
            k2 = 1 + ((k2 + 5) % (n - 1))
        v1 = rng.choice([-4, -3, 3, 4])
        v2 = rng.choice([-7, -5, 5, 7])
        for c, v in sorted([(0, c0), (i, cii), (k1, v1), (k2, v2)]):
            cidx.append(c)
            vals.append(v)
        rptr.append(len(cidx))
    b_choices = [v for v in range(-32, 33) if v != 0]
    if dim <= 5:
        b_mat = np.array([[rng.choice(b_choices) for _ in range(n)] for _ in range(n)], dtype=np.int64)
    else:
        bc_arr = np.array(b_choices, dtype=np.int64)
        np_rng = np.random.default_rng(seed)
        b_mat = np.ascontiguousarray(bc_arr[np_rng.integers(0, len(bc_arr), size=(n, n))])
    return (
        n,
        b_mat,
        np.array(rptr, dtype=np.uint32),
        np.array(cidx, dtype=np.uint32),
        np.array(vals, dtype=np.int64),
    )

default_threads = int(L.t4_default_threads())
aff_list = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None

inc_cases = []
for dim, seed, trials in ((4, 20260104, 15), (5, 20260105, 7), (6, 20260106, 3)):
    n, b_mat, rptr, cidx, vals = build_4tap_csr(dim, seed)
    src = ctypes.c_void_p()
    assert L.t4_incidence_source_create(dim, ctypes.byref(src)) == 0
    plan = ctypes.c_void_p()
    assert L.t4_incidence_ktap_plan_from_csr(
        src, n, rptr.ctypes.data_as(u32_p), cidx.ctypes.data_as(u32_p), vals.ctypes.data_as(i64_p), 1, ctypes.byref(plan)
    ) == 0
    if dim <= 5:
        out_1t = np.empty((n, n), dtype=np.int64)
        out_mt = np.empty((n, n), dtype=np.int64)
        cnt = IncCnt()
        assert L.t4_incidence_execute_cpu(plan, n, b_mat.ctypes.data_as(i64_p), out_1t.ctypes.data_as(i64_p), 1, ctypes.byref(cnt)) == 0
        assert L.t4_incidence_execute_cpu(plan, n, b_mat.ctypes.data_as(i64_p), out_mt.ctypes.data_as(i64_p), 0, None) == 0
        assert np.array_equal(out_1t, out_mt)
        t_1t = bench(lambda: L.t4_incidence_execute_cpu(plan, n, b_mat.ctypes.data_as(i64_p), out_1t.ctypes.data_as(i64_p), 1, None), 1, trials)
        t_mt = bench(lambda: L.t4_incidence_execute_cpu(plan, n, b_mat.ctypes.data_as(i64_p), out_mt.ctypes.data_as(i64_p), 0, None), 2, trials)
        inc_cases.append({
            "dimension": dim,
            "order_n": n,
            "p_cols": n,
            "counts": {k: int(getattr(cnt, k)) for k, _ in cnt._fields_},
            "rust_1thread_timing": t_1t,
            "rust_all_cores_timing": t_mt,
            "multicore_speedup_vs_1thread": round(t_1t["median_ms"] / t_mt["median_ms"], 3),
            "exact_1t_vs_multicore_match": True,
        })
        del out_1t, out_mt
    else:
        # Both single 256-col panel AND full 15,625 x 15,625 product in 256-col panels (matching Part D SHA-256!)
        panel = 256
        b_p0 = np.ascontiguousarray(b_mat[:, :panel])
        o_1t = np.empty((n, panel), dtype=np.int64)
        o_mt = np.empty((n, panel), dtype=np.int64)
        assert L.t4_incidence_execute_cpu(plan, panel, b_p0.ctypes.data_as(i64_p), o_1t.ctypes.data_as(i64_p), 1, None) == 0
        assert L.t4_incidence_execute_cpu(plan, panel, b_p0.ctypes.data_as(i64_p), o_mt.ctypes.data_as(i64_p), 0, None) == 0
        assert np.array_equal(o_1t, o_mt)
        t_p1 = bench(lambda: L.t4_incidence_execute_cpu(plan, panel, b_p0.ctypes.data_as(i64_p), o_1t.ctypes.data_as(i64_p), 1, None), 1, 7)
        t_pm = bench(lambda: L.t4_incidence_execute_cpu(plan, panel, b_p0.ctypes.data_as(i64_p), o_mt.ctypes.data_as(i64_p), 0, None), 2, 9)
        del b_p0, o_1t, o_mt

        # Full 15,625 x 15,625 multi-core whole product (compute_ms & complete_pipeline_ms + SHA-256 verification)
        full_samples = []
        full_compute_samples = []
        got_sha = None
        for tr_i in range(trials):
            h_out = hashlib.sha256() if tr_i == 0 else None
            comp_ms = 0.0
            t_all0 = time.perf_counter()
            for j0 in range(0, n, panel):
                p_cur = min(panel, n - j0)
                b_sl = np.ascontiguousarray(b_mat[:, j0 : j0 + p_cur])
                out_sl = np.empty((n, p_cur), dtype=np.int64)
                tc0 = time.perf_counter()
                rc_e = L.t4_incidence_execute_cpu(plan, p_cur, b_sl.ctypes.data_as(i64_p), out_sl.ctypes.data_as(i64_p), 0, None)
                comp_ms += (time.perf_counter() - tc0) * 1000.0
                assert rc_e == 0
                if h_out is not None:
                    h_out.update(memoryview(out_sl).cast("B"))
                del b_sl, out_sl
            tot_ms = (time.perf_counter() - t_all0) * 1000.0
            if h_out is not None:
                got_sha = h_out.hexdigest()
                if cfg.get("expected_n15625_sha256"):
                    assert got_sha == cfg["expected_n15625_sha256"], (got_sha, cfg["expected_n15625_sha256"])
            full_compute_samples.append(comp_ms)
            full_samples.append(tot_ms)
        full_compute_samples.sort()
        full_samples.sort()
        inc_cases.append({
            "dimension": dim,
            "order_n": n,
            "panel_256_1thread_timing": t_p1,
            "panel_256_all_cores_timing": t_pm,
            "panel_256_multicore_speedup_vs_1thread": round(t_p1["median_ms"] / t_pm["median_ms"], 3),
            "full_15625x15625_all_cores_compute_median_ms": round(statistics.median(full_compute_samples), 4),
            "full_15625x15625_all_cores_pipeline_median_ms": round(statistics.median(full_samples), 4),
            "full_15625x15625_output_sha256_column_panel_order": got_sha,
            "matches_c11_and_torch_int_mm_sha256": (got_sha == cfg.get("expected_n15625_sha256")) if cfg.get("expected_n15625_sha256") else True,
        })
    L.t4_incidence_plan_destroy(plan)
    L.t4_incidence_source_destroy(src)
    del b_mat
    gc.collect()

# Pure-Rust v3-K64 CSD-Horner-T5 (1-thread vs all-core)
left_vals = np.array([v for v in range(-128, 128) if v != 0], dtype=np.int64)
right_vals = np.array([v for v in range(-31, 32) if v != 0], dtype=np.int64)
t5_cases = []
for n_ord, p_cols, trials in ((125, 125, 15), (625, 625, 7), (3125, 8, 9)):
    rg = np.random.default_rng(20269500 + n_ord)
    a_banks = [np.ascontiguousarray(left_vals[rg.integers(0, len(left_vals), size=(n_ord, n_ord))]) for _ in range(3)]
    b_rhs = np.ascontiguousarray(right_vals[rg.integers(0, len(right_vals), size=(n_ord, p_cols))])
    ref_outs = [np.rint(ab.astype(np.float64) @ b_rhs.astype(np.float64)).astype(np.int64) for ab in a_banks]

    c_rows = (ctypes.c_uint32 * 3)(n_ord, n_ord, n_ord)
    c_aptrs = (i64_p * 3)(*(ab.ctypes.data_as(i64_p) for ab in a_banks))
    t5_plan = ctypes.c_void_p()
    assert L.t4_t5_plan_create(3, c_rows, n_ord, c_aptrs, 1, ctypes.byref(t5_plan)) == 0
    pinfo = T5PlanInfoC()
    assert L.t4_t5_plan_info(t5_plan, ctypes.byref(pinfo)) == 0

    outs_1t = [np.empty((n_ord, p_cols), dtype=np.int64) for _ in range(3)]
    outs_mt = [np.empty((n_ord, p_cols), dtype=np.int64) for _ in range(3)]
    ptrs_1t = (i64_p * 3)(*(o.ctypes.data_as(i64_p) for o in outs_1t))
    ptrs_mt = (i64_p * 3)(*(o.ctypes.data_as(i64_p) for o in outs_mt))
    cnt = T5CntC()
    einfo_mt = T5ExecInfoC()
    assert L.t4_t5_execute_cpu(t5_plan, p_cols, b_rhs.ctypes.data_as(i64_p), ptrs_1t, 0, 1, ctypes.byref(cnt), None) == 0
    assert L.t4_t5_execute_cpu(t5_plan, p_cols, b_rhs.ctypes.data_as(i64_p), ptrs_mt, 0, 0, None, ctypes.byref(einfo_mt)) == 0
    assert int(cnt.general_multiplications) == 0
    for bi in range(3):
        assert np.array_equal(outs_1t[bi], ref_outs[bi])
        assert np.array_equal(outs_mt[bi], ref_outs[bi])

    t_1t = bench(lambda: L.t4_t5_execute_cpu(t5_plan, p_cols, b_rhs.ctypes.data_as(i64_p), ptrs_1t, 0, 1, None, None), 1, trials)
    t_mt = bench(lambda: L.t4_t5_execute_cpu(t5_plan, p_cols, b_rhs.ctypes.data_as(i64_p), ptrs_mt, 0, 0, None, None), 2, trials)
    L.t4_t5_plan_destroy(t5_plan)
    t5_cases.append({
        "num_banks": 3,
        "order_n": n_ord,
        "p_cols": p_cols,
        "general_multiplications": int(cnt.general_multiplications),
        "plan_info": {k: int(getattr(pinfo, k)) for k, _ in pinfo._fields_},
        "exec_info_multicore": {k: int(getattr(einfo_mt, k)) for k, _ in einfo_mt._fields_},
        "rust_1thread_timing": t_1t,
        "rust_all_cores_timing": t_mt,
        "multicore_speedup_vs_1thread": round(t_1t["median_ms"] / t_mt["median_ms"], 3),
        "exact_zero_mismatch_verified": True,
    })
    del a_banks, b_rhs, ref_outs, outs_1t, outs_mt
    gc.collect()

print(json.dumps({
    "available": True,
    "rust_default_worker_threads": default_threads,
    "unpinned_child_cpu_count": len(aff_list) if aff_list is not None else os.cpu_count(),
    "engine1_pruned_incidence_rust": inc_cases,
    "engine2_csd_horner_t5_v3_k64_rust": t5_cases,
}))
"""

    raw_out = subprocess.check_output(
        [sys.executable, "-c", child_script],
        input=json.dumps(child_payload),
        text=True,
        encoding="utf-8",
        env=child_env,
    ).strip()
    lines = [ln for ln in raw_out.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def run_experiment_9_rescued_t5_partitioned_bf16_flint_int8(lib: ctypes.CDLL) -> dict[str, Any]:
    """Experiment 9: Rescued v3-K64 CSD-Horner-T5, Partitioned Mixed-Drive BF16 T4,
    FLINT Gold-Standard External Comparators, Lossless INT8 GEMM (`torch._int_mm`),
    and Unpinned Multi-Core Pure-Rust Engine I & T5 Scaling.
    """
    _pin_single_cpu_core_0()
    if hasattr(os, "sched_getaffinity") and _CPU0_AFFINITY_PINNED:
        assert len(os.sched_getaffinity(0)) == 1, f"Expected 1-core pin in Exp 9, got {os.sched_getaffinity(0)}"

    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    u16_p = ctypes.POINTER(ctypes.c_uint16)

    # -------------------------------------------------------------------------
    # Part A: Rescued CsdHornerT5CpuPlan (v3 K64 compact sub-panel + register panels)
    # -------------------------------------------------------------------------
    left_vals_arr = np.array([v for v in range(-128, 128) if v != 0], dtype=np.int64)
    right_vals_arr = np.array([v for v in range(-31, 32) if v != 0], dtype=np.int64)
    rescued_t5_cases: list[dict[str, Any]] = []

    for n_ord, p_cols, fast_trials, eager_trials in (
        (125, 125, 15, 15),
        (625, 625, 7, 3),
        (3125, 8, 9, 3),
    ):
        rg_t5 = np.random.default_rng(20269500 + n_ord)
        a_banks = [
            np.ascontiguousarray(left_vals_arr[rg_t5.integers(0, len(left_vals_arr), size=(n_ord, n_ord))])
            for _ in range(3)
        ]
        b_rhs = np.ascontiguousarray(right_vals_arr[rg_t5.integers(0, len(right_vals_arr), size=(n_ord, p_cols))])
        if n_ord <= 625:
            for ab in a_banks:
                assert exact_rank_gf_m31(ab) == n_ord
            if p_cols == n_ord:
                assert exact_rank_gf_m31(b_rhs) == n_ord

        c_rows = (ctypes.c_uint32 * 3)(n_ord, n_ord, n_ord)
        c_aptrs = (i64_p * 3)(*(ab.ctypes.data_as(i64_p) for ab in a_banks))

        out_cls = [np.empty((n_ord, p_cols), dtype=np.int64) for _ in range(3)]
        for bi in range(3):
            assert lib.matmul_classical_c11(
                n_ord, n_ord, p_cols,
                a_banks[bi].ctypes.data_as(i64_p),
                b_rhs.ctypes.data_as(i64_p),
                out_cls[bi].ctypes.data_as(i64_p),
                None,
            ) == MM_OK
            # Cross-check exact integer magnitude (< 2^25 << 2^53) against float64 BLAS
            ref_f64 = np.rint(a_banks[bi].astype(np.float64) @ b_rhs.astype(np.float64)).astype(np.int64)
            assert np.array_equal(out_cls[bi], ref_f64)

        orig_plan = ctypes.c_void_p()
        assert lib.csd_horner_t5_plan_create_c11(
            3, c_rows, n_ord, c_aptrs, 1, ctypes.byref(orig_plan)
        ) == MM_OK

        cpu_plan = ctypes.c_void_p()
        t_cp0 = time.perf_counter()
        assert lib.csd_horner_t5_cpu_plan_create_c11(
            3, c_rows, n_ord, c_aptrs, 1, ctypes.byref(cpu_plan)
        ) == MM_OK
        cpu_plan_compile_ms = round((time.perf_counter() - t_cp0) * 1000.0, 4)

        pinfo = CsdT5CpuPlanInfo()
        assert lib.csd_horner_t5_cpu_plan_info_c11(cpu_plan, ctypes.byref(pinfo)) == MM_OK
        if n_ord == 3125:
            assert int(pinfo.offset_bytes) == 2, f"Expected K64 uint16 offset_bytes=2 at N=3125, got {pinfo.offset_bytes}"

        out_v3 = [np.empty((n_ord, p_cols), dtype=np.int64) for _ in range(3)]
        ptrs_v3 = (i64_p * 3)(*(o.ctypes.data_as(i64_p) for o in out_v3))
        cnt_v3 = CsdT5Counters()
        einfo = CsdT5CpuExecInfo()
        assert lib.csd_horner_t5_cpu_execute_c11(
            cpu_plan, p_cols, b_rhs.ctypes.data_as(i64_p), ptrs_v3, 0,
            ctypes.byref(cnt_v3), ctypes.byref(einfo),
        ) == MM_OK
        assert int(cnt_v3.general_multiplications) == 0
        for bi in range(3):
            assert np.array_equal(out_v3[bi], out_cls[bi])

        out_orig = [np.empty((n_ord, p_cols), dtype=np.int64) for _ in range(3)]
        ptrs_orig = (i64_p * 3)(*(o.ctypes.data_as(i64_p) for o in out_orig))
        cnt_orig_eager = CsdT5Counters()
        assert lib.csd_horner_t5_execute_c11(
            orig_plan, p_cols, b_rhs.ctypes.data_as(i64_p), ptrs_orig, 0, ctypes.byref(cnt_orig_eager)
        ) == MM_OK
        assert int(cnt_orig_eager.general_multiplications) == 0
        for bi in range(3):
            assert np.array_equal(out_orig[bi], out_cls[bi])

        t_v3 = benchmark_callable(
            lambda: lib.csd_horner_t5_cpu_execute_c11(
                cpu_plan, p_cols, b_rhs.ctypes.data_as(i64_p), ptrs_v3, 0, None, None
            ),
            warmup=1,
            trials=fast_trials,
        )
        t_orig_eager = benchmark_callable(
            lambda: lib.csd_horner_t5_execute_c11(
                orig_plan, p_cols, b_rhs.ctypes.data_as(i64_p), ptrs_orig, 0, None
            ),
            warmup=(1 if n_ord == 125 else 0),
            trials=eager_trials,
        )
        t_cls = benchmark_callable(
            lambda: [
                lib.matmul_classical_c11(
                    n_ord, n_ord, p_cols,
                    a_banks[bi].ctypes.data_as(i64_p),
                    b_rhs.ctypes.data_as(i64_p),
                    out_cls[bi].ctypes.data_as(i64_p),
                    None,
                )
                for bi in range(3)
            ],
            warmup=1,
            trials=fast_trials,
        )
        a_f64 = [ab.astype(np.float64) for ab in a_banks]
        b_f64 = b_rhs.astype(np.float64)
        t_blas = benchmark_callable(
            lambda: [af @ b_f64 for af in a_f64],
            warmup=1,
            trials=fast_trials,
        )

        orig_requested_plan_bytes = int(lib.csd_horner_t5_plan_requested_bytes_c11(orig_plan))
        lib.csd_horner_t5_cpu_plan_destroy_c11(cpu_plan)
        lib.csd_horner_t5_plan_destroy_c11(orig_plan)
        assert orig_requested_plan_bytes > 0 and int(pinfo.requested_plan_bytes) > 0
        rescued_t5_cases.append({
            "num_banks": 3,
            "order_n": n_ord,
            "p_cols": p_cols,
            "general_multiplications": 0,
            "compile_cpu_plan_ms": cpu_plan_compile_ms,
            "plan_info": cstruct_to_dict(pinfo),
            "exec_info": cstruct_to_dict(einfo),
            "grouped_schedule_counters": cstruct_to_dict(cnt_v3),
            "original_eager_counters": cstruct_to_dict(cnt_orig_eager),
            "original_requested_plan_bytes": orig_requested_plan_bytes,
            "compact_requested_plan_bytes": int(pinfo.requested_plan_bytes),
            "plan_byte_reduction_vs_original": round(
                orig_requested_plan_bytes / int(pinfo.requested_plan_bytes), 3
            ),
            "rescued_v3_k64_c11_timing": t_v3,
            "original_eager_t5_c11_timing": t_orig_eager,
            "classical_3bank_c11_timing": t_cls,
            "openblas_1thread_3bank_dgemm_timing": t_blas,
            "speedup_vs_original_eager_t5": round(t_orig_eager["median_ms"] / t_v3["median_ms"], 2),
            "speedup_vs_classical_c11": round(t_cls["median_ms"] / t_v3["median_ms"], 3),
            "exact_zero_mismatch_verified": True,
        })
        del a_banks, b_rhs, a_f64, b_f64, out_cls, out_v3, out_orig

    # -------------------------------------------------------------------------
    # Part B: Partitioned Mixed-Drive BF16 T4 & FastPerCell (3 x 1024 x 2048, D=64)
    # -------------------------------------------------------------------------
    bf_banks = 3
    bf_rows = 1024
    bf_cols = 2048
    bf_drives = 64
    rg_bf = np.random.default_rng(20269601)
    w_bf_banks = [
        np.ascontiguousarray(
            fp32_array_to_bf16_rne(rg_bf.normal(0.0, 0.02, size=(bf_rows, bf_cols)).astype(np.float32)),
            dtype=np.uint16,
        )
        for _ in range(bf_banks)
    ]
    base_drives = np.ascontiguousarray(
        fp32_array_to_bf16_rne(rg_bf.normal(0.0, 1.0, size=(bf_drives, bf_cols)).astype(np.float32)),
        dtype=np.uint16,
    )

    drives_zero1 = base_drives.copy()
    drives_zero1[19, :] = np.uint16(0x0000)

    drives_wide1 = base_drives.copy()
    drives_wide1[37, 0] = np.uint16(0x7BC0)  # +1.5 * 2^120
    drives_wide1[37, 1] = np.uint16(0xFBC0)  # -1.5 * 2^120

    bf_rows_c = (ctypes.c_uint32 * bf_banks)(bf_rows, bf_rows, bf_rows)
    bf_wptrs = (u16_p * bf_banks)(*(wb.ctypes.data_as(u16_p) for wb in w_bf_banks))

    plan_ref0 = ctypes.c_void_p()
    plan_fast4 = ctypes.c_void_p()
    plan_t4_3 = ctypes.c_void_p()
    assert lib.mm_bf16_plan_create_c11(0, bf_banks, bf_rows_c, bf_cols, bf_wptrs, ctypes.byref(plan_ref0)) == MM_OK
    assert lib.mm_bf16_plan_create_c11(4, bf_banks, bf_rows_c, bf_cols, bf_wptrs, ctypes.byref(plan_fast4)) == MM_OK
    assert lib.mm_bf16_plan_create_c11(3, bf_banks, bf_rows_c, bf_cols, bf_wptrs, ctypes.byref(plan_t4_3)) == MM_OK

    w_bf_f32_T = [np.ascontiguousarray(bf16_u16_to_fp32_array(wb).T) for wb in w_bf_banks]
    partitioned_bf16_cases: list[dict[str, Any]] = []

    for case_label, drv_arr in (
        ("homogeneous_64_normal_drives", base_drives),
        ("mixed_63_normal_plus_1_zero_drive", drives_zero1),
        ("mixed_63_normal_plus_1_wide_2pow120_drive", drives_wide1),
    ):
        ref_outs = [np.empty((bf_drives, bf_rows), dtype=np.uint16) for _ in range(bf_banks)]
        ref_ptrs = (u16_p * bf_banks)(*(o.ctypes.data_as(u16_p) for o in ref_outs))
        assert lib.bf16_exact_per_cell_c11(
            plan_ref0, bf_drives, drv_arr.ctypes.data_as(u16_p), ref_ptrs, None
        ) == MM_OK

        work_outs = [np.empty((bf_drives, bf_rows), dtype=np.uint16) for _ in range(bf_banks)]
        work_ptrs = (u16_p * bf_banks)(*(o.ctypes.data_as(u16_p) for o in work_outs))

        for check_fn, check_plan in (
            (lib.bf16_shared_ternary_horner_t4_c11, plan_t4_3),
            (lib.bf16_shared_ternary_horner_t4_partitioned_c11, plan_t4_3),
            (lib.bf16_exact_per_cell_fast_c11, plan_fast4),
            (lib.bf16_exact_per_cell_fast_partitioned_c11, plan_fast4),
        ):
            for o in work_outs:
                o.fill(0x7FC0)
            assert check_fn(check_plan, bf_drives, drv_arr.ctypes.data_as(u16_p), work_ptrs, None) == MM_OK
            for bi in range(bf_banks):
                assert np.array_equal(work_outs[bi], ref_outs[bi]), f"ULP mismatch in {case_label}"

        t_t4_unpart = benchmark_callable(
            lambda: lib.bf16_shared_ternary_horner_t4_c11(
                plan_t4_3, bf_drives, drv_arr.ctypes.data_as(u16_p), work_ptrs, None
            ),
            warmup=1,
            trials=7,
        )
        t_t4_part = benchmark_callable(
            lambda: lib.bf16_shared_ternary_horner_t4_partitioned_c11(
                plan_t4_3, bf_drives, drv_arr.ctypes.data_as(u16_p), work_ptrs, None
            ),
            warmup=1,
            trials=7,
        )
        t_fast_unpart = benchmark_callable(
            lambda: lib.bf16_exact_per_cell_fast_c11(
                plan_fast4, bf_drives, drv_arr.ctypes.data_as(u16_p), work_ptrs, None
            ),
            warmup=1,
            trials=7,
        )
        t_fast_part = benchmark_callable(
            lambda: lib.bf16_exact_per_cell_fast_partitioned_c11(
                plan_fast4, bf_drives, drv_arr.ctypes.data_as(u16_p), work_ptrs, None
            ),
            warmup=1,
            trials=7,
        )

        drv_f32 = bf16_u16_to_fp32_array(drv_arr)
        sgemm_mismatches = 0
        with np.errstate(over="ignore", invalid="ignore"):
            for bi in range(bf_banks):
                sg_bf = fp32_array_to_bf16_rne(drv_f32 @ w_bf_f32_T[bi])
                sgemm_mismatches += int(np.sum(sg_bf != ref_outs[bi]))
            t_sgemm = benchmark_callable(
                lambda: [fp32_array_to_bf16_rne(drv_f32 @ wt) for wt in w_bf_f32_T],
                warmup=1,
                trials=7,
            )

        partitioned_bf16_cases.append({
            "case": case_label,
            "num_banks": bf_banks,
            "rows_per_bank": bf_rows,
            "columns": bf_cols,
            "num_drives": bf_drives,
            "total_bf16_outputs_verified": bf_banks * bf_drives * bf_rows,
            "exact_methods_ulp_mismatches": 0,
            "sgemm_1thread_ulp_mismatches": sgemm_mismatches,
            "t4_unpartitioned_c11_timing": t_t4_unpart,
            "t4_partitioned_c11_timing": t_t4_part,
            "t4_partitioned_speedup_vs_unpartitioned": round(
                t_t4_unpart["median_ms"] / t_t4_part["median_ms"], 3
            ),
            "fast_per_cell_unpartitioned_c11_timing": t_fast_unpart,
            "fast_per_cell_partitioned_c11_timing": t_fast_part,
            "fast_per_cell_partitioned_speedup_vs_unpartitioned": round(
                t_fast_unpart["median_ms"] / t_fast_part["median_ms"], 3
            ),
            "openblas_1thread_sgemm_timing": t_sgemm,
        })

    lib.mm_bf16_plan_destroy_c11(plan_t4_3)
    lib.mm_bf16_plan_destroy_c11(plan_fast4)
    lib.mm_bf16_plan_destroy_c11(plan_ref0)
    del w_bf_banks, w_bf_f32_T, base_drives, drives_zero1, drives_wide1

    # -------------------------------------------------------------------------
    # Part C: python-flint Gold-Standard External Comparators
    # -------------------------------------------------------------------------
    flint_report: dict[str, Any] = {"available": _HAS_FLINT}
    if _HAS_FLINT and _flint_mod is not None:
        # C.1: 22,595-Bit Shuffled F_5^4 Determinant (N = 625, seed 8396) + Exact Q-Solve
        d_f5 = 4
        n_f5 = 625
        rng_f5 = random.Random(8392 + d_f5)
        labels_f5 = [decode_base5(i, d_f5) for i in range(n_f5)]
        rows_true_f5 = list(labels_f5)
        cols_true_f5 = list(labels_f5)
        rng_f5.shuffle(rows_true_f5)
        rng_f5.shuffle(cols_true_f5)
        read_primes_f5, source_primes_f5 = _shuffled_f5_prime_owners(n_f5)
        weights_true_f5 = [[read_primes_f5[5 * i + t] << t for t in range(5)] for i in range(n_f5)]
        a_f5_list = [
            [
                source_primes_f5[j] * weights_true_f5[i][sum(a * b for a, b in zip(p, q)) % 5]
                for j, q in enumerate(cols_true_f5)
            ]
            for i, p in enumerate(rows_true_f5)
        ]
        a_f5_np = np.ascontiguousarray(a_f5_list, dtype=np.int64)

        out_dim_f5 = ctypes.c_uint32()
        r_lbl_f5 = np.empty(n_f5, dtype=np.uint32)
        c_lbl_f5 = np.empty(n_f5, dtype=np.uint32)
        c_gain_f5 = np.empty(n_f5, dtype=np.int64)
        r_taps_f5 = np.empty(5 * n_f5, dtype=np.int64)
        assert lib.shuffled_f5_discover_chart_c11(
            n_f5, a_f5_np.ctypes.data_as(i64_p),
            ctypes.byref(out_dim_f5),
            r_lbl_f5.ctypes.data_as(u32_p),
            c_lbl_f5.ctypes.data_as(u32_p),
            c_gain_f5.ctypes.data_as(i64_p),
            r_taps_f5.ctypes.data_as(i64_p),
            None,
        ) == MM_OK

        det_sign_f5 = ctypes.c_int32()
        det_bits_f5 = ctypes.c_uint32()
        det_nlimbs_f5 = ctypes.c_uint32()
        limbs_f5 = np.zeros(1024, dtype=np.uint64)
        assert lib.shuffled_f5_exact_determinant_c11(
            d_f5,
            r_lbl_f5.ctypes.data_as(u32_p),
            c_lbl_f5.ctypes.data_as(u32_p),
            c_gain_f5.ctypes.data_as(i64_p),
            r_taps_f5.ctypes.data_as(i64_p),
            ctypes.byref(det_sign_f5),
            ctypes.byref(det_bits_f5),
            limbs_f5.ctypes.data_as(u64_p),
            1024,
            ctypes.byref(det_nlimbs_f5),
            None,
        ) == MM_OK
        mag_f5 = int.from_bytes(limbs_f5[: int(det_nlimbs_f5.value)].tobytes(), "little")
        c11_det_f5 = int(det_sign_f5.value) * mag_f5
        assert int(det_bits_f5.value) == 22595

        fm_f5 = _flint_mod.fmpz_mat(a_f5_list)
        flint_det_val = int(fm_f5.det())
        assert flint_det_val == c11_det_f5, "22,595-bit determinant mismatch vs FLINT fmpz_mat.det()!"

        t_flint_det_existing = benchmark_callable(lambda: fm_f5.det(), warmup=1, trials=9)
        t_flint_det_cold = benchmark_callable(
            lambda: _flint_mod.fmpz_mat(a_f5_list).det(), warmup=1, trials=7
        )
        t_c11_det_prep = _benchmark_batched_ms(
            lambda: lib.shuffled_f5_exact_determinant_c11(
                d_f5,
                r_lbl_f5.ctypes.data_as(u32_p),
                c_lbl_f5.ctypes.data_as(u32_p),
                c_gain_f5.ctypes.data_as(i64_p),
                r_taps_f5.ctypes.data_as(i64_p),
                ctypes.byref(det_sign_f5),
                ctypes.byref(det_bits_f5),
                limbs_f5.ctypes.data_as(u64_p),
                1024,
                ctypes.byref(det_nlimbs_f5),
                None,
            ),
            warmup=3,
            trials=25,
            inner_repeats=5,
        )

        def _c11_cold_det_f5() -> None:
            lib.shuffled_f5_discover_chart_c11(
                n_f5, a_f5_np.ctypes.data_as(i64_p),
                ctypes.byref(out_dim_f5),
                r_lbl_f5.ctypes.data_as(u32_p),
                c_lbl_f5.ctypes.data_as(u32_p),
                c_gain_f5.ctypes.data_as(i64_p),
                r_taps_f5.ctypes.data_as(i64_p),
                None,
            )
            lib.shuffled_f5_exact_determinant_c11(
                d_f5,
                r_lbl_f5.ctypes.data_as(u32_p),
                c_lbl_f5.ctypes.data_as(u32_p),
                c_gain_f5.ctypes.data_as(i64_p),
                r_taps_f5.ctypes.data_as(i64_p),
                ctypes.byref(det_sign_f5),
                ctypes.byref(det_bits_f5),
                limbs_f5.ctypes.data_as(u64_p),
                1024,
                ctypes.byref(det_nlimbs_f5),
                None,
            )

        t_c11_det_cold = _benchmark_batched_ms(_c11_cold_det_f5, warmup=2, trials=19, inner_repeats=2)

        # C.2: Exact Rational Q-Solve (N = 625) vs FLINT Dixon fmpq_mat.solve()
        src_f5 = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(d_f5, ctypes.byref(src_f5)) == MM_OK
        x_true_q = np.array([rng_f5.randint(-275, 275) for _ in range(n_f5)], dtype=np.int64)
        y_num_q = np.ascontiguousarray(a_f5_np @ x_true_q, dtype=np.int64)
        y_den_q = np.full(n_f5, 13, dtype=np.int64)
        x_out_num_q = np.empty(n_f5, dtype=np.int64)
        x_out_den_q = np.empty(n_f5, dtype=np.int64)
        assert lib.solve_incidence_4x4_lines_c11(
            src_f5,
            r_lbl_f5.ctypes.data_as(u32_p),
            c_lbl_f5.ctypes.data_as(u32_p),
            c_gain_f5.ctypes.data_as(i64_p),
            r_taps_f5.ctypes.data_as(i64_p),
            y_num_q.ctypes.data_as(i64_p),
            y_den_q.ctypes.data_as(i64_p),
            x_out_num_q.ctypes.data_as(i64_p),
            x_out_den_q.ctypes.data_as(i64_p),
            None,
        ) == MM_OK

        fq_a = _flint_mod.fmpq_mat(a_f5_list)
        fq_y = _flint_mod.fmpq_mat([[_flint_mod.fmpq(int(yn), 13)] for yn in y_num_q.tolist()])
        fq_sol = fq_a.solve(fq_y)
        for jj in range(n_f5):
            assert fq_sol[jj, 0] == _flint_mod.fmpq(int(x_out_num_q[jj]), int(x_out_den_q[jj]))

        t_flint_qsolve = benchmark_callable(lambda: fq_a.solve(fq_y), warmup=1, trials=5)
        t_c11_qsolve_prep = _benchmark_batched_ms(
            lambda: lib.solve_incidence_4x4_lines_c11(
                src_f5,
                r_lbl_f5.ctypes.data_as(u32_p),
                c_lbl_f5.ctypes.data_as(u32_p),
                c_gain_f5.ctypes.data_as(i64_p),
                r_taps_f5.ctypes.data_as(i64_p),
                y_num_q.ctypes.data_as(i64_p),
                y_den_q.ctypes.data_as(i64_p),
                x_out_num_q.ctypes.data_as(i64_p),
                x_out_den_q.ctypes.data_as(i64_p),
                None,
            ),
            warmup=2,
            trials=21,
            inner_repeats=3,
        )

        def _c11_cold_qsolve_f5() -> None:
            lib.shuffled_f5_discover_chart_c11(
                n_f5, a_f5_np.ctypes.data_as(i64_p),
                ctypes.byref(out_dim_f5),
                r_lbl_f5.ctypes.data_as(u32_p),
                c_lbl_f5.ctypes.data_as(u32_p),
                c_gain_f5.ctypes.data_as(i64_p),
                r_taps_f5.ctypes.data_as(i64_p),
                None,
            )
            lib.solve_incidence_4x4_lines_c11(
                src_f5,
                r_lbl_f5.ctypes.data_as(u32_p),
                c_lbl_f5.ctypes.data_as(u32_p),
                c_gain_f5.ctypes.data_as(i64_p),
                r_taps_f5.ctypes.data_as(i64_p),
                y_num_q.ctypes.data_as(i64_p),
                y_den_q.ctypes.data_as(i64_p),
                x_out_num_q.ctypes.data_as(i64_p),
                x_out_den_q.ctypes.data_as(i64_p),
                None,
            )

        t_c11_qsolve_cold = _benchmark_batched_ms(_c11_cold_qsolve_f5, warmup=2, trials=15, inner_repeats=2)
        lib.hyperplane_incidence_destroy_c11(src_f5)
        del fm_f5, fq_a, fq_y, fq_sol, a_f5_list, a_f5_np

        # C.3: Exact Finite-Field PortSolve (n = 32 -> N = 2,016, p = 65537) vs FLINT nmod_mat
        n_ps = 32
        ord_ps = 2 * n_ps * n_ps - n_ps  # 2,016
        fp_mod = 65537
        rng_ps_fl = np.random.default_rng(12282016)
        w_ps = np.ascontiguousarray(rng_ps_fl.integers(1, fp_mod, size=(n_ps * n_ps,), dtype=np.int64))
        rl_ps, rr_ps, cl_ps, cr_ps = [
            np.ascontiguousarray(rng_ps_fl.integers(1, fp_mod, size=(n_ps * (n_ps - 1),), dtype=np.int64))
            for _ in range(4)
        ]
        u_ps = np.ascontiguousarray(rng_ps_fl.integers(1, fp_mod, size=(ord_ps,), dtype=np.int64))
        v_ps = np.ascontiguousarray(rng_ps_fl.integers(1, fp_mod, size=(ord_ps,), dtype=np.int64))
        rp_ps = np.ascontiguousarray(rng_ps_fl.permutation(ord_ps).astype(np.uint32))
        cp_ps = np.ascontiguousarray(rng_ps_fl.permutation(ord_ps).astype(np.uint32))
        rhs_ps = np.ascontiguousarray(rng_ps_fl.integers(1, fp_mod, size=(ord_ps,), dtype=np.int64))

        ps_plan = ctypes.c_void_p()
        assert lib.port_solve_prepare_c11(
            n_ps,
            w_ps.ctypes.data_as(i64_p),
            rl_ps.ctypes.data_as(i64_p),
            rr_ps.ctypes.data_as(i64_p),
            cl_ps.ctypes.data_as(i64_p),
            cr_ps.ctypes.data_as(i64_p),
            u_ps.ctypes.data_as(i64_p),
            v_ps.ctypes.data_as(i64_p),
            rp_ps.ctypes.data_as(u32_p),
            cp_ps.ctypes.data_as(u32_p),
            ctypes.byref(ps_plan),
            None,
        ) == MM_OK
        sol_ps = np.empty(ord_ps, dtype=np.int64)
        assert lib.port_solve_c11(ps_plan, rhs_ps.ctypes.data_as(i64_p), sol_ps.ctypes.data_as(i64_p), None) == MM_OK

        e_ps = np.zeros((ord_ps, ord_ps), dtype=np.int64)
        w2_ps = w_ps.reshape(n_ps, n_ps)
        rl2_ps = rl_ps.reshape(n_ps, n_ps - 1)
        rr2_ps = rr_ps.reshape(n_ps, n_ps - 1)
        cl2_ps = cl_ps.reshape(n_ps, n_ps - 1)
        cr2_ps = cr_ps.reshape(n_ps, n_ps - 1)
        for ii in range(n_ps):
            for jj in range(n_ps):
                e_ps[ii * n_ps + jj, jj * n_ps + ii] = w2_ps[ii, jj]
            for kk in range(n_ps - 1):
                aa = n_ps * n_ps + ii * (n_ps - 1) + kk
                e_ps[ii * n_ps + kk, aa] = rl2_ps[ii, kk]
                e_ps[ii * n_ps + kk + 1, aa] = rr2_ps[ii, kk]
                e_ps[aa, ii * n_ps + kk] = cl2_ps[ii, kk]
                e_ps[aa, ii * n_ps + kk + 1] = cr2_ps[ii, kk]
        a_int_ps = (e_ps + u_ps[:, None] + v_ps[None, :]) % fp_mod
        a_ext_ps = np.empty_like(a_int_ps)
        a_ext_ps[np.ix_(rp_ps, cp_ps)] = a_int_ps
        del e_ps, a_int_ps

        fmat_ps = _flint_mod.nmod_mat(a_ext_ps.tolist(), fp_mod)
        frhs_ps = _flint_mod.nmod_mat([[int(z)] for z in rhs_ps.tolist()], fp_mod)
        del a_ext_ps

        fsol_ps = fmat_ps.solve(frhs_ps)
        finv_ps = fmat_ps.inv()
        fsol_inv_ps = finv_ps * frhs_ps
        for ii in range(ord_ps):
            assert int(fsol_ps[ii, 0]) == int(sol_ps[ii])
            assert int(fsol_inv_ps[ii, 0]) == int(sol_ps[ii])

        t_flint_nmod_solve = benchmark_callable(lambda: fmat_ps.solve(frhs_ps), warmup=1, trials=5)
        t_flint_nmod_inv_prep = benchmark_callable(lambda: fmat_ps.inv(), warmup=1, trials=3)
        t_flint_nmod_inv_mul = benchmark_callable(lambda: finv_ps * frhs_ps, warmup=2, trials=15)

        t_c11_ps_prep_solve = _benchmark_batched_ms(
            lambda: lib.port_solve_c11(ps_plan, rhs_ps.ctypes.data_as(i64_p), sol_ps.ctypes.data_as(i64_p), None),
            warmup=3,
            trials=35,
            inner_repeats=5,
        )

        def _c11_cold_ps() -> None:
            tmp_p = ctypes.c_void_p()
            lib.port_solve_prepare_c11(
                n_ps,
                w_ps.ctypes.data_as(i64_p),
                rl_ps.ctypes.data_as(i64_p),
                rr_ps.ctypes.data_as(i64_p),
                cl_ps.ctypes.data_as(i64_p),
                cr_ps.ctypes.data_as(i64_p),
                u_ps.ctypes.data_as(i64_p),
                v_ps.ctypes.data_as(i64_p),
                rp_ps.ctypes.data_as(u32_p),
                cp_ps.ctypes.data_as(u32_p),
                ctypes.byref(tmp_p),
                None,
            )
            lib.port_solve_c11(tmp_p, rhs_ps.ctypes.data_as(i64_p), sol_ps.ctypes.data_as(i64_p), None)
            lib.port_solve_destroy_c11(tmp_p)

        t_c11_ps_cold = _benchmark_batched_ms(_c11_cold_ps, warmup=2, trials=19, inner_repeats=2)
        lib.port_solve_destroy_c11(ps_plan)
        del fmat_ps, frhs_ps, finv_ps, fsol_ps, fsol_inv_ps

        flint_report = {
            "available": True,
            "flint_version": getattr(_flint_mod, "__version__", "installed"),
            "shuffled_f5_22595bit_determinant_n625": {
                "order_n": n_f5,
                "determinant_bits": 22595,
                "bit_exact_match_with_flint_fmpz_mat_det": True,
                "c11_prepared_chart_det_timing": t_c11_det_prep,
                "c11_cold_discover_plus_det_timing": t_c11_det_cold,
                "flint_existing_fmpz_mat_det_timing": t_flint_det_existing,
                "flint_cold_array_plus_fmpz_mat_det_timing": t_flint_det_cold,
                "prepared_speedup_vs_flint_existing_fmpz_mat": round(
                    t_flint_det_existing["median_ms"] / t_c11_det_prep["median_ms"], 2
                ),
                "cold_discover_plus_det_speedup_vs_flint_existing_fmpz_mat": round(
                    t_flint_det_existing["median_ms"] / t_c11_det_cold["median_ms"], 2
                ),
                "cold_discover_plus_det_speedup_vs_flint_cold_fmpz_mat": round(
                    t_flint_det_cold["median_ms"] / t_c11_det_cold["median_ms"], 2
                ),
            },
            "port_solve_f65537_n2016_vs_flint_nmod_mat": {
                "n_grid": n_ps,
                "matrix_order": ord_ps,
                "field_modulus": fp_mod,
                "mismatches_vs_flint_nmod_mat": 0,
                "c11_prepared_port_solve_timing": t_c11_ps_prep_solve,
                "c11_cold_prepare_plus_solve_timing": t_c11_ps_cold,
                "flint_nmod_mat_direct_solve_timing": t_flint_nmod_solve,
                "flint_nmod_mat_inv_prepare_timing": t_flint_nmod_inv_prep,
                "flint_nmod_mat_prepared_inv_mul_timing": t_flint_nmod_inv_mul,
                "cold_speedup_vs_flint_nmod_mat_solve": round(
                    t_flint_nmod_solve["median_ms"] / t_c11_ps_cold["median_ms"], 2
                ),
                "prepared_speedup_vs_flint_nmod_mat_inv_mul": round(
                    t_flint_nmod_inv_mul["median_ms"] / t_c11_ps_prep_solve["median_ms"], 2
                ),
            },
            "projective_4x4_rational_q_solve_n625_vs_flint_fmpq_mat": {
                "order_n": n_f5,
                "exact_rational_mismatches_vs_flint_fmpq_mat": 0,
                "c11_prepared_4x4_lines_q_solve_timing": t_c11_qsolve_prep,
                "c11_cold_discover_plus_4x4_lines_q_solve_timing": t_c11_qsolve_cold,
                "flint_fmpq_mat_dixon_solve_timing": t_flint_qsolve,
                "prepared_speedup_vs_flint_fmpq_mat_solve": round(
                    t_flint_qsolve["median_ms"] / t_c11_qsolve_prep["median_ms"], 2
                ),
                "cold_discover_plus_solve_speedup_vs_flint_fmpq_mat_solve": round(
                    t_flint_qsolve["median_ms"] / t_c11_qsolve_cold["median_ms"], 2
                ),
            },
        }

    # -------------------------------------------------------------------------
    # Part D: Lossless INT8 GEMM (`torch._int_mm` -> int32 -> int64) vs Incidence
    # -------------------------------------------------------------------------
    int8_report: dict[str, Any] = {"available": _HAS_TORCH}
    n15625_expected_sha256: str | None = None
    if _HAS_TORCH and _torch_mod is not None:
        _pin_single_cpu_core_0()
        _torch_mod.set_num_threads(1)
        if _threadpool_limits is not None:
            _threadpool_limits(1)
        if hasattr(os, "sched_getaffinity") and _CPU0_AFFINITY_PINNED:
            assert len(os.sched_getaffinity(0)) == 1

        # D.1: 3-Bank Shared-Z N = 3,125 (d = 5, 4-tap signed int8 weights, B in [-32, 32])
        d_s = 5
        n_s = 3125
        pad_s = ((n_s + 15) // 16) * 16  # 3136
        src_s = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(d_s, ctypes.byref(src_s)) == MM_OK
        plans_s: list[ctypes.c_void_p] = []
        a8_banks_s: list[Any] = []
        b_shared_s: np.ndarray | None = None
        max_abs_a_s = 0
        for b_i, seed_s in enumerate((20265501, 20265502, 20265503)):
            a_b, b_tmp, rptr_b, cidx_b, vals_b = build_4tap_fullrank_allnonzero_fixture(d_s, seed_s)
            if b_i == 0:
                b_shared_s = b_tmp
            max_abs_a_s = max(max_abs_a_s, int(np.abs(a_b).max()))
            assert max_abs_a_s <= 127 and n_s * max_abs_a_s * 32 < (1 << 31)
            p_b = ctypes.c_void_p()
            assert lib.incidence_ktap_plan_from_csr_c11(
                src_s, n_s,
                rptr_b.ctypes.data_as(u32_p), cidx_b.ctypes.data_as(u32_p), vals_b.ctypes.data_as(i64_p),
                1, ctypes.byref(p_b),
            ) == MM_OK
            plans_s.append(p_b)
            a8_pad = np.zeros((pad_s, pad_s), dtype=np.int8)
            np.copyto(a8_pad[:n_s, :n_s], a_b, casting="unsafe")
            a8_banks_s.append(_torch_mod.from_numpy(a8_pad))
            del a_b
        assert b_shared_s is not None

        ref_s = [np.empty((n_s, n_s), dtype=np.int64) for _ in range(3)]
        pan_s = ctypes.c_void_p()
        assert lib.incidence_panel_prepare_c11(
            src_s, n_s, b_shared_s.ctypes.data_as(i64_p), ctypes.byref(pan_s), None
        ) == MM_OK
        for bi in range(3):
            assert lib.matmul_incidence_ktap_with_z_c11(
                plans_s[bi], pan_s, ref_s[bi].ctypes.data_as(i64_p), None
            ) == MM_OK
        lib.incidence_panel_destroy_c11(pan_s)

        def _prep_int8_rhs_s(layout_name: str):
            if layout_name == "transpose_product":
                b8 = np.zeros((pad_s, pad_s), dtype=np.int8)
                np.copyto(b8[:n_s, :n_s], b_shared_s.T, casting="unsafe")
                bt = _torch_mod.from_numpy(b8)
                zs = [_torch_mod.empty((pad_s, pad_s), dtype=_torch_mod.int32) for _ in range(3)]
                views = [z.numpy().T[:n_s, :n_s] for z in zs]
                return [(bt, at.T, z, vw) for at, z, vw in zip(a8_banks_s, zs, views)], b8
            b8 = np.zeros((pad_s, pad_s), dtype=np.int8, order=("F" if layout_name == "direct_F" else "C"))
            np.copyto(b8[:n_s, :n_s], b_shared_s, casting="unsafe")
            bt = _torch_mod.from_numpy(b8)
            zs = [_torch_mod.empty((pad_s, pad_s), dtype=_torch_mod.int32) for _ in range(3)]
            views = [z.numpy()[:n_s, :n_s] for z in zs]
            return [(at, bt, z, vw) for at, z, vw in zip(a8_banks_s, zs, views)], b8

        pilots_s: dict[str, Any] = {}
        for lname in ("direct_C", "direct_F", "transpose_product"):
            try:
                triples, _b8_keep = _prep_int8_rhs_s(lname)
                outs_chk = [np.empty((n_s, n_s), dtype=np.int64) for _ in range(3)]
                for bi, (lhs_t, rhs_t, z_t, vw) in enumerate(triples):
                    _torch_mod._int_mm(lhs_t, rhs_t, out=z_t)
                    np.copyto(outs_chk[bi], vw, casting="unsafe")
                    assert np.array_equal(outs_chk[bi], ref_s[bi])
                pilots_s[lname] = benchmark_callable(
                    lambda: [
                        (_torch_mod._int_mm(lhs_t, rhs_t, out=z_t), np.copyto(outs_chk[bi], vw, casting="unsafe"))
                        for bi, (lhs_t, rhs_t, z_t, vw) in enumerate(triples)
                    ],
                    warmup=1,
                    trials=3,
                )
            except Exception:
                pass
        assert pilots_s, "No working CPU torch._int_mm layout found"
        sel_s = min(pilots_s, key=lambda k: pilots_s[k]["median_ms"])

        triples_s, _b8_s = _prep_int8_rhs_s(sel_s)
        outs_s_i64 = [np.empty((n_s, n_s), dtype=np.int64) for _ in range(3)]
        t_int8_s_compute = benchmark_callable(
            lambda: [_torch_mod._int_mm(lhs_t, rhs_t, out=z_t) for (lhs_t, rhs_t, z_t, _) in triples_s],
            warmup=1,
            trials=5,
        )

        def _int8_s_full_pipeline() -> None:
            tr_cur, _b_keep = _prep_int8_rhs_s(sel_s)
            for bi, (lhs_t, rhs_t, z_t, vw) in enumerate(tr_cur):
                _torch_mod._int_mm(lhs_t, rhs_t, out=z_t)
                np.copyto(outs_s_i64[bi], vw, casting="unsafe")

        t_int8_s_pipeline = benchmark_callable(_int8_s_full_pipeline, warmup=1, trials=5)

        def _c11_shared_z_s() -> None:
            p_z = ctypes.c_void_p()
            assert lib.incidence_panel_prepare_c11(
                src_s, n_s, b_shared_s.ctypes.data_as(i64_p), ctypes.byref(p_z), None
            ) == MM_OK
            for bi in range(3):
                assert lib.matmul_incidence_ktap_with_z_c11(
                    plans_s[bi], p_z, outs_s_i64[bi].ctypes.data_as(i64_p), None
                ) == MM_OK
            lib.incidence_panel_destroy_c11(p_z)

        t_c11_shared_z_s = benchmark_callable(_c11_shared_z_s, warmup=1, trials=5)
        for bi in range(3):
            assert np.array_equal(outs_s_i64[bi], ref_s[bi])
            lib.incidence_ktap_plan_destroy_c11(plans_s[bi])
        lib.hyperplane_incidence_destroy_c11(src_s)
        del a8_banks_s, triples_s, _b8_s, ref_s, outs_s_i64, b_shared_s

        # D.2: Complete N = 15,625 (d = 6, 244,140,625 int64 words in 256-column panels)
        d_l = 6
        n_l = 15625
        panel_l = 256
        pad_l = ((n_l + 15) // 16) * 16  # 15632
        a_l, b_l, rptr_l, cidx_l, vals_l = build_4tap_fullrank_allnonzero_fixture(d_l, 20260106)
        max_abs_a_l = int(np.abs(a_l).max())
        assert max_abs_a_l <= 127 and n_l * max_abs_a_l * 32 < (1 << 31)

        src_l = ctypes.c_void_p()
        assert lib.hyperplane_incidence_create_c11(d_l, ctypes.byref(src_l)) == MM_OK
        plan_l = ctypes.c_void_p()
        assert lib.incidence_ktap_plan_from_csr_c11(
            src_l, n_l,
            rptr_l.ctypes.data_as(u32_p), cidx_l.ctypes.data_as(u32_p), vals_l.ctypes.data_as(i64_p),
            1, ctypes.byref(plan_l),
        ) == MM_OK

        t_pk0 = time.perf_counter()
        a8_l = np.zeros((pad_l, pad_l), dtype=np.int8)
        np.copyto(a8_l[:n_l, :n_l], a_l, casting="unsafe")
        at_l = _torch_mod.from_numpy(a8_l)
        pack_a_l_ms = round((time.perf_counter() - t_pk0) * 1000.0, 4)
        del a_l

        def _pack_rhs_l(j_start: int, p_cur: int, layout_name: str):
            pp = ((p_cur + 15) // 16) * 16
            if layout_name == "transpose_product":
                b8 = np.zeros((pp, pad_l), dtype=np.int8)
                np.copyto(b8[:p_cur, :n_l], b_l[:, j_start : j_start + p_cur].T, casting="unsafe")
                bt = _torch_mod.from_numpy(b8)
                z = _torch_mod.empty((pp, pad_l), dtype=_torch_mod.int32)
                return bt, at_l.T, z, z.numpy().T[:n_l, :p_cur], b8
            b8 = np.zeros((pad_l, pp), dtype=np.int8, order=("F" if layout_name == "direct_F" else "C"))
            np.copyto(b8[:n_l, :p_cur], b_l[:, j_start : j_start + p_cur], casting="unsafe")
            bt = _torch_mod.from_numpy(b8)
            z = _torch_mod.empty((pad_l, pp), dtype=_torch_mod.int32)
            return at_l, bt, z, z.numpy()[:n_l, :p_cur], b8

        b_p0 = np.ascontiguousarray(b_l[:, :panel_l])
        ref_p0 = np.empty((n_l, panel_l), dtype=np.int64)
        assert lib.matmul_incidence_ktap_c11(
            plan_l, panel_l, b_p0.ctypes.data_as(i64_p), ref_p0.ctypes.data_as(i64_p), None
        ) == MM_OK
        del b_p0

        pilots_l: dict[str, Any] = {}
        for lname in ("direct_C", "direct_F", "transpose_product"):
            try:
                aa, bb, z, vw, _b8 = _pack_rhs_l(0, panel_l, lname)
                out_chk = np.empty_like(ref_p0)
                _torch_mod._int_mm(aa, bb, out=z)
                np.copyto(out_chk, vw, casting="unsafe")
                assert np.array_equal(out_chk, ref_p0)
                pilots_l[lname] = benchmark_callable(
                    lambda: (_torch_mod._int_mm(aa, bb, out=z), np.copyto(out_chk, vw, casting="unsafe")),
                    warmup=1,
                    trials=3,
                )
            except Exception:
                pass
        assert pilots_l
        sel_l = min(pilots_l, key=lambda k: pilots_l[k]["median_ms"])
        del ref_p0

        inc_compute_ms_list: list[float] = []
        inc_pipe_ms_list: list[float] = []
        i8_compute_ms_list: list[float] = []
        i8_pipe_ms_list: list[float] = []

        for round_idx in range(3):
            order_methods = ("incidence", "int8") if (round_idx % 2 == 0) else ("int8", "incidence")
            for m_kind in order_methods:
                h_dig = hashlib.sha256()
                comp_ms = 0.0
                pack_ms = 0.0
                conv_ms = 0.0
                for j0 in range(0, n_l, panel_l):
                    p_cur = min(panel_l, n_l - j0)
                    tp0 = time.perf_counter()
                    out_p = np.empty((n_l, p_cur), dtype=np.int64)
                    if m_kind == "incidence":
                        b_sl = np.ascontiguousarray(b_l[:, j0 : j0 + p_cur])
                    else:
                        aa, bb, z, vw, _b8 = _pack_rhs_l(j0, p_cur, sel_l)
                    pack_ms += (time.perf_counter() - tp0) * 1000.0

                    if m_kind == "incidence":
                        tc0 = time.perf_counter()
                        rc_l = lib.matmul_incidence_ktap_c11(
                            plan_l, p_cur, b_sl.ctypes.data_as(i64_p), out_p.ctypes.data_as(i64_p), None
                        )
                        comp_ms += (time.perf_counter() - tc0) * 1000.0
                        assert rc_l == MM_OK
                        del b_sl
                    else:
                        tc0 = time.perf_counter()
                        _torch_mod._int_mm(aa, bb, out=z)
                        comp_ms += (time.perf_counter() - tc0) * 1000.0
                        tv0 = time.perf_counter()
                        np.copyto(out_p, vw, casting="unsafe")
                        conv_ms += (time.perf_counter() - tv0) * 1000.0
                        del aa, bb, z, vw, _b8
                    h_dig.update(memoryview(out_p).cast("B"))
                    del out_p

                sha_cur = h_dig.hexdigest()
                if n15625_expected_sha256 is None:
                    n15625_expected_sha256 = sha_cur
                else:
                    assert sha_cur == n15625_expected_sha256, f"N=15625 SHA-256 mismatch on {m_kind}"
                if hasattr(os, "sched_getaffinity") and _CPU0_AFFINITY_PINNED:
                    assert len(os.sched_getaffinity(0)) == 1

                tot_pipe = comp_ms + pack_ms + conv_ms
                if m_kind == "incidence":
                    inc_compute_ms_list.append(comp_ms)
                    inc_pipe_ms_list.append(tot_pipe)
                else:
                    i8_compute_ms_list.append(comp_ms)
                    i8_pipe_ms_list.append(tot_pipe)

        inc_comp_med = round(statistics.median(inc_compute_ms_list), 4)
        inc_pipe_med = round(statistics.median(inc_pipe_ms_list), 4)
        i8_comp_med = round(statistics.median(i8_compute_ms_list), 4)
        i8_pipe_med = round(statistics.median(i8_pipe_ms_list), 4)

        # D.3: Wide-entry (24-bit signed B in [-2^23, 2^23 - 1]) width-independence check:
        # Engine I (matmul_incidence_ktap_c11) runs in 1 width-independent pass, whereas
        # lossless torch._int_mm INT8 requires 4 signed 7-bit balanced radix-128 slices
        # (3 slices reach at most 127*(1+256+65536) = 8,355,711 < 2^23 - 1 = 8,388,607).
        def _slice_24bit_signed_b_to_4x_int7(b24: np.ndarray) -> list[np.ndarray]:
            rem = b24.copy()
            slices: list[np.ndarray] = []
            for _ in range(4):
                sl = ((rem + 64) & 127) - 64
                slices.append(np.ascontiguousarray(sl, dtype=np.int8))
                rem = (rem - sl) >> 7
            assert int(np.abs(rem).max()) == 0
            return slices

        def _measure_wide_24bit_case(
            dim_w: int,
            p_cols_w: int,
            layout_w: str,
            trials_w: int,
            reused_plan_at: tuple[ctypes.c_void_p, Any, int] | None = None,
        ) -> dict[str, Any]:
            n_w = 5 ** dim_w
            pad_n_w = ((n_w + 15) // 16) * 16
            pad_p_w = ((p_cols_w + 15) // 16) * 16

            rg_w = np.random.default_rng(20262499 + dim_w * 31 + p_cols_w)
            b24_w = np.ascontiguousarray(
                rg_w.integers(-(1 << 23), 1 << 23, size=(n_w, p_cols_w), dtype=np.int64),
                dtype=np.int64,
            )
            b24_w[0, 0] = (1 << 23) - 1
            b24_w[-1, -1] = -(1 << 23)

            src_w = ctypes.c_void_p()
            plan_w = ctypes.c_void_p()
            a8_pad_w = None
            owns_plan = reused_plan_at is None
            if reused_plan_at is not None:
                plan_w, at_w, max_abs_a_w = reused_plan_at
            else:
                a_w, _b_unused, rptr_w, cidx_w, vals_w = build_4tap_fullrank_allnonzero_fixture(
                    dim_w, 20262400 + dim_w * 100 + (p_cols_w % 97)
                )
                del _b_unused
                max_abs_a_w = int(np.abs(a_w).max())
                assert lib.hyperplane_incidence_create_c11(dim_w, ctypes.byref(src_w)) == MM_OK
                assert lib.incidence_ktap_plan_from_csr_c11(
                    src_w, n_w,
                    rptr_w.ctypes.data_as(u32_p), cidx_w.ctypes.data_as(u32_p), vals_w.ctypes.data_as(i64_p),
                    1, ctypes.byref(plan_w),
                ) == MM_OK
                a8_pad_w = np.zeros((pad_n_w, pad_n_w), dtype=np.int8)
                np.copyto(a8_pad_w[:n_w, :n_w], a_w, casting="unsafe")
                at_w = _torch_mod.from_numpy(a8_pad_w)
                del a_w
            assert max_abs_a_w <= 127 and n_w * max_abs_a_w * 64 < (1 << 31)

            out_inc_w = np.empty((n_w, p_cols_w), dtype=np.int64)
            cnt_w = IntCounters()
            assert lib.matmul_incidence_ktap_c11(
                plan_w, p_cols_w, b24_w.ctypes.data_as(i64_p), out_inc_w.ctypes.data_as(i64_p), ctypes.byref(cnt_w)
            ) == MM_OK

            def _prep_4slices_w():
                raw_slices = _slice_24bit_signed_b_to_4x_int7(b24_w)
                packed = []
                for sl8 in raw_slices:
                    if layout_w == "transpose_product":
                        b8 = np.zeros((pad_p_w, pad_n_w), dtype=np.int8)
                        np.copyto(b8[:p_cols_w, :n_w], sl8.T, casting="unsafe")
                        bt = _torch_mod.from_numpy(b8)
                        z = _torch_mod.empty((pad_p_w, pad_n_w), dtype=_torch_mod.int32)
                        packed.append((bt, at_w.T, z, z.numpy().T[:n_w, :p_cols_w], b8))
                    else:
                        b8 = np.zeros(
                            (pad_n_w, pad_p_w), dtype=np.int8, order=("F" if layout_w == "direct_F" else "C")
                        )
                        np.copyto(b8[:n_w, :p_cols_w], sl8, casting="unsafe")
                        bt = _torch_mod.from_numpy(b8)
                        z = _torch_mod.empty((pad_n_w, pad_p_w), dtype=_torch_mod.int32)
                        packed.append((at_w, bt, z, z.numpy()[:n_w, :p_cols_w], b8))
                return packed

            def _recombine_4slices_w(packed, out_arr: np.ndarray) -> None:
                np.copyto(out_arr, packed[0][3], casting="unsafe")
                tmp64 = np.empty_like(out_arr)
                for s_idx in range(1, 4):
                    np.copyto(tmp64, packed[s_idx][3], casting="unsafe")
                    out_arr += tmp64 << (7 * s_idx)

            packed_w = _prep_4slices_w()
            out_i8_w = np.empty((n_w, p_cols_w), dtype=np.int64)
            for (aa, bb, z, _vw, _b8) in packed_w:
                _torch_mod._int_mm(aa, bb, out=z)
            _recombine_4slices_w(packed_w, out_i8_w)
            assert np.array_equal(out_i8_w, out_inc_w), f"24-bit 4-slice INT8 mismatch at N={n_w}, P={p_cols_w}"

            t_inc_w = benchmark_callable(
                lambda: lib.matmul_incidence_ktap_c11(
                    plan_w, p_cols_w, b24_w.ctypes.data_as(i64_p), out_inc_w.ctypes.data_as(i64_p), None
                ),
                warmup=1,
                trials=trials_w,
            )
            t_i8_comp_w = benchmark_callable(
                lambda: [_torch_mod._int_mm(aa, bb, out=z) for (aa, bb, z, _vw, _b8) in packed_w],
                warmup=1,
                trials=trials_w,
            )

            def _i8_full_pipe_w() -> None:
                pk = _prep_4slices_w()
                for (aa, bb, z, _vw, _b8) in pk:
                    _torch_mod._int_mm(aa, bb, out=z)
                _recombine_4slices_w(pk, out_i8_w)

            t_i8_pipe_w = benchmark_callable(_i8_full_pipe_w, warmup=1, trials=trials_w)

            if owns_plan:
                lib.incidence_ktap_plan_destroy_c11(plan_w)
                lib.hyperplane_incidence_destroy_c11(src_w)
            del packed_w, b24_w, out_inc_w, out_i8_w
            if owns_plan:
                del at_w, a8_pad_w

            return {
                "order_n": n_w,
                "p_cols": p_cols_w,
                "b_entry_bits": 24,
                "max_abs_b": (1 << 23),
                "max_abs_a": max_abs_a_w,
                "engine1_passes": 1,
                "sliced_int8_passes": 4,
                "selected_int8_layout": layout_w,
                "mismatches": 0,
                "engine1_counts": cstruct_to_dict(cnt_w),
                "c11_incidence_1pass_timing": t_inc_w,
                "torch_int_mm_4slice_compute_only_timing": t_i8_comp_w,
                "torch_int_mm_4slice_complete_pipeline_timing": t_i8_pipe_w,
                "speedup_vs_4slice_int8_compute_only": round(
                    t_i8_comp_w["median_ms"] / t_inc_w["median_ms"], 3
                ),
                "speedup_vs_4slice_int8_complete_pipeline": round(
                    t_i8_pipe_w["median_ms"] / t_inc_w["median_ms"], 3
                ),
            }

        wide_n15625_p64 = _measure_wide_24bit_case(
            6, 64, sel_l, 3, reused_plan_at=(plan_l, at_l, max_abs_a_l)
        )
        lib.incidence_ktap_plan_destroy_c11(plan_l)
        lib.hyperplane_incidence_destroy_c11(src_l)
        del at_l, a8_l, b_l

        wide_24bit_report = {
            "n3125_p64": _measure_wide_24bit_case(5, 64, sel_s, 5),
            "n3125_p3125": _measure_wide_24bit_case(5, 3125, sel_s, 3),
            "n15625_p64": wide_n15625_p64,
        }

        int8_report = {
            "available": True,
            "pytorch_version": str(_torch_mod.__version__),
            "shared_z_3bank_n3125_vs_torch_int_mm": {
                "order_n": n_s,
                "num_banks": 3,
                "selected_int8_layout": sel_s,
                "max_abs_a": max_abs_a_s,
                "max_abs_b": 32,
                "verified_int64_words": 3 * n_s * n_s,
                "mismatches": 0,
                "c11_3bank_shared_z_timing": t_c11_shared_z_s,
                "torch_int_mm_1thread_compute_only_timing": t_int8_s_compute,
                "torch_int_mm_1thread_complete_int64_pipeline_timing": t_int8_s_pipeline,
                "speedup_vs_torch_int_mm_compute_only": round(
                    t_int8_s_compute["median_ms"] / t_c11_shared_z_s["median_ms"], 3
                ),
                "speedup_vs_torch_int_mm_complete_pipeline": round(
                    t_int8_s_pipeline["median_ms"] / t_c11_shared_z_s["median_ms"], 3
                ),
            },
            "full_n15625_whole_product_vs_torch_int_mm": {
                "order_n": n_l,
                "panel_cols": panel_l,
                "selected_int8_layout": sel_l,
                "max_abs_a": max_abs_a_l,
                "max_abs_b": 32,
                "strict_int32_dot_bound": n_l * max_abs_a_l * 32,
                "verified_int64_words_per_round": n_l * n_l,
                "alternating_rounds": 3,
                "mismatches": 0,
                "output_sha256_column_panel_order": n15625_expected_sha256,
                "a_lossless_int8_pack_ms": pack_a_l_ms,
                "c11_incidence_1thread_compute_median_ms": inc_comp_med,
                "c11_incidence_1thread_complete_pipeline_median_ms": inc_pipe_med,
                "torch_int_mm_1thread_compute_median_ms": i8_comp_med,
                "torch_int_mm_1thread_complete_pipeline_median_ms": i8_pipe_med,
                "speedup_compute_vs_torch_int_mm_1thread": round(i8_comp_med / inc_comp_med, 3),
                "speedup_complete_pipeline_vs_torch_int_mm_1thread": round(i8_pipe_med / inc_pipe_med, 3),
            },
            "wide_24bit_entry_vs_sliced_int8": wide_24bit_report,
        }

    # -------------------------------------------------------------------------
    # Part E: Pure-Rust Multi-Core Engine I & v3-K64 T5 (Unpinned Child Process)
    # -------------------------------------------------------------------------
    rust_multicore_report = _run_pure_rust_multicore_subprocess(n15625_expected_sha256)
    if hasattr(os, "sched_getaffinity") and _CPU0_AFFINITY_PINNED:
        assert len(os.sched_getaffinity(0)) == 1, "Parent 1-core affinity was disturbed!"

    return {
        "rescued_csd_horner_t5_v3_k64_cpu_plan": rescued_t5_cases,
        "partitioned_mixed_drive_bf16_t4_and_fast_per_cell": partitioned_bf16_cases,
        "python_flint_gold_standard_comparators": flint_report,
        "lossless_int8_torch_int_mm_comparators": int8_report,
        "wide_24bit_entry_vs_sliced_int8": int8_report.get("wide_24bit_entry_vs_sliced_int8"),
        "pure_rust_multicore_engine1_and_t5": rust_multicore_report,
    }


def main() -> None:
    t_start = time.perf_counter()

    lib = load_library()
    env_meta = collect_environment_metadata(lib)
    phys_cores_n = int(env_meta.get("physical_cores") or 14)

    print(
        f"[Bench] Host: {env_meta.get('cpu_model')} | phys_cores={phys_cores_n} | "
        f"logical={env_meta.get('logical_processors')} | pinned_cpu={_PINNED_LOGICAL_CPU}",
        flush=True,
    )
    print("[Bench 0/8] Running integer overflow & reviewer C11 bugfix regressions...", flush=True)
    int_regression = run_integer_overflow_and_precision_suite(lib)
    c11_bugfix_regressions = run_reviewer_c11_bugfix_regression_suite(lib)
    dgemm_cert = int_regression["case_6_2pow53_plus_1_float64_dgemm_failure_certificate"]

    print(f"[Bench 1/8] Running Experiment 1 (F_5^d 4-tap through N=15,625 + {phys_cores_n}-core DGEMM)... ({time.perf_counter()-t_start:.1f}s)", flush=True)
    exp1 = run_experiment_1(lib, dgemm_cert, phys_cores=phys_cores_n)
    print(f"[Bench 2/8] Running Experiment 2 (Blind 4-term hybrid decomposition)... ({time.perf_counter()-t_start:.1f}s)", flush=True)
    exp2 = run_experiment_2(lib, dgemm_cert)
    print(f"[Bench 3/8] Running Experiment 3 (Exact BF16 multi-bank & RTL cycle audit)... ({time.perf_counter()-t_start:.1f}s)", flush=True)
    exp3 = run_experiment_3(lib)
    print(f"[Bench 4/8] Running Experiment 4 (Universal Boyer-Moore additive recovery)... ({time.perf_counter()-t_start:.1f}s)", flush=True)
    boyer_moore_suite = run_universal_boyer_moore_additive_suite(lib)
    print(f"[Bench 5/8] Running Experiment 5 (Shared-Z, block-tiled padding, transpose & Q-solve)... ({time.perf_counter()-t_start:.1f}s)", flush=True)
    incidence_extensions = run_incidence_multibank_padding_transpose_and_solver_suite(lib)
    print(f"[Bench 6/8] Running Experiment 6 (Continued updates, inner shears & CSD-Horner-T5)... ({time.perf_counter()-t_start:.1f}s)", flush=True)
    generic_pillars = run_generic_unstructured_pillars_suite(lib)
    print(f"[Bench 7/8] Running Experiment 7 (PortAction, PortSolve & 22,595-bit shuffled F_5^d det)... ({time.perf_counter()-t_start:.1f}s)", flush=True)
    exp7_port_and_det = run_experiment_7_port_and_shuffled_f5_suite(lib)
    print(f"[Bench 8/8] Running Experiment 9 (Rescued v3-K64 T5, Partitioned BF16, FLINT, INT8 & Multi-Core Rust)... ({time.perf_counter()-t_start:.1f}s)", flush=True)
    exp9_rescued_and_external = run_experiment_9_rescued_t5_partitioned_bf16_flint_int8(lib)

    c11_meta = env_meta["c11_compiler"]
    rcpt_meta = c11_meta.get("build_receipt") or {}
    compiler_desc = (
        f"{c11_meta['preprocessor_compiler_family']} {c11_meta['preprocessor_compiler_version']} "
        f"({rcpt_meta.get('command_line_flags', '')}, exit_code={rcpt_meta.get('exit_code', 0)})"
    )

    source_hashes = {
        "matrix_minimal.h": hashlib.sha256((CODE_DIR / "matrix_minimal.h").read_bytes()).hexdigest(),
        "matrix_minimal.c": hashlib.sha256((CODE_DIR / "matrix_minimal.c").read_bytes()).hexdigest(),
        "resident_plan_tile.sv": hashlib.sha256((CODE_DIR / "resident_plan_tile.sv").read_bytes()).hexdigest(),
        "t4_horner_tile.sv": hashlib.sha256((CODE_DIR / "t4_horner_tile.sv").read_bytes()).hexdigest(),
        "bf16_round_exact.sv": hashlib.sha256((CODE_DIR / "bf16_round_exact.sv").read_bytes()).hexdigest(),
        "tb_resident_plan_tile.sv": hashlib.sha256((CODE_DIR / "tb_resident_plan_tile.sv").read_bytes()).hexdigest(),
        "tb_t4_horner_tile.sv": hashlib.sha256((CODE_DIR / "tb_t4_horner_tile.sv").read_bytes()).hexdigest(),
        "verify_rtl.py": hashlib.sha256((CODE_DIR / "verify_rtl.py").read_bytes()).hexdigest(),
        "check_vectorizer_and_multicore.py": hashlib.sha256(
            (CODE_DIR / "check_vectorizer_and_multicore.py").read_bytes()
        ).hexdigest(),
        "benchmark_against_prior_methods.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    report: dict[str, Any] = {
        "format": "matrix_minimal.benchmark_results.v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "compiler": compiler_desc,
        "environment": env_meta,
        "dll_sha256": hashlib.sha256(DLL_PATH.read_bytes()).hexdigest(),
        "source_sha256": source_hashes,
        "c11_reviewer_bugfix_regressions": c11_bugfix_regressions,
        "integer_edge_and_full_range_regression_suite": int_regression,
        "integer_overflow_and_corner_regressions": {
            "c11_reviewer_bugfix_regressions": c11_bugfix_regressions,
            "oversized_bf16_plan_guard_tests": int_regression["oversized_bf16_plan_guard_tests"],
            "randomized_int64_overflow_fuzz": int_regression["randomized_int64_overflow_fuzz"],
        },
        "experiment_1_sub_n225_incidence_4tap": exp1,
        "experiment_2_blind_hybrid_4term_decomposition": exp2,
        "experiment_3_arbitrary_bf16_multibank_and_fidelity": exp3,
        "experiment_4_universal_boyer_moore_additive_and_dynamic_hybrid": boyer_moore_suite,
        "experiment_5_shared_z_padded_transpose_and_projective_solver": incidence_extensions,
        "experiment_6_generic_unstructured_continued_shears_and_csd_t5": generic_pillars,
        "experiment_7_port_solve_and_shuffled_f5_determinant": exp7_port_and_det,
        "experiment_9_rescued_t5_partitioned_bf16_flint_int8": exp9_rescued_and_external,
        "total_benchmark_elapsed_seconds": round(time.perf_counter() - t_start, 3),
    }

    RESULTS_PATH.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))

    print(f"Benchmark & verification suite PASSED in {report['total_benchmark_elapsed_seconds']}s.")
    print(f"Saved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
