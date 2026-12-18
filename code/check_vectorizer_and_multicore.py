#!/usr/bin/env python3
"""
Standalone & importable diagnostic harness for Experiment 1 fair baselines:
  1. MSVC auto-vectorizer audit: compares default `/O2` vs scalar unvectorized
     `/O2 /d2Qvec-` compiled C11 kernels (`matmul_classical_c11` and
     `matmul_incidence_ktap_c11`) built in an isolated temporary directory so
     `build/matrix_minimal.dll` is never modified.
  2. Multi-core OpenBLAS `DGEMM` audit: measures all-core (`OPENBLAS_NUM_THREADS=14`)
     vs 1-thread (`OPENBLAS_NUM_THREADS=1`) float64 BLAS `DGEMM` at N = 3,125 in
     clean child subprocesses with full CPU affinity restored so parent 1-thread
     pinning is never disturbed.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _build_4tap_fixture_seed(dim: int, seed: int):
    import numpy as np

    rng = random.Random(seed)
    n = 5 ** dim
    row_ptr = [0]
    col_idx: list[int] = []
    values: list[int] = []

    for c, v in ((0, 61), (1, 3), (2, -5), (3, 7)):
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
        for c, v in entries:
            col_idx.append(c)
            values.append(v)
        row_ptr.append(len(col_idx))

    # Build A via compact dot-product table
    seen: set[int] = set()
    reps: list[int] = []
    for p in range(1, n):
        if p not in seen:
            tmp = p
            coords = []
            for _ in range(dim):
                tmp, r = divmod(tmp, 5)
                coords.append(r)
            for k in range(1, 5):
                seen.add(sum(((k * a) % 5) * (5 ** idx) for idx, a in enumerate(coords)))
            reps.append(p)

    idx_arr = np.arange(n, dtype=np.int32)
    cols_mat = np.column_stack([(idx_arr // (5 ** s)) % 5 for s in range(dim)]).astype(np.int32)
    reps_mat = cols_mat[np.array(reps, dtype=np.int32)]
    dots_u8 = ((reps_mat @ cols_mat.T) % 5).astype(np.uint8)
    a_dense = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for pos in range(row_ptr[i], row_ptr[i + 1]):
            ck = col_idx[pos]
            vk = values[pos]
            if ck == 0:
                a_dense[i] += vk
            else:
                a_dense[i, dots_u8[(ck - 1) >> 2] == (1 + ((ck - 1) & 3))] += vk

    b_choices = [v for v in range(-32, 33) if v != 0]
    b_dense = np.array(
        [[rng.choice(b_choices) for _ in range(n)] for _ in range(n)],
        dtype=np.int64,
    )
    return (
        a_dense,
        b_dense,
        np.array(row_ptr, dtype=np.uint32),
        np.array(col_idx, dtype=np.uint32),
        np.array(values, dtype=np.int64),
    )


def measure_multicore_openblas_dgemm_subprocess(
    n: int = 3125,
    num_threads: int = 14,
    warmup: int = 2,
    trials: int = 7,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Benchmark OpenBLAS float64 DGEMM in an unpinned, unthrottled (non-EcoQoS, HIGH_PRIORITY_CLASS) child subprocess."""
    child_code = f"""
import ctypes, gc, json, os, platform, statistics, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "{int(num_threads)}"

# Restore full all-core affinity mask and disable Windows 11 EcoQoS power throttling BEFORE importing numpy/OpenBLAS
ncpu = os.cpu_count() or 1
high_priority_set = False
ecoqos_throttling_disabled = False
if hasattr(os, "sched_setaffinity"):
    try:
        os.sched_setaffinity(0, set(range(ncpu)))
    except Exception:
        pass
elif platform.system() == "Windows":
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        hproc = k32.GetCurrentProcess()

        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = ctypes.c_int
        full_mask = (1 << min(ncpu, 64)) - 1
        k32.SetProcessAffinityMask(hproc, ctypes.c_size_t(full_mask))

        # HIGH_PRIORITY_CLASS = 0x00000080
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass.restype = ctypes.c_int
        high_priority_set = bool(k32.SetPriorityClass(hproc, ctypes.c_uint32(0x00000080)))

        # ProcessPowerThrottling = 4; PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 1, StateMask = 0 (unthrottled)
        class _PowerThrottlingState(ctypes.Structure):
            _fields_ = [
                ("Version", ctypes.c_uint32),
                ("ControlMask", ctypes.c_uint32),
                ("StateMask", ctypes.c_uint32),
            ]

        pts = _PowerThrottlingState(1, 1, 0)
        k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        k32.SetProcessInformation.restype = ctypes.c_int
        ecoqos_throttling_disabled = bool(
            k32.SetProcessInformation(hproc, 4, ctypes.byref(pts), ctypes.sizeof(pts))
        )
    except Exception:
        pass

import numpy as np
rng = np.random.default_rng({int(seed)})
if {int(n)} <= 3125:
    a = rng.integers(-64, 65, size=({int(n)}, {int(n)}), dtype=np.int64).astype(np.float64)
    b = rng.integers(-32, 33, size=({int(n)}, {int(n)}), dtype=np.int64).astype(np.float64)
else:
    a_tmp = rng.integers(-64, 65, size=({int(n)}, {int(n)}), dtype=np.int8)
    a = a_tmp.astype(np.float64)
    del a_tmp
    gc.collect()
    b_tmp = rng.integers(-32, 33, size=({int(n)}, {int(n)}), dtype=np.int8)
    b = b_tmp.astype(np.float64)
    del b_tmp
    gc.collect()
out = np.empty(({int(n)}, {int(n)}), dtype=np.float64)
for _ in range({int(warmup)}):
    np.matmul(a, b, out=out)
samples = []
for _ in range({int(trials)}):
    t0 = time.perf_counter()
    np.matmul(a, b, out=out)
    samples.append((time.perf_counter() - t0) * 1000.0)
samples.sort()
print(json.dumps({{
    "order_n": {int(n)},
    "threads_configured": {int(num_threads)},
    "logical_cpus_available_in_subprocess": ncpu,
    "high_priority_class_set": high_priority_set,
    "ecoqos_power_throttling_disabled": ecoqos_throttling_disabled,
    "median_ms": round(statistics.median(samples), 4),
    "min_ms": round(samples[0], 4),
    "max_ms": round(samples[-1], 4),
    "trials": {int(trials)},
}}))
"""
    env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[k] = str(num_threads)
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        capture_output=True,
        text=True,
        env=env,
        timeout=360,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"Subprocess produced no JSON output: {proc.stdout}\n{proc.stderr}")
    return json.loads(lines[-1])


def _compile_temp_novec_dll(tmp_dir: Path) -> tuple[Path, str, str] | None:
    """Compile a temporary unvectorized shared library (`/O2 /d2Qvec-` on Windows MSVC or
    `-O3 -march=native -fno-tree-vectorize` on Linux GCC); returns None if compiler unavailable.
    """
    src = HERE / "matrix_minimal.c"
    if platform.system() == "Linux":
        gcc_bin = shutil.which("gcc")
        if not gcc_bin:
            return None
        tmp_dir.mkdir(parents=True, exist_ok=True)
        so_out = tmp_dir / "libmatrix_minimal_novec.so"
        proc = subprocess.run(
            [
                gcc_bin,
                "-O3",
                "-march=native",
                "-fno-tree-vectorize",
                "-std=c11",
                "-shared",
                "-fPIC",
                str(src),
                "-lm",
                "-o",
                str(so_out),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0 or not so_out.exists():
            return None
        return (
            so_out,
            "-O3 -march=native -std=c11 -Wall -Wextra -Wpedantic -Werror -shared -fPIC",
            "-O3 -march=native -fno-tree-vectorize -std=c11 -shared -fPIC",
        )

    if platform.system() != "Windows":
        return None
    prog_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(prog_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return None
    inst = subprocess.check_output(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        text=True,
        timeout=15,
    ).strip()
    if not inst:
        return None
    vcvars = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vcvars.exists():
        return None

    tmp_dir.mkdir(parents=True, exist_ok=True)
    dll_out = tmp_dir / "matrix_minimal_novec.dll"
    obj_out = tmp_dir / "matrix_minimal_novec.obj"
    lib_out = tmp_dir / "matrix_minimal_novec.lib"

    bat_out = tmp_dir / "build_novec.bat"
    bat_out.write_text(
        f'@echo off\r\n'
        f'call "{vcvars}" >nul\r\n'
        f'if errorlevel 1 exit /b 1\r\n'
        f'cl.exe /nologo /O2 /d2Qvec- /MT /LD /std:c11 /W4 /WX /Fo"{obj_out}" "{src}" /link /OUT:"{dll_out}" /IMPLIB:"{lib_out}"\r\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        [os.environ.get("ComSpec", "cmd.exe"), "/d", "/c", str(bat_out)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0 or not dll_out.exists():
        raise RuntimeError(f"MSVC /d2Qvec- build failed:\n{proc.stdout}\n{proc.stderr}")
    return (
        dll_out,
        "/O2 /MT /LD /std:c11 /W4 /WX",
        "/O2 /d2Qvec- /MT /LD /std:c11 /W4 /WX",
    )


def _bind_minimal_dll(dll_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dll_path))
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)

    lib.matmul_classical_c11.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        i64_p, i64_p, i64_p, ctypes.c_void_p,
    ]
    lib.matmul_classical_c11.restype = ctypes.c_int

    lib.hyperplane_incidence_create_c11.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    lib.hyperplane_incidence_create_c11.restype = ctypes.c_int
    lib.hyperplane_incidence_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.hyperplane_incidence_destroy_c11.restype = None

    lib.incidence_ktap_plan_from_csr_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, u32_p, u32_p, i64_p,
        ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.incidence_ktap_plan_from_csr_c11.restype = ctypes.c_int
    lib.incidence_ktap_plan_destroy_c11.argtypes = [ctypes.c_void_p]
    lib.incidence_ktap_plan_destroy_c11.restype = None

    lib.matmul_incidence_ktap_c11.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, i64_p, i64_p, ctypes.c_void_p,
    ]
    lib.matmul_incidence_ktap_c11.restype = ctypes.c_int
    return lib


def _bench_ms(fn, warmup: int, trials: int) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return {
        "median_ms": round(statistics.median(samples), 4),
        "min_ms": round(samples[0], 4),
        "max_ms": round(samples[-1], 4),
        "trials": trials,
    }


def run_vectorizer_and_multicore_audit(phys_cores: int = 14) -> dict[str, Any]:
    """Run `/O2` vs `/O2 /d2Qvec-` auto-vectorization audit and 1-thread vs all-core OpenBLAS DGEMM."""
    import numpy as np

    lib_name = "matrix_minimal.dll" if platform.system() == "Windows" else "libmatrix_minimal.so"
    default_dll = HERE / "build" / lib_name
    if not default_dll.exists():
        raise FileNotFoundError(f"build/{lib_name} not found; build shared library first.")

    tmp_dir = HERE / "build" / "tmp_novec_audit"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    vectorizer_report: dict[str, Any] = {"available": False}
    novec_lib = None
    try:
        novec_res = _compile_temp_novec_dll(tmp_dir)
        if novec_res is not None:
            novec_dll, def_flags_str, novec_flags_str = novec_res
            vec_lib = _bind_minimal_dll(default_dll)
            novec_lib = _bind_minimal_dll(novec_dll)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            u32_p = ctypes.POINTER(ctypes.c_uint32)

            # 1. N = 625 (d = 4): Classical C11 & Pruned Incidence 4-tap (/O2 vs /O2 /d2Qvec-)
            a625, b625, rptr625, cidx625, vals625 = _build_4tap_fixture_seed(4, 20261213)
            out_vec625 = np.empty((625, 625), dtype=np.int64)
            out_nov625 = np.empty((625, 625), dtype=np.int64)

            t_cls_vec625 = _bench_ms(
                lambda: vec_lib.matmul_classical_c11(
                    625, 625, 625,
                    a625.ctypes.data_as(i64_p), b625.ctypes.data_as(i64_p),
                    out_vec625.ctypes.data_as(i64_p), None,
                ),
                warmup=1, trials=5,
            )
            t_cls_nov625 = _bench_ms(
                lambda: novec_lib.matmul_classical_c11(
                    625, 625, 625,
                    a625.ctypes.data_as(i64_p), b625.ctypes.data_as(i64_p),
                    out_nov625.ctypes.data_as(i64_p), None,
                ),
                warmup=1, trials=5,
            )
            assert np.array_equal(out_vec625, out_nov625)

            s_vec4 = ctypes.c_void_p()
            p_vec4 = ctypes.c_void_p()
            assert vec_lib.hyperplane_incidence_create_c11(4, ctypes.byref(s_vec4)) == 0
            assert vec_lib.incidence_ktap_plan_from_csr_c11(
                s_vec4, 625, rptr625.ctypes.data_as(u32_p), cidx625.ctypes.data_as(u32_p),
                vals625.ctypes.data_as(i64_p), 1, ctypes.byref(p_vec4),
            ) == 0

            s_nov4 = ctypes.c_void_p()
            p_nov4 = ctypes.c_void_p()
            assert novec_lib.hyperplane_incidence_create_c11(4, ctypes.byref(s_nov4)) == 0
            assert novec_lib.incidence_ktap_plan_from_csr_c11(
                s_nov4, 625, rptr625.ctypes.data_as(u32_p), cidx625.ctypes.data_as(u32_p),
                vals625.ctypes.data_as(i64_p), 1, ctypes.byref(p_nov4),
            ) == 0

            t_inc_vec625 = _bench_ms(
                lambda: vec_lib.matmul_incidence_ktap_c11(
                    p_vec4, 625, b625.ctypes.data_as(i64_p), out_vec625.ctypes.data_as(i64_p), None
                ),
                warmup=2, trials=9,
            )
            t_inc_nov625 = _bench_ms(
                lambda: novec_lib.matmul_incidence_ktap_c11(
                    p_nov4, 625, b625.ctypes.data_as(i64_p), out_nov625.ctypes.data_as(i64_p), None
                ),
                warmup=2, trials=9,
            )
            assert np.array_equal(out_vec625, out_nov625)
            vec_lib.incidence_ktap_plan_destroy_c11(p_vec4)
            vec_lib.hyperplane_incidence_destroy_c11(s_vec4)
            novec_lib.incidence_ktap_plan_destroy_c11(p_nov4)
            novec_lib.hyperplane_incidence_destroy_c11(s_nov4)

            # 2. N = 3125 (d = 5): Pruned Incidence 4-tap (/O2 vs /O2 /d2Qvec-)
            a3125, b3125, rptr3125, cidx3125, vals3125 = _build_4tap_fixture_seed(5, 20261214)
            del a3125
            out_vec3125 = np.empty((3125, 3125), dtype=np.int64)
            out_nov3125 = np.empty((3125, 3125), dtype=np.int64)

            s_vec5 = ctypes.c_void_p()
            p_vec5 = ctypes.c_void_p()
            assert vec_lib.hyperplane_incidence_create_c11(5, ctypes.byref(s_vec5)) == 0
            assert vec_lib.incidence_ktap_plan_from_csr_c11(
                s_vec5, 3125, rptr3125.ctypes.data_as(u32_p), cidx3125.ctypes.data_as(u32_p),
                vals3125.ctypes.data_as(i64_p), 1, ctypes.byref(p_vec5),
            ) == 0

            s_nov5 = ctypes.c_void_p()
            p_nov5 = ctypes.c_void_p()
            assert novec_lib.hyperplane_incidence_create_c11(5, ctypes.byref(s_nov5)) == 0
            assert novec_lib.incidence_ktap_plan_from_csr_c11(
                s_nov5, 3125, rptr3125.ctypes.data_as(u32_p), cidx3125.ctypes.data_as(u32_p),
                vals3125.ctypes.data_as(i64_p), 1, ctypes.byref(p_nov5),
            ) == 0

            t_inc_vec3125 = _bench_ms(
                lambda: vec_lib.matmul_incidence_ktap_c11(
                    p_vec5, 3125, b3125.ctypes.data_as(i64_p), out_vec3125.ctypes.data_as(i64_p), None
                ),
                warmup=1, trials=5,
            )
            t_inc_nov3125 = _bench_ms(
                lambda: novec_lib.matmul_incidence_ktap_c11(
                    p_nov5, 3125, b3125.ctypes.data_as(i64_p), out_nov3125.ctypes.data_as(i64_p), None
                ),
                warmup=1, trials=5,
            )
            assert np.array_equal(out_vec3125, out_nov3125)
            vec_lib.incidence_ktap_plan_destroy_c11(p_vec5)
            vec_lib.hyperplane_incidence_destroy_c11(s_vec5)
            novec_lib.incidence_ktap_plan_destroy_c11(p_nov5)
            novec_lib.hyperplane_incidence_destroy_c11(s_nov5)

            vectorizer_report = {
                "available": True,
                "default_flags": def_flags_str,
                "scalar_novec_flags": novec_flags_str,
                "n625_classical_c11": {
                    "o2_autovec_timing": t_cls_vec625,
                    "o2_d2Qvec_minus_scalar_timing": t_cls_nov625,
                    "autovec_speedup_ratio": round(t_cls_nov625["median_ms"] / t_cls_vec625["median_ms"], 3),
                },
                "n625_pruned_incidence_4tap_c11": {
                    "o2_autovec_timing": t_inc_vec625,
                    "o2_d2Qvec_minus_scalar_timing": t_inc_nov625,
                    "autovec_speedup_ratio": round(t_inc_nov625["median_ms"] / t_inc_vec625["median_ms"], 3),
                },
                "n3125_pruned_incidence_4tap_c11": {
                    "o2_autovec_timing": t_inc_vec3125,
                    "o2_d2Qvec_minus_scalar_timing": t_inc_nov3125,
                    "autovec_speedup_ratio": round(t_inc_nov3125["median_ms"] / t_inc_vec3125["median_ms"], 3),
                },
                "bit_exact_match_verified": True,
            }
    finally:
        if novec_lib is not None and platform.system() == "Windows":
            try:
                k32 = ctypes.windll.kernel32
                k32.FreeLibrary.argtypes = [ctypes.c_void_p]
                k32.FreeLibrary(ctypes.c_void_p(novec_lib._handle))
            except Exception:
                pass
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    dgemm_1thread_3125 = measure_multicore_openblas_dgemm_subprocess(
        n=3125, num_threads=1, warmup=1, trials=5, seed=20261214
    )
    dgemm_multicore_3125 = measure_multicore_openblas_dgemm_subprocess(
        n=3125, num_threads=phys_cores, warmup=2, trials=7, seed=20261214
    )

    inc_3125_ms = (
        vectorizer_report.get("n3125_pruned_incidence_4tap_c11", {})
        .get("o2_autovec_timing", {})
        .get("median_ms")
    )
    return {
        "msvc_autovectorizer_audit": vectorizer_report,
        "openblas_dgemm_n3125_thread_scaling": {
            "dgemm_1thread_subprocess": dgemm_1thread_3125,
            "dgemm_all_physical_cores_subprocess": dgemm_multicore_3125,
            "multicore_dgemm_speedup_over_1thread": round(
                dgemm_1thread_3125["median_ms"] / dgemm_multicore_3125["median_ms"], 3
            ),
            "c11_1thread_incidence_speedup_vs_allcore_dgemm": (
                round(dgemm_multicore_3125["median_ms"] / inc_3125_ms, 3)
                if inc_3125_ms is not None
                else None
            ),
        },
    }


if __name__ == "__main__":
    summary = run_vectorizer_and_multicore_audit(14)
    print(json.dumps(summary, indent=2))
