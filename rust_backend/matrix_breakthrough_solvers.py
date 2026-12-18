"""Cross-Platform Python / PyTorch / NumPy Bridge for Engine I Multi-Bank Shared-Z,
Arbitrary-Shape Non-5^d Block-Tiled Incidence Contractions, and Exact C11 Algebraic Solvers.

Bridges two native compiled libraries across Windows (`.dll`) and Linux (`.so`):
  1. `zero_mul_bf16_rust` (`rust_backend/build/{zero_mul_bf16_rust.dll,libzero_mul_bf16_rust.so}`):
     - `SharedIncidenceZPanel` & `IncidenceBankGroup`: prepares the zero-multiplication
       `O(N^2 log N)` radix-5 hyperplane panel `Z = R B` once for a right-hand input `B` and
       amortizes it across `S` sibling `RustIncidenceLinear` operator banks (`S x` reuse of `Z`).
     - `ArbitraryShapeIncidenceLinear`: lifts the `n_cols == 5^d` constraint for arbitrary
       rectangular and LLM matrix shapes (`n in {1024, 1536, 2048, 3584, 4096, ...}`) by
       partitioning `K` across multi-scale `5^d` column tiles (`< 4%` padding overhead on standard
       Transformer widths vs. naive next-`5^d` padding) on multi-core Rust CPU or `SM 7.0+` CUDA PTX,
       plus optional exact C11 reference-row Boyer-Moore additive untangling.
  2. `matrix_minimal` (`code/build/{matrix_minimal.dll,libmatrix_minimal.so}`, with automatic
     on-the-fly `gcc -O3 -shared -fPIC -std=c11` compilation into `tempfile.gettempdir()` on Linux
     when only `matrix_minimal.c` is present):
     - `Degree3PortSolver`: universal degree-3 (`N = 2 n^2 - n`) `PortAction` forward/transpose
       operator and exact `O(N)` Schur-complement + `2x2` Woodbury `PortSolve` over `F_65537`.
     - `ShuffledF5ExactDeterminantAndSolve`: blind `O(N^2 log N)` 2-adic/GCD chart discovery on
       hidden-shuffled `F_5^d` matrices, `O(N)`-block exact arbitrary-precision signed integer
       determinants (`22,595` bits at `N = 625`), and `O(N log N)` projective `4x4`-line `Q`-solves.
     - `ContinuedGenericBaseUpdater`: invariant unimodular `E_2 / E_3` unit-shear inner-frame
       transformations (`det E = 1`, `rank(E - I) = K`) and 384-bit-guarded amortized generic-base
       continued updates `(A + U V^T)(B + S T^T)` crossing strictly below `(1/2) N^(9/4)`.
     - `hybrid_incidence_transpose_matmul` & `C11HybridIncidenceOperator`: exact `O(N^2 log N)`
       adjoint contractions `A^T G` (`0` multiplications in `R^T`) without materializing dense `A^T`.
"""

from __future__ import annotations

import ctypes
from fractions import Fraction
import hashlib
import importlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

try:
    from . import zero_mul_bf16 as _zm
except ImportError:
    _HERE_DIR = Path(__file__).resolve().parent
    if str(_HERE_DIR) not in sys.path:
        sys.path.insert(0, str(_HERE_DIR))
    import zero_mul_bf16 as _zm  # type: ignore[no-redef]


TensorOrArray = Union[torch.Tensor, np.ndarray]

MM_OK = 0
MM_BAD_ARGUMENT = 1
MM_NONFINITE = 2
MM_ALLOCATION_FAILED = 3
MM_ERR_OVERFLOW = 4


# =========================================================================
# Native Ctypes Structures for `matrix_minimal`
# =========================================================================


class MmBuildInfo(ctypes.Structure):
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


class MmIntCounters(ctypes.Structure):
    _fields_ = [
        ("multiplications", ctypes.c_uint64),
        ("additions", ctypes.c_uint64),
        ("divisions", ctypes.c_uint64),
        ("total_scalar_ops", ctypes.c_uint64),
    ]

    def to_dict(self) -> Dict[str, int]:
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


class MmHybridInfo(ctypes.Structure):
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

    def to_dict(self) -> Dict[str, int]:
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


class MmAdditivePlanInfo(ctypes.Structure):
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

    def to_dict(self) -> Dict[str, int]:
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


class MmPortActionInfo(ctypes.Structure):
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

    def to_dict(self) -> Dict[str, int]:
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


# =========================================================================
# Runtime Loaders (`zero_mul_bf16_rust` Panel Bindings & `matrix_minimal`)
# =========================================================================


def _ensure_rust_panel_bindings() -> Any:
    """Return `zero_mul_bf16.get_runtime()` with idempotent panel C-ABI signatures bound."""
    rt = _zm.get_runtime()
    if not getattr(rt, "_panel_api_bound", False):
        lib = rt.lib
        if not (
            hasattr(lib, "t4_incidence_panel_prepare")
            and hasattr(lib, "t4_incidence_panel_destroy")
            and hasattr(lib, "t4_incidence_execute_with_panel")
        ):
            raise RuntimeError(
                "Compiled Rust library does not export t4_incidence_panel_prepare / execute_with_panel."
            )
        lib.t4_incidence_panel_prepare.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_zm.IncidenceCounters),
        ]
        lib.t4_incidence_panel_prepare.restype = ctypes.c_int32

        lib.t4_incidence_panel_destroy.argtypes = [ctypes.c_void_p]
        lib.t4_incidence_panel_destroy.restype = None

        lib.t4_incidence_execute_with_panel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint32,
            ctypes.POINTER(_zm.IncidenceCounters),
        ]
        lib.t4_incidence_execute_with_panel.restype = ctypes.c_int32
        setattr(rt, "_panel_api_bound", True)
    return rt


def _raise_mm_error(fn_name: str, rc: int) -> None:
    if rc == MM_OK:
        return
    if rc == MM_ERR_OVERFLOW:
        raise OverflowError(f"{fn_name} detected certified int64/rational overflow (MM_ERR_OVERFLOW={rc})")
    if rc == MM_BAD_ARGUMENT:
        raise ValueError(f"{fn_name} rejected invalid or singular arguments (MM_BAD_ARGUMENT={rc})")
    if rc == MM_ALLOCATION_FAILED:
        raise MemoryError(f"{fn_name} failed heap allocation (MM_ALLOCATION_FAILED={rc})")
    raise RuntimeError(f"{fn_name} failed with status code {rc}")


class _MatrixMinimalRuntime:
    """Cross-platform dynamic loader (and Linux GCC on-the-fly builder) for `matrix_minimal`."""

    def __init__(self) -> None:
        self.lib_path = self._locate_or_compile_shared_lib()
        self._loaded_mtime_ns = self.lib_path.stat().st_mtime_ns if self.lib_path.exists() else 0
        self.lib = ctypes.CDLL(str(self.lib_path))
        self.has_recovery_compile_v1 = False
        self._bind_signatures()

    @staticmethod
    def _discover_pkg_data_dir() -> Optional[Path]:
        try:
            pkg = importlib.import_module("_zero_mul_bf16_data")
            pkg_file = getattr(pkg, "__file__", None)
            if pkg_file:
                return Path(pkg_file).resolve().parent
            pkg_paths = getattr(pkg, "__path__", None)
            if pkg_paths:
                for entry in pkg_paths:
                    return Path(entry).resolve()
        except Exception:
            pass
        return None

    @staticmethod
    def _locate_or_compile_shared_lib() -> Path:
        env_override = os.environ.get("MATRIX_MINIMAL_LIB_PATH", "").strip()
        if env_override:
            p = Path(env_override).expanduser().resolve()
            if p.exists():
                return p
            raise FileNotFoundError(f"MATRIX_MINIMAL_LIB_PATH={env_override!r} does not exist")

        here = Path(__file__).resolve().parent
        pkg_data_dir = _MatrixMinimalRuntime._discover_pkg_data_dir()
        is_win = sys.platform == "win32"
        lib_name = "matrix_minimal.dll" if is_win else "libmatrix_minimal.so"

        candidate_dirs: List[Path] = []
        if pkg_data_dir is not None:
            candidate_dirs.append(pkg_data_dir)
        for cand_dir in (
            here / "_zero_mul_bf16_data",
            here / "build",
            here.parent / "code" / "build",
            here.parent / "code",
            here,
        ):
            if cand_dir not in candidate_dirs:
                candidate_dirs.append(cand_dir)

        existing_libs = [cand_dir / lib_name for cand_dir in candidate_dirs if (cand_dir / lib_name).exists()]
        if existing_libs:
            if len(existing_libs) == 1:
                return existing_libs[0]
            return max(existing_libs, key=lambda p: p.stat().st_mtime_ns)

        # Locate `matrix_minimal.c` + `matrix_minimal.h` for on-the-fly compilation into tempdir
        src_dirs: List[Path] = []
        if pkg_data_dir is not None:
            src_dirs.append(pkg_data_dir)
        for sd in (
            here / "_zero_mul_bf16_data",
            here.parent / "code",
            here,
        ):
            if sd not in src_dirs:
                src_dirs.append(sd)
        c_src = next(
            (d / "matrix_minimal.c" for d in src_dirs if (d / "matrix_minimal.c").exists() and (d / "matrix_minimal.h").exists()),
            None,
        )
        if c_src is None:
            raise FileNotFoundError(
                f"Could not locate {lib_name} or matrix_minimal.c in {[str(d) for d in candidate_dirs]}."
            )

        h_src = c_src.parent / "matrix_minimal.h"
        digest = hashlib.sha256(h_src.read_bytes() + b"\n" + c_src.read_bytes()).hexdigest()[:16]
        tmp_dir = Path(tempfile.gettempdir())

        if not is_win:
            out_so = tmp_dir / f"libmatrix_minimal_{digest}.so"
            if out_so.exists() and out_so.stat().st_size > 4096:
                return out_so
            cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
            if cc is None:
                raise RuntimeError(
                    f"Prebuilt {lib_name} not found and no C11 compiler (gcc/cc/clang) available to compile {c_src}."
                )
            tmp_so = tmp_dir / f"libmatrix_minimal_{digest}_{os.getpid()}.so.tmp"
            cmd = [
                cc,
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c11",
                str(c_src),
                f"-I{c_src.parent}",
                "-lm",
                "-o",
                str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not tmp_so.exists():
                raise RuntimeError(
                    f"On-the-fly C11 compilation failed ({' '.join(cmd)}): rc={proc.returncode}\n{proc.stderr}"
                )
            os.replace(str(tmp_so), str(out_so))
            return out_so

        # Windows fallback if `matrix_minimal.dll` was not prebuilt
        out_dll = tmp_dir / f"matrix_minimal_{digest}.dll"
        if out_dll.exists() and out_dll.stat().st_size > 4096:
            return out_dll
        cl_bin = shutil.which("cl")
        if cl_bin is not None:
            tmp_dll = tmp_dir / f"matrix_minimal_{digest}_{os.getpid()}.dll"
            cmd_win = [
                cl_bin,
                "/nologo",
                "/O2",
                "/MT",
                "/LD",
                "/std:c11",
                str(c_src),
                f"/I{c_src.parent}",
                f"/Fe:{tmp_dll}",
            ]
            proc = subprocess.run(cmd_win, cwd=str(tmp_dir), capture_output=True, text=True, check=False)
            if proc.returncode == 0 and tmp_dll.exists():
                os.replace(str(tmp_dll), str(out_dll))
                return out_dll
        raise FileNotFoundError(
            f"Compiled {lib_name} not found in {[str(d) for d in candidate_dirs]}; run code/build_code.ps1."
        )

    def _bind_signatures(self) -> None:
        L = self.lib
        i64_p = ctypes.POINTER(ctypes.c_int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        cnt_p = ctypes.POINTER(MmIntCounters)

        L.mm_get_build_info.argtypes = [ctypes.POINTER(MmBuildInfo)]
        L.mm_get_build_info.restype = ctypes.c_int

        L.matmul_classical_c11.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            i64_p,
            i64_p,
            i64_p,
            cnt_p,
        ]
        L.matmul_classical_c11.restype = ctypes.c_int

        L.hyperplane_incidence_create_c11.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        L.hyperplane_incidence_create_c11.restype = ctypes.c_int
        L.hyperplane_incidence_destroy_c11.argtypes = [ctypes.c_void_p]
        L.hyperplane_incidence_destroy_c11.restype = None

        L.incidence_tiled_select_dim_c11.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            u32_p,
            u32_p,
        ]
        L.incidence_tiled_select_dim_c11.restype = ctypes.c_int

        L.incidence_tiled_plan_compile_c11.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            i64_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            u64_p,
            cnt_p,
        ]
        L.incidence_tiled_plan_compile_c11.restype = ctypes.c_int
        L.incidence_tiled_plan_destroy_c11.argtypes = [ctypes.c_void_p]
        L.incidence_tiled_plan_destroy_c11.restype = None

        L.matmul_incidence_tiled_padded_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            i64_p,
            ctypes.c_uint32,
            i64_p,
            i64_p,
            cnt_p,
        ]
        L.matmul_incidence_tiled_padded_c11.restype = ctypes.c_int

        L.solve_incidence_4x4_lines_c11.argtypes = [
            ctypes.c_void_p,
            u32_p,
            u32_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            cnt_p,
        ]
        L.solve_incidence_4x4_lines_c11.restype = ctypes.c_int

        L.compile_hybrid_incidence_additive_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            i64_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(MmHybridInfo),
        ]
        L.compile_hybrid_incidence_additive_c11.restype = ctypes.c_int
        L.hybrid_incidence_additive_destroy_c11.argtypes = [ctypes.c_void_p]
        L.hybrid_incidence_additive_destroy_c11.restype = None

        L.matmul_hybrid_incidence_additive_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            i64_p,
            i64_p,
            cnt_p,
        ]
        L.matmul_hybrid_incidence_additive_c11.restype = ctypes.c_int

        L.matmul_hybrid_transpose_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            i64_p,
            i64_p,
            cnt_p,
        ]
        L.matmul_hybrid_transpose_c11.restype = ctypes.c_int

        L.additive_plan_recover_c11.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            i64_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(MmAdditivePlanInfo),
        ]
        L.additive_plan_recover_c11.restype = ctypes.c_int
        L.additive_plan_destroy_c11.argtypes = [ctypes.c_void_p]
        L.additive_plan_destroy_c11.restype = None

        L.matmul_additive_plan_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            i64_p,
            i64_p,
            cnt_p,
        ]
        L.matmul_additive_plan_c11.restype = ctypes.c_int

        L.apply_inner_frame_shears_c11.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            i64_p,
            i64_p,
            ctypes.c_uint32,
            u32_p,
            u32_p,
            i64_p,
            cnt_p,
        ]
        L.apply_inner_frame_shears_c11.restype = ctypes.c_int

        L.matmul_continued_update_c11.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            ctypes.c_int,
            cnt_p,
        ]
        L.matmul_continued_update_c11.restype = ctypes.c_int

        L.port_action_prepare_c11.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            u32_p,
            u32_p,
            i64_p,
            i64_p,
            i64_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(MmPortActionInfo),
        ]
        L.port_action_prepare_c11.restype = ctypes.c_int
        L.port_action_destroy_c11.argtypes = [ctypes.c_void_p]
        L.port_action_destroy_c11.restype = None
        L.port_action_apply_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            cnt_p,
        ]
        L.port_action_apply_c11.restype = ctypes.c_int

        L.port_solve_prepare_c11.argtypes = [
            ctypes.c_uint32,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            i64_p,
            u32_p,
            u32_p,
            ctypes.POINTER(ctypes.c_void_p),
            cnt_p,
        ]
        L.port_solve_prepare_c11.restype = ctypes.c_int
        L.port_solve_destroy_c11.argtypes = [ctypes.c_void_p]
        L.port_solve_destroy_c11.restype = None
        L.port_solve_c11.argtypes = [ctypes.c_void_p, i64_p, i64_p, cnt_p]
        L.port_solve_c11.restype = ctypes.c_int
        L.port_solve_apply_mod_c11.argtypes = [ctypes.c_void_p, i64_p, i64_p, cnt_p]
        L.port_solve_apply_mod_c11.restype = ctypes.c_int

        L.shuffled_f5_discover_chart_c11.argtypes = [
            ctypes.c_uint32,
            i64_p,
            u32_p,
            u32_p,
            u32_p,
            i64_p,
            i64_p,
            cnt_p,
        ]
        L.shuffled_f5_discover_chart_c11.restype = ctypes.c_int

        L.shuffled_f5_exact_determinant_c11.argtypes = [
            ctypes.c_uint32,
            u32_p,
            u32_p,
            i64_p,
            i64_p,
            i32_p,
            u32_p,
            u64_p,
            ctypes.c_uint32,
            u32_p,
            cnt_p,
        ]
        L.shuffled_f5_exact_determinant_c11.restype = ctypes.c_int

        self.has_recovery_compile_v1 = hasattr(L, "recovery_compile_v1")
        if self.has_recovery_compile_v1:
            L.recovery_compile_v1.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                i64_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            L.recovery_compile_v1.restype = ctypes.c_int32


_MM_RUNTIME: Optional[_MatrixMinimalRuntime] = None


def get_matrix_minimal_runtime() -> _MatrixMinimalRuntime:
    """Load (or compile on Linux if needed) and cache the `matrix_minimal` C11 runtime."""
    global _MM_RUNTIME
    if _MM_RUNTIME is not None and not _MM_RUNTIME.has_recovery_compile_v1:
        try:
            fresh_path = _MatrixMinimalRuntime._locate_or_compile_shared_lib()
            if (
                fresh_path != _MM_RUNTIME.lib_path
                or (fresh_path.exists() and fresh_path.stat().st_mtime_ns != _MM_RUNTIME._loaded_mtime_ns)
            ):
                _MM_RUNTIME = None
        except Exception:
            pass
    if _MM_RUNTIME is None:
        _MM_RUNTIME = _MatrixMinimalRuntime()
    return _MM_RUNTIME


def is_matrix_minimal_available() -> bool:
    """Return `True` if `matrix_minimal` is prebuilt or compilable on the current host."""
    try:
        _ = get_matrix_minimal_runtime()
        return True
    except Exception:
        return False


# =========================================================================
# Tensor / NumPy Conversion Helpers
# =========================================================================


def _to_cpu_i64_tensor(x: TensorOrArray, *, name: str = "input") -> Tuple[torch.Tensor, bool, Optional[torch.device]]:
    """Normalize a PyTorch `int64` tensor or NumPy integer array to a contiguous CPU `torch.int64` tensor.

    Returns `(cpu_tensor, was_torch, orig_torch_device)`.
    """
    if isinstance(x, torch.Tensor):
        if x.dtype != torch.int64:
            raise TypeError(f"{name} must have dtype torch.int64, got {x.dtype}")
        return x.detach().to(device="cpu", dtype=torch.int64).contiguous(), True, x.device
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must be an integer array or torch.int64 tensor, got {arr.dtype}")
    arr64 = np.ascontiguousarray(arr, dtype=np.int64)
    return torch.from_numpy(arr64), False, None


def _to_contiguous_np_i64(x: TensorOrArray, *, name: str = "input") -> Tuple[np.ndarray, bool, Optional[torch.device]]:
    if isinstance(x, torch.Tensor):
        if x.dtype != torch.int64:
            raise TypeError(f"{name} must have dtype torch.int64, got {x.dtype}")
        arr = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.int64)
        return arr, True, x.device
    arr_raw = np.asarray(x)
    if not np.issubdtype(arr_raw.dtype, np.integer):
        raise TypeError(f"{name} must be an integer array or torch.int64 tensor, got {arr_raw.dtype}")
    return np.ascontiguousarray(arr_raw, dtype=np.int64), False, None


def _to_contiguous_np_u32(x: TensorOrArray, *, name: str = "indices") -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must have integer dtype, got {arr.dtype}")
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) > 0xFFFFFFFF):
        raise ValueError(f"{name} entries must fit in uint32")
    return np.ascontiguousarray(arr, dtype=np.uint32)


def _restore_output_type(arr: np.ndarray, was_torch: bool, orig_dev: Optional[torch.device]) -> TensorOrArray:
    if was_torch:
        t = torch.from_numpy(arr)
        return t.to(orig_dev) if orig_dev is not None else t
    return arr


def _infer_power_of_5_dim(n_cols: int) -> int:
    dim = 0
    rem = int(n_cols)
    while rem > 1 and (rem % 5 == 0):
        rem //= 5
        dim += 1
    if rem != 1 or dim < 1 or dim > 7:
        raise ValueError(f"Expected N = 5^d with 1 <= d <= 7, got {n_cols}")
    return dim


# =========================================================================
# 1. Multi-Bank Shared-Z Panel (`SharedIncidenceZPanel` & `IncidenceBankGroup`)
# =========================================================================


class SharedIncidenceZPanel:
    """Retained zero-multiplication `F_5^d` hyperplane projection panel `Z = R B`.

    Wraps `t4_incidence_panel_prepare`, `t4_incidence_execute_with_panel`, and
    `t4_incidence_panel_destroy` from `zero_mul_bf16_rust`, computing `Z = R B` once in
    `O(N P log N)` pure additions (`0` multiplications) so `S` sibling `RustIncidenceLinear`
    banks (`[A_0 @ B, ..., A_{S-1} @ B]`) share `Z` without recomputing `R B`.
    """

    def __init__(
        self,
        b_mat: TensorOrArray,
        *,
        dimension: Optional[int] = None,
        num_threads: int = 0,
    ) -> None:
        rt = _ensure_rust_panel_bindings()
        was_torch = isinstance(b_mat, torch.Tensor)
        orig_dev: Optional[torch.device] = b_mat.device if was_torch else None
        if was_torch and b_mat.dtype != torch.int64:
            raise TypeError(f"b_mat must have dtype torch.int64, got {b_mat.dtype}")

        use_gpu_panel = bool(
            was_torch
            and isinstance(b_mat, torch.Tensor)
            and b_mat.is_cuda
            and _zm.is_gpu_ptx_available()
            and getattr(rt, "has_incidence_with_z_gpu_api", False)
        )

        if use_gpu_panel and isinstance(b_mat, torch.Tensor):
            squeeze_vec = b_mat.ndim == 1
            b_gpu_2d = (b_mat.unsqueeze(1) if squeeze_vec else b_mat).contiguous()
            if b_gpu_2d.ndim != 2:
                raise ValueError(f"Expected 1D or 2D right-hand input B, got shape={tuple(b_mat.shape)}")
            n_rows, p_cols = int(b_gpu_2d.shape[0]), int(b_gpu_2d.shape[1])
            b_cpu_opt: Optional[torch.Tensor] = None
        else:
            b_cpu, was_torch, orig_dev = _to_cpu_i64_tensor(b_mat, name="b_mat")
            squeeze_vec = b_cpu.ndim == 1
            b_cpu_opt = b_cpu.unsqueeze(1).contiguous() if squeeze_vec else b_cpu
            if b_cpu_opt.ndim != 2:
                raise ValueError(f"Expected 1D or 2D right-hand input B, got shape={tuple(b_cpu.shape)}")
            n_rows, p_cols = int(b_cpu_opt.shape[0]), int(b_cpu_opt.shape[1])
            b_gpu_2d = None

        inferred_dim = _infer_power_of_5_dim(n_rows)
        if dimension is not None and int(dimension) != inferred_dim:
            raise ValueError(f"dimension={dimension} does not match b_mat rows={n_rows} (5^{inferred_dim})")

        self.dimension = inferred_dim
        self.n_rows = n_rows
        self.p_cols = p_cols
        self.num_threads = int(num_threads)
        self._squeeze_vec = squeeze_vec
        self._was_torch = was_torch
        self._orig_device = orig_dev
        self._b_cpu: Optional[torch.Tensor] = b_cpu_opt
        self._b_gpu: Optional[torch.Tensor] = b_gpu_2d
        self._z_gpu: Optional[torch.Tensor] = None
        self._gpu_max_b: int = 0
        self._src_ptr: Optional[int] = None
        self._panel_ptr: Optional[int] = None
        self.prepare_counters: Dict[str, int] = {
            "multiplications": 0,
            "additions": 0,
            "divisions": 0,
            "total_scalar_ops": 0,
        }

        if p_cols == 0:
            return

        out_src = ctypes.c_void_p(None)
        rc_s = rt.lib.t4_incidence_source_create(ctypes.c_uint32(self.dimension), ctypes.byref(out_src))
        if rc_s != _zm.T4_OK or not out_src.value:
            raise RuntimeError(f"t4_incidence_source_create(d={self.dimension}) failed: rc={rc_s}")
        self._src_ptr = int(out_src.value)

        if use_gpu_panel and self._b_gpu is not None:
            z_gpu = torch.empty((n_rows, p_cols), dtype=torch.int64, device=self._b_gpu.device)
            stream_h = int(torch.cuda.current_stream(self._b_gpu.device).cuda_stream)
            rc_gz = rt.lib.t4_gpu_incidence_transform_z_dev(
                ctypes.c_void_p(self._src_ptr),
                os.fsencode(str(rt.ptx_path)),
                ctypes.c_uint32(p_cols),
                ctypes.c_uint64(self._b_gpu.data_ptr()),
                ctypes.c_uint64(z_gpu.data_ptr()),
                ctypes.c_uint32(1),
                ctypes.c_uint64(stream_h),
            )
            if rc_gz != _zm.T4_OK:
                rt.lib.t4_incidence_source_destroy(ctypes.c_void_p(self._src_ptr))
                self._src_ptr = None
                if rc_gz == _zm.T4_ERR_OVERFLOW:
                    raise OverflowError("Certified int64 overflow during GPU SharedIncidenceZPanel transform")
                raise RuntimeError(
                    f"t4_gpu_incidence_transform_z_dev failed: rc={rc_gz}, cu_err={rt.lib.t4_gpu_last_cu_error()}"
                )
            self._z_gpu = z_gpu
            if hasattr(rt.lib, "t4_incidence_source_adds_per_vec"):
                adds_per_col = int(rt.lib.t4_incidence_source_adds_per_vec(ctypes.c_void_p(self._src_ptr)))
            else:
                adds_per_col = 4 if self.dimension <= 1 else ((20 * self.dimension - 25) * n_rows + 41) // 4
            tot_adds = adds_per_col * p_cols
            self.prepare_counters = {
                "multiplications": 0,
                "additions": tot_adds,
                "divisions": 0,
                "total_scalar_ops": tot_adds,
            }
            return

        self._ensure_cpu_panel_prepared()

    def _ensure_cpu_panel_prepared(self) -> None:
        if self._panel_ptr is not None:
            return
        if self._src_ptr is None:
            raise RuntimeError("SharedIncidenceZPanel has already been closed")
        rt = _ensure_rust_panel_bindings()
        if self._b_cpu is None:
            assert self._b_gpu is not None
            self._b_cpu = self._b_gpu.detach().cpu().contiguous()
        out_panel = ctypes.c_void_p(None)
        cnt = _zm.IncidenceCounters()
        rc_p = rt.lib.t4_incidence_panel_prepare(
            ctypes.c_void_p(self._src_ptr),
            ctypes.c_uint32(self.p_cols),
            ctypes.cast(self._b_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_uint32(self.num_threads),
            ctypes.byref(out_panel),
            ctypes.byref(cnt),
        )
        if rc_p != _zm.T4_OK or not out_panel.value:
            if self._z_gpu is None:
                rt.lib.t4_incidence_source_destroy(ctypes.c_void_p(self._src_ptr))
                self._src_ptr = None
            if rc_p == _zm.T4_ERR_OVERFLOW:
                raise OverflowError("Certified int64/i128 overflow during t4_incidence_panel_prepare")
            raise RuntimeError(f"t4_incidence_panel_prepare failed: rc={rc_p}")
        self._panel_ptr = int(out_panel.value)
        self.prepare_counters = cnt.to_dict()

    @classmethod
    def prepare(
        cls,
        b_mat: TensorOrArray,
        *,
        dimension: Optional[int] = None,
        num_threads: int = 0,
    ) -> "SharedIncidenceZPanel":
        """Prepare and return a retained `Z = R B` hyperplane panel."""
        return cls(b_mat, dimension=dimension, num_threads=num_threads)

    def execute_bank(
        self,
        bank: _zm.RustIncidenceLinear,
        *,
        num_threads: Optional[int] = None,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Contract `bank @ B` against this already-prepared `Z = R B` panel (`0` `R B` recomputation)."""
        if bank._cpu_plan_ptr is None:
            raise RuntimeError("RustIncidenceLinear bank has already been closed")
        if bank.in_features != self.n_rows:
            raise ValueError(
                f"Bank in_features={bank.in_features} does not match panel n_rows={self.n_rows}"
            )
        if self.p_cols == 0:
            empty_np = np.empty((bank.out_features, 0), dtype=np.int64)
            if self._squeeze_vec:
                empty_np = empty_np[:, 0]
            out_empty = _restore_output_type(empty_np, self._was_torch, self._orig_device)
            return (out_empty, {"multiplications": 0, "additions": 0, "divisions": 0, "total_scalar_ops": 0}) if return_counters else out_empty

        if self._src_ptr is None:
            raise RuntimeError("SharedIncidenceZPanel has already been closed")

        rt = _ensure_rust_panel_bindings()
        if (
            self._z_gpu is not None
            and self._b_gpu is not None
            and (not return_counters)
            and bank.backend != "cpu"
            and getattr(rt, "has_incidence_with_z_gpu_api", False)
        ):
            dev_idx = int(self._z_gpu.device.index or 0)
            gp = bank._ensure_gpu_plan(dev_idx)
            out_gpu = torch.empty((bank.out_features, self.p_cols), dtype=torch.int64, device=self._z_gpu.device)
            stream_h = int(torch.cuda.current_stream(self._z_gpu.device).cuda_stream)
            rc_g = rt.lib.t4_gpu_incidence_execute_with_z_dev(
                ctypes.c_void_p(gp),
                ctypes.c_uint32(self.p_cols),
                ctypes.c_uint64(self._b_gpu.data_ptr()),
                ctypes.c_uint64(self._z_gpu.data_ptr()),
                ctypes.c_uint64(0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(out_gpu.data_ptr()),
                ctypes.c_uint32(1 if bank.certify_overflow else 0),
                ctypes.c_uint64(stream_h),
            )
            if rc_g != _zm.T4_OK:
                if rc_g == _zm.T4_ERR_OVERFLOW:
                    raise OverflowError("Certified int64 overflow during GPU SharedIncidenceZPanel execute_bank")
                raise RuntimeError(
                    f"t4_gpu_incidence_execute_with_z_dev failed: rc={rc_g}, cu_err={rt.lib.t4_gpu_last_cu_error()}"
                )
            res_g = out_gpu.squeeze(1) if self._squeeze_vec else out_gpu
            if self._orig_device is not None and res_g.device != self._orig_device:
                res_g = res_g.to(self._orig_device)
            return res_g

        self._ensure_cpu_panel_prepared()
        assert self._panel_ptr is not None and self._b_cpu is not None
        nt = self.num_threads if num_threads is None else int(num_threads)
        out_cpu = torch.empty((bank.out_features, self.p_cols), dtype=torch.int64, device="cpu")
        cnt = _zm.IncidenceCounters() if return_counters else None
        cnt_arg = ctypes.byref(cnt) if cnt is not None else None

        rc = rt.lib.t4_incidence_execute_with_panel(
            ctypes.c_void_p(bank._cpu_plan_ptr),
            ctypes.c_void_p(self._panel_ptr),
            ctypes.cast(self._b_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            ctypes.cast(out_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_uint32(nt),
            cnt_arg,
        )
        if rc != _zm.T4_OK:
            if rc == _zm.T4_ERR_OVERFLOW:
                raise OverflowError("Certified int64 overflow during t4_incidence_execute_with_panel")
            raise RuntimeError(f"t4_incidence_execute_with_panel failed: rc={rc}")

        res_t = out_cpu.squeeze(1) if self._squeeze_vec else out_cpu
        if self._was_torch:
            out_final: TensorOrArray = res_t.to(self._orig_device) if self._orig_device is not None else res_t
        else:
            out_final = res_t.numpy()

        if return_counters:
            assert cnt is not None
            return out_final, cnt.to_dict()
        return out_final

    def close(self) -> None:
        rt = _ensure_rust_panel_bindings()
        self._z_gpu = None
        self._b_gpu = None
        if self._panel_ptr is not None:
            rt.lib.t4_incidence_panel_destroy(ctypes.c_void_p(self._panel_ptr))
            self._panel_ptr = None
        if self._src_ptr is not None:
            rt.lib.t4_incidence_source_destroy(ctypes.c_void_p(self._src_ptr))
            self._src_ptr = None

    def __enter__(self) -> "SharedIncidenceZPanel":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class IncidenceBankGroup(nn.Module):
    """Multi-bank `F_5^d` incidence module sharing a single `Z = R B` transform across `S` sibling banks.

    Evaluates `[A_0 @ B, A_1 @ B, ..., A_{S-1} @ B]` (such as fused `Q/K/V`, `Gate/Up`, or multi-operator
    ensembles) by preparing `Z = R B` once via `SharedIncidenceZPanel` and executing all `S` banks
    against the retained panel (`S x` amortization of the `O(N^2 log N)` radix-5 projection).
    """

    def __init__(
        self,
        banks: Sequence[_zm.RustIncidenceLinear],
        *,
        num_threads: int = 0,
    ) -> None:
        super().__init__()
        if not banks:
            raise ValueError("IncidenceBankGroup requires at least 1 RustIncidenceLinear bank")
        dim0 = banks[0].dimension
        in_f0 = banks[0].in_features
        for idx, b in enumerate(banks):
            if b.dimension != dim0 or b.in_features != in_f0:
                raise ValueError(
                    f"Bank {idx} has (dim={b.dimension}, in_features={b.in_features}) != ({dim0}, {in_f0})"
                )
        self.dimension = dim0
        self.in_features = in_f0
        self.bank_rows = tuple(int(b.out_features) for b in banks)
        self.num_banks = len(banks)
        self.num_threads = int(num_threads)
        self.banks = nn.ModuleList(list(banks))

    @classmethod
    def from_dense_blind(
        cls,
        weight_banks: Sequence[TensorOrArray],
        *,
        max_taps_per_row: int = 0,
        pure_ktap: bool = False,
        backend: str = "auto",
        num_threads: int = 0,
        certify_overflow: bool = True,
    ) -> "IncidenceBankGroup":
        """Compile `S` raw dense `[M_s, 5^d]` `int64` matrices into a shared-`Z` `IncidenceBankGroup`."""
        if not weight_banks:
            raise ValueError("weight_banks must contain at least 1 matrix")
        compiled: List[_zm.RustIncidenceLinear] = []
        for w in weight_banks:
            w_t, _, _ = _to_cpu_i64_tensor(w, name="weight_bank")
            compiled.append(
                _zm.RustIncidenceLinear.from_dense_blind(
                    w_t,
                    max_taps_per_row=max_taps_per_row,
                    pure_ktap=pure_ktap,
                    backend=backend,
                    num_threads=num_threads,
                    certify_overflow=certify_overflow,
                )
            )
        return cls(compiled, num_threads=num_threads)

    @classmethod
    def from_ktap_csr_banks(
        cls,
        dimension: int,
        csr_banks: Sequence[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, int]],
        *,
        backend: str = "auto",
        num_threads: int = 0,
        certify_overflow: bool = True,
    ) -> "IncidenceBankGroup":
        """Construct from `S` `(m_rows, row_ptr, col_idx, values, denominator)` CSR tuples."""
        if not csr_banks:
            raise ValueError("csr_banks must contain at least 1 CSR tuple")
        compiled = [
            _zm.RustIncidenceLinear.from_ktap_csr(
                dimension,
                m_rows,
                rp,
                ci,
                vv,
                denominator=denom,
                backend=backend,
                num_threads=num_threads,
                certify_overflow=certify_overflow,
            )
            for (m_rows, rp, ci, vv, denom) in csr_banks
        ]
        return cls(compiled, num_threads=num_threads)

    def prepare_panel(self, b_mat: TensorOrArray) -> SharedIncidenceZPanel:
        """Prepare a `SharedIncidenceZPanel` (`Z = R B`) for right-hand operand `b_mat`."""
        return SharedIncidenceZPanel(
            b_mat,
            dimension=self.dimension,
            num_threads=self.num_threads,
        )

    def execute_with_panel(
        self,
        panel: SharedIncidenceZPanel,
        *,
        return_counters: bool = False,
    ) -> Union[List[TensorOrArray], Tuple[List[TensorOrArray], Dict[str, Any]]]:
        """Execute all `S` banks against an already-prepared `SharedIncidenceZPanel`."""
        outputs: List[TensorOrArray] = []
        per_bank_counters: List[Dict[str, int]] = []
        tot_mul = int(panel.prepare_counters["multiplications"])
        tot_add = int(panel.prepare_counters["additions"])
        tot_div = int(panel.prepare_counters["divisions"])
        tot_ops = int(panel.prepare_counters["total_scalar_ops"])

        for bank in self.banks:
            assert isinstance(bank, _zm.RustIncidenceLinear)
            if return_counters:
                res_b, cnt_b = panel.execute_bank(bank, num_threads=self.num_threads, return_counters=True)  # type: ignore[misc]
                outputs.append(res_b)
                per_bank_counters.append(cnt_b)
                tot_mul += int(cnt_b["multiplications"])
                tot_add += int(cnt_b["additions"])
                tot_div += int(cnt_b["divisions"])
                tot_ops += int(cnt_b["total_scalar_ops"])
            else:
                res_b = panel.execute_bank(bank, num_threads=self.num_threads, return_counters=False)  # type: ignore[assignment]
                outputs.append(res_b)

        if return_counters:
            summary = {
                "prepare_z_counters": dict(panel.prepare_counters),
                "per_bank_readout_counters": per_bank_counters,
                "multiplications": tot_mul,
                "additions": tot_add,
                "divisions": tot_div,
                "total_scalar_ops": tot_ops,
            }
            return outputs, summary
        return outputs

    def matmul_right(
        self,
        b_mat: TensorOrArray,
        *,
        panel: Optional[SharedIncidenceZPanel] = None,
        return_counters: bool = False,
    ) -> Union[List[TensorOrArray], Tuple[List[TensorOrArray], Dict[str, Any]]]:
        """Evaluate `[A_0 @ B, ..., A_{S-1} @ B]` sharing one `Z = R B` panel across all `S` banks."""
        if panel is not None:
            return self.execute_with_panel(panel, return_counters=return_counters)
        with self.prepare_panel(b_mat) as shared_panel:
            return self.execute_with_panel(shared_panel, return_counters=return_counters)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """PyTorch `nn.Linear`-convention forward pass: `x` `[..., N] -> Tuple[[..., M_0], ..., [..., M_{S-1}]]`."""
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected trailing dimension {self.in_features}, got {tuple(x.shape)}")
        lead_shape = x.shape[:-1]
        p_drives = 1
        for s in lead_shape:
            p_drives *= int(s)
        x_2d = x.reshape(p_drives, self.in_features)
        b_col = x_2d.t().contiguous()
        outs_mp = self.matmul_right(b_col, return_counters=False)
        assert isinstance(outs_mp, list)
        result_views: List[torch.Tensor] = []
        for m_s, out_t in zip(self.bank_rows, outs_mp):
            assert isinstance(out_t, torch.Tensor)
            result_views.append(out_t.t().contiguous().view(*lead_shape, m_s))
        return tuple(result_views)

    def close(self) -> None:
        for bank in self.banks:
            if isinstance(bank, _zm.RustIncidenceLinear):
                bank.close()


# =========================================================================
# 2. Arbitrary-Shape Non-5^d Block-Tiled & Boyer-Moore Incidence Layer
# =========================================================================


def plan_radix5_column_tiles(
    k_cols: int,
    *,
    max_dim: int = 6,
    max_tiles: int = 6,
) -> List[Tuple[int, int, int, int]]:
    """Partition arbitrary inner width `K >= 1` into `(col_start, col_end, tile_5powd, dim)` blocks.

    Chooses multi-scale `5^d` tiles (`5^d in {5, 25, 125, 625, 3125, 15625}`) minimizing padded
    columns while keeping tile count bounded (`<= max_tiles` whenever `K <= max_tiles * 5^max_dim`),
    achieving `< 4%` padding overhead across standard Transformer widths (`1024, 1536, 2048, 3584, 4096`).
    """
    if k_cols <= 0:
        raise ValueError(f"k_cols must be >= 1, got {k_cols}")
    if max_dim < 1 or max_dim > 7:
        raise ValueError(f"max_dim must satisfy 1 <= max_dim <= 7, got {max_dim}")
    if max_tiles < 1:
        raise ValueError(f"max_tiles must be >= 1, got {max_tiles}")

    # Fast exact check if K is already a supported power 5^d
    rem_exact = int(k_cols)
    d_exact = 0
    while rem_exact > 1 and (rem_exact % 5 == 0):
        rem_exact //= 5
        d_exact += 1
    if rem_exact == 1 and 1 <= d_exact <= 7:
        return [(0, int(k_cols), int(k_cols), d_exact)]

    powers = [(d, 5 ** d) for d in range(max_dim, 0, -1)]
    best_plan: Optional[List[Tuple[int, int, int, int]]] = None

    for min_d in range(1, max_dim + 1):
        min_w = 5 ** min_d
        allowed = [(d, w) for (d, w) in powers if d >= min_d]
        tiles: List[Tuple[int, int, int, int]] = []
        pos = 0
        while pos < k_cols:
            rem = k_cols - pos
            picked = next(((d, w) for (d, w) in allowed if w <= rem), None)
            if picked is not None:
                d_sel, w_sel = picked
                tiles.append((pos, pos + w_sel, w_sel, d_sel))
                pos += w_sel
            else:
                # Final partial block (< min_w) padded up to min_w = 5^min_d
                tiles.append((pos, k_cols, min_w, min_d))
                pos = k_cols

        eff_budget = max(max_tiles, (k_cols + (5 ** max_dim) - 1) // (5 ** max_dim) + 4)
        if len(tiles) <= eff_budget:
            best_plan = tiles
            break

    if best_plan is None:
        # Fallback uniform ceiling tiles at max_dim
        top_w = 5 ** max_dim
        best_plan = []
        for pos in range(0, k_cols, top_w):
            end = min(k_cols, pos + top_w)
            best_plan.append((pos, end, top_w, max_dim))
    return best_plan


def _checked_i64_add_tensors(acc: torch.Tensor, delta: torch.Tensor, certify_overflow: bool) -> torch.Tensor:
    out = acc + delta
    if certify_overflow:
        overflow_mask = ((acc ^ delta) >= 0) & ((acc ^ out) < 0)
        if bool(overflow_mask.any().item()):
            raise OverflowError("Certified int64 overflow while summing tiled incidence sub-products")
    return out


class ArbitraryShapeIncidenceLinear(nn.Module):
    """Exact `int64` incidence & additive-untangling linear operator for arbitrary `[M, K]` shapes.

    Lifts the `n_cols == 5^d` constraint across two exact execution modes:
      - `mode="tiled_incidence"` (default): partitions `K` into multi-scale `5^d` column blocks via
        `plan_radix5_column_tiles` and executes compiled multi-core Rust or `SM 7.0+` CUDA PTX
        `RustIncidenceLinear` tiles with `0` error and `< 4%` padding on standard LLM dimensions.
      - `mode="boyer_moore_additive"`: invokes C11 `additive_plan_recover_c11` and
        `matmul_additive_plan_c11` (`A = u 1^T + 1 v^T + E` reference-row Boyer-Moore majority
        recovery directly on arbitrary rectangular `[M, K]` without padding).
    """

    def __init__(
        self,
        weight_i64: TensorOrArray,
        *,
        mode: str = "tiled_incidence",
        max_tile_dim: int = 6,
        max_tiles: int = 6,
        max_taps_per_row: int = 0,
        pure_ktap: bool = False,
        backend: str = "auto",
        num_threads: int = 0,
        certify_overflow: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("tiled_incidence", "boyer_moore_additive", "auto"):
            raise ValueError(f"Unsupported mode={mode!r}")

        w_cpu, _, _ = _to_cpu_i64_tensor(weight_i64, name="weight_i64")
        if w_cpu.ndim != 2:
            raise ValueError(f"Expected 2D int64 matrix [M, K], got shape={tuple(w_cpu.shape)}")
        m_rows, k_cols = int(w_cpu.shape[0]), int(w_cpu.shape[1])
        if m_rows <= 0 or k_cols <= 0:
            raise ValueError(f"Matrix dimensions must be positive, got [{m_rows}, {k_cols}]")

        self.out_features = m_rows
        self.in_features = k_cols
        self.backend = backend
        self.num_threads = int(num_threads)
        self.certify_overflow = bool(certify_overflow)

        self.tile_specs: List[Tuple[int, int, int, int]] = []
        self.tiles = nn.ModuleList()
        self._c11_additive_plan_ptr: Optional[int] = None
        self.additive_info: Optional[Dict[str, int]] = None

        if mode == "boyer_moore_additive":
            self.active_mode = "boyer_moore_additive"
            self._compile_c11_additive(w_cpu)
        elif mode == "tiled_incidence":
            self.active_mode = "tiled_incidence"
            self._compile_tiled_incidence(
                w_cpu,
                max_tile_dim=max_tile_dim,
                max_tiles=max_tiles,
                max_taps_per_row=max_taps_per_row,
                pure_ktap=pure_ktap,
            )
        else:
            # `mode == "auto"`: always build CPU+GPU tiled incidence, and also compare C11 Boyer-Moore
            # when `matrix_minimal` is available and `backend == "cpu"`.
            self._compile_tiled_incidence(
                w_cpu,
                max_tile_dim=max_tile_dim,
                max_tiles=max_tiles,
                max_taps_per_row=max_taps_per_row,
                pure_ktap=pure_ktap,
            )
            self.active_mode = "tiled_incidence"
            if backend == "cpu" and is_matrix_minimal_available():
                self._compile_c11_additive(w_cpu)
                assert self.additive_info is not None
                tiled_params = sum(int(t.info.total_retained_parameters) for t in self.tiles)  # type: ignore[attr-defined]
                if int(self.additive_info["total_retained_parameters"]) < tiled_params:
                    self.active_mode = "boyer_moore_additive"

    def _compile_tiled_incidence(
        self,
        w_cpu: torch.Tensor,
        *,
        max_tile_dim: int,
        max_tiles: int,
        max_taps_per_row: int,
        pure_ktap: bool,
    ) -> None:
        m_rows, k_cols = int(w_cpu.shape[0]), int(w_cpu.shape[1])
        specs = plan_radix5_column_tiles(k_cols, max_dim=max_tile_dim, max_tiles=max_tiles)
        self.tile_specs = specs
        compiled_tiles: List[_zm.RustIncidenceLinear] = []
        for c0, c1, tile_w, _dim in specs:
            w_slice = w_cpu[:, c0:c1]
            actual_w = c1 - c0
            if actual_w < tile_w:
                w_pad = torch.zeros((m_rows, tile_w), dtype=torch.int64, device="cpu")
                w_pad[:, :actual_w] = w_slice
                w_block = w_pad
            else:
                w_block = w_slice.contiguous()
            compiled_tiles.append(
                _zm.RustIncidenceLinear.from_dense_blind(
                    w_block,
                    max_taps_per_row=max_taps_per_row,
                    pure_ktap=pure_ktap,
                    backend=self.backend,
                    num_threads=self.num_threads,
                    certify_overflow=self.certify_overflow,
                )
            )
        self.tiles = nn.ModuleList(compiled_tiles)

    def _compile_c11_additive(self, w_cpu: torch.Tensor) -> None:
        mm = get_matrix_minimal_runtime()
        m_rows, k_cols = int(w_cpu.shape[0]), int(w_cpu.shape[1])
        out_plan = ctypes.c_void_p(None)
        ainfo = MmAdditivePlanInfo()
        rc = mm.lib.additive_plan_recover_c11(
            ctypes.c_uint32(m_rows),
            ctypes.c_uint32(k_cols),
            ctypes.cast(w_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(out_plan),
            ctypes.byref(ainfo),
        )
        _raise_mm_error("additive_plan_recover_c11", rc)
        if not out_plan.value:
            raise RuntimeError("additive_plan_recover_c11 returned NULL plan")
        self._c11_additive_plan_ptr = int(out_plan.value)
        self.additive_info = ainfo.to_dict()

    @classmethod
    def from_dense_blind(
        cls,
        weight_i64: TensorOrArray,
        **kwargs: Any,
    ) -> "ArbitraryShapeIncidenceLinear":
        """Construct an `ArbitraryShapeIncidenceLinear` layer from any dense `[M, K]` `int64` matrix."""
        return cls(weight_i64, **kwargs)

    @classmethod
    def from_boyer_moore_c11(
        cls,
        weight_i64: TensorOrArray,
    ) -> "ArbitraryShapeIncidenceLinear":
        """Construct directly using C11 `additive_plan_recover_c11` (`A = u 1^T + 1 v^T + E`)."""
        return cls(weight_i64, mode="boyer_moore_additive")

    @property
    def padded_in_features(self) -> int:
        if not self.tile_specs:
            return self.in_features
        return sum(tile_w for (_c0, _c1, tile_w, _d) in self.tile_specs)

    @property
    def padding_overhead_pct(self) -> float:
        return 100.0 * float(self.padded_in_features - self.in_features) / float(self.in_features)

    @property
    def dense_i64_bytes(self) -> int:
        return self.out_features * self.in_features * 8

    @property
    def packed_csr_bytes(self) -> int:
        if self.active_mode == "boyer_moore_additive" and self.additive_info is not None:
            return int(
                (self.additive_info["retained_u_nnz"] + self.additive_info["retained_v_nnz"]) * 12
                + self.additive_info["retained_exceptions"] * 16
            )
        return sum(int(t.packed_csr_bytes) for t in self.tiles)  # type: ignore[attr-defined]

    def matmul_boyer_moore_c11(
        self,
        b_mat: TensorOrArray,
        *,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Execute exact `[M, K] @ [K, P]` using C11 `matmul_additive_plan_c11`."""
        if self._c11_additive_plan_ptr is None:
            raise RuntimeError("Boyer-Moore C11 additive plan was not compiled on this instance")
        b_np, was_torch, orig_dev = _to_contiguous_np_i64(b_mat, name="b_mat")
        squeeze_vec = b_np.ndim == 1
        b_2d = b_np[:, None] if squeeze_vec else b_np
        if b_2d.ndim != 2 or int(b_2d.shape[0]) != self.in_features:
            raise ValueError(f"Expected B shape [{self.in_features}, P], got {tuple(b_np.shape)}")
        p_cols = int(b_2d.shape[1])
        if p_cols == 0:
            empty_np = np.empty((self.out_features, 0), dtype=np.int64)
            if squeeze_vec:
                empty_np = empty_np[:, 0]
            out_e = _restore_output_type(empty_np, was_torch, orig_dev)
            return (out_e, {"multiplications": 0, "additions": 0, "divisions": 0, "total_scalar_ops": 0}) if return_counters else out_e

        b_c = np.ascontiguousarray(b_2d, dtype=np.int64)
        out_np = np.empty((self.out_features, p_cols), dtype=np.int64)
        cnt = MmIntCounters() if return_counters else None
        mm = get_matrix_minimal_runtime()
        rc = mm.lib.matmul_additive_plan_c11(
            ctypes.c_void_p(self._c11_additive_plan_ptr),
            ctypes.c_uint32(p_cols),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(cnt) if cnt is not None else None,
        )
        _raise_mm_error("matmul_additive_plan_c11", rc)
        res_np = out_np[:, 0] if squeeze_vec else out_np
        res = _restore_output_type(res_np, was_torch, orig_dev)
        if return_counters:
            assert cnt is not None
            return res, cnt.to_dict()
        return res

    def matmul_right(
        self,
        b_mat: TensorOrArray,
        *,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Evaluate exact `A @ B` (`[M, K] @ [K, P] -> [M, P]`) for arbitrary inner dimension `K`."""
        if self.active_mode == "boyer_moore_additive":
            return self.matmul_boyer_moore_c11(b_mat, return_counters=return_counters)

        was_torch = isinstance(b_mat, torch.Tensor)
        if was_torch:
            assert isinstance(b_mat, torch.Tensor)
            if b_mat.dtype != torch.int64:
                raise TypeError(f"Expected torch.int64 input, got {b_mat.dtype}")
            b_t = b_mat
        else:
            arr, _, _ = _to_contiguous_np_i64(b_mat, name="b_mat")
            b_t = torch.from_numpy(arr)

        squeeze_vec = b_t.ndim == 1
        b_2d = b_t.unsqueeze(1) if squeeze_vec else b_t
        if b_2d.ndim != 2 or int(b_2d.shape[0]) != self.in_features:
            raise ValueError(f"Expected B shape [{self.in_features}, P], got {tuple(b_t.shape)}")
        p_cols = int(b_2d.shape[1])
        if p_cols == 0:
            empty_t = torch.empty((self.out_features, 0), dtype=torch.int64, device=b_t.device)
            res_empty = empty_t.squeeze(1) if squeeze_vec else empty_t
            out_e: TensorOrArray = res_empty if was_torch else res_empty.cpu().numpy()
            return (out_e, {"multiplications": 0, "additions": 0, "divisions": 0, "total_scalar_ops": 0}) if return_counters else out_e

        acc_out: Optional[torch.Tensor] = None
        tot_cnt = {"multiplications": 0, "additions": 0, "divisions": 0, "total_scalar_ops": 0}

        for tile_mod, (c0, c1, tile_w, _dim) in zip(self.tiles, self.tile_specs):
            assert isinstance(tile_mod, _zm.RustIncidenceLinear)
            b_slice = b_2d[c0:c1, :]
            actual_w = c1 - c0
            if actual_w < tile_w:
                b_pad = torch.zeros((tile_w, p_cols), dtype=torch.int64, device=b_2d.device)
                b_pad[:actual_w, :] = b_slice
                b_block = b_pad
            else:
                b_block = b_slice.contiguous()

            if return_counters:
                part_out, part_cnt = tile_mod.matmul_right(b_block, return_counters=True)
                assert isinstance(part_out, torch.Tensor)
                for k_name in tot_cnt:
                    tot_cnt[k_name] += int(part_cnt.get(k_name, 0))
            else:
                part_out = tile_mod.matmul_right(b_block, return_counters=False)  # type: ignore[assignment]
                assert isinstance(part_out, torch.Tensor)

            if acc_out is None:
                acc_out = part_out
            else:
                if return_counters:
                    tot_cnt["additions"] += self.out_features * p_cols
                    tot_cnt["total_scalar_ops"] += self.out_features * p_cols
                acc_out = _checked_i64_add_tensors(acc_out, part_out, self.certify_overflow)

        assert acc_out is not None
        final_t = acc_out.squeeze(1) if squeeze_vec else acc_out
        final_out: TensorOrArray = final_t if was_torch else final_t.cpu().numpy()
        if return_counters:
            return final_out, tot_cnt
        return final_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch `nn.Linear`-compatible forward pass: `x` of shape `[..., K] -> [..., M]` (`x @ A^T`)."""
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected trailing dimension {self.in_features}, got {tuple(x.shape)}")
        lead_shape = x.shape[:-1]
        p_drives = 1
        for s in lead_shape:
            p_drives *= int(s)
        x_2d = x.reshape(p_drives, self.in_features)
        b_col = x_2d.t().contiguous()
        out_mp = self.matmul_right(b_col, return_counters=False)
        assert isinstance(out_mp, torch.Tensor)
        return out_mp.t().contiguous().view(*lead_shape, self.out_features)

    def close(self) -> None:
        for t in self.tiles:
            if isinstance(t, _zm.RustIncidenceLinear):
                t.close()
        if self._c11_additive_plan_ptr is not None:
            mm = get_matrix_minimal_runtime()
            mm.lib.additive_plan_destroy_c11(ctypes.c_void_p(self._c11_additive_plan_ptr))
            self._c11_additive_plan_ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# =========================================================================
# 3A. Universal Degree-3 Port-Connector Operator & Schur-Woodbury PortSolve
# =========================================================================


class Degree3PortSolver:
    """Python bridge for Paper 2's degree-3 `PortAction` and exact `F_65537` `PortSolve` C11 kernels.

    Covers universal degree-3 port-connector graphs of order `N = 2 n^2 - n` (`5 n^2 - 4 n` sparse
    edges) perturbed by dense rank-2 backgrounds `u * 1^T + 1 * v^T`:
      - `apply(x, transpose=False, use_double=False)`: exact `int64` or IEEE-754 `float64` operator
        evaluation via `port_action_apply_c11` (`2.35x` vs. C11 CSR+rank-2).
      - `solve_mod65537(rhs)` & `apply_mod65537(x)`: exact `O(N)` Schur-complement + `2x2` Woodbury
        linear solver over `F_65537` (`3,259x` cold / `63.2x` cached speedup vs. `FLINT 0.9.0`
        `nmod_mat`, `5.22x` vs. pre-factored SuperLU).
    """

    FIELD_MODULUS = 65537

    def __init__(
        self,
        *,
        n_grid: int,
        matrix_order: int,
        action_plan_ptr: Optional[int] = None,
        action_info: Optional[Dict[str, int]] = None,
        solve_plan_ptr: Optional[int] = None,
        solve_prepare_counters: Optional[Dict[str, int]] = None,
    ) -> None:
        self.n_grid = int(n_grid)
        self.matrix_order = int(matrix_order)
        self._action_plan_ptr = action_plan_ptr
        self.action_info = action_info
        self._solve_plan_ptr = solve_plan_ptr
        self.solve_prepare_counters = solve_prepare_counters

    @classmethod
    def from_connector(
        cls,
        n_grid: int,
        external_w: TensorOrArray,
        *,
        row_left: Optional[TensorOrArray] = None,
        row_right: Optional[TensorOrArray] = None,
        col_left: Optional[TensorOrArray] = None,
        col_right: Optional[TensorOrArray] = None,
        u_int: Optional[TensorOrArray] = None,
        v_int: Optional[TensorOrArray] = None,
        row_perm: Optional[TensorOrArray] = None,
        col_perm: Optional[TensorOrArray] = None,
        prepare_action: bool = True,
        prepare_solve: bool = True,
    ) -> "Degree3PortSolver":
        """Construct both `PortActionPlan` and `PortSolvePlan` from an `n x n` port weight grid."""
        n = int(n_grid)
        if n < 1:
            raise ValueError(f"n_grid must be >= 1, got {n}")
        order_n = 2 * n * n - n
        mm = get_matrix_minimal_runtime()
        i64_p = ctypes.POINTER(ctypes.c_int64)
        u32_p = ctypes.POINTER(ctypes.c_uint32)

        w_np, _, _ = _to_contiguous_np_i64(external_w, name="external_w")
        w_flat = np.ascontiguousarray(w_np.reshape(-1), dtype=np.int64)
        if w_flat.size != n * n:
            raise ValueError(f"external_w must have n^2 = {n * n} entries, got {w_flat.size}")

        n_aux = n * (n - 1)

        def _opt_conn(arr_opt: Optional[TensorOrArray], label: str) -> Optional[np.ndarray]:
            if arr_opt is None:
                return None
            c_np, _, _ = _to_contiguous_np_i64(arr_opt, name=label)
            c_flat = np.ascontiguousarray(c_np.reshape(-1), dtype=np.int64)
            if c_flat.size != n_aux:
                raise ValueError(f"{label} must have n*(n-1) = {n_aux} entries, got {c_flat.size}")
            return c_flat

        rl_np = _opt_conn(row_left, "row_left")
        rr_np = _opt_conn(row_right, "row_right")
        cl_np = _opt_conn(col_left, "col_left")
        cr_np = _opt_conn(col_right, "col_right")

        u_np = (
            np.zeros(order_n, dtype=np.int64)
            if u_int is None
            else np.ascontiguousarray(_to_contiguous_np_i64(u_int, name="u_int")[0].reshape(-1), dtype=np.int64)
        )
        v_np = (
            np.zeros(order_n, dtype=np.int64)
            if v_int is None
            else np.ascontiguousarray(_to_contiguous_np_i64(v_int, name="v_int")[0].reshape(-1), dtype=np.int64)
        )
        if u_np.size != order_n or v_np.size != order_n:
            raise ValueError(f"u_int and v_int must have length N = {order_n}")

        rp_np = None if row_perm is None else _to_contiguous_np_u32(row_perm, name="row_perm").reshape(-1)
        cp_np = None if col_perm is None else _to_contiguous_np_u32(col_perm, name="col_perm").reshape(-1)
        if (rp_np is not None and rp_np.size != order_n) or (cp_np is not None and cp_np.size != order_n):
            raise ValueError(f"row_perm and col_perm must have length N = {order_n}")

        action_ptr_int: Optional[int] = None
        action_info_dict: Optional[Dict[str, int]] = None

        if prepare_action:
            rp_idx = np.arange(order_n, dtype=np.uint32) if rp_np is None else rp_np
            cp_idx = np.arange(order_n, dtype=np.uint32) if cp_np is None else cp_np
            rl_eff = np.ones(n_aux, dtype=np.int64) if rl_np is None else rl_np
            rr_eff = np.ones(n_aux, dtype=np.int64) if rr_np is None else rr_np
            cl_eff = np.ones(n_aux, dtype=np.int64) if cl_np is None else cl_np
            cr_eff = np.ones(n_aux, dtype=np.int64) if cr_np is None else cr_np

            w2 = w_flat.reshape(n, n)
            rl2 = rl_eff.reshape(n, n - 1) if n > 1 else np.empty((n, 0), dtype=np.int64)
            rr2 = rr_eff.reshape(n, n - 1) if n > 1 else np.empty((n, 0), dtype=np.int64)
            cl2 = cl_eff.reshape(n, n - 1) if n > 1 else np.empty((n, 0), dtype=np.int64)
            cr2 = cr_eff.reshape(n, n - 1) if n > 1 else np.empty((n, 0), dtype=np.int64)

            num_edges = 5 * n * n - 4 * n
            er = np.empty(num_edges, dtype=np.uint32)
            ec = np.empty(num_edges, dtype=np.uint32)
            eg = np.empty(num_edges, dtype=np.int64)
            pos = 0
            for ii in range(n):
                for jj in range(n):
                    er[pos] = rp_idx[ii * n + jj]
                    ec[pos] = cp_idx[jj * n + ii]
                    eg[pos] = w2[ii, jj]
                    pos += 1
                for kk in range(n - 1):
                    aa = n * n + ii * (n - 1) + kk
                    r_a = rp_idx[aa]
                    c_a = cp_idx[aa]
                    er[pos] = rp_idx[ii * n + kk]
                    ec[pos] = c_a
                    eg[pos] = rl2[ii, kk]
                    er[pos + 1] = rp_idx[ii * n + kk + 1]
                    ec[pos + 1] = c_a
                    eg[pos + 1] = rr2[ii, kk]
                    er[pos + 2] = r_a
                    ec[pos + 2] = cp_idx[ii * n + kk]
                    eg[pos + 2] = cl2[ii, kk]
                    er[pos + 3] = r_a
                    ec[pos + 3] = cp_idx[ii * n + kk + 1]
                    eg[pos + 3] = cr2[ii, kk]
                    pos += 4

            u_ext = np.empty(order_n, dtype=np.int64)
            v_ext = np.empty(order_n, dtype=np.int64)
            u_ext[rp_idx] = u_np
            v_ext[cp_idx] = v_np

            pa_plan = ctypes.c_void_p(None)
            pa_info = MmPortActionInfo()
            rc_a = mm.lib.port_action_prepare_c11(
                ctypes.c_uint32(n),
                ctypes.c_uint32(order_n),
                ctypes.c_uint32(num_edges),
                er.ctypes.data_as(u32_p),
                ec.ctypes.data_as(u32_p),
                eg.ctypes.data_as(i64_p),
                u_ext.ctypes.data_as(i64_p),
                v_ext.ctypes.data_as(i64_p),
                ctypes.byref(pa_plan),
                ctypes.byref(pa_info),
            )
            _raise_mm_error("port_action_prepare_c11", rc_a)
            action_ptr_int = int(pa_plan.value)  # type: ignore[arg-type]
            action_info_dict = pa_info.to_dict()

        solve_ptr_int: Optional[int] = None
        solve_prep_dict: Optional[Dict[str, int]] = None

        if prepare_solve:
            ps_plan = ctypes.c_void_p(None)
            prep_cnt = MmIntCounters()
            rc_s = mm.lib.port_solve_prepare_c11(
                ctypes.c_uint32(n),
                w_flat.ctypes.data_as(i64_p),
                None if rl_np is None else rl_np.ctypes.data_as(i64_p),
                None if rr_np is None else rr_np.ctypes.data_as(i64_p),
                None if cl_np is None else cl_np.ctypes.data_as(i64_p),
                None if cr_np is None else cr_np.ctypes.data_as(i64_p),
                u_np.ctypes.data_as(i64_p),
                v_np.ctypes.data_as(i64_p),
                None if rp_np is None else rp_np.ctypes.data_as(u32_p),
                None if cp_np is None else cp_np.ctypes.data_as(u32_p),
                ctypes.byref(ps_plan),
                ctypes.byref(prep_cnt),
            )
            if rc_s != MM_OK:
                if action_ptr_int is not None:
                    mm.lib.port_action_destroy_c11(ctypes.c_void_p(action_ptr_int))
                _raise_mm_error("port_solve_prepare_c11", rc_s)
            solve_ptr_int = int(ps_plan.value)  # type: ignore[arg-type]
            solve_prep_dict = prep_cnt.to_dict()

        return cls(
            n_grid=n,
            matrix_order=order_n,
            action_plan_ptr=action_ptr_int,
            action_info=action_info_dict,
            solve_plan_ptr=solve_ptr_int,
            solve_prepare_counters=solve_prep_dict,
        )

    @classmethod
    def from_raw_edges(
        cls,
        input_order_n: int,
        edge_rows: TensorOrArray,
        edge_cols: TensorOrArray,
        edge_gains: TensorOrArray,
        row_u: TensorOrArray,
        col_v: TensorOrArray,
        *,
        matrix_order: Optional[int] = None,
    ) -> "Degree3PortSolver":
        """Prepare a `PortActionPlan` directly from arbitrary degree-`<= 3` directed edges."""
        n = int(input_order_n)
        ord_n = (2 * n * n - n) if matrix_order is None else int(matrix_order)
        er = _to_contiguous_np_u32(edge_rows, name="edge_rows").reshape(-1)
        ec = _to_contiguous_np_u32(edge_cols, name="edge_cols").reshape(-1)
        eg, _, _ = _to_contiguous_np_i64(edge_gains, name="edge_gains")
        eg = eg.reshape(-1)
        ru, _, _ = _to_contiguous_np_i64(row_u, name="row_u")
        cv, _, _ = _to_contiguous_np_i64(col_v, name="col_v")
        ru = ru.reshape(-1)
        cv = cv.reshape(-1)
        if not (er.size == ec.size == eg.size):
            raise ValueError("edge_rows, edge_cols, and edge_gains must have identical length")
        if ru.size != ord_n or cv.size != ord_n:
            raise ValueError(f"row_u and col_v must have length {ord_n}")

        mm = get_matrix_minimal_runtime()
        pa_plan = ctypes.c_void_p(None)
        pa_info = MmPortActionInfo()
        rc = mm.lib.port_action_prepare_c11(
            ctypes.c_uint32(n),
            ctypes.c_uint32(ord_n),
            ctypes.c_uint32(er.size),
            er.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            eg.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ru.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            cv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(pa_plan),
            ctypes.byref(pa_info),
        )
        _raise_mm_error("port_action_prepare_c11", rc)
        return cls(
            n_grid=n,
            matrix_order=ord_n,
            action_plan_ptr=int(pa_plan.value),  # type: ignore[arg-type]
            action_info=pa_info.to_dict(),
        )

    def apply(
        self,
        x_in: TensorOrArray,
        *,
        transpose: bool = False,
        use_double: Optional[bool] = None,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Apply `A' @ X` (or `(A')^T @ X` when `transpose=True`) in exact `int64` or `float64`."""
        if self._action_plan_ptr is None:
            raise RuntimeError("PortActionPlan is not prepared on this Degree3PortSolver")

        was_torch = isinstance(x_in, torch.Tensor)
        orig_dev = x_in.device if isinstance(x_in, torch.Tensor) else None
        if use_double is None:
            if isinstance(x_in, torch.Tensor):
                use_double = x_in.is_floating_point()
            else:
                use_double = np.issubdtype(np.asarray(x_in).dtype, np.floating)

        if use_double:
            arr = (
                np.ascontiguousarray(x_in.detach().cpu().to(torch.float64).numpy(), dtype=np.float64)
                if isinstance(x_in, torch.Tensor)
                else np.ascontiguousarray(np.asarray(x_in), dtype=np.float64)
            )
        else:
            arr, _, _ = _to_contiguous_np_i64(x_in, name="x_in")

        squeeze_1d = arr.ndim == 1
        arr_2d = np.ascontiguousarray(arr[:, None] if squeeze_1d else arr)
        if arr_2d.ndim != 2 or int(arr_2d.shape[0]) != self.matrix_order:
            raise ValueError(f"Expected input shape [{self.matrix_order}, K], got {tuple(arr.shape)}")
        rhs_cols = int(arr_2d.shape[1])
        out_2d = np.empty_like(arr_2d)

        mm = get_matrix_minimal_runtime()
        cnt = MmIntCounters() if return_counters else None
        rc = mm.lib.port_action_apply_c11(
            ctypes.c_void_p(self._action_plan_ptr),
            ctypes.c_int(1 if transpose else 0),
            ctypes.c_int(1 if use_double else 0),
            ctypes.c_uint32(rhs_cols),
            ctypes.c_void_p(arr_2d.ctypes.data),
            ctypes.c_void_p(out_2d.ctypes.data),
            ctypes.byref(cnt) if cnt is not None else None,
        )
        _raise_mm_error("port_action_apply_c11", rc)
        out_arr = out_2d[:, 0] if squeeze_1d else out_2d
        res = _restore_output_type(out_arr, was_torch, orig_dev)
        if return_counters:
            assert cnt is not None
            return res, cnt.to_dict()
        return res

    def solve_mod65537(
        self,
        rhs: TensorOrArray,
        *,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Solve `A' x == rhs (mod 65537)` in `O(N)` exact field operations (supports 1D `[N]` or 2D `[N, K]`)."""
        if self._solve_plan_ptr is None:
            raise RuntimeError("PortSolvePlan is not prepared on this Degree3PortSolver")
        rhs_np, was_torch, orig_dev = _to_contiguous_np_i64(rhs, name="rhs")
        squeeze_1d = rhs_np.ndim == 1
        rhs_2d = rhs_np[:, None] if squeeze_1d else rhs_np
        if rhs_2d.ndim != 2 or int(rhs_2d.shape[0]) != self.matrix_order:
            raise ValueError(f"Expected rhs shape [{self.matrix_order}] or [{self.matrix_order}, K], got {tuple(rhs_np.shape)}")

        k_cols = int(rhs_2d.shape[1])
        out_2d = np.empty((self.matrix_order, k_cols), dtype=np.int64)
        mm = get_matrix_minimal_runtime()
        i64_p = ctypes.POINTER(ctypes.c_int64)
        tot = {"multiplications": 0, "additions": 0, "divisions": 0, "total_scalar_ops": 0}

        for col in range(k_cols):
            r_col = np.ascontiguousarray(rhs_2d[:, col], dtype=np.int64)
            x_col = np.empty(self.matrix_order, dtype=np.int64)
            cnt = MmIntCounters() if return_counters else None
            rc = mm.lib.port_solve_c11(
                ctypes.c_void_p(self._solve_plan_ptr),
                r_col.ctypes.data_as(i64_p),
                x_col.ctypes.data_as(i64_p),
                ctypes.byref(cnt) if cnt is not None else None,
            )
            _raise_mm_error("port_solve_c11", rc)
            out_2d[:, col] = x_col
            if cnt is not None:
                for k_name, v_val in cnt.to_dict().items():
                    tot[k_name] += v_val

        out_arr = out_2d[:, 0] if squeeze_1d else out_2d
        res = _restore_output_type(out_arr, was_torch, orig_dev)
        if return_counters:
            return res, tot
        return res

    def apply_mod65537(
        self,
        x_vec: TensorOrArray,
        *,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Evaluate `y = A' x (mod 65537)` in `O(N)` field operations via `port_solve_apply_mod_c11`."""
        if self._solve_plan_ptr is None:
            raise RuntimeError("PortSolvePlan is not prepared on this Degree3PortSolver")
        x_np, was_torch, orig_dev = _to_contiguous_np_i64(x_vec, name="x_vec")
        if x_np.ndim != 1 or x_np.size != self.matrix_order:
            raise ValueError(f"Expected 1D vector of length {self.matrix_order}, got {tuple(x_np.shape)}")
        y_np = np.empty(self.matrix_order, dtype=np.int64)
        cnt = MmIntCounters() if return_counters else None
        mm = get_matrix_minimal_runtime()
        i64_p = ctypes.POINTER(ctypes.c_int64)
        rc = mm.lib.port_solve_apply_mod_c11(
            ctypes.c_void_p(self._solve_plan_ptr),
            x_np.ctypes.data_as(i64_p),
            y_np.ctypes.data_as(i64_p),
            ctypes.byref(cnt) if cnt is not None else None,
        )
        _raise_mm_error("port_solve_apply_mod_c11", rc)
        res = _restore_output_type(y_np, was_torch, orig_dev)
        if return_counters:
            assert cnt is not None
            return res, cnt.to_dict()
        return res

    def close(self) -> None:
        if self._action_plan_ptr is not None or self._solve_plan_ptr is not None:
            mm = get_matrix_minimal_runtime()
            if self._action_plan_ptr is not None:
                mm.lib.port_action_destroy_c11(ctypes.c_void_p(self._action_plan_ptr))
                self._action_plan_ptr = None
            if self._solve_plan_ptr is not None:
                mm.lib.port_solve_destroy_c11(ctypes.c_void_p(self._solve_plan_ptr))
                self._solve_plan_ptr = None

    def __enter__(self) -> "Degree3PortSolver":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# =========================================================================
# 3B. Hidden-Shuffled F_5^d Blind Discovery, 22,595-Bit Determinant & Q-Solve
# =========================================================================


class ShuffledF5ExactDeterminantAndSolve:
    """Exact `O(N)` arbitrary-precision determinant and `O(N log N)` rational `Q`-solver on `F_5^d` charts.

    Wraps `shuffled_f5_discover_chart_c11`, `shuffled_f5_exact_determinant_c11`, and
    `solve_incidence_4x4_lines_c11` from `matrix_minimal`:
      - Blindly recovers hidden-shuffled row/column `F_5^d` coordinates, odd column gains `v_j`,
        and 5-tap weights `h_{i,0..4}` from raw `64`-bit entries (`A_{i,j} = v_j * h_{i,<p_i,q_j> mod 5}`).
      - Evaluates exact arbitrary-precision signed determinants as Python `int` (`22,595` bits at
        `N = 625`, `29,450x` faster prepared and `3,184x` faster cold than `FLINT` `fmpz_mat.det()`).
      - Solves `A x = y` exactly over `Q` in `(N - 1) / 4` decoupled `4x4` projective-line systems
        (`44.9x` faster prepared and `34.2x` faster cold than `FLINT` Dixon `fmpq_mat.solve()`).
    """

    def __init__(
        self,
        dimension: int,
        row_labels: np.ndarray,
        col_labels: np.ndarray,
        col_gains: np.ndarray,
        row_taps: np.ndarray,
        *,
        discovery_counters: Optional[Dict[str, int]] = None,
    ) -> None:
        d = int(dimension)
        if d < 1 or d > 7:
            raise ValueError(f"Expected 1 <= dimension <= 7, got {d}")
        n = 5 ** d
        self.dimension = d
        self.order_n = n
        self.row_labels = np.ascontiguousarray(row_labels.reshape(n), dtype=np.uint32)
        self.col_labels = np.ascontiguousarray(col_labels.reshape(n), dtype=np.uint32)
        self.col_gains = np.ascontiguousarray(col_gains.reshape(n), dtype=np.int64)
        self.row_taps = np.ascontiguousarray(row_taps.reshape(n, 5), dtype=np.int64)
        self.discovery_counters = discovery_counters

    @classmethod
    def from_dense_blind(cls, a_mat: TensorOrArray) -> "ShuffledF5ExactDeterminantAndSolve":
        """Blindly discover the hidden-shuffled `F_5^d` chart from a raw `[N, N]` `int64` matrix."""
        a_np, _, _ = _to_contiguous_np_i64(a_mat, name="a_mat")
        if a_np.ndim != 2 or a_np.shape[0] != a_np.shape[1]:
            raise ValueError(f"Expected square 2D int64 matrix [N, N], got shape={tuple(a_np.shape)}")
        n_ord = int(a_np.shape[0])
        exp_dim = _infer_power_of_5_dim(n_ord)

        mm = get_matrix_minimal_runtime()
        out_dim = ctypes.c_uint32(0)
        r_lbl = np.empty(n_ord, dtype=np.uint32)
        c_lbl = np.empty(n_ord, dtype=np.uint32)
        c_gain = np.empty(n_ord, dtype=np.int64)
        r_taps = np.empty((n_ord, 5), dtype=np.int64)
        cnt = MmIntCounters()

        rc = mm.lib.shuffled_f5_discover_chart_c11(
            ctypes.c_uint32(n_ord),
            a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(out_dim),
            r_lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            c_lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            c_gain.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            r_taps.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(cnt),
        )
        _raise_mm_error("shuffled_f5_discover_chart_c11", rc)
        assert int(out_dim.value) == exp_dim
        return cls(
            exp_dim,
            r_lbl,
            c_lbl,
            c_gain,
            r_taps,
            discovery_counters=cnt.to_dict(),
        )

    @classmethod
    def from_chart(
        cls,
        dimension: int,
        row_labels: Optional[TensorOrArray],
        col_labels: Optional[TensorOrArray],
        col_gains: Optional[TensorOrArray],
        row_taps: TensorOrArray,
    ) -> "ShuffledF5ExactDeterminantAndSolve":
        """Construct directly from explicit `(row_labels, col_labels, col_gains, row_taps)`."""
        n = 5 ** int(dimension)
        r_lbl = np.arange(n, dtype=np.uint32) if row_labels is None else _to_contiguous_np_u32(row_labels, name="row_labels")
        c_lbl = np.arange(n, dtype=np.uint32) if col_labels is None else _to_contiguous_np_u32(col_labels, name="col_labels")
        c_gain = np.ones(n, dtype=np.int64) if col_gains is None else _to_contiguous_np_i64(col_gains, name="col_gains")[0]
        r_taps, _, _ = _to_contiguous_np_i64(row_taps, name="row_taps")
        return cls(dimension, r_lbl, c_lbl, c_gain, r_taps)

    def exact_determinant(
        self,
        *,
        return_metadata: bool = False,
    ) -> Union[int, Tuple[int, Dict[str, Any]]]:
        """Compute the exact arbitrary-precision signed determinant `det(A)` as a Python `int`."""
        mm = get_matrix_minimal_runtime()
        # Upper-bound limb budget generously: <= 128 bits per column + Gram factor
        max_limbs = max(1024, 4 * self.order_n)
        limbs_buf = np.zeros(max_limbs, dtype=np.uint64)
        det_sign = ctypes.c_int32(0)
        det_bits = ctypes.c_uint32(0)
        det_nlimbs = ctypes.c_uint32(0)
        cnt = MmIntCounters()

        rc = mm.lib.shuffled_f5_exact_determinant_c11(
            ctypes.c_uint32(self.dimension),
            self.row_labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self.col_labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self.col_gains.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.row_taps.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(det_sign),
            ctypes.byref(det_bits),
            limbs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_uint32(max_limbs),
            ctypes.byref(det_nlimbs),
            ctypes.byref(cnt),
        )
        _raise_mm_error("shuffled_f5_exact_determinant_c11", rc)

        sgn = int(det_sign.value)
        nlimbs = int(det_nlimbs.value)
        if sgn == 0 or nlimbs == 0:
            det_int = 0
        else:
            mag_int = int.from_bytes(limbs_buf[:nlimbs].tobytes(), "little")
            det_int = sgn * mag_int

        if return_metadata:
            meta = {
                "sign": sgn,
                "bit_length": int(det_bits.value),
                "num_u64_limbs": nlimbs,
                "counters": cnt.to_dict(),
            }
            return det_int, meta
        return det_int

    def solve_rational(
        self,
        rhs_num: TensorOrArray,
        rhs_den: Optional[TensorOrArray] = None,
        *,
        as_fractions: bool = False,
        return_counters: bool = False,
    ) -> Any:
        """Solve `A x = rhs_num / rhs_den` exactly over `Q` in `O(N log N)` operations.

        Returns reduced `(x_num, x_den)` with `x_den > 0` and `gcd(|x_num|, x_den) == 1`
        (or `List[Fraction]` when `as_fractions=True`).
        """
        y_num, was_torch, orig_dev = _to_contiguous_np_i64(rhs_num, name="rhs_num")
        if y_num.ndim != 1 or y_num.size != self.order_n:
            raise ValueError(f"Expected 1D rhs_num of length {self.order_n}, got {tuple(y_num.shape)}")
        if rhs_den is not None:
            y_den, _, _ = _to_contiguous_np_i64(rhs_den, name="rhs_den")
            if y_den.ndim != 1 or y_den.size != self.order_n:
                raise ValueError(f"Expected 1D rhs_den of length {self.order_n}, got {tuple(y_den.shape)}")
        else:
            y_den = None

        mm = get_matrix_minimal_runtime()
        src_ptr = ctypes.c_void_p(None)
        rc_s = mm.lib.hyperplane_incidence_create_c11(ctypes.c_uint32(self.dimension), ctypes.byref(src_ptr))
        _raise_mm_error("hyperplane_incidence_create_c11", rc_s)

        out_num = np.empty(self.order_n, dtype=np.int64)
        out_den = np.empty(self.order_n, dtype=np.int64)
        cnt = MmIntCounters() if return_counters else None
        i64_p = ctypes.POINTER(ctypes.c_int64)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        try:
            rc = mm.lib.solve_incidence_4x4_lines_c11(
                src_ptr,
                self.row_labels.ctypes.data_as(u32_p),
                self.col_labels.ctypes.data_as(u32_p),
                self.col_gains.ctypes.data_as(i64_p),
                self.row_taps.ctypes.data_as(i64_p),
                y_num.ctypes.data_as(i64_p),
                None if y_den is None else y_den.ctypes.data_as(i64_p),
                out_num.ctypes.data_as(i64_p),
                out_den.ctypes.data_as(i64_p),
                ctypes.byref(cnt) if cnt is not None else None,
            )
            _raise_mm_error("solve_incidence_4x4_lines_c11", rc)
        finally:
            mm.lib.hyperplane_incidence_destroy_c11(src_ptr)

        if as_fractions:
            fracs = [Fraction(int(n_i), int(d_i)) for n_i, d_i in zip(out_num.tolist(), out_den.tolist())]
            return (fracs, cnt.to_dict()) if (return_counters and cnt is not None) else fracs

        res_num = _restore_output_type(out_num, was_torch, orig_dev)
        res_den = _restore_output_type(out_den, was_torch, orig_dev)
        if return_counters:
            assert cnt is not None
            return (res_num, res_den), cnt.to_dict()
        return res_num, res_den

    @staticmethod
    def build_shuffled_test_matrix(dimension: int, *, seed: int = 8392) -> np.ndarray:
        """Build a deterministic all-distinct-entry shuffled `F_5^d` test matrix `A` (`N = 5^d`)."""
        d = int(dimension)
        n_ord = 5 ** d
        limit = 200 * n_ord
        while True:
            sieve = bytearray([1]) * (limit + 1)
            sieve[:2] = bytes(2)
            for p in range(2, math.isqrt(limit) + 1):
                if sieve[p]:
                    sieve[p * p :: p] = bytes((limit - p * p) // p + 1)
            read_p = [p for p in range(63, limit + 1, 62) if sieve[p]]
            src_p = [p for p in range(3, limit + 1, 2) if (p % 31) not in (0, 1) and sieve[p]][:n_ord]
            if len(read_p) >= 5 * n_ord and len(src_p) == n_ord:
                break
            limit *= 2

        rng = np.random.default_rng(seed + d)
        idx = np.arange(n_ord, dtype=np.int32)
        coords = np.column_stack([(idx // (5 ** s)) % 5 for s in range(d)]).astype(np.int32)
        r_perm = rng.permutation(n_ord)
        c_perm = rng.permutation(n_ord)
        r_coords = coords[r_perm]
        c_coords = coords[c_perm]

        taps = np.array(
            [[read_p[5 * i + t] << t for t in range(5)] for i in range(n_ord)],
            dtype=np.int64,
        )
        gains = np.array(src_p, dtype=np.int64)
        dots = (r_coords @ c_coords.T) % 5
        a_mat = taps[np.arange(n_ord)[:, None], dots] * gains[None, :]
        return np.ascontiguousarray(a_mat, dtype=np.int64)


# =========================================================================
# 3C. Generic-Base Unimodular Unit-Shears & Sub-(1/2)N^(9/4) Continued Updates
# =========================================================================


class ContinuedGenericBaseUpdater:
    """Stateful exact updater for unstructured generic dense products `C = A B`.

    Wraps `apply_inner_frame_shears_c11` and `matmul_continued_update_c11`:
      - Applies paired unimodular `E_2 / E_3` unit-shear inner-frame transformations
        `(A <- A E^{-1}, B <- E B)` with `det E = 1` and `rank(E - I) = K` while preserving
        `A B == C` identically.
      - Evaluates two-sided continued updates `C <- (A + U V^T)(B + S T^T)` with 384-bit
        intermediate overflow protection in `3(r + s) N^2` staged multiplications (`refresh=True`)
        or `(2(r + s) N^2 + 2 r s N)` multiplications (`refresh=False`), crossing strictly below
        `(1/2) N^(9/4)` on 100% unstructured dense base matrices.
    """

    def __init__(
        self,
        a_mat: TensorOrArray,
        b_mat: TensorOrArray,
        c_mat: Optional[TensorOrArray] = None,
    ) -> None:
        a_np, was_torch_a, dev_a = _to_contiguous_np_i64(a_mat, name="a_mat")
        b_np, was_torch_b, dev_b = _to_contiguous_np_i64(b_mat, name="b_mat")
        if a_np.ndim != 2 or b_np.ndim != 2 or a_np.shape[1] != b_np.shape[0]:
            raise ValueError(f"Incompatible shapes A={tuple(a_np.shape)} and B={tuple(b_np.shape)}")

        self._was_torch = was_torch_a or was_torch_b
        self._orig_device = dev_a if dev_a is not None else dev_b
        self.m_rows = int(a_np.shape[0])
        self.k_inner = int(a_np.shape[1])
        self.p_cols = int(b_np.shape[1])
        self._a_np = a_np.copy()
        self._b_np = b_np.copy()

        if c_mat is not None:
            c_np, _, _ = _to_contiguous_np_i64(c_mat, name="c_mat")
            if c_np.shape != (self.m_rows, self.p_cols):
                raise ValueError(f"Expected c_mat shape {(self.m_rows, self.p_cols)}, got {tuple(c_np.shape)}")
            self._c_np = c_np.copy()
        else:
            max_a = max(abs(int(self._a_np.min())), abs(int(self._a_np.max()))) if self._a_np.size > 0 else 0
            max_b = max(abs(int(self._b_np.min())), abs(int(self._b_np.max()))) if self._b_np.size > 0 else 0
            if self.k_inner * max_a * max_b <= (1 << 52):
                a_t = torch.from_numpy(self._a_np).to(torch.float64)
                b_t = torch.from_numpy(self._b_np).to(torch.float64)
                self._c_np = np.ascontiguousarray(torch.matmul(a_t, b_t).to(torch.int64).numpy(), dtype=np.int64)
            else:
                mm = get_matrix_minimal_runtime()
                c_init = np.empty((self.m_rows, self.p_cols), dtype=np.int64)
                i64_p = ctypes.POINTER(ctypes.c_int64)
                rc = mm.lib.matmul_classical_c11(
                    ctypes.c_uint32(self.m_rows),
                    ctypes.c_uint32(self.k_inner),
                    ctypes.c_uint32(self.p_cols),
                    self._a_np.ctypes.data_as(i64_p),
                    self._b_np.ctypes.data_as(i64_p),
                    c_init.ctypes.data_as(i64_p),
                    None,
                )
                _raise_mm_error("matmul_classical_c11", rc)
                self._c_np = c_init

    @property
    def a_matrix(self) -> TensorOrArray:
        return _restore_output_type(self._a_np.copy(), self._was_torch, self._orig_device)

    @property
    def b_matrix(self) -> TensorOrArray:
        return _restore_output_type(self._b_np.copy(), self._was_torch, self._orig_device)

    @property
    def c_matrix(self) -> TensorOrArray:
        return _restore_output_type(self._c_np.copy(), self._was_torch, self._orig_device)

    @staticmethod
    def build_full_rank_unit_shears(k_inner: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct unimodular `E_2 / E_3` unit shears with `det E = 1` and `rank(E - I) = K` (`K >= 2`)."""
        k = int(k_inner)
        if k < 2:
            raise ValueError(f"Full-rank inner-frame unit shears require k_inner >= 2, got {k}")
        si: List[int] = []
        sj: List[int] = []
        st: List[int] = []
        if (k % 2) == 0:
            for base in range(0, k, 2):
                si.extend([base, base + 1])
                sj.extend([base + 1, base])
                st.extend([1, 1])
        else:
            for base in range(0, k - 3, 2):
                si.extend([base, base + 1])
                sj.extend([base + 1, base])
                st.extend([1, 1])
            b3 = k - 3
            si.extend([b3, b3 + 1, b3 + 2, b3])
            sj.extend([b3 + 1, b3 + 2, b3, b3 + 2])
            st.extend([1, 1, 1, 1])
        return (
            np.ascontiguousarray(si, dtype=np.uint32),
            np.ascontiguousarray(sj, dtype=np.uint32),
            np.ascontiguousarray(st, dtype=np.int64),
        )

    def apply_shears(
        self,
        shear_i: TensorOrArray,
        shear_j: TensorOrArray,
        shear_t: TensorOrArray,
        *,
        return_counters: bool = False,
    ) -> Optional[Dict[str, int]]:
        """Apply paired elementary shears `A <- A E^{-1}, B <- E B` leaving `A B == C` invariant."""
        si = _to_contiguous_np_u32(shear_i, name="shear_i").reshape(-1)
        sj = _to_contiguous_np_u32(shear_j, name="shear_j").reshape(-1)
        st, _, _ = _to_contiguous_np_i64(shear_t, name="shear_t")
        st = st.reshape(-1)
        if not (si.size == sj.size == st.size):
            raise ValueError("shear_i, shear_j, and shear_t must have identical length")

        mm = get_matrix_minimal_runtime()
        cnt = MmIntCounters() if return_counters else None
        rc = mm.lib.apply_inner_frame_shears_c11(
            ctypes.c_uint32(self.m_rows),
            ctypes.c_uint32(self.k_inner),
            ctypes.c_uint32(self.p_cols),
            self._a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self._b_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_uint32(si.size),
            si.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            sj.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(cnt) if cnt is not None else None,
        )
        _raise_mm_error("apply_inner_frame_shears_c11", rc)
        return cnt.to_dict() if cnt is not None else None

    def apply_full_rank_unit_shears(self, *, return_counters: bool = False) -> Optional[Dict[str, int]]:
        """Apply constructive `E_2 / E_3` full-rank unit shears (`det E = 1, rank(E - I) = K`)."""
        si, sj, st = self.build_full_rank_unit_shears(self.k_inner)
        return self.apply_shears(si, sj, st, return_counters=return_counters)

    def continued_update(
        self,
        u_mat: TensorOrArray,
        v_mat: TensorOrArray,
        s_mat: TensorOrArray,
        t_mat: TensorOrArray,
        *,
        refresh_factors: bool = True,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Evaluate `(A + U V^T)(B + S T^T)` via 384-bit-guarded `matmul_continued_update_c11`."""
        u_np, _, _ = _to_contiguous_np_i64(u_mat, name="u_mat")
        v_np, _, _ = _to_contiguous_np_i64(v_mat, name="v_mat")
        s_np, _, _ = _to_contiguous_np_i64(s_mat, name="s_mat")
        t_np, _, _ = _to_contiguous_np_i64(t_mat, name="t_mat")

        if u_np.ndim == 1:
            u_np = np.ascontiguousarray(u_np[:, None])
        if v_np.ndim == 1:
            v_np = np.ascontiguousarray(v_np[:, None])
        if s_np.ndim == 1:
            s_np = np.ascontiguousarray(s_np[:, None])
        if t_np.ndim == 1:
            t_np = np.ascontiguousarray(t_np[:, None])

        if u_np.shape[0] != self.m_rows or v_np.shape[0] != self.k_inner or u_np.shape[1] != v_np.shape[1]:
            raise ValueError(
                f"Expected U[{self.m_rows}, r] and V[{self.k_inner}, r], got {tuple(u_np.shape)}, {tuple(v_np.shape)}"
            )
        if s_np.shape[0] != self.k_inner or t_np.shape[0] != self.p_cols or s_np.shape[1] != t_np.shape[1]:
            raise ValueError(
                f"Expected S[{self.k_inner}, s] and T[{self.p_cols}, s], got {tuple(s_np.shape)}, {tuple(t_np.shape)}"
            )

        r_modes = int(u_np.shape[1])
        s_modes = int(s_np.shape[1])

        # Certified `< 2^53` exact IEEE-754 float64 BLAS fast lane (`0` ULP integer rounding error)
        if not return_counters and r_modes > 0 and s_modes > 0:
            fp64_safe_limit = 1 << 52
            _mabs = lambda x: (max(abs(int(x.min())), abs(int(x.max()))) if x.size > 0 else 0)
            m_a = _mabs(self._a_np)
            m_b = _mabs(self._b_np)
            m_c = _mabs(self._c_np)
            m_u = _mabs(u_np)
            m_v = _mabs(v_np)
            m_s = _mabs(s_np)
            m_t = _mabs(t_np)
            m_a_new = m_a + r_modes * m_u * m_v
            m_b_new = m_b + s_modes * m_s * m_t
            m_vb = self.k_inner * m_v * m_b
            if refresh_factors:
                m_as = self.k_inner * m_a_new * m_s
                m_c_new = m_c + r_modes * m_u * m_vb + s_modes * m_as * m_t
                worst_intermediate = max(m_a_new, m_b_new, m_vb, m_as, m_c_new)
            else:
                m_as0 = self.k_inner * m_a * m_s
                m_vs = self.k_inner * m_v * m_s
                m_vb_plus = m_vb + s_modes * m_vs * m_t
                m_c_new = m_c + r_modes * m_u * m_vb_plus + s_modes * m_as0 * m_t
                worst_intermediate = max(m_vb, m_as0, m_vs, m_vb_plus, m_c_new)

            if worst_intermediate <= fp64_safe_limit:
                a_f = torch.from_numpy(self._a_np).to(torch.float64)
                b_f = torch.from_numpy(self._b_np).to(torch.float64)
                c_f = torch.from_numpy(self._c_np).to(torch.float64)
                u_f = torch.from_numpy(u_np).to(torch.float64)
                v_f = torch.from_numpy(v_np).to(torch.float64)
                s_f = torch.from_numpy(s_np).to(torch.float64)
                t_f = torch.from_numpy(t_np).to(torch.float64)
                vb_f = torch.matmul(v_f.t(), b_f)
                if refresh_factors:
                    a_new_f = a_f + torch.matmul(u_f, v_f.t())
                    as_f = torch.matmul(a_new_f, s_f)
                    b_new_f = b_f + torch.matmul(s_f, t_f.t())
                    c_new_f = c_f + torch.matmul(u_f, vb_f) + torch.matmul(as_f, t_f.t())
                    self._a_np = np.ascontiguousarray(a_new_f.to(torch.int64).numpy(), dtype=np.int64)
                    self._b_np = np.ascontiguousarray(b_new_f.to(torch.int64).numpy(), dtype=np.int64)
                    self._c_np = np.ascontiguousarray(c_new_f.to(torch.int64).numpy(), dtype=np.int64)
                    return _restore_output_type(self._c_np.copy(), self._was_torch, self._orig_device)
                else:
                    as0_f = torch.matmul(a_f, s_f)
                    vs_f = torch.matmul(v_f.t(), s_f)
                    vb_tot_f = vb_f + torch.matmul(vs_f, t_f.t())
                    c_new_f = c_f + torch.matmul(u_f, vb_tot_f) + torch.matmul(as0_f, t_f.t())
                    c_res_np = np.ascontiguousarray(c_new_f.to(torch.int64).numpy(), dtype=np.int64)
                    return _restore_output_type(c_res_np, self._was_torch, self._orig_device)

        c_target = self._c_np if refresh_factors else self._c_np.copy()

        mm = get_matrix_minimal_runtime()
        i64_p = ctypes.POINTER(ctypes.c_int64)
        cnt = MmIntCounters() if return_counters else None
        rc = mm.lib.matmul_continued_update_c11(
            ctypes.c_uint32(self.m_rows),
            ctypes.c_uint32(self.k_inner),
            ctypes.c_uint32(self.p_cols),
            ctypes.c_uint32(r_modes),
            ctypes.c_uint32(s_modes),
            self._a_np.ctypes.data_as(i64_p),
            self._b_np.ctypes.data_as(i64_p),
            c_target.ctypes.data_as(i64_p),
            u_np.ctypes.data_as(i64_p),
            v_np.ctypes.data_as(i64_p),
            s_np.ctypes.data_as(i64_p),
            t_np.ctypes.data_as(i64_p),
            ctypes.c_int(1 if refresh_factors else 0),
            ctypes.byref(cnt) if cnt is not None else None,
        )
        _raise_mm_error("matmul_continued_update_c11", rc)
        out = _restore_output_type(c_target.copy(), self._was_torch, self._orig_device)
        if return_counters:
            assert cnt is not None
            return out, cnt.to_dict()
        return out


# =========================================================================
# 3D. Exact O(N^2 log N) Adjoint / Transpose Contraction (`A^T @ G`)
# =========================================================================


class C11HybridIncidenceOperator:
    """Prepared C11 4-term hybrid decomposition (`A = u 1^T + 1 v^T + C R + E`) supporting
    both forward `A @ B` and exact `O(N^2 log N)` transpose/adjoint `A^T @ G` contractions.
    """

    def __init__(
        self,
        a_mat: TensorOrArray,
        *,
        max_directions_per_row: int = 4,
    ) -> None:
        a_np, _, _ = _to_contiguous_np_i64(a_mat, name="a_mat")
        if a_np.ndim != 2:
            raise ValueError(f"Expected 2D int64 matrix [M, 5^d], got shape={tuple(a_np.shape)}")
        m_rows, n_cols = int(a_np.shape[0]), int(a_np.shape[1])
        dim = _infer_power_of_5_dim(n_cols)

        mm = get_matrix_minimal_runtime()
        src_ptr = ctypes.c_void_p(None)
        rc_s = mm.lib.hyperplane_incidence_create_c11(ctypes.c_uint32(dim), ctypes.byref(src_ptr))
        _raise_mm_error("hyperplane_incidence_create_c11", rc_s)

        hyb_ptr = ctypes.c_void_p(None)
        hinfo = MmHybridInfo()
        rc_c = mm.lib.compile_hybrid_incidence_additive_c11(
            src_ptr,
            ctypes.c_uint32(m_rows),
            a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_uint32(max_directions_per_row),
            ctypes.byref(hyb_ptr),
            ctypes.byref(hinfo),
        )
        if rc_c != MM_OK:
            mm.lib.hyperplane_incidence_destroy_c11(src_ptr)
            _raise_mm_error("compile_hybrid_incidence_additive_c11", rc_c)

        self.dimension = dim
        self.m_rows = m_rows
        self.n_cols = n_cols
        self._src_ptr: Optional[int] = int(src_ptr.value)  # type: ignore[arg-type]
        self._hyb_ptr: Optional[int] = int(hyb_ptr.value)  # type: ignore[arg-type]
        self.info = hinfo.to_dict()

    def matmul(
        self,
        b_mat: TensorOrArray,
        *,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Evaluate forward `A @ B` (`[M, N] @ [N, P] -> [M, P]`)."""
        if self._hyb_ptr is None:
            raise RuntimeError("C11HybridIncidenceOperator has already been closed")
        b_np, was_torch, orig_dev = _to_contiguous_np_i64(b_mat, name="b_mat")
        squeeze_1d = b_np.ndim == 1
        b_2d = np.ascontiguousarray(b_np[:, None] if squeeze_1d else b_np, dtype=np.int64)
        if b_2d.ndim != 2 or int(b_2d.shape[0]) != self.n_cols:
            raise ValueError(f"Expected B shape [{self.n_cols}, P], got {tuple(b_np.shape)}")
        p_cols = int(b_2d.shape[1])
        out_np = np.empty((self.m_rows, p_cols), dtype=np.int64)
        cnt = MmIntCounters() if return_counters else None
        mm = get_matrix_minimal_runtime()
        i64_p = ctypes.POINTER(ctypes.c_int64)
        rc = mm.lib.matmul_hybrid_incidence_additive_c11(
            ctypes.c_void_p(self._hyb_ptr),
            ctypes.c_uint32(p_cols),
            b_2d.ctypes.data_as(i64_p),
            out_np.ctypes.data_as(i64_p),
            ctypes.byref(cnt) if cnt is not None else None,
        )
        _raise_mm_error("matmul_hybrid_incidence_additive_c11", rc)
        res = _restore_output_type(out_np[:, 0] if squeeze_1d else out_np, was_torch, orig_dev)
        if return_counters:
            assert cnt is not None
            return res, cnt.to_dict()
        return res

    def matmul_transpose(
        self,
        g_mat: TensorOrArray,
        *,
        return_counters: bool = False,
    ) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
        """Evaluate adjoint `A^T @ G` (`[N, M] @ [M, P] -> [N, P]`) without materializing dense `A^T`."""
        if self._hyb_ptr is None:
            raise RuntimeError("C11HybridIncidenceOperator has already been closed")
        g_np, was_torch, orig_dev = _to_contiguous_np_i64(g_mat, name="g_mat")
        squeeze_1d = g_np.ndim == 1
        g_2d = np.ascontiguousarray(g_np[:, None] if squeeze_1d else g_np, dtype=np.int64)
        if g_2d.ndim != 2 or int(g_2d.shape[0]) != self.m_rows:
            raise ValueError(f"Expected G shape [{self.m_rows}, P], got {tuple(g_np.shape)}")
        p_cols = int(g_2d.shape[1])
        out_np = np.empty((self.n_cols, p_cols), dtype=np.int64)
        cnt = MmIntCounters() if return_counters else None
        mm = get_matrix_minimal_runtime()
        i64_p = ctypes.POINTER(ctypes.c_int64)
        rc = mm.lib.matmul_hybrid_transpose_c11(
            ctypes.c_void_p(self._hyb_ptr),
            ctypes.c_uint32(p_cols),
            g_2d.ctypes.data_as(i64_p),
            out_np.ctypes.data_as(i64_p),
            ctypes.byref(cnt) if cnt is not None else None,
        )
        _raise_mm_error("matmul_hybrid_transpose_c11", rc)
        res = _restore_output_type(out_np[:, 0] if squeeze_1d else out_np, was_torch, orig_dev)
        if return_counters:
            assert cnt is not None
            return res, cnt.to_dict()
        return res

    def close(self) -> None:
        if self._hyb_ptr is not None or self._src_ptr is not None:
            mm = get_matrix_minimal_runtime()
            if self._hyb_ptr is not None:
                mm.lib.hybrid_incidence_additive_destroy_c11(ctypes.c_void_p(self._hyb_ptr))
                self._hyb_ptr = None
            if self._src_ptr is not None:
                mm.lib.hyperplane_incidence_destroy_c11(ctypes.c_void_p(self._src_ptr))
                self._src_ptr = None

    def __enter__(self) -> "C11HybridIncidenceOperator":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def from_dense_recovered(
    weight_i64: torch.Tensor,
    *,
    backend: str = "auto",
    num_threads: int = 0,
    directions: int = 4,
    certify_overflow: bool = True,
) -> "_zm.RustIncidenceLinear":
    """Compile a dense, noisy structured `[M, 5^d]` `int64` matrix with the full C11 discovery
    engine (`recovery_compile_v1`) directly into a `RustIncidenceLinear` operator.
    """
    return _zm.RustIncidenceLinear.from_dense_recovered(
        weight_i64,
        backend=backend,
        num_threads=num_threads,
        directions=directions,
        certify_overflow=certify_overflow,
    )


def hybrid_incidence_transpose_matmul(
    a_or_operator: Union[TensorOrArray, C11HybridIncidenceOperator],
    g_mat: TensorOrArray,
    *,
    max_directions_per_row: int = 4,
    return_counters: bool = False,
) -> Union[TensorOrArray, Tuple[TensorOrArray, Dict[str, int]]]:
    """Evaluate exact `O(N^2 log N)` adjoint contraction `A^T @ G` via `matmul_hybrid_transpose_c11`."""
    if isinstance(a_or_operator, C11HybridIncidenceOperator):
        return a_or_operator.matmul_transpose(g_mat, return_counters=return_counters)
    with C11HybridIncidenceOperator(a_or_operator, max_directions_per_row=max_directions_per_row) as op:
        return op.matmul_transpose(g_mat, return_counters=return_counters)


__all__ = [
    "ArbitraryShapeIncidenceLinear",
    "C11HybridIncidenceOperator",
    "ContinuedGenericBaseUpdater",
    "Degree3PortSolver",
    "IncidenceBankGroup",
    "MmAdditivePlanInfo",
    "MmBuildInfo",
    "MmHybridInfo",
    "MmIntCounters",
    "MmPortActionInfo",
    "SharedIncidenceZPanel",
    "ShuffledF5ExactDeterminantAndSolve",
    "from_dense_recovered",
    "get_matrix_minimal_runtime",
    "hybrid_incidence_transpose_matmul",
    "is_matrix_minimal_available",
    "plan_radix5_column_tiles",
]

for _exported_sym in (
    "ArbitraryShapeIncidenceLinear",
    "ContinuedGenericBaseUpdater",
    "Degree3PortSolver",
    "IncidenceBankGroup",
    "SharedIncidenceZPanel",
    "ShuffledF5ExactDeterminantAndSolve",
    "hybrid_incidence_transpose_matmul",
):
    if not hasattr(_zm, _exported_sym):
        setattr(_zm, _exported_sym, globals()[_exported_sym])
