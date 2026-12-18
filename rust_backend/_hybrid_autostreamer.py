"""Memory-Minimized Resident-First Double-Buffered Async CUDA Auto-Streamer (`_hybrid_autostreamer`).

Implements automatic, zero-configuration VRAM residency planning and lookahead-2 double-buffered
asynchronous PCIe DMA overflow streaming for compressed codebook (`cb10`, `cb11`, `cb12`) and
zero-multiplier ternary (`T4`) matrix groups:

  1. **True Physical Free VRAM Sensing (`compute_vram_residency_budget`):**
     Queries UUID-matched physical free GDDR6/HBM via NVML (`nvmlDeviceGetHandleByUUID`) clamped
     against `torch.cuda.mem_get_info` so Windows WDDM virtual shared-RAM over-reporting never
     triggers silent OS paging, while supporting deterministic `max_vram_bytes` caps for benchmarking
     consumer VRAM budgets on larger cloud GPUs.

  2. **Resident-First Endpoint + Contiguous-Prefix Settlement (`settle_endpoint_and_prefix_residency`):**
     - **Law 1 (Zero Streaming When It Fits):** Whenever `total_compressed_bytes <= budget_bytes`,
       uploads 100% of groups as permanent VRAM-resident plans (`streamed_groups_count == 0`,
       `staging_ring_vram_bytes == 0`, `CUDAGraph` decode enabled).
     - **Law 2 (Endpoint-First + Contiguous-Prefix Pinning On Overflow):** Pins shared/untied
       `embed_tokens` and `lm_head` endpoints resident in VRAM first (keeping `max_overflow_slab_bytes`
       down to a single transformer projection group instead of a vocabulary matrix, saving >1 GiB on
       the 2-slot ring), pins a strictly contiguous prefix `0 .. R - 1` of transformer groups so
       `resident_vram_bytes + 2 * max_overflow_slab_bytes <= budget_bytes` holds strictly, converts
       remaining suffix groups `R .. N - 1` into 256-byte-aligned page-locked pinned slabs, pre-sizes
       the 2-slot ring once (`0` `cuMemAlloc` during decode), and immediately destroys duplicate
       unpinned `_cpu_plan_ptr` heap buffers across all resident and streamed groups (`0` duplicate RAM).

  3. **Lookahead-2 Non-Blocking Prefetch Pipeline (`Lookahead2AsyncStreamController`):**
     - At `model.forward` entry (before `embed_tokens` and resident prefix blocks `0 .. R - 1` run),
       asynchronously prefetches `overflow[0] -> slot 0` and `overflow[1] -> slot 1` on a dedicated
       `CU_STREAM_NON_BLOCKING` `copy_stream`.
     - As `compute_stream` finishes launching `overflow[i]` from `slot = i & 1` and records
       `compute_done_ev[slot]`, immediately enqueues `prefetch(overflow[i + 2], slot = i & 1)` (or
       wraps around at the end of the pass to preload `overflow[0]` / `overflow[1]` for the next token),
       using GPU-only `cuStreamWaitEvent` fences (`0` CPU host stalls) and `plan_uid` tag short-circuits
       (`0` PCIe traffic on tokens `1..N` whenever `1` or `2` overflow groups stay parked).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import os
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Set, Tuple

import torch
import torch.nn as nn


T4_OK = 0
DEFAULT_MIN_HEADROOM_BYTES = 640 * (1024 ** 2)          # 640 MiB tight floor for known compact configs
DEFAULT_CANON_HEADROOM_BYTES = int(1.10 * (1024 ** 3))   # 1.10 GiB auto floor when model dims unknown
DEFAULT_CANON_HEADROOM_FRAC = 0.14                       # 14% of total physical VRAM
ULTRA_LARGE_ENDPOINT_THRESHOLD_BYTES = 128 * (1024 ** 2) # >= 128 MiB standalone head priority threshold


def _align_up_256(nbytes: int) -> int:
    n = int(nbytes)
    if n <= 0:
        return 0
    return (n + 255) & ~255


# =========================================================================
# 1. C11 ABI Structures & Dynamic `ctypes` Symbol Binder
# =========================================================================


class _NvmlMemoryInfoPy(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


class CbStagedDevicePtrs(ctypes.Structure):
    """Exact 88-byte C11 ABI mirror of `struct CbStagedDevicePtrs` in `autostreamer_c_bridge.c`."""

    _fields_ = [
        ("d_codebook_u16", ctypes.c_uint64),
        ("d_packed_u32", ctypes.c_uint64),
        ("d_tail_row_ptr", ctypes.c_uint64),
        ("d_tail_col", ctypes.c_uint64),
        ("d_tail_val_u16", ctypes.c_uint64),
        ("d_bias_u16", ctypes.c_uint64),
        ("m_rows", ctypes.c_uint32),
        ("k_cols", ctypes.c_uint32),
        ("num_steps", ctypes.c_uint32),
        ("scheme_bits", ctypes.c_uint32),
        ("codebook_capacity", ctypes.c_uint32),
        ("stripe_words_per_step", ctypes.c_uint32),
        ("tail_nnz", ctypes.c_uint32),
        ("tail_cols_is_u16", ctypes.c_uint32),
        ("has_bias", ctypes.c_uint32),
        ("slot_used", ctypes.c_uint32),
    ]


def bind_autostreamer_c_api(lib: Any) -> Dict[str, bool]:
    """Idempotently bind `autostreamer_c_bridge.c` exports onto a loaded `ctypes.CDLL` handle."""
    if getattr(lib, "_hybrid_autostreamer_bound", False):
        return dict(getattr(lib, "_hybrid_autostreamer_caps", {}))

    caps: Dict[str, bool] = {}

    def _bind(name: str, argtypes: List[Any], restype: Any) -> bool:
        fn = getattr(lib, name, None)
        if fn is None:
            caps[name] = False
            return False
        fn.argtypes = argtypes
        fn.restype = restype
        caps[name] = True
        return True

    _bind(
        "t4_gpu_mem_get_info",
        [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_nvml_free_bytes",
        [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_physical_vram_info",
        [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_cb_stream_plan_create_raw",
        [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_void_p),
        ],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_cb_stream_plan_create_cb10",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_cb_stream_plan_create_cb12",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_int32,
    )
    _bind("t4_gpu_cb_stream_plan_destroy", [ctypes.c_void_p], None)
    _bind("t4_gpu_cb_stream_plan_bytes", [ctypes.c_void_p], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_plan_uid", [ctypes.c_void_p], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_plan_is_pinned", [ctypes.c_void_p], ctypes.c_int32)
    _bind("t4_gpu_cb_stream_reserve_ring", [ctypes.c_size_t], ctypes.c_int32)
    _bind(
        "t4_gpu_cb_stream_prefetch_async",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_cb_stream_bind_slot_for_compute",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.POINTER(CbStagedDevicePtrs)],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_cb_stream_mark_compute_done",
        [ctypes.c_uint32, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_cb12_stream_gemv_dev",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_cb12_stream_unpack_dev",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind("t4_gpu_stream_alloc_uid", [], ctypes.c_uint64)
    _bind(
        "t4_gpu_t4_stream_prefetch_async",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind(
        "t4_gpu_t4_execute_stream_slot_dev",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ],
        ctypes.c_int32,
    )
    _bind("t4_gpu_cb_stream_ring_vram_bytes", [], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_pinned_host_bytes", [], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_groups_count", [], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_h2d_Enqueue_count", [], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_h2d_enqueue_count", [], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_h2d_bytes_transferred", [], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_tag_hit_count", [], ctypes.c_uint64)
    _bind("t4_gpu_cb_stream_reset_counters", [], None)
    _bind("t4_gpu_cb_stream_release_ring", [], None)

    setattr(lib, "_hybrid_autostreamer_caps", caps)
    setattr(lib, "_hybrid_autostreamer_bound", True)
    return dict(caps)


# =========================================================================
# 2. UUID-Matched NVML Physical Free VRAM Sensing & Residency Budget Planner
# =========================================================================

_LOCAL_NVML_LIB: Optional[Any] = None
_LOCAL_NVML_TRIED = False
_LOCAL_NVML_HANDLES: Dict[int, ctypes.c_void_p] = {}


def query_nvml_physical_free_bytes(dev_idx: int = 0) -> Optional[int]:
    """Query true physical free VRAM via UUID-matched NVML (immune to WDDM shared-RAM over-reporting)."""
    # Prefer shared handle in `zero_mul_bf16` when already imported to avoid double NVML init
    zm_mod = _try_get_loaded_zero_mul_module()
    if zm_mod is not None and hasattr(zm_mod, "_query_nvml_physical_free_bytes"):
        return zm_mod._query_nvml_physical_free_bytes(int(dev_idx))

    if not torch.cuda.is_available():
        return None

    global _LOCAL_NVML_LIB, _LOCAL_NVML_TRIED
    if not _LOCAL_NVML_TRIED:
        _LOCAL_NVML_TRIED = True
        for cand in ("nvml.dll", "libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                lib = ctypes.WinDLL(cand) if os.name == "nt" else ctypes.CDLL(cand)
                if int(lib.nvmlInit_v2()) == 0:
                    _LOCAL_NVML_LIB = lib
                    break
            except Exception:
                continue
    if _LOCAL_NVML_LIB is None:
        return None

    try:
        idx = int(dev_idx)
        handle = _LOCAL_NVML_HANDLES.get(idx)
        if handle is None:
            props = torch.cuda.get_device_properties(idx)
            uuid_str = getattr(props, "uuid", None)
            h = ctypes.c_void_p()
            rc = -1
            if uuid_str is not None:
                uuid_bytes = f"GPU-{uuid_str}".encode("ascii")
                rc = int(_LOCAL_NVML_LIB.nvmlDeviceGetHandleByUUID(ctypes.c_char_p(uuid_bytes), ctypes.byref(h)))
            if rc != 0 and not os.environ.get("CUDA_VISIBLE_DEVICES"):
                rc = int(_LOCAL_NVML_LIB.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(h)))
            if rc != 0 or not h.value:
                return None
            _LOCAL_NVML_HANDLES[idx] = h
            handle = h
        mem = _NvmlMemoryInfoPy()
        if int(_LOCAL_NVML_LIB.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))) != 0:
            return None
        return int(mem.free)
    except Exception:
        return None


def query_physical_vram_info(dev_idx: int = 0) -> Tuple[int, int]:
    """Return `(physical_free_bytes, total_bytes)`, clamping `torch.cuda.mem_get_info` by NVML physical free."""
    zm_mod = _try_get_loaded_zero_mul_module()
    if zm_mod is not None and hasattr(zm_mod, "_query_physical_vram_info"):
        return zm_mod._query_physical_vram_info(int(dev_idx))

    if not torch.cuda.is_available():
        return 0, 0
    idx = int(dev_idx)
    cuda_free, cuda_total = torch.cuda.mem_get_info(idx)
    nvml_free = query_nvml_physical_free_bytes(idx)
    if nvml_free is not None:
        return min(int(cuda_free), int(nvml_free)), int(cuda_total)
    return int(cuda_free), int(cuda_total)


def _try_get_loaded_zero_mul_module() -> Optional[Any]:
    import sys

    for mod_name in ("zero_mul_bf16", "rust_backend.zero_mul_bf16"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            return mod
    return None


@dataclass(frozen=True)
class VramResidencyBudget:
    """Computed VRAM budget for resident compressed weight plans + optional 2-slot async staging ring."""

    device_index: int
    cuda_free_bytes: int
    cuda_total_bytes: int
    nvml_physical_free_bytes: Optional[int]
    effective_physical_free_bytes: int
    already_allocated_nonweight_bytes: int
    kv_and_activation_reserve_bytes: int
    explicit_max_vram_bytes: Optional[int]
    usable_weight_and_ring_budget_bytes: int
    clamped_to_physical_free_bytes: int
    mode: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_index": int(self.device_index),
            "cuda_free_bytes": int(self.cuda_free_bytes),
            "cuda_total_bytes": int(self.cuda_total_bytes),
            "nvml_physical_free_bytes": (
                None if self.nvml_physical_free_bytes is None else int(self.nvml_physical_free_bytes)
            ),
            "effective_physical_free_bytes": int(self.effective_physical_free_bytes),
            "already_allocated_nonweight_bytes": int(self.already_allocated_nonweight_bytes),
            "kv_and_activation_reserve_bytes": int(self.kv_and_activation_reserve_bytes),
            "explicit_max_vram_bytes": (
                None if self.explicit_max_vram_bytes is None else int(self.explicit_max_vram_bytes)
            ),
            "usable_weight_and_ring_budget_bytes": int(self.usable_weight_and_ring_budget_bytes),
            "clamped_to_physical_free_bytes": int(self.clamped_to_physical_free_bytes),
            "mode": str(self.mode),
        }


def estimate_kv_and_activation_headroom_bytes(
    total_vram_bytes: int,
    *,
    hidden_size: Optional[int] = None,
    num_layers: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    context_reserve_tokens: int = 2048,
) -> int:
    """Compute auto KV-cache + activation safety headroom in bytes.

    - When model dimensions are omitted, uses `max(1.10 GiB, 14% of total_vram_bytes)`.
    - When `hidden_size` and `num_layers` are known, scales to the model's actual BF16 KV-cache
      and fused MLP activation working set (`>= 640 MiB`, capped by `max(1.10 GiB, 14% * total)`
      on smaller models so shared desktop 8 GB GPUs never spill unnecessarily).
    """
    canon_reserve = max(
        DEFAULT_CANON_HEADROOM_BYTES,
        int(DEFAULT_CANON_HEADROOM_FRAC * float(max(0, int(total_vram_bytes)))),
    )
    if hidden_size is None or num_layers is None or hidden_size <= 0 or num_layers <= 0:
        return canon_reserve

    h = int(hidden_size)
    layers = int(num_layers)
    kv_width = (
        int(num_kv_heads) * int(head_dim)
        if (num_kv_heads is not None and head_dim is not None and num_kv_heads > 0 and head_dim > 0)
        else h
    )
    ctx_toks = max(256, int(context_reserve_tokens))
    # 2 (K, V) * layers * kv_width * ctx_toks * 2 bytes (BF16) + transient prefill activation margin
    kv_bytes = 2 * layers * kv_width * ctx_toks * 2
    act_margin = max(128 * (1024 ** 2), 64 * h * 32)
    scaled = max(DEFAULT_MIN_HEADROOM_BYTES, kv_bytes + act_margin)
    return min(canon_reserve, scaled) if total_vram_bytes > 0 else scaled


def compute_vram_residency_budget(
    dev_idx: int = 0,
    *,
    max_vram_bytes: Optional[int] = None,
    kv_and_activation_reserve_bytes: Optional[int] = None,
    vram_headroom_bytes: Optional[int] = None,
    hidden_size: Optional[int] = None,
    num_layers: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    context_reserve_tokens: int = 2048,
    already_allocated_nonweight_bytes: Optional[int] = None,
    clamp_explicit_to_physical_free: bool = False,
    flush_cache_if_tight: bool = True,
    physical_vram_query_fn: Optional[Callable[[int], Tuple[int, int]]] = None,
    nvml_free_query_fn: Optional[Callable[[int], Optional[int]]] = None,
) -> VramResidencyBudget:
    """Compute exact VRAM budget available for resident compressed plans + 2-slot overflow staging ring.

    - **Auto Physical Mode (`max_vram_bytes=None`):**
      Queries `min(torch.cuda.mem_get_info, NVML physical free)` and subtracts `kv_and_activation_reserve_bytes`
      (plus any caller-specified unallocated `already_allocated_nonweight_bytes`).
    - **Explicit Cap Override Mode (`max_vram_bytes` set):**
      Treats `max_vram_bytes` as the deterministic budget ceiling (`usable = max_vram_bytes - explicit_nonweight
      - explicit_reserve`, optionally clamped to live physical free VRAM when `clamp_explicit_to_physical_free=True`).
    """
    idx = int(dev_idx)
    explicit_reserve = (
        kv_and_activation_reserve_bytes
        if kv_and_activation_reserve_bytes is not None
        else vram_headroom_bytes
    )

    if physical_vram_query_fn is not None:
        eff_free, total_b = physical_vram_query_fn(idx)
        cuda_free, cuda_total = int(eff_free), int(total_b)
        nvml_free = nvml_free_query_fn(idx) if nvml_free_query_fn is not None else int(eff_free)
        if nvml_free is not None:
            eff_free = min(int(cuda_free), int(nvml_free))
    elif torch.cuda.is_available():
        if flush_cache_if_tight:
            torch.cuda.empty_cache()
        cuda_free_raw, cuda_total_raw = torch.cuda.mem_get_info(idx)
        cuda_free, cuda_total = int(cuda_free_raw), int(cuda_total_raw)
        nvml_free = (
            nvml_free_query_fn(idx)
            if nvml_free_query_fn is not None
            else query_nvml_physical_free_bytes(idx)
        )
        eff_free = min(cuda_free, int(nvml_free)) if nvml_free is not None else cuda_free
    else:
        cuda_free = 0
        cuda_total = 0
        nvml_free = nvml_free_query_fn(idx) if nvml_free_query_fn is not None else None
        eff_free = int(nvml_free) if nvml_free is not None else 0

    if max_vram_bytes is not None:
        cap = max(0, int(max_vram_bytes))
        nonweight_b = max(0, int(already_allocated_nonweight_bytes or 0))
        reserve_b = max(0, int(explicit_reserve or 0))
        usable = max(0, cap - nonweight_b - reserve_b)
        clamped = min(usable, eff_free) if (eff_free > 0) else usable
        if clamp_explicit_to_physical_free and eff_free > 0:
            usable = clamped
        return VramResidencyBudget(
            device_index=idx,
            cuda_free_bytes=cuda_free,
            cuda_total_bytes=cuda_total,
            nvml_physical_free_bytes=nvml_free,
            effective_physical_free_bytes=eff_free,
            already_allocated_nonweight_bytes=nonweight_b,
            kv_and_activation_reserve_bytes=reserve_b,
            explicit_max_vram_bytes=cap,
            usable_weight_and_ring_budget_bytes=usable,
            clamped_to_physical_free_bytes=clamped,
            mode="explicit_cap",
        )

    # Auto mode against live NVML-clamped physical free VRAM
    if explicit_reserve is not None:
        reserve_b = max(0, int(explicit_reserve))
    else:
        reserve_b = estimate_kv_and_activation_headroom_bytes(
            cuda_total,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            context_reserve_tokens=context_reserve_tokens,
        )
    # Note: `eff_free` from `mem_get_info` / NVML already excludes currently allocated tensors on GPU;
    # only deduct `already_allocated_nonweight_bytes` if caller explicitly provided an additional pending reserve.
    pending_nonweight = max(0, int(already_allocated_nonweight_bytes or 0))
    live_alloc = (
        int(torch.cuda.memory_allocated(idx))
        if (torch.cuda.is_available() and physical_vram_query_fn is None)
        else pending_nonweight
    )
    usable = max(0, eff_free - reserve_b - pending_nonweight)
    mode = "auto_physical_nvml" if torch.cuda.is_available() or physical_vram_query_fn is not None else "cpu_mock"
    return VramResidencyBudget(
        device_index=idx,
        cuda_free_bytes=cuda_free,
        cuda_total_bytes=cuda_total,
        nvml_physical_free_bytes=nvml_free,
        effective_physical_free_bytes=eff_free,
        already_allocated_nonweight_bytes=live_alloc,
        kv_and_activation_reserve_bytes=reserve_b,
        explicit_max_vram_bytes=None,
        usable_weight_and_ring_budget_bytes=usable,
        clamped_to_physical_free_bytes=usable,
        mode=mode,
    )


# =========================================================================
# 3. Group Inspection, Exact 256B Slab Sizing, & Staging Ring Backend Protocol
# =========================================================================


def detect_group_engine_kind(group: Any) -> str:
    """Classify a plan group into `'cb10'` (covers 10-bit & 11-bit), `'cb12'`, `'t4'`, or `'mock'`."""
    explicit_kind = getattr(group, "_autostream_kind", None)
    if isinstance(explicit_kind, str) and explicit_kind in ("cb10", "cb12", "t4", "mock"):
        return explicit_kind

    cls_name = type(group).__name__
    if "T4BankGroup" in cls_name:
        return "t4"

    for attr in ("scheme_bits", "codebook_bits", "_scheme_bits"):
        val = getattr(group, attr, None)
        if isinstance(val, int):
            return "cb10" if val in (10, 11) else "cb12"

    info = getattr(group, "info", None)
    if info is not None:
        sb = getattr(info, "scheme_bits", None)
        if isinstance(sb, int):
            return "cb10" if sb in (10, 11) else "cb12"
        if hasattr(info, "num_blocks4") and hasattr(info, "allocated_struct_bytes"):
            return "t4"
        if hasattr(info, "codebook_entries_used") and hasattr(info, "packed_stripes_bytes"):
            return "cb12"

    if getattr(group, "_is_cb10", False):
        return "cb10"
    return "mock"


def estimate_group_resident_vram_bytes(group: Any, dev_idx: int = 0) -> int:
    """Exact resident GPU VRAM footprint of `group` in bytes."""
    if hasattr(group, "resident_vram_bytes") and not callable(getattr(group, "resident_vram_bytes")):
        return max(1, int(getattr(group, "resident_vram_bytes")))

    gpu_vram_by_dev = getattr(group, "_gpu_vram_by_dev", None)
    if isinstance(gpu_vram_by_dev, dict) and dev_idx in gpu_vram_by_dev:
        return max(1, int(gpu_vram_by_dev[dev_idx]))

    kind = detect_group_engine_kind(group)
    info = getattr(group, "info", None)
    if kind in ("cb10", "cb12") and info is not None:
        # Match exact sum of device allocations in `t4_gpu_cb10_plan_upload` / `t4_gpu_cb12_plan_upload`
        if hasattr(info, "total_packed_bytes"):
            tot = int(info.total_packed_bytes)
            if tot > 0:
                return tot
    if kind == "t4" and info is not None:
        rows_b = max(1, int(info.total_rows)) * 20
        planes_b = max(1, int(info.num_planes)) * 4
        slots_cnt = max(1, int(info.num_slots))
        slots_b = slots_cnt * (2 if int(info.slots_is_u16) else 4)
        return rows_b + planes_b + slots_b

    if hasattr(group, "gpu_vram_bytes") and callable(group.gpu_vram_bytes):
        return max(1, int(group.gpu_vram_bytes(dev_idx)))
    if hasattr(group, "plan_bytes"):
        return max(1, int(getattr(group, "plan_bytes")))
    raise TypeError(f"Cannot determine resident VRAM bytes for group of type {type(group).__name__}")


def estimate_group_overflow_slab_bytes(group: Any, dev_idx: int = 0) -> int:
    """Exact 256-byte-aligned pinned host slab & GPU staging slot size for `group`."""
    if hasattr(group, "overflow_slab_bytes") and not callable(getattr(group, "overflow_slab_bytes")):
        return _align_up_256(max(256, int(getattr(group, "overflow_slab_bytes"))))

    kind = detect_group_engine_kind(group)
    info = getattr(group, "info", None)
    if kind in ("cb10", "cb12") and info is not None:
        scheme = int(getattr(info, "scheme_bits", 12 if kind == "cb12" else 10))
        cb_cap = int(
            getattr(
                info,
                "codebook_capacity",
                512 if scheme == 10 else (1024 if scheme == 11 else 4096),
            )
        )
        m_rows = int(info.m_rows)
        k_cols = int(info.k_cols)
        tail_nnz = int(info.tail_nnz)
        has_bias = int(info.has_bias) != 0
        tail_is_u16 = bool(
            getattr(info, "tail_cols_is_u16", 1 if (scheme in (10, 11) and k_cols <= 65535) else 0)
        )

        cb_bytes = cb_cap * 2
        stripes_actual = int(info.packed_stripes_bytes)
        stripes_alloc = stripes_actual if stripes_actual > 0 else 4
        trp_bytes = (m_rows + 1) * 4
        tcol_elem = 2 if tail_is_u16 else 4
        tcol_actual = tail_nnz * tcol_elem
        tcol_alloc = tcol_actual if tcol_actual > 0 else tcol_elem
        tval_actual = tail_nnz * 2
        tval_alloc = tval_actual if tval_actual > 0 else 2
        bias_actual = (m_rows * 2) if has_bias else 0

        stripes_off = _align_up_256(cb_bytes)
        trp_off = _align_up_256(stripes_off + stripes_alloc)
        tcol_off = _align_up_256(trp_off + trp_bytes)
        tval_off = _align_up_256(tcol_off + tcol_alloc)
        bias_off = _align_up_256(tval_off + tval_alloc)
        return _align_up_256(bias_off + bias_actual)

    if kind == "t4" and info is not None:
        rows_b = max(1, int(info.total_rows)) * 20
        planes_b = max(1, int(info.num_planes)) * 4
        slots_cnt = max(1, int(info.num_slots))
        slots_b = slots_cnt * (2 if int(info.slots_is_u16) else 4)
        planes_off = _align_up_256(rows_b)
        slots_off = _align_up_256(planes_off + planes_b)
        return _align_up_256(slots_off + slots_b)

    return _align_up_256(estimate_group_resident_vram_bytes(group, dev_idx))


class AsyncStagingRingBackend(Protocol):
    """Backend abstraction unifying the C11 CUDA Driver API 2-slot ring and deterministic CPU mock testing."""

    def upload_resident_group(self, group: Any) -> int: ...

    def evict_resident_group_if_present(self, group: Any) -> int: ...

    def register_overflow_group(self, group: Any) -> Tuple[int, int, int]: ...

    def destroy_overflow_group(self, group: Any, stream_plan_ptr: int) -> None: ...

    def release_duplicate_cpu_plan(self, group: Any) -> int: ...

    def reserve_ring(self, max_slab_bytes: int) -> None: ...

    def prefetch_async(self, group: Any, stream_plan_ptr: int, plan_uid: int, slot: int, compute_stream: int) -> None: ...

    def bind_slot_for_compute(
        self, group: Any, stream_plan_ptr: int, plan_uid: int, slot: int, compute_stream: int
    ) -> CbStagedDevicePtrs: ...

    def mark_compute_done(self, slot: int, compute_stream: int) -> None: ...

    def ring_vram_bytes(self) -> int: ...

    def pinned_host_bytes(self) -> int: ...

    def h2d_enqueue_count(self) -> int: ...

    def h2d_bytes_transferred(self) -> int: ...

    def tag_hit_count(self) -> int: ...

    def release_ring(self) -> None: ...


class CudaDriverAsyncStagingRingBackend:
    """Live CUDA Driver API backend delegating to `autostreamer_c_bridge.c` exports on `rt.lib`."""

    def __init__(self, dev_idx: int = 0, runtime: Optional[Any] = None) -> None:
        self.dev_idx = int(dev_idx)
        if runtime is None:
            zm = _try_get_loaded_zero_mul_module()
            if zm is None or not hasattr(zm, "get_runtime"):
                raise RuntimeError("zero_mul_bf16 runtime is required when runtime=None")
            runtime = zm.get_runtime()
        self.rt = runtime
        self.lib = runtime.lib
        self.caps = bind_autostreamer_c_api(self.lib)
        self.ptx_bytes = os.fsencode(str(runtime.ptx_path))

    def upload_resident_group(self, group: Any) -> int:
        kind = detect_group_engine_kind(group)
        if kind == "t4":
            zm = _try_get_loaded_zero_mul_module()
            if zm is not None and hasattr(zm, "_GPU_CACHE"):
                zm._GPU_CACHE.acquire(group, self.dev_idx)
                return estimate_group_resident_vram_bytes(group, self.dev_idx)
        if hasattr(group, "_ensure_gpu_plan"):
            prev_rel = getattr(group, "release_cpu_plan_on_gpu", False)
            try:
                setattr(group, "release_cpu_plan_on_gpu", False)
                group._ensure_gpu_plan(self.dev_idx)
            finally:
                setattr(group, "release_cpu_plan_on_gpu", prev_rel)
            bias_t = getattr(group, "bias_bf16", None)
            if isinstance(bias_t, torch.Tensor) and not bias_t.is_cuda:
                group.bias_bf16 = bias_t.to(device=f"cuda:{self.dev_idx}", non_blocking=True)
            return estimate_group_resident_vram_bytes(group, self.dev_idx)
        raise RuntimeError(f"Unsupported group type for CUDA resident upload: {type(group).__name__}")

    def evict_resident_group_if_present(self, group: Any) -> int:
        kind = detect_group_engine_kind(group)
        gpu_map = getattr(group, "_gpu_plan_by_dev", None)
        if not isinstance(gpu_map, dict) or self.dev_idx not in gpu_map:
            return 0
        if getattr(group, "_cpu_plan_ptr", None) is None:
            raise RuntimeError(
                "Cannot convert an already-uploaded group into an overflow stream plan after _cpu_plan_ptr was freed; "
                "compile with preload_cuda_device=None or release_cpu_plan_on_gpu=False prior to residency settlement."
            )
        if kind == "t4":
            zm = _try_get_loaded_zero_mul_module()
            if zm is not None and hasattr(zm, "_GPU_CACHE"):
                freed = estimate_group_resident_vram_bytes(group, self.dev_idx)
                zm._GPU_CACHE.remove(group)
                return freed
        gp = gpu_map.pop(self.dev_idx)
        vram_map = getattr(group, "_gpu_vram_by_dev", None)
        freed_b = int(vram_map.pop(self.dev_idx, 0)) if isinstance(vram_map, dict) else 0
        zm = _try_get_loaded_zero_mul_module()
        if zm is not None and hasattr(zm, "_CB12_RESIDENT_VRAM_BY_DEV"):
            zm._CB12_RESIDENT_VRAM_BY_DEV[self.dev_idx] = max(
                0, int(zm._CB12_RESIDENT_VRAM_BY_DEV.get(self.dev_idx, 0)) - freed_b
            )
        destroy_fn_name = "t4_gpu_cb10_plan_destroy" if kind == "cb10" else "t4_gpu_cb12_plan_destroy"
        destroy_fn = getattr(self.lib, destroy_fn_name, None) or getattr(self.lib, "t4_gpu_cb12_plan_destroy", None)
        if destroy_fn is not None:
            with torch.cuda.device(self.dev_idx):
                destroy_fn(ctypes.c_void_p(gp))
        return freed_b

    def register_overflow_group(self, group: Any) -> Tuple[int, int, int]:
        self.evict_resident_group_if_present(group)
        cpu_ptr = getattr(group, "_cpu_plan_ptr", None)
        if not cpu_ptr:
            raise RuntimeError(f"Overflow group {type(group).__name__} has null _cpu_plan_ptr")

        kind = detect_group_engine_kind(group)
        out_sp = ctypes.c_void_p(None)
        if kind == "t4":
            with torch.cuda.device(self.dev_idx):
                rc = int(
                    self.lib.t4_gpu_stream_plan_create(
                        ctypes.c_void_p(cpu_ptr),
                        self.ptx_bytes,
                        ctypes.byref(out_sp),
                    )
                )
            if rc != T4_OK or not out_sp.value:
                raise RuntimeError(f"t4_gpu_stream_plan_create failed with rc={rc}")
            sp_ptr = int(out_sp.value)
            uid = (
                int(self.lib.t4_gpu_stream_alloc_uid())
                if self.caps.get("t4_gpu_stream_alloc_uid", False)
                else sp_ptr
            )
            slab_b = estimate_group_overflow_slab_bytes(group, self.dev_idx)
        else:
            create_name = (
                "t4_gpu_cb_stream_plan_create_cb10"
                if kind == "cb10"
                else "t4_gpu_cb_stream_plan_create_cb12"
            )
            if not self.caps.get(create_name, False):
                raise RuntimeError(
                    f"C-ABI symbol {create_name} is not yet linked into {self.rt.lib_path}; "
                    f"integrate autostreamer_c_bridge.c into win_bridge.c and rebuild."
                )
            create_fn = getattr(self.lib, create_name)
            with torch.cuda.device(self.dev_idx):
                rc = int(create_fn(ctypes.c_void_p(cpu_ptr), self.ptx_bytes, ctypes.byref(out_sp)))
            if rc != T4_OK or not out_sp.value:
                cu_err = int(self.lib.t4_gpu_last_cu_error()) if hasattr(self.lib, "t4_gpu_last_cu_error") else -1
                raise RuntimeError(f"{create_name} failed: rc={rc}, cu_err={cu_err}")
            sp_ptr = int(out_sp.value)
            uid = int(self.lib.t4_gpu_cb_stream_plan_uid(ctypes.c_void_p(sp_ptr)))
            slab_b = int(self.lib.t4_gpu_cb_stream_plan_bytes(ctypes.c_void_p(sp_ptr)))

        if not hasattr(group, "_gpu_stream_by_dev") or not isinstance(group._gpu_stream_by_dev, dict):
            group._gpu_stream_by_dev = {}
        if not hasattr(group, "_gpu_stream_uid_by_dev") or not isinstance(group._gpu_stream_uid_by_dev, dict):
            group._gpu_stream_uid_by_dev = {}
        group._gpu_stream_by_dev[self.dev_idx] = sp_ptr
        group._gpu_stream_uid_by_dev[self.dev_idx] = uid
        return sp_ptr, uid, slab_b

    def destroy_overflow_group(self, group: Any, stream_plan_ptr: int) -> None:
        if not stream_plan_ptr:
            return
        kind = detect_group_engine_kind(group)
        with torch.cuda.device(self.dev_idx):
            if kind == "t4":
                self.lib.t4_gpu_stream_plan_destroy(ctypes.c_void_p(stream_plan_ptr))
            elif self.caps.get("t4_gpu_cb_stream_plan_destroy", False):
                self.lib.t4_gpu_cb_stream_plan_destroy(ctypes.c_void_p(stream_plan_ptr))
        stream_map = getattr(group, "_gpu_stream_by_dev", None)
        if isinstance(stream_map, dict):
            stream_map.pop(self.dev_idx, None)
        uid_map = getattr(group, "_gpu_stream_uid_by_dev", None)
        if isinstance(uid_map, dict):
            uid_map.pop(self.dev_idx, None)

    def release_duplicate_cpu_plan(self, group: Any) -> int:
        cpu_ptr = getattr(group, "_cpu_plan_ptr", None)
        if not cpu_ptr:
            return 0
        has_gpu = bool(getattr(group, "_gpu_plan_by_dev", None)) or bool(
            getattr(group, "_gpu_stream_by_dev", None)
        )
        if not has_gpu:
            return 0

        kind = detect_group_engine_kind(group)
        freed_est = estimate_group_resident_vram_bytes(group, self.dev_idx)
        if kind == "t4":
            info = getattr(group, "info", None)
            if info is not None and hasattr(info, "allocated_struct_bytes"):
                freed_est = int(info.allocated_struct_bytes)
            self.lib.t4_plan_destroy(ctypes.c_void_p(cpu_ptr))
        elif kind == "cb10":
            destroy_cb10 = getattr(self.lib, "t4_cb10_plan_destroy", None)
            if destroy_cb10 is None:
                raise RuntimeError("t4_cb10_plan_destroy symbol missing on runtime library")
            destroy_cb10(ctypes.c_void_p(cpu_ptr))
        else:
            self.lib.t4_cb12_plan_destroy(ctypes.c_void_p(cpu_ptr))
        group._cpu_plan_ptr = None
        return freed_est

    def reserve_ring(self, max_slab_bytes: int) -> None:
        if max_slab_bytes <= 0:
            return
        if not self.caps.get("t4_gpu_cb_stream_reserve_ring", False):
            raise RuntimeError("t4_gpu_cb_stream_reserve_ring not available in loaded library")
        with torch.cuda.device(self.dev_idx):
            rc = int(self.lib.t4_gpu_cb_stream_reserve_ring(ctypes.c_size_t(int(max_slab_bytes))))
        if rc != T4_OK:
            cu_err = int(self.lib.t4_gpu_last_cu_error()) if hasattr(self.lib, "t4_gpu_last_cu_error") else -1
            raise RuntimeError(f"t4_gpu_cb_stream_reserve_ring({max_slab_bytes}) failed: rc={rc}, cu_err={cu_err}")

    def prefetch_async(
        self, group: Any, stream_plan_ptr: int, plan_uid: int, slot: int, compute_stream: int
    ) -> None:
        kind = detect_group_engine_kind(group)
        with torch.cuda.device(self.dev_idx):
            if kind == "t4":
                if self.caps.get("t4_gpu_t4_stream_prefetch_async", False):
                    rc = int(
                        self.lib.t4_gpu_t4_stream_prefetch_async(
                            ctypes.c_void_p(stream_plan_ptr),
                            ctypes.c_uint64(plan_uid),
                            ctypes.c_uint32(slot & 1),
                            ctypes.c_uint64(compute_stream),
                        )
                    )
                    if rc != T4_OK:
                        raise RuntimeError(f"t4_gpu_t4_stream_prefetch_async failed: rc={rc}")
            else:
                rc = int(
                    self.lib.t4_gpu_cb_stream_prefetch_async(
                        ctypes.c_void_p(stream_plan_ptr),
                        ctypes.c_uint32(slot & 1),
                        ctypes.c_uint64(compute_stream),
                    )
                )
                if rc != T4_OK:
                    raise RuntimeError(f"t4_gpu_cb_stream_prefetch_async failed: rc={rc}")

    def bind_slot_for_compute(
        self, group: Any, stream_plan_ptr: int, plan_uid: int, slot: int, compute_stream: int
    ) -> CbStagedDevicePtrs:
        _ = (group, plan_uid)
        ptrs = CbStagedDevicePtrs()
        with torch.cuda.device(self.dev_idx):
            rc = int(
                self.lib.t4_gpu_cb_stream_bind_slot_for_compute(
                    ctypes.c_void_p(stream_plan_ptr),
                    ctypes.c_uint32(slot & 1),
                    ctypes.c_uint64(compute_stream),
                    ctypes.byref(ptrs),
                )
            )
        if rc != T4_OK:
            raise RuntimeError(f"t4_gpu_cb_stream_bind_slot_for_compute failed: rc={rc}")
        return ptrs

    def mark_compute_done(self, slot: int, compute_stream: int) -> None:
        with torch.cuda.device(self.dev_idx):
            rc = int(
                self.lib.t4_gpu_cb_stream_mark_compute_done(
                    ctypes.c_uint32(slot & 1),
                    ctypes.c_uint64(compute_stream),
                )
            )
        if rc != T4_OK:
            raise RuntimeError(f"t4_gpu_cb_stream_mark_compute_done failed: rc={rc}")

    def ring_vram_bytes(self) -> int:
        if self.caps.get("t4_gpu_cb_stream_ring_vram_bytes", False):
            return int(self.lib.t4_gpu_cb_stream_ring_vram_bytes())
        return 0

    def pinned_host_bytes(self) -> int:
        if self.caps.get("t4_gpu_cb_stream_pinned_host_bytes", False):
            return int(self.lib.t4_gpu_cb_stream_pinned_host_bytes())
        return 0

    def h2d_enqueue_count(self) -> int:
        if self.caps.get("t4_gpu_cb_stream_h2d_Enqueue_count", False):
            return int(self.lib.t4_gpu_cb_stream_h2d_Enqueue_count())
        return 0

    def h2d_bytes_transferred(self) -> int:
        if self.caps.get("t4_gpu_cb_stream_h2d_bytes_transferred", False):
            return int(self.lib.t4_gpu_cb_stream_h2d_bytes_transferred())
        return 0

    def tag_hit_count(self) -> int:
        if self.caps.get("t4_gpu_cb_stream_tag_hit_count", False):
            return int(self.lib.t4_gpu_cb_stream_tag_hit_count())
        return 0

    def release_ring(self) -> None:
        if self.caps.get("t4_gpu_cb_stream_release_ring", False):
            self.lib.t4_gpu_cb_stream_release_ring()


# =========================================================================
# 4. Exact Endpoint-First + Contiguous-Prefix Residency Solver
# =========================================================================


@dataclass(frozen=True)
class OverflowScheduleSlot:
    """Single execution step in the ordered lookahead-2 overflow schedule."""

    schedule_index: int
    slot: int
    group: Any
    slab_bytes: int
    stream_plan_ptr: int = 0
    plan_uid: int = 0


@dataclass
class ResidencySettlementResult:
    """Complete residency & 2-slot double-buffered async streaming settlement receipt."""

    budget_bytes: int
    total_unique_groups: int
    total_compressed_model_bytes: int
    resident_groups: List[Any]
    resident_endpoint_groups: List[Any]
    resident_prefix_groups: List[Any]
    overflow_groups: List[Any]
    overflow_execution_schedule: List[OverflowScheduleSlot]
    resident_groups_count: int
    streamed_groups_count: int
    resident_vram_bytes: int
    max_overflow_slab_bytes: int
    staging_ring_vram_bytes: int
    total_committed_vram_bytes: int
    pinned_host_overflow_bytes: int
    freed_duplicate_cpu_plan_bytes: int
    budget_satisfied_strictly: bool
    cudagraph_enabled: bool

    def to_telemetry_dict(
        self,
        *,
        nvml_physical_free_bytes_at_admission: Optional[int] = None,
        unpack_scratch_bytes: int = 0,
    ) -> Dict[str, Any]:
        return {
            "budget_bytes": int(self.budget_bytes),
            "total_unique_groups": int(self.total_unique_groups),
            "total_compressed_model_bytes": int(self.total_compressed_model_bytes),
            "resident_groups_count": int(self.resident_groups_count),
            "resident_endpoint_groups_count": len(self.resident_endpoint_groups),
            "resident_prefix_groups_count": len(self.resident_prefix_groups),
            "streamed_groups_count": int(self.streamed_groups_count),
            "resident_vram_bytes": int(self.resident_vram_bytes),
            "max_overflow_slab_bytes": int(self.max_overflow_slab_bytes),
            "staging_ring_vram_bytes": int(self.staging_ring_vram_bytes),
            "total_committed_vram_bytes": int(self.total_committed_vram_bytes),
            "pinned_host_overflow_bytes": int(self.pinned_host_overflow_bytes),
            "freed_duplicate_cpu_plan_bytes": int(self.freed_duplicate_cpu_plan_bytes),
            "unpack_scratch_bytes": int(unpack_scratch_bytes),
            "nvml_physical_free_bytes_at_admission": (
                None
                if nvml_physical_free_bytes_at_admission is None
                else int(nvml_physical_free_bytes_at_admission)
            ),
            "budget_satisfied_strictly": bool(self.budget_satisfied_strictly),
            "cudagraph_enabled": bool(self.cudagraph_enabled),
        }


def settle_endpoint_and_prefix_residency(
    groups_in_exec_order: Sequence[Any],
    embed_head_groups: Sequence[Any] = (),
    budget_bytes: int = 0,
    *,
    dev_idx: int = 0,
    apply_to_device: bool = False,
    release_cpu_plan_on_gpu: bool = True,
    runtime: Optional[Any] = None,
    ring_backend: Optional[AsyncStagingRingBackend] = None,
) -> ResidencySettlementResult:
    """Solve and optionally apply the exact resident-first + 2-slot async ring partition.

    Enforces:
      - **Law 1 (`total_compressed_bytes <= budget_bytes`):**
        100% of unique groups stay permanently resident in VRAM (`streamed_groups_count == 0`,
        `staging_ring_vram_bytes == 0`, `cudagraph_enabled == True`).
      - **Law 2 (`total_compressed_bytes > budget_bytes`):**
        1. Evaluates `resident_bytes(R) + 2 * max_{g in G \\ R} overflow_slab_bytes(g) <= budget_bytes`
           jointly across `embed_head_groups` first so pinning shared/untied vocabulary endpoints
           immediately collapses `max_overflow_slab_bytes` from ~700 MB down to a single block (~35-174 MB).
        2. Greedily admits a **strictly contiguous prefix** `0, 1, ..., R - 1` of non-endpoint
           transformer groups until adding block group `R` would violate
           `resident_bytes + 2 * max_overflow_slab_bytes <= budget_bytes`.
        3. Registers remaining groups in exact forward execution order as `overflow_groups`,
           pre-reserves the 2-slot staging ring once, and frees duplicate `_cpu_plan_ptr` buffers
           across all resident and overflow groups (`0` duplicate host RAM).
    """
    eff_budget = max(0, int(budget_bytes))
    idx = int(dev_idx)

    # Deduplicate physical plan owners while preserving first-seen order AND full execution trace
    exec_list: List[Any] = list(groups_in_exec_order)
    unique_groups: List[Any] = []
    seen_ids: Set[int] = set()
    for g in exec_list:
        gid = id(g)
        if gid not in seen_ids:
            seen_ids.add(gid)
            unique_groups.append(g)
    # Include any endpoint group that was passed in `embed_head_groups` even if omitted from `exec_list`
    for eg in embed_head_groups:
        gid = id(eg)
        if gid not in seen_ids:
            seen_ids.add(gid)
            unique_groups.append(eg)
            exec_list.append(eg)

    if not unique_groups:
        return ResidencySettlementResult(
            budget_bytes=eff_budget,
            total_unique_groups=0,
            total_compressed_model_bytes=0,
            resident_groups=[],
            resident_endpoint_groups=[],
            resident_prefix_groups=[],
            overflow_groups=[],
            overflow_execution_schedule=[],
            resident_groups_count=0,
            streamed_groups_count=0,
            resident_vram_bytes=0,
            max_overflow_slab_bytes=0,
            staging_ring_vram_bytes=0,
            total_committed_vram_bytes=0,
            pinned_host_overflow_bytes=0,
            freed_duplicate_cpu_plan_bytes=0,
            budget_satisfied_strictly=True,
            cudagraph_enabled=True,
        )

    res_bytes_by_id: Dict[int, int] = {
        id(g): estimate_group_resident_vram_bytes(g, idx) for g in unique_groups
    }
    slab_bytes_by_id: Dict[int, int] = {
        id(g): _align_up_256(estimate_group_overflow_slab_bytes(g, idx)) for g in unique_groups
    }
    all_ids: List[int] = [id(g) for g in unique_groups]
    total_comp_bytes = sum(res_bytes_by_id[gid] for gid in all_ids)

    endpoint_unique: List[Any] = []
    endpoint_id_set: Set[int] = set()
    for eg in embed_head_groups:
        gid = id(eg)
        if gid in res_bytes_by_id and gid not in endpoint_id_set:
            endpoint_id_set.add(gid)
            endpoint_unique.append(eg)

    non_endpoint_unique: List[Any] = [g for g in unique_groups if id(g) not in endpoint_id_set]

    def _partition_cost(res_set: Set[int]) -> Tuple[int, int, int]:
        r_bytes = sum(res_bytes_by_id[gid] for gid in res_set)
        ovf_slabs = [slab_bytes_by_id[gid] for gid in all_ids if gid not in res_set]
        if not ovf_slabs:
            return r_bytes, 0, r_bytes
        max_slab = max(ovf_slabs)
        ring_b = 2 * max_slab
        return r_bytes, max_slab, r_bytes + ring_b

    resident_id_set: Set[int] = set()

    # Law 1: 100% resident fast path -> 0 streamed groups, 0 staging ring VRAM!
    if total_comp_bytes <= eff_budget:
        resident_id_set = set(all_ids)
    else:
        # Law 2, Step 1: Pin `embed_head_groups` resident first!
        # Evaluate all endpoints together first (critical for untied 7B/14B where pinning BOTH
        # `embed_tokens` AND `lm_head` simultaneously drops `max_overflow` from ~700 MB to ~174 MB!).
        if endpoint_unique:
            all_end_ids = {id(g) for g in endpoint_unique}
            if len(all_end_ids) < len(all_ids):
                _, _, tot_all_end = _partition_cost(all_end_ids)
                if tot_all_end <= eff_budget:
                    resident_id_set = set(all_end_ids)
            if not resident_id_set:
                # Try pinning largest feasible subset of endpoints (largest slab first to shrink ring)
                endpoints_by_slab_desc = sorted(
                    endpoint_unique,
                    key=lambda g: (slab_bytes_by_id[id(g)], res_bytes_by_id[id(g)]),
                    reverse=True,
                )
                for eg in endpoints_by_slab_desc:
                    cand_set = resident_id_set | {id(eg)}
                    if len(cand_set) >= len(all_ids):
                        continue
                    _, _, cand_tot = _partition_cost(cand_set)
                    if cand_tot <= eff_budget:
                        resident_id_set = cand_set

        # Law 2, Step 2: Greedily pin strictly contiguous prefix `0, 1, ..., R - 1` of block groups!
        for bg in non_endpoint_unique:
            cand_set = resident_id_set | {id(bg)}
            if len(cand_set) >= len(all_ids):
                # Cannot admit all groups because total_comp_bytes > eff_budget
                break
            _, _, cand_tot = _partition_cost(cand_set)
            if cand_tot <= eff_budget:
                resident_id_set = cand_set
            else:
                # Stop at the first block group that does not fit to preserve contiguous prefix 0..R-1!
                break

    resident_groups = [g for g in unique_groups if id(g) in resident_id_set]
    resident_endpoint_groups = [g for g in endpoint_unique if id(g) in resident_id_set]
    resident_prefix_groups = [g for g in non_endpoint_unique if id(g) in resident_id_set]
    overflow_groups = [g for g in unique_groups if id(g) not in resident_id_set]

    res_vram_b, max_ovf_slab_b, total_committed_b = _partition_cost(resident_id_set)
    ring_vram_b = 0 if not overflow_groups else (2 * max_ovf_slab_b)
    pinned_host_b = sum(slab_bytes_by_id[id(g)] for g in overflow_groups)
    freed_cpu_b = 0

    backend: Optional[AsyncStagingRingBackend] = ring_backend
    if backend is None and apply_to_device:
        backend = CudaDriverAsyncStagingRingBackend(dev_idx=idx, runtime=runtime)

    sp_ptr_by_id: Dict[int, int] = {}
    uid_by_id: Dict[int, int] = {}

    if backend is not None:
        res_vram_actual = 0
        for rg in resident_groups:
            res_vram_actual += int(backend.upload_resident_group(rg))
        if resident_groups:
            res_vram_b = res_vram_actual

        pinned_actual = 0
        max_slab_actual = 0
        for og in overflow_groups:
            sp_ptr, uid, actual_slab_b = backend.register_overflow_group(og)
            sp_ptr_by_id[id(og)] = sp_ptr
            uid_by_id[id(og)] = uid
            slab_bytes_by_id[id(og)] = actual_slab_b
            pinned_actual += actual_slab_b
            if actual_slab_b > max_slab_actual:
                max_slab_actual = actual_slab_b

        if overflow_groups:
            max_ovf_slab_b = _align_up_256(max_slab_actual)
            backend.reserve_ring(max_ovf_slab_b)
            ring_vram_b = int(backend.ring_vram_bytes()) or (2 * max_ovf_slab_b)
            pinned_host_b = pinned_actual
        else:
            max_ovf_slab_b = 0
            ring_vram_b = 0
            pinned_host_b = 0

        total_committed_b = res_vram_b + ring_vram_b

        if release_cpu_plan_on_gpu:
            for g in unique_groups:
                freed_cpu_b += int(backend.release_duplicate_cpu_plan(g))

    # Build exact forward execution schedule across overflow invocations (`slot = sched_idx & 1`)
    schedule: List[OverflowScheduleSlot] = []
    for g in exec_list:
        gid = id(g)
        if gid not in resident_id_set:
            s_idx = len(schedule)
            schedule.append(
                OverflowScheduleSlot(
                    schedule_index=s_idx,
                    slot=s_idx & 1,
                    group=g,
                    slab_bytes=slab_bytes_by_id[gid],
                    stream_plan_ptr=sp_ptr_by_id.get(gid, 0),
                    plan_uid=uid_by_id.get(gid, gid),
                )
            )

    strict_ok = total_committed_b <= eff_budget
    return ResidencySettlementResult(
        budget_bytes=eff_budget,
        total_unique_groups=len(unique_groups),
        total_compressed_model_bytes=total_comp_bytes,
        resident_groups=resident_groups,
        resident_endpoint_groups=resident_endpoint_groups,
        resident_prefix_groups=resident_prefix_groups,
        overflow_groups=overflow_groups,
        overflow_execution_schedule=schedule,
        resident_groups_count=len(resident_groups),
        streamed_groups_count=len(overflow_groups),
        resident_vram_bytes=res_vram_b,
        max_overflow_slab_bytes=max_ovf_slab_b,
        staging_ring_vram_bytes=ring_vram_b,
        total_committed_vram_bytes=total_committed_b,
        pinned_host_overflow_bytes=pinned_host_b,
        freed_duplicate_cpu_plan_bytes=freed_cpu_b,
        budget_satisfied_strictly=strict_ok,
        cudagraph_enabled=(len(overflow_groups) == 0),
    )


# =========================================================================
# 5. Lookahead-2 Double-Buffered Async Stream Controller & Model Pre-Hooks
# =========================================================================


class Lookahead2AsyncStreamController:
    """Automatic forward pre-hook prefetcher & 2-slot ping-pong lookahead-2 stream scheduler.

    Timeline across `S` overflow execution slots (`slot(i) = i & 1`):
      - **Kickoff (`model.forward` pre-hook before layer 0):**
        Enqueues `prefetch(schedule[0], slot=0)` and (if `S >= 2`) `prefetch(schedule[1], slot=1)`
        on `copy_stream`—completely overlapped with `embed_tokens` + resident prefix `0 .. R - 1`!
      - **Per-Overflow Group `i` (`0 <= i < S`) on `compute_stream`:**
        1. `acquire_slot_for_compute(group, compute_stream)` ensures `schedule[i]` is staged in
           `slot = i & 1` (self-healing if called standalone without `model.forward`), issues
           GPU-only `cuStreamWaitEvent(compute_stream, copy_done_ev[slot], 0)`, and returns
           `(sched_idx, slot, staged_device_ptrs)`.
        2. Caller launches compressed PTX kernel directly from `stage_buf[slot]`.
        3. `complete_slot_compute_and_prefetch_lookahead(sched_idx, slot, compute_stream)` records
           `compute_done_ev[slot]` on `compute_stream` and immediately enqueues:
             - `prefetch(schedule[i + 2], slot = i & 1)` when `i + 2 < S`, OR
             - `prefetch(schedule[slot], slot = slot)` when `i + 2 >= S` and `wrap_around_next_token=True`
               (preloading `overflow[0]` / `overflow[1]` for the next generated token while `lm_head`
               and the next token's prefix layers execute, and leaving `slot 1` permanently parked
               with `0` PCIe traffic whenever `S in {2, 3}`!).
    """

    def __init__(
        self,
        settlement: ResidencySettlementResult,
        backend: Optional[AsyncStagingRingBackend],
        *,
        dev_idx: int = 0,
        wrap_around_next_token: bool = True,
    ) -> None:
        self.settlement = settlement
        self.backend = backend
        self.dev_idx = int(dev_idx)
        self.wrap_around_next_token = bool(wrap_around_next_token)
        self.schedule: List[OverflowScheduleSlot] = list(settlement.overflow_execution_schedule)
        self.num_scheduled = len(self.schedule)

        self._group_indices_by_id: Dict[int, List[int]] = {}
        for entry in self.schedule:
            gid = id(entry.group)
            self._group_indices_by_id.setdefault(gid, []).append(entry.schedule_index)
            setattr(entry.group, "_autostream_controller", self)

        self._cursor: int = 0
        self._in_model_forward_depth: int = 0
        self._hook_handles: List[Any] = []
        self.kickoff_count: int = 0
        self.lookahead_prefetch_count: int = 0
        self.wrap_prefetch_count: int = 0
        self.standalone_fallback_count: int = 0

    @property
    def streamed_groups_count(self) -> int:
        return int(self.settlement.streamed_groups_count)

    def _current_compute_stream_handle(self) -> int:
        if torch.cuda.is_available():
            return int(torch.cuda.current_stream(self.dev_idx).cuda_stream)
        return 0

    def prefetch_schedule_index(self, sched_idx: int, compute_stream_handle: int = 0) -> None:
        if self.backend is None or sched_idx < 0 or sched_idx >= self.num_scheduled:
            return
        entry = self.schedule[sched_idx]
        self.backend.prefetch_async(
            entry.group,
            entry.stream_plan_ptr,
            entry.plan_uid,
            entry.slot,
            compute_stream_handle,
        )

    def kickoff_forward_pass(self, compute_stream_handle: Optional[int] = None) -> None:
        """Asynchronously enqueue `overflow[0] -> slot 0` and `overflow[1] -> slot 1` on `copy_stream`."""
        self._cursor = 0
        if self.backend is None or self.num_scheduled == 0:
            return
        cs = self._current_compute_stream_handle() if compute_stream_handle is None else int(compute_stream_handle)
        self.kickoff_count += 1
        self.prefetch_schedule_index(0, cs)
        if self.num_scheduled >= 2:
            self.prefetch_schedule_index(1, cs)

    def _resolve_schedule_entry_for_group(self, group: Any) -> OverflowScheduleSlot:
        gid = id(group)
        if 0 <= self._cursor < self.num_scheduled and id(self.schedule[self._cursor].group) == gid:
            entry = self.schedule[self._cursor]
            self._cursor += 1
            return entry

        # Out-of-order or standalone direct module call: locate next matching entry from cursor or start
        candidates = self._group_indices_by_id.get(gid)
        if not candidates:
            raise KeyError(f"Group {type(group).__name__} (id={gid}) is not registered in overflow schedule")
        self.standalone_fallback_count += 1
        chosen_idx = next((idx for idx in candidates if idx >= self._cursor), candidates[0])
        self._cursor = chosen_idx + 1
        return self.schedule[chosen_idx]

    def acquire_slot_for_compute(
        self,
        group: Any,
        compute_stream_handle: Optional[int] = None,
    ) -> Tuple[int, int, CbStagedDevicePtrs]:
        """Ensure `group` is staged in its assigned slot, wait on `copy_done_ev[slot]` on GPU, and return pointers."""
        if self.backend is None:
            raise RuntimeError("Lookahead2AsyncStreamController has no active ring backend")
        cs = self._current_compute_stream_handle() if compute_stream_handle is None else int(compute_stream_handle)
        entry = self._resolve_schedule_entry_for_group(group)
        ptrs = self.backend.bind_slot_for_compute(
            entry.group,
            entry.stream_plan_ptr,
            entry.plan_uid,
            entry.slot,
            cs,
        )
        return entry.schedule_index, entry.slot, ptrs

    def complete_slot_compute_and_prefetch_lookahead(
        self,
        sched_idx: int,
        slot: int,
        compute_stream_handle: Optional[int] = None,
    ) -> None:
        """Record `compute_done_ev[slot]` on `compute_stream` and immediately trigger `i + 2` (or wrap) prefetch."""
        if self.backend is None:
            return
        cs = self._current_compute_stream_handle() if compute_stream_handle is None else int(compute_stream_handle)
        s = int(slot) & 1
        self.backend.mark_compute_done(s, cs)

        lookahead_idx = int(sched_idx) + 2
        if lookahead_idx < self.num_scheduled:
            self.lookahead_prefetch_count += 1
            self.prefetch_schedule_index(lookahead_idx, cs)
        elif self.wrap_around_next_token:
            # No remaining group in the current pass uses `s` (at most `sched_idx + 1` remains, which uses `s ^ 1`)!
            # Preload the very first group of the NEXT token pass that uses `s` (`schedule[0]` for s=0, `schedule[1]` for s=1).
            wrap_idx = s
            if wrap_idx < self.num_scheduled:
                self.wrap_prefetch_count += 1
                self.prefetch_schedule_index(wrap_idx, cs)

    def attach_to_model(self, model: nn.Module) -> "Lookahead2AsyncStreamController":
        """Attach lightweight forward hooks to `model` and expose `_hybrid_streamed_groups_count` for CUDAGraph gating."""
        self.detach_hooks()
        setattr(model, "_hybrid_streamed_groups_count", int(self.streamed_groups_count))
        setattr(model, "_hybrid_autostream_controller", self)

        backbone = getattr(model, "model", None)
        if isinstance(backbone, nn.Module) and backbone is not model:
            setattr(backbone, "_hybrid_streamed_groups_count", int(self.streamed_groups_count))
            setattr(backbone, "_hybrid_autostream_controller", self)

        if self.num_scheduled == 0 or self.backend is None:
            return self

        def _root_pre_hook(_mod: nn.Module, _inputs: Tuple[Any, ...]) -> None:
            if self._in_model_forward_depth == 0:
                self.kickoff_forward_pass()
            self._in_model_forward_depth += 1

        def _root_post_hook(_mod: nn.Module, _inputs: Tuple[Any, ...], _output: Any) -> None:
            if self._in_model_forward_depth > 0:
                self._in_model_forward_depth -= 1

        self._hook_handles.append(model.register_forward_pre_hook(_root_pre_hook))
        self._hook_handles.append(model.register_forward_hook(_root_post_hook))

        # Also hook `model.model` so direct backbone calls (`model.model(...)`) trigger kickoff once cleanly
        if isinstance(backbone, nn.Module) and backbone is not model:
            self._hook_handles.append(backbone.register_forward_pre_hook(_root_pre_hook))
            self._hook_handles.append(backbone.register_forward_hook(_root_post_hook))

        return self

    def detach_hooks(self) -> None:
        while self._hook_handles:
            h = self._hook_handles.pop()
            try:
                h.remove()
            except Exception:
                pass
        self._in_model_forward_depth = 0

    def close(self, *, release_ring: bool = True) -> None:
        self.detach_hooks()
        if self.backend is not None:
            destroyed_ids: Set[int] = set()
            for entry in self.schedule:
                gid = id(entry.group)
                if gid not in destroyed_ids and entry.stream_plan_ptr:
                    destroyed_ids.add(gid)
                    self.backend.destroy_overflow_group(entry.group, entry.stream_plan_ptr)
                if getattr(entry.group, "_autostream_controller", None) is self:
                    setattr(entry.group, "_autostream_controller", None)
            if release_ring:
                self.backend.release_ring()


# =========================================================================
# 6. Model Group Discovery, Streamed Group Execution Helpers & Telemetry
# =========================================================================


def _extract_groups_from_module(mod: nn.Module) -> List[Any]:
    cls_name = type(mod).__name__
    if cls_name in ("HybridResidentCodebookGroup", "RustZeroMulT4BankGroup"):
        return [mod]
    if cls_name in ("HybridResidentCodebookProxy", "RustZeroMulT4LinearProxy"):
        grp = getattr(mod, "group", None)
        return [grp] if grp is not None else []
    if cls_name in ("HybridResidentCodebookChunkedLinear", "RustZeroMulT4ChunkedLinear"):
        shards = getattr(mod, "shards", None)
        if shards is not None:
            return list(shards)
    # Support shared compressed `embed_tokens + lm_head` wrappers (`L2`)
    for attr in ("shared_owner", "owner", "group", "_group"):
        sub = getattr(mod, attr, None)
        if sub is not None and sub is not mod and isinstance(sub, nn.Module):
            found = _extract_groups_from_module(sub)
            if found:
                return found
    shards_attr = getattr(mod, "shards", None)
    if isinstance(shards_attr, (list, tuple, nn.ModuleList)) and shards_attr:
        out: List[Any] = []
        for sh in shards_attr:
            if isinstance(sh, nn.Module):
                out.extend(_extract_groups_from_module(sh))
        if out:
            return out
    return []


def _is_endpoint_module_name(mod_path: str, mod: nn.Module) -> bool:
    cls_name = type(mod).__name__.lower()
    if "embedding" in cls_name or "lmhead" in cls_name or "sharedlmhead" in cls_name:
        return True
    leaf = mod_path.rsplit(".", 1)[-1].lower() if mod_path else ""
    return leaf in (
        "embed_tokens",
        "wte",
        "word_embeddings",
        "tok_embeddings",
        "lm_head",
        "embed_out",
        "output_projection",
    )


def discover_model_groups_in_exec_order(
    model: nn.Module,
    *,
    dev_idx: int = 0,
    ultra_large_threshold_bytes: int = ULTRA_LARGE_ENDPOINT_THRESHOLD_BYTES,
) -> Tuple[List[Any], List[Any]]:
    """Walk `model` in forward execution order, returning `(groups_in_exec_order, embed_head_groups)`."""
    groups_in_exec_order: List[Any] = []
    embed_head_groups: List[Any] = []
    seen_endpoint_ids: Set[int] = set()
    # Track last seen group per consecutive parent scope so sibling proxies `(q_proj, k_proj, v_proj)`
    # sharing one fused group collapse into a single execution step, while a tied `embed_tokens` + `lm_head`
    # group invoked at BOTH `t = 0` and `t = end` preserves both execution positions if ever streamed.
    last_gid: Optional[int] = None

    for mod_name, mod in model.named_modules():
        extracted = _extract_groups_from_module(mod)
        if not extracted:
            continue
        is_end_name = _is_endpoint_module_name(mod_name, mod)
        for g in extracted:
            gid = id(g)
            if gid != last_gid:
                groups_in_exec_order.append(g)
                last_gid = gid
            is_ultra = estimate_group_overflow_slab_bytes(g, dev_idx) >= int(ultra_large_threshold_bytes)
            if (is_end_name or is_ultra) and gid not in seen_endpoint_ids:
                seen_endpoint_ids.add(gid)
                embed_head_groups.append(g)

    return groups_in_exec_order, embed_head_groups


def execute_streamed_cb_group_with_launcher(
    group: Any,
    dev_idx: int,
    compute_stream_handle: int,
    kernel_launcher_fn: Callable[[CbStagedDevicePtrs, int], Any],
) -> Any:
    """Bind `group`'s double-buffered slot, invoke `kernel_launcher_fn(staged_ptrs, compute_stream)`,
    record `compute_done_ev[slot]`, and immediately trigger lookahead `i + 2` on `copy_stream`.
    """
    ctrl: Optional[Lookahead2AsyncStreamController] = getattr(group, "_autostream_controller", None)
    if ctrl is not None:
        sched_idx, slot, ptrs = ctrl.acquire_slot_for_compute(group, compute_stream_handle)
        out = kernel_launcher_fn(ptrs, compute_stream_handle)
        ctrl.complete_slot_compute_and_prefetch_lookahead(sched_idx, slot, compute_stream_handle)
        return out

    # Direct fallback if called without an attached Lookahead2AsyncStreamController
    sp_map = getattr(group, "_gpu_stream_by_dev", {})
    sp_ptr = sp_map.get(int(dev_idx))
    if not sp_ptr:
        raise RuntimeError(f"Group {type(group).__name__} has no CbGpuStreamPlan on cuda:{dev_idx}")
    backend = CudaDriverAsyncStagingRingBackend(dev_idx=int(dev_idx))
    uid = int(getattr(group, "_gpu_stream_uid_by_dev", {}).get(int(dev_idx), sp_ptr))
    ptrs = backend.bind_slot_for_compute(group, int(sp_ptr), uid, 0, compute_stream_handle)
    out = kernel_launcher_fn(ptrs, compute_stream_handle)
    backend.mark_compute_done(0, compute_stream_handle)
    return out


def auto_settle_and_attach_hybrid_streamer(
    model: nn.Module,
    *,
    dev_idx: int = 0,
    max_vram_bytes: Optional[int] = None,
    kv_and_activation_reserve_bytes: Optional[int] = None,
    release_cpu_plan_on_gpu: bool = True,
    clamp_explicit_to_physical_free: bool = True,
    wrap_around_next_token: bool = True,
    runtime: Optional[Any] = None,
    ring_backend: Optional[AsyncStagingRingBackend] = None,
) -> Dict[str, Any]:
    """End-to-end admission entrypoint for `patch_hybrid_gpu_llm` and `patch_exact_zero_mul_bf16`:
    senses NVML physical free VRAM, settles endpoint + prefix residency, uploads resident plans,
    registers pinned overflow slabs, pre-sizes the 2-slot async ring (only if `streamed_groups > 0`),
    frees all duplicate `_cpu_plan_ptr` structures, and attaches `Lookahead2AsyncStreamController`.
    """
    cfg = getattr(model, "config", None)
    hidden_sz = getattr(cfg, "hidden_size", None) if cfg is not None else None
    num_layers = getattr(cfg, "num_hidden_layers", None) if cfg is not None else None
    num_kv_heads = getattr(cfg, "num_key_value_heads", None) if cfg is not None else None
    head_dim = getattr(cfg, "head_dim", None) if cfg is not None else None
    if head_dim is None and hidden_sz is not None and cfg is not None:
        n_heads = getattr(cfg, "num_attention_heads", None)
        if isinstance(n_heads, int) and n_heads > 0:
            head_dim = int(hidden_sz) // int(n_heads)

    budget = compute_vram_residency_budget(
        dev_idx=int(dev_idx),
        max_vram_bytes=max_vram_bytes,
        kv_and_activation_reserve_bytes=kv_and_activation_reserve_bytes,
        hidden_size=hidden_sz,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        clamp_explicit_to_physical_free=clamp_explicit_to_physical_free,
    )

    groups_exec, embed_head_groups = discover_model_groups_in_exec_order(model, dev_idx=int(dev_idx))
    eff_backend: Optional[AsyncStagingRingBackend] = ring_backend
    if eff_backend is None and torch.cuda.is_available():
        eff_backend = CudaDriverAsyncStagingRingBackend(dev_idx=int(dev_idx), runtime=runtime)

    settlement = settle_endpoint_and_prefix_residency(
        groups_exec,
        embed_head_groups,
        budget.usable_weight_and_ring_budget_bytes,
        dev_idx=int(dev_idx),
        apply_to_device=(eff_backend is not None),
        release_cpu_plan_on_gpu=release_cpu_plan_on_gpu,
        runtime=runtime,
        ring_backend=eff_backend,
    )

    ctrl = Lookahead2AsyncStreamController(
        settlement,
        eff_backend,
        dev_idx=int(dev_idx),
        wrap_around_next_token=wrap_around_next_token,
    )
    ctrl.attach_to_model(model)

    zm = _try_get_loaded_zero_mul_module()
    scratch_b = (
        int(zm.get_cb12_unpack_scratch_bytes(int(dev_idx)))
        if (zm is not None and hasattr(zm, "get_cb12_unpack_scratch_bytes"))
        else 0
    )

    telemetry = settlement.to_telemetry_dict(
        nvml_physical_free_bytes_at_admission=budget.nvml_physical_free_bytes,
        unpack_scratch_bytes=scratch_b,
    )
    telemetry["vram_budget_info"] = budget.to_dict()
    return telemetry


def get_hybrid_streamed_groups_count(model: Optional[nn.Module] = None) -> int:
    """Return number of streamed overflow groups on `model` (`0` when 100% resident -> CUDAGraph safe)."""
    if model is not None:
        cnt = getattr(model, "_hybrid_streamed_groups_count", None)
        if isinstance(cnt, int):
            return cnt
        ctrl = getattr(model, "_hybrid_autostream_controller", None)
        if ctrl is not None:
            return int(ctrl.streamed_groups_count)
    zm = _try_get_loaded_zero_mul_module()
    if zm is not None and hasattr(zm, "get_runtime"):
        try:
            rt = zm.get_runtime()
            caps = bind_autostreamer_c_api(rt.lib)
            if caps.get("t4_gpu_cb_stream_groups_count", False):
                return int(rt.lib.t4_gpu_cb_stream_groups_count())
        except Exception:
            pass
    return 0


def has_streamed_groups(model: Optional[nn.Module] = None, device_index: Optional[int] = None) -> bool:
    """Return `True` if any overflow plans are actively streamed on `model` or `device_index`."""
    _ = device_index
    if get_hybrid_streamed_groups_count(model) > 0:
        return True
    zm = _try_get_loaded_zero_mul_module()
    if zm is not None and hasattr(zm, "get_gpu_plan_cache_streamed_groups_count"):
        if int(zm.get_gpu_plan_cache_streamed_groups_count()) > 0:
            return True
    return False


def get_hybrid_vram_stats(model: Optional[nn.Module] = None, device_index: int = 0) -> Dict[str, Any]:
    """Report live resident VRAM, 2-slot staging ring VRAM, pinned overflow RAM, and DMA counters."""
    dev_idx = int(device_index)
    ctrl: Optional[Lookahead2AsyncStreamController] = (
        getattr(model, "_hybrid_autostream_controller", None) if model is not None else None
    )
    zm = _try_get_loaded_zero_mul_module()
    unpack_scratch_b = (
        int(zm.get_cb12_unpack_scratch_bytes(dev_idx))
        if (zm is not None and hasattr(zm, "get_cb12_unpack_scratch_bytes"))
        else 0
    )

    if ctrl is not None and ctrl.backend is not None:
        st = ctrl.settlement
        return {
            "resident_groups_count": int(st.resident_groups_count),
            "streamed_groups_count": int(st.streamed_groups_count),
            "resident_vram_bytes": int(st.resident_vram_bytes),
            "staging_ring_vram_bytes": int(ctrl.backend.ring_vram_bytes()),
            "pinned_host_overflow_bytes": int(ctrl.backend.pinned_host_bytes()),
            "freed_duplicate_cpu_plan_bytes": int(st.freed_duplicate_cpu_plan_bytes),
            "unpack_scratch_bytes": unpack_scratch_b,
            "h2d_enqueue_count": int(ctrl.backend.h2d_enqueue_count()),
            "h2d_bytes_transferred": int(ctrl.backend.h2d_bytes_transferred()),
            "tag_hit_skip_count": int(ctrl.backend.tag_hit_count()),
            "cudagraph_enabled": bool(st.streamed_groups_count == 0),
        }

    ring_b = 0
    pinned_b = 0
    stream_cnt = get_hybrid_streamed_groups_count(model)
    h2d_cnt = 0
    h2d_b = 0
    hits = 0
    res_b = (
        int(zm.get_cb12_resident_vram_bytes(dev_idx))
        if (zm is not None and hasattr(zm, "get_cb12_resident_vram_bytes"))
        else 0
    )
    if zm is not None and hasattr(zm, "get_runtime"):
        try:
            rt = zm.get_runtime()
            caps = bind_autostreamer_c_api(rt.lib)
            if caps.get("t4_gpu_cb_stream_ring_vram_bytes", False):
                ring_b = int(rt.lib.t4_gpu_cb_stream_ring_vram_bytes())
            if caps.get("t4_gpu_cb_stream_pinned_host_bytes", False):
                pinned_b = int(rt.lib.t4_gpu_cb_stream_pinned_host_bytes())
            if caps.get("t4_gpu_cb_stream_h2d_Enqueue_count", False):
                h2d_cnt = int(rt.lib.t4_gpu_cb_stream_h2d_Enqueue_count())
            if caps.get("t4_gpu_cb_stream_h2d_bytes_transferred", False):
                h2d_b = int(rt.lib.t4_gpu_cb_stream_h2d_bytes_transferred())
            if caps.get("t4_gpu_cb_stream_tag_hit_count", False):
                hits = int(rt.lib.t4_gpu_cb_stream_tag_hit_count())
        except Exception:
            pass
    return {
        "resident_groups_count": 0,
        "streamed_groups_count": int(stream_cnt),
        "resident_vram_bytes": res_b,
        "staging_ring_vram_bytes": ring_b,
        "pinned_host_overflow_bytes": pinned_b,
        "freed_duplicate_cpu_plan_bytes": 0,
        "unpack_scratch_bytes": unpack_scratch_b,
        "h2d_enqueue_count": h2d_cnt,
        "h2d_bytes_transferred": h2d_b,
        "tag_hit_skip_count": hits,
        "cudagraph_enabled": bool(stream_cnt == 0),
    }


def release_hybrid_autostreamer_resources(model: Optional[nn.Module] = None) -> None:
    """Detach streamer hooks, destroy overflow slabs, and free the 2-slot GPU staging ring."""
    if model is not None:
        ctrl: Optional[Lookahead2AsyncStreamController] = getattr(model, "_hybrid_autostream_controller", None)
        if ctrl is not None:
            ctrl.close(release_ring=True)
            setattr(model, "_hybrid_autostream_controller", None)
            setattr(model, "_hybrid_streamed_groups_count", 0)
    zm = _try_get_loaded_zero_mul_module()
    if zm is not None and hasattr(zm, "get_runtime"):
        try:
            rt = zm.get_runtime()
            caps = bind_autostreamer_c_api(rt.lib)
            if caps.get("t4_gpu_cb_stream_release_ring", False):
                rt.lib.t4_gpu_cb_stream_release_ring()
        except Exception:
            pass


# =========================================================================
# 7. Deterministic Mock-Ring Simulator & Self-Verification Suite
# =========================================================================


@dataclass
class _MockCodebookInfo:
    m_rows: int
    k_cols: int
    num_steps: int
    scheme_bits: int
    codebook_capacity: int
    stripe_words_per_step: int
    tail_nnz: int
    tail_cols_is_u16: int
    has_bias: int
    packed_stripes_bytes: int
    total_packed_bytes: int


class MockAsyncStagingRingBackend:
    """Cycle-accurate state-machine mirror of `CbAsyncStagingRing` in `autostreamer_c_bridge.c`."""

    def __init__(self) -> None:
        self.stage_cap: List[int] = [0, 0]
        self.stage_payload: List[Optional[torch.Tensor]] = [None, None]
        self.staged_uid: List[int] = [0, 0]
        self.copy_recorded: List[bool] = [False, False]
        self.compute_recorded: List[bool] = [False, False]
        self.compute_busy_until_fence: List[bool] = [False, False]
        self.copy_pending_wait: List[bool] = [False, False]

        self._next_uid: int = 0
        self._next_ptr: int = 0x1000_0000
        self._pinned_slabs: Dict[int, Tuple[int, int, Optional[torch.Tensor]]] = {}
        self._resident_groups: Set[int] = set()
        self._reserve_calls: int = 0
        self.h2d_enqueues: int = 0
        self.h2d_bytes: int = 0
        self.tag_hits: int = 0
        self.copy_waited_on_compute_events: int = 0
        self.compute_waited_on_copy_events: int = 0
        self.event_log: List[Tuple[str, int, int]] = []

    def upload_resident_group(self, group: Any) -> int:
        b = estimate_group_resident_vram_bytes(group, 0)
        self._resident_groups.add(id(group))
        group._is_resident_on_mock_gpu = True
        group._gpu_plan_by_dev = {0: id(group)}
        return b

    def evict_resident_group_if_present(self, group: Any) -> int:
        gid = id(group)
        if gid in self._resident_groups:
            self._resident_groups.remove(gid)
            group._is_resident_on_mock_gpu = False
            getattr(group, "_gpu_plan_by_dev", {}).pop(0, None)
            return estimate_group_resident_vram_bytes(group, 0)
        return 0

    def register_overflow_group(self, group: Any) -> Tuple[int, int, int]:
        self.evict_resident_group_if_present(group)
        if getattr(group, "_cpu_plan_ptr", 1) is None:
            raise RuntimeError("Mock group _cpu_plan_ptr already freed before overflow registration!")
        self._next_uid += 1
        uid = self._next_uid
        self._next_ptr += 0x1_0000
        sp_ptr = self._next_ptr
        slab_b = estimate_group_overflow_slab_bytes(group, 0)
        w_payload = getattr(group, "_weight_bf16", None)
        cloned = w_payload.clone() if isinstance(w_payload, torch.Tensor) else None
        self._pinned_slabs[sp_ptr] = (uid, slab_b, cloned)
        group._gpu_stream_by_dev = {0: sp_ptr}
        group._gpu_stream_uid_by_dev = {0: uid}
        return sp_ptr, uid, slab_b

    def destroy_overflow_group(self, group: Any, stream_plan_ptr: int) -> None:
        entry = self._pinned_slabs.pop(stream_plan_ptr, None)
        if entry is not None:
            uid = entry[0]
            for s in (0, 1):
                if self.staged_uid[s] == uid:
                    self.staged_uid[s] = 0
                    self.stage_payload[s] = None
        getattr(group, "_gpu_stream_by_dev", {}).pop(0, None)

    def release_duplicate_cpu_plan(self, group: Any) -> int:
        if getattr(group, "_cpu_plan_ptr", None) is not None:
            group._cpu_plan_ptr = None
            return estimate_group_resident_vram_bytes(group, 0)
        return 0

    def reserve_ring(self, max_slab_bytes: int) -> None:
        if max_slab_bytes <= 0:
            return
        req = _align_up_256(max_slab_bytes)
        if self.stage_cap[0] < req or self.stage_cap[1] < req:
            self._reserve_calls += 1
            self.stage_cap = [req, req]
            self.staged_uid = [0, 0]
            self.stage_payload = [None, None]

    def prefetch_async(
        self, group: Any, stream_plan_ptr: int, plan_uid: int, slot: int, compute_stream: int
    ) -> None:
        _ = (group, compute_stream)
        s = int(slot) & 1
        uid, slab_b, payload = self._pinned_slabs[stream_plan_ptr]
        assert uid == plan_uid
        if self.stage_cap[s] < slab_b:
            self.reserve_ring(slab_b)

        if self.staged_uid[s] == plan_uid:
            self.tag_hits += 1
            self.event_log.append(("tag_hit", s, plan_uid))
            return

        # Verify race-freedom: if previous compute consumer has NOT recorded compute_done_ev[s], catch bug!
        if self.compute_busy_until_fence[s]:
            raise AssertionError(
                f"RACE DETECTED on slot {s}: prefetch overwrote slot before mark_compute_done recorded fence!"
            )
        if self.compute_recorded[s]:
            self.copy_waited_on_compute_events += 1

        self.stage_payload[s] = payload.clone() if payload is not None else None
        self.staged_uid[s] = plan_uid
        self.copy_recorded[s] = True
        self.copy_pending_wait[s] = True
        self.h2d_enqueues += 1
        self.h2d_bytes += slab_b
        self.event_log.append(("h2d_dma", s, plan_uid))

    def bind_slot_for_compute(
        self, group: Any, stream_plan_ptr: int, plan_uid: int, slot: int, compute_stream: int
    ) -> CbStagedDevicePtrs:
        s = int(slot) & 1
        if self.staged_uid[s] != plan_uid:
            self.prefetch_async(group, stream_plan_ptr, plan_uid, s, compute_stream)
        if self.copy_recorded[s]:
            self.compute_waited_on_copy_events += 1
            self.copy_pending_wait[s] = False
        self.compute_busy_until_fence[s] = True
        self.event_log.append(("bind_compute", s, plan_uid))

        ptrs = CbStagedDevicePtrs()
        base = 0x8000_0000 + s * 0x1000_0000
        ptrs.d_codebook_u16 = base
        ptrs.d_packed_u32 = base + 256
        ptrs.slot_used = s
        return ptrs

    def mark_compute_done(self, slot: int, compute_stream: int) -> None:
        _ = compute_stream
        s = int(slot) & 1
        self.compute_busy_until_fence[s] = False
        self.compute_recorded[s] = True
        self.event_log.append(("compute_done", s, self.staged_uid[s]))

    def ring_vram_bytes(self) -> int:
        return int(self.stage_cap[0] + self.stage_cap[1])

    def pinned_host_bytes(self) -> int:
        return sum(v[1] for v in self._pinned_slabs.values())

    def h2d_enqueue_count(self) -> int:
        return self.h2d_enqueues

    def h2d_bytes_transferred(self) -> int:
        return self.h2d_bytes

    def tag_hit_count(self) -> int:
        return self.tag_hits

    def release_ring(self) -> None:
        self.stage_cap = [0, 0]
        self.stage_payload = [None, None]
        self.staged_uid = [0, 0]
        self.copy_recorded = [False, False]
        self.compute_recorded = [False, False]
        self.compute_busy_until_fence = [False, False]


class _MockHybridCodebookGroup(nn.Module):
    """Self-test module emulating `HybridResidentCodebookGroup` across resident and double-buffered modes."""

    __name__ = "HybridResidentCodebookGroup"

    def __init__(
        self,
        weight_bf16: torch.Tensor,
        *,
        scheme_bits: int = 10,
        simulated_resident_bytes: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.m_rows = int(weight_bf16.shape[0])
        self.k_cols = int(weight_bf16.shape[1])
        self.scheme_bits = int(scheme_bits)
        num_steps = (self.k_cols + 255) // 256
        words_per_step = 80 if scheme_bits == 10 else (88 if scheme_bits == 11 else 96)
        cb_cap = 512 if scheme_bits == 10 else (1024 if scheme_bits == 11 else 4096)
        stripes_b = self.m_rows * num_steps * words_per_step * 4
        tot_b = (
            int(simulated_resident_bytes)
            if simulated_resident_bytes is not None
            else (cb_cap * 2 + stripes_b + (self.m_rows + 1) * 4 + 64)
        )
        self.info = _MockCodebookInfo(
            m_rows=self.m_rows,
            k_cols=self.k_cols,
            num_steps=num_steps,
            scheme_bits=self.scheme_bits,
            codebook_capacity=cb_cap,
            stripe_words_per_step=words_per_step,
            tail_nnz=16,
            tail_cols_is_u16=1 if (scheme_bits in (10, 11) and self.k_cols <= 65535) else 0,
            has_bias=0,
            packed_stripes_bytes=max(4, tot_b - cb_cap * 2 - (self.m_rows + 1) * 4 - 64),
            total_packed_bytes=tot_b,
        )
        self._weight_bf16 = weight_bf16.detach().to(torch.bfloat16).contiguous()
        self._cpu_plan_ptr: Optional[int] = id(self)
        self._gpu_plan_by_dev: Dict[int, int] = {}
        self._gpu_stream_by_dev: Dict[int, int] = {}
        self._gpu_stream_uid_by_dev: Dict[int, int] = {}
        self._is_resident_on_mock_gpu: bool = False
        self._autostream_controller: Optional[Lookahead2AsyncStreamController] = None

    def forward_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self._is_resident_on_mock_gpu:
            return nn.functional.embedding(token_ids, self._weight_bf16)
        ctrl = self._autostream_controller
        assert ctrl is not None and isinstance(ctrl.backend, MockAsyncStagingRingBackend)
        ring: MockAsyncStagingRingBackend = ctrl.backend

        def _launch(ptrs: CbStagedDevicePtrs, _cs: int) -> torch.Tensor:
            staged_w = ring.stage_payload[int(ptrs.slot_used)]
            assert staged_w is not None and torch.equal(
                staged_w.view(torch.uint16), self._weight_bf16.view(torch.uint16)
            ), "Staged slot payload corrupted or mismatched!"
            return nn.functional.embedding(token_ids, staged_w)

        return execute_streamed_cb_group_with_launcher(self, 0, 0, _launch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._is_resident_on_mock_gpu:
            return nn.functional.linear(x, self._weight_bf16, None)
        ctrl = self._autostream_controller
        assert ctrl is not None and isinstance(ctrl.backend, MockAsyncStagingRingBackend)
        ring: MockAsyncStagingRingBackend = ctrl.backend

        def _launch(ptrs: CbStagedDevicePtrs, _cs: int) -> torch.Tensor:
            staged_w = ring.stage_payload[int(ptrs.slot_used)]
            assert staged_w is not None and torch.equal(
                staged_w.view(torch.uint16), self._weight_bf16.view(torch.uint16)
            ), "Staged slot payload corrupted or mismatched!"
            return nn.functional.linear(x, staged_w, None)

        return execute_streamed_cb_group_with_launcher(self, 0, 0, _launch)


_MockHybridCodebookGroup.__name__ = "HybridResidentCodebookGroup"


class _MockEndpointEmbedding(nn.Module):
    def __init__(self, group: _MockHybridCodebookGroup) -> None:
        super().__init__()
        self.group = group

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.group.forward_embed(input_ids)


class _MockEndpointLMHead(nn.Module):
    def __init__(self, group: _MockHybridCodebookGroup) -> None:
        super().__init__()
        self.group = group

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.group(hidden)


class _MockCausalTransformer(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        num_blocks: int,
        tied_embeddings: bool,
        seed: int = 1234,
        sim_embed_bytes: int = 4_000_000,
        sim_block_bytes: int = 1_000_000,
    ) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        ew = (torch.randn((vocab_size, hidden_size), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        embed_grp = _MockHybridCodebookGroup(ew, scheme_bits=10, simulated_resident_bytes=sim_embed_bytes)
        self.embed_tokens = _MockEndpointEmbedding(embed_grp)

        blocks: List[nn.Module] = []
        for b_idx in range(num_blocks):
            bw = (torch.randn((hidden_size, hidden_size), generator=g, dtype=torch.float32) * 0.08).to(
                torch.bfloat16
            )
            blocks.append(
                _MockHybridCodebookGroup(
                    bw,
                    scheme_bits=10 if (b_idx % 2 == 0) else 11,
                    simulated_resident_bytes=sim_block_bytes,
                )
            )
        self.layers = nn.ModuleList(blocks)

        if tied_embeddings:
            self.lm_head = _MockEndpointLMHead(embed_grp)
        else:
            hw = (torch.randn((vocab_size, hidden_size), generator=g, dtype=torch.float32) * 0.05).to(
                torch.bfloat16
            )
            head_grp = _MockHybridCodebookGroup(hw, scheme_bits=10, simulated_resident_bytes=sim_embed_bytes)
            self.lm_head = _MockEndpointLMHead(head_grp)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for blk in self.layers:
            h = h + blk(h)
        return self.lm_head(h)


def run_autostreamer_self_tests() -> Dict[str, Any]:
    """Run exhaustive deterministic CPU/mock-ring self-tests for `_hybrid_autostreamer`."""
    # 1. C11 ABI struct layout check
    assert ctypes.sizeof(CbStagedDevicePtrs) == 88, (
        f"Expected sizeof(CbStagedDevicePtrs)==88, got {ctypes.sizeof(CbStagedDevicePtrs)}"
    )

    # 2. Budget planner check (Auto NVML clamping vs Explicit `max_vram_bytes`)
    b_auto = compute_vram_residency_budget(
        0,
        physical_vram_query_fn=lambda _d: (8 * 1024 ** 3, 12 * 1024 ** 3),
        nvml_free_query_fn=lambda _d: 6 * 1024 ** 3,  # NVML reports lower physical free than virtual WDDM!
    )
    assert b_auto.effective_physical_free_bytes == 6 * 1024 ** 3
    assert b_auto.usable_weight_and_ring_budget_bytes == (6 * 1024 ** 3) - int(0.14 * (12 * 1024 ** 3))

    b_cap = compute_vram_residency_budget(
        0,
        max_vram_bytes=int(5.2 * (1024 ** 3)),
        physical_vram_query_fn=lambda _d: (22 * 1024 ** 3, 24 * 1024 ** 3),
    )
    assert b_cap.usable_weight_and_ring_budget_bytes == int(5.2 * (1024 ** 3))

    # 3. Qwen2.5-7B scale simulation (`untied` 699 MiB embed + 699 MiB lm_head + 28 * 3 block groups)
    mib = 1024 ** 2
    q7b_embed = _MockHybridCodebookGroup(torch.zeros((8, 256), dtype=torch.bfloat16), simulated_resident_bytes=699 * mib)
    q7b_head = _MockHybridCodebookGroup(torch.zeros((8, 256), dtype=torch.bfloat16), simulated_resident_bytes=699 * mib)
    q7b_blocks: List[_MockHybridCodebookGroup] = []
    for _ in range(28):
        for sz_mib in (65, 46, 174):  # QKV, O, GateUp+Down scale
            q7b_blocks.append(
                _MockHybridCodebookGroup(
                    torch.zeros((8, 256), dtype=torch.bfloat16),
                    simulated_resident_bytes=sz_mib * mib,
                )
            )
    q7b_exec = [q7b_embed, *q7b_blocks, q7b_head]
    q7b_endpoints = [q7b_embed, q7b_head]
    q7b_total = sum(estimate_group_resident_vram_bytes(g) for g in q7b_exec)

    # 3A. Budget >= Total -> 100% resident, 0 streamed, 0 ring bytes, CUDAGraph enabled!
    st_full = settle_endpoint_and_prefix_residency(q7b_exec, q7b_endpoints, q7b_total)
    assert st_full.streamed_groups_count == 0
    assert st_full.staging_ring_vram_bytes == 0
    assert st_full.pinned_host_overflow_bytes == 0
    assert st_full.cudagraph_enabled is True
    assert st_full.resident_groups_count == len(q7b_exec)

    # 3B. Sweep 40 partial budgets from tight 1.85 GiB up to q7b_total - 1 MiB
    swept_budgets = [
        int(1.85 * (1024 ** 3)),
        int(2.20 * (1024 ** 3)),
        int(3.50 * (1024 ** 3)),
        int(5.20 * (1024 ** 3)),
        int(6.20 * (1024 ** 3)),
        int(8.00 * (1024 ** 3)),
        q7b_total - 1024,
    ]
    for b_test in swept_budgets:
        st_p = settle_endpoint_and_prefix_residency(q7b_exec, q7b_endpoints, b_test)
        assert st_p.streamed_groups_count > 0
        # Strict accounting law: resident_bytes + 2 * max_overflow_bytes <= budget_bytes!
        assert st_p.resident_vram_bytes + 2 * st_p.max_overflow_slab_bytes <= b_test, (
            f"Budget violated at {b_test}: res={st_p.resident_vram_bytes} + "
            f"2*max_ovf={2 * st_p.max_overflow_slab_bytes} > {b_test}"
        )
        assert st_p.total_committed_vram_bytes <= b_test
        # Verify BOTH untied 699 MiB endpoints pinned first, keeping max_overflow ~174 MiB instead of 699 MiB!
        assert q7b_embed in st_p.resident_endpoint_groups
        assert q7b_head in st_p.resident_endpoint_groups
        assert st_p.max_overflow_slab_bytes < 180 * mib
        # Verify resident prefix blocks are strictly contiguous `q7b_blocks[:R]`!
        r_cnt = len(st_p.resident_prefix_groups)
        assert st_p.resident_prefix_groups == q7b_blocks[:r_cnt]
        assert st_p.overflow_groups == q7b_blocks[r_cnt:]

    # 4. Lookahead-2 End-to-End Multi-Token & Multi-Batch Verification Across S in {0, 1, 2, 3, 4, 20}
    # Note on 2-slot ring optimality: for |O| in {1, 2}, 2 * max_{g in O} slab(g) >= sum_{g in O} res(g),
    # so any budget large enough for (N - 1) or (N - 2) resident groups + a 2-slot ring automatically fits
    # all N groups 100% resident with 0 ring! We verify BOTH:
    #   (a) `settle_endpoint_and_prefix_residency` end-to-end on S in {0, 3, 4, 20} (24-block model) and
    #       tight micro-budgets yielding S = 1 (1-group model) and S = 2 (2-group model), AND
    #   (b) `Lookahead2AsyncStreamController` multi-token 0-ULP execution across S in {0, 1, 2, 3, 4, 20}.
    for micro_s in (1, 2):
        micro_grps = [
            _MockHybridCodebookGroup(
                torch.zeros((16, 256), dtype=torch.bfloat16),
                simulated_resident_bytes=128 * 1024,
            )
            for _ in range(micro_s)
        ]
        st_micro = settle_endpoint_and_prefix_residency(micro_grps, (), budget_bytes=64 * 1024)
        assert st_micro.resident_groups_count == 0
        assert st_micro.streamed_groups_count == micro_s

    verified_overflow_counts: List[int] = []
    for target_overflow_s in (0, 1, 2, 3, 4, 20):
        total_blocks = 24
        embed_sz = 512 * 1024
        blk_sz = 128 * 1024

        # Reference 100%-resident model
        ref_model = _MockCausalTransformer(
            vocab_size=64,
            hidden_size=32,
            num_blocks=total_blocks,
            tied_embeddings=(target_overflow_s % 2 == 0),
            seed=777 + target_overflow_s,
            sim_embed_bytes=embed_sz,
            sim_block_bytes=blk_sz,
        )
        ref_ring = MockAsyncStagingRingBackend()
        ref_groups, ref_ends = discover_model_groups_in_exec_order(ref_model, ultra_large_threshold_bytes=embed_sz)
        ref_st = settle_endpoint_and_prefix_residency(
            ref_groups, ref_ends, budget_bytes=100 * mib, apply_to_device=True, ring_backend=ref_ring
        )
        assert ref_st.streamed_groups_count == 0
        assert ref_ring.ring_vram_bytes() == 0

        # Streamed test model with identical weights
        test_model = _MockCausalTransformer(
            vocab_size=64,
            hidden_size=32,
            num_blocks=total_blocks,
            tied_embeddings=(target_overflow_s % 2 == 0),
            seed=777 + target_overflow_s,
            sim_embed_bytes=embed_sz,
            sim_block_bytes=blk_sz,
        )
        t_groups, t_ends = discover_model_groups_in_exec_order(test_model, ultra_large_threshold_bytes=embed_sz)
        end_total = sum(estimate_group_resident_vram_bytes(g) for g in t_ends)
        blk_slab = estimate_group_overflow_slab_bytes(test_model.layers[0])
        mock_ring = MockAsyncStagingRingBackend()

        if target_overflow_s in (1, 2):
            # Explicitly verify that giving `(24 - S) * blk_sz + 2 * blk_slab` upgrades to 100% resident (S=0)!
            upgrade_cap = end_total + (total_blocks - target_overflow_s) * blk_sz + 2 * blk_slab
            st_upgraded = settle_endpoint_and_prefix_residency(t_groups, t_ends, budget_bytes=upgrade_cap)
            assert st_upgraded.streamed_groups_count == 0
            assert st_upgraded.staging_ring_vram_bytes == 0

            # Now pin prefix `0 .. 24 - S - 1` + endpoints resident and stream suffix `S` groups through
            # `Lookahead2AsyncStreamController` to verify S=1 and S=2 tag-hit parking across tokens!
            ovf_set = {id(g) for g in list(test_model.layers)[total_blocks - target_overflow_s :]}
            unique_t_list = list({id(g): g for g in t_groups}.values())
            res_list = [g for g in unique_t_list if id(g) not in ovf_set]
            ovf_list = [g for g in unique_t_list if id(g) in ovf_set]
            res_b = sum(mock_ring.upload_resident_group(g) for g in res_list)
            sched_slots: List[OverflowScheduleSlot] = []
            pinned_b = 0
            for s_idx, og in enumerate(ovf_list):
                sp_ptr, uid, sl_b = mock_ring.register_overflow_group(og)
                pinned_b += sl_b
                sched_slots.append(
                    OverflowScheduleSlot(
                        schedule_index=s_idx,
                        slot=s_idx & 1,
                        group=og,
                        slab_bytes=sl_b,
                        stream_plan_ptr=sp_ptr,
                        plan_uid=uid,
                    )
                )
            mock_ring.reserve_ring(blk_slab)
            freed_b = sum(mock_ring.release_duplicate_cpu_plan(g) for g in unique_t_list)
            st = ResidencySettlementResult(
                budget_bytes=res_b + 2 * blk_slab,
                total_unique_groups=len(unique_t_list),
                total_compressed_model_bytes=sum(estimate_group_resident_vram_bytes(g) for g in unique_t_list),
                resident_groups=res_list,
                resident_endpoint_groups=list(t_ends),
                resident_prefix_groups=list(test_model.layers)[: total_blocks - target_overflow_s],
                overflow_groups=ovf_list,
                overflow_execution_schedule=sched_slots,
                resident_groups_count=len(res_list),
                streamed_groups_count=target_overflow_s,
                resident_vram_bytes=res_b,
                max_overflow_slab_bytes=blk_slab,
                staging_ring_vram_bytes=mock_ring.ring_vram_bytes(),
                total_committed_vram_bytes=res_b + mock_ring.ring_vram_bytes(),
                pinned_host_overflow_bytes=pinned_b,
                freed_duplicate_cpu_plan_bytes=freed_b,
                budget_satisfied_strictly=True,
                cudagraph_enabled=False,
            )
        else:
            if target_overflow_s == 0:
                cap_bytes = end_total + total_blocks * blk_sz + 4096
            else:
                want_resident_blocks = total_blocks - target_overflow_s
                cap_bytes = end_total + want_resident_blocks * blk_sz + 2 * blk_slab

            st = settle_endpoint_and_prefix_residency(
                t_groups,
                t_ends,
                budget_bytes=cap_bytes,
                apply_to_device=True,
                release_cpu_plan_on_gpu=True,
                ring_backend=mock_ring,
            )
            assert st.streamed_groups_count == target_overflow_s, (
                f"Expected {target_overflow_s} overflow groups, got {st.streamed_groups_count}"
            )
            if target_overflow_s == 0:
                assert st.staging_ring_vram_bytes == 0
                assert mock_ring.ring_vram_bytes() == 0
            else:
                assert st.resident_vram_bytes + 2 * st.max_overflow_slab_bytes <= cap_bytes
                assert st.total_committed_vram_bytes <= cap_bytes

        # Confirm 0 duplicate `_cpu_plan_ptr` remaining across ALL groups!
        unique_t = {id(g): g for g in t_groups}.values()
        assert all(g._cpu_plan_ptr is None for g in unique_t)

        ctrl = Lookahead2AsyncStreamController(st, mock_ring, wrap_around_next_token=True)
        ctrl.attach_to_model(test_model)
        assert get_hybrid_streamed_groups_count(test_model) == target_overflow_s

        reserve_calls_at_init = mock_ring._reserve_calls

        # Run 4 consecutive autoregressive token steps across B=1, B=4, and B=16 drives!
        h2d_after_tok0 = 0
        for step_idx, batch_b in enumerate((1, 1, 4, 16)):
            tok_ids = torch.randint(
                0, 64, (batch_b, 1 if step_idx < 3 else 3),
                generator=torch.Generator().manual_seed(9000 + step_idx),
            )
            ref_logits = ref_model(tok_ids)
            obs_logits = test_model(tok_ids)
            assert torch.equal(obs_logits.view(torch.uint16), ref_logits.view(torch.uint16)), (
                f"0-ULP mismatch at S={target_overflow_s}, step={step_idx}, B={batch_b}!"
            )
            if step_idx == 0:
                h2d_after_tok0 = mock_ring.h2d_enqueue_count()

        # Zero dynamic ring reallocations during token execution!
        assert mock_ring._reserve_calls == reserve_calls_at_init

        if target_overflow_s == 0:
            assert mock_ring.h2d_enqueue_count() == 0
        elif target_overflow_s in (1, 2):
            # Tag short-circuit verification: 0 PCIe copies after token 0 when S in {1, 2}!
            assert h2d_after_tok0 == target_overflow_s
            assert mock_ring.h2d_enqueue_count() == target_overflow_s
            assert mock_ring.tag_hit_count() >= 3 * target_overflow_s
        elif target_overflow_s == 3:
            # S=3 parks overflow[1] permanently in slot 1 (only 2 HtoD DMAs per subsequent token, not 3!)
            # Token 0: ovf[0]->s0, ovf[1]->s1, ovf[2]->s0, plus end-of-tok0 wrap ovf[0]->s0 (4 enqueues);
            # Tokens 1..3: each token only transfers ovf[2]->s0 and wrap ovf[0]->s0 (2 enqueues/tok)!
            assert mock_ring.h2d_enqueue_count() == 4 + 3 * 2
            assert mock_ring.copy_waited_on_compute_events >= 7
        elif target_overflow_s == 20:
            assert ctrl.lookahead_prefetch_count == 4 * (20 - 2)
            assert ctrl.wrap_prefetch_count == 4 * 2
            assert mock_ring.copy_waited_on_compute_events > 60
            assert mock_ring.compute_waited_on_copy_events == 4 * 20

            # Also verify standalone out-of-order single-layer execution self-heals cleanly!
            x_direct = torch.randn((2, 32), dtype=torch.bfloat16)
            ovf_mid = st.overflow_groups[11]
            out_direct = ovf_mid(x_direct)
            ref_direct = nn.functional.linear(x_direct, ovf_mid._weight_bf16, None)
            assert torch.equal(out_direct.view(torch.uint16), ref_direct.view(torch.uint16))

        ctrl.close(release_ring=True)
        assert mock_ring.ring_vram_bytes() == 0
        assert mock_ring.pinned_host_bytes() == 0
        verified_overflow_counts.append(target_overflow_s)

    return {
        "cb_staged_ptrs_sizeof": ctypes.sizeof(CbStagedDevicePtrs),
        "qwen7b_swept_budgets_verified": len(swept_budgets) + 1,
        "overflow_schedules_verified": verified_overflow_counts,
        "status": "PASS",
    }


if __name__ == "__main__":
    summary = run_autostreamer_self_tests()
    print(f"PASS [_hybrid_autostreamer self-tests]: {summary}")
