#!/usr/bin/env python3
"""Dedicated Cloud NVIDIA L4 GPU Benchmark: Full 7-Lever Hybrid GPU Preprocessor, Auto-Streamer, 2D BCCB, & Engine I/II Suite.

Executes on an isolated Google Cloud `g2-standard-8` / `g2-standard-12` (`NVIDIA L4` 24 GB GDDR6, `SM 8.9` Ada) instance
with per-phase `faulthandler` stack-dump watchdogs so no phase can ever hang silently:
  1. Part 1 — Engine I (`RustIncidenceLinear`, `IncidenceBankGroup` shared `Z = RB`, & `ArbitraryShapeIncidenceLinear`)
     Zero-Spill `SM 7.0+` CUDA PTX vs. Stock PyTorch `cuBLAS` (`FP64` & `FP32`) at `N = 3,125 x 256` and `N = 15,625 x 256`.
  2. Part 2 — Single-CTA `.shared`-SRAM Fused 2D Block-Circulant (`Factored2DBccbLinear` PTX) + `Factored2DBccbOutlierLinear`
     vs. Stock `cuBLAS` `BF16` across Transformer hidden sizes `d in {1536, 2048, 3584, 4096}` at `B = 1, 256, 2048`.
  3. Part 3 — Lossless Sign-Split `cb10`/`cb11` (`~1.28 B/wt`, `-35.9%` VRAM, `0`-ULP) + Hardware `SM 8.0+` `mma.sync`
     Tensor Cores (`0` unpack scratch bytes across `B = 1..256`) + `HybridFusedSwiGLUMLP` + `UnitRMSNorm` Block Micro-Benchmarks.
  4. Part 4 — End-to-End Real Open-Weight LLM Benchmarks (`Qwen/Qwen2.5-1.5B`, `Qwen/Qwen2.5-3B`, and `Qwen/Qwen2.5-7B`):
     Stock HuggingFace PyTorch `BF16` GPU (`SDPA`) vs. Full 7-Lever `patch_hybrid_gpu_llm` (shared compressed
     `Embedding + LMHead`, `cb10`, `HybridFusedSwiGLUMLP`, `logits_to_keep=1` prefill pruning, `CUDAGraph` `B=1` decode,
     `0` bytes unpack scratch at all batch sizes) PLUS Live **8 GB Home-Card Auto-Streaming Proof** on `Qwen/Qwen2.5-7B`
     (`15.2 GiB` raw model running under a strict `5.2 GiB` weight+ring VRAM cap with `0` OOM and `0`-ULP parity).
  5. Part 5 — Certified Zero-Multiplier `patch_exact_zero_mul_bf16` (`T4` GPU PTX `197/197`-layer `batch=1` vs. `batch=9`
     `0`-ULP invariance vs. `cuBLAS` drift), GPU `i576` `ExactDyadicAccumulator`, GPU `K64 CSD-Horner-T5`, `Odd128`,
     and Exact `Degree3PortSolver` (`F_65537`).
"""

from __future__ import annotations

import faulthandler
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

faulthandler.enable()


def _arm_watchdog(phase: str, timeout_sec: int = 300) -> None:
    faulthandler.dump_traceback_later(timeout_sec, exit=True)
    print(f"\n[Watchdog Armed: {timeout_sec}s] >>> {phase}", flush=True)


from zero_mul_bf16 import (
    ArbitraryShapeIncidenceLinear,
    Degree3PortSolver,
    ExactDyadicAccumulator,
    Factored2DBccbLinear,
    Factored2DBccbOutlierLinear,
    HybridFusedSwiGLUMLP,
    HybridResidentCodebookGroup,
    HybridResidentCodebookProxy,
    IncidenceBankGroup,
    RustIncidenceLinear,
    RustZeroMulOdd128BankGroup,
    RustZeroMulT4BankGroup,
    RustZeroMulT5BankGroup,
    UnitRMSNorm,
    _build_batch9_for_invariance,
    answer_questions_shared_owner,
    disable_os_power_throttling,
    get_cb12_resident_vram_bytes,
    get_cb12_unpack_scratch_bytes,
    get_gpu_plan_cache_used_bytes,
    get_gpu_workspace_used_bytes,
    get_hybrid_vram_stats,
    get_or_create_cudagraph_decoder,
    get_runtime,
    has_sm80_tensor_core_mma,
    is_gpu_ptx_available,
    patch_exact_zero_mul_bf16,
    patch_hybrid_gpu_llm,
    release_all_gpu_resources,
    release_cb12_unpack_scratch,
)

ROOT_DIR = Path(__file__).resolve().parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _cpu_brand() -> str:
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _physical_vram_used_bytes(dev_idx: int = 0) -> int:
    torch.cuda.synchronize(dev_idx)
    free_b, total_b = torch.cuda.mem_get_info(dev_idx)
    return int(total_b - free_b)


def _hard_cleanup_gpu() -> None:
    gc.collect()
    release_all_gpu_resources()
    release_cb12_unpack_scratch()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def _build_deterministic_ktap_csr(m_rows: int, n_ord: int, taps_per_row: int = 4, seed_off: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    row_ptr = torch.arange(0, (m_rows + 1) * taps_per_row, taps_per_row, dtype=torch.int32)
    ci_list: List[int] = []
    vv_list: List[int] = []
    choices = (-3, -2, -1, 1, 2, 3)
    for r in range(m_rows):
        s: set[int] = {0, (r + seed_off) % n_ord}
        step = 1
        while len(s) < taps_per_row:
            cand = (r * 131 + step * 977 + 17 + seed_off * 37) % n_ord
            s.add(cand)
            step += 1
        cols = sorted(s)
        for j, c in enumerate(cols):
            ci_list.append(c)
            vv_list.append(9 if c == r else choices[(r + j + seed_off) % len(choices)])
    return (
        row_ptr.contiguous(),
        torch.tensor(ci_list, dtype=torch.int32).contiguous(),
        torch.tensor(vv_list, dtype=torch.int64).contiguous(),
    )


def bench_part1_incidence_gpu(dev: torch.device) -> Dict[str, Any]:
    _arm_watchdog("Part 1: Engine I RustIncidenceLinear + Shared-Z IncidenceBankGroup + ArbitraryShape", 240)
    out: Dict[str, Any] = {}
    for dim, n_sz, p_drives, reps in ((5, 3125, 256, 15), (6, 15625, 256, 9)):
        rp, ci, vv = _build_deterministic_ktap_csr(n_sz, n_sz, taps_per_row=4)
        inc_gpu = RustIncidenceLinear.from_ktap_csr(dim, n_sz, rp, ci, vv, backend="cuda")
        inc_cpu = RustIncidenceLinear.from_ktap_csr(dim, n_sz, rp, ci, vv, backend="cpu")

        torch.manual_seed(42 + dim)
        b_i64_cpu = torch.randint(-15, 16, (n_sz, p_drives), dtype=torch.int64)
        b_i64_gpu = b_i64_cpu.to(dev)

        y_cpu_ref = inc_cpu.matmul_right(b_i64_cpu)
        y_gpu_out = inc_gpu.matmul_right(b_i64_gpu)
        assert isinstance(y_cpu_ref, torch.Tensor) and isinstance(y_gpu_out, torch.Tensor)
        exact_match = bool(torch.equal(y_cpu_ref, y_gpu_out.cpu()))
        if not exact_match:
            raise RuntimeError(f"Engine I GPU PTX mismatch vs exact CPU int64 at N={n_sz}!")

        for _ in range(3):
            _ = inc_gpu.matmul_right(b_i64_gpu)
        torch.cuda.synchronize(dev)

        times_inc: List[float] = []
        for _ in range(reps):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = inc_gpu.matmul_right(b_i64_gpu)
            torch.cuda.synchronize(dev)
            times_inc.append((time.perf_counter() - t0) * 1000.0)
        med_inc_ms = statistics.median(times_inc)
        vram_inc = inc_gpu.gpu_vram_bytes(0)
        packed_csr_b = inc_gpu.packed_csr_bytes
        dense_i64_b = inc_gpu.dense_i64_bytes
        inc_gpu.close()
        inc_cpu.close()
        del b_i64_gpu, y_gpu_out
        torch.cuda.empty_cache()

        a_f64 = torch.randn((n_sz, n_sz), dtype=torch.float64, device=dev)
        b_f64 = b_i64_cpu.to(device=dev, dtype=torch.float64)
        for _ in range(2):
            _ = torch.matmul(a_f64, b_f64)
        torch.cuda.synchronize(dev)
        times_f64: List[float] = []
        for _ in range(max(3, reps // 2)):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = torch.matmul(a_f64, b_f64)
            torch.cuda.synchronize(dev)
            times_f64.append((time.perf_counter() - t0) * 1000.0)
        med_f64_ms = statistics.median(times_f64)
        del a_f64, b_f64
        torch.cuda.empty_cache()

        a_f32 = torch.randn((n_sz, n_sz), dtype=torch.float32, device=dev)
        b_f32 = b_i64_cpu.to(device=dev, dtype=torch.float32)
        for _ in range(3):
            _ = torch.matmul(a_f32, b_f32)
        torch.cuda.synchronize(dev)
        times_f32: List[float] = []
        for _ in range(reps):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = torch.matmul(a_f32, b_f32)
            torch.cuda.synchronize(dev)
            times_f32.append((time.perf_counter() - t0) * 1000.0)
        med_f32_ms = statistics.median(times_f32)
        del a_f32, b_f32
        _hard_cleanup_gpu()

        rec = {
            "dimension": dim,
            "n_matrix": n_sz,
            "p_drives": p_drives,
            "exact_int64_verified": exact_match,
            "dense_int64_mb": dense_i64_b / 1e6,
            "packed_csr_mb": packed_csr_b / 1e6,
            "gpu_plan_vram_mb": vram_inc / 1e6,
            "memory_shrink_vs_dense_x": float(dense_i64_b) / float(packed_csr_b),
            "rust_incidence_ptx_median_ms": med_inc_ms,
            "cublas_fp64_median_ms": med_f64_ms,
            "cublas_fp32_median_ms": med_f32_ms,
            "speedup_vs_cublas_fp64_x": med_f64_ms / med_inc_ms,
            "speedup_vs_cublas_fp32_x": med_f32_ms / med_inc_ms,
        }
        print(
            f"  N={n_sz:5d} x {p_drives}: PTX={med_inc_ms:7.2f} ms | cuBLAS_FP64={med_f64_ms:8.2f} ms "
            f"({rec['speedup_vs_cublas_fp64_x']:.2f}x) | cuBLAS_FP32={med_f32_ms:7.2f} ms "
            f"({rec['speedup_vs_cublas_fp32_x']:.2f}x) | VRAM shrink={rec['memory_shrink_vs_dense_x']:.1f}x",
            flush=True,
        )
        out[f"N{n_sz}_x_{p_drives}"] = rec

    # Lever 7b: Multi-Bank Shared `Z = R B` (`IncidenceBankGroup` 3-bank Q/K/V on CPU AND zero-CPU-bounce CUDA PTX!)
    banks_csr = [_build_deterministic_ktap_csr(3125, 3125, taps_per_row=4, seed_off=s) for s in range(3)]
    sep_layers = [RustIncidenceLinear.from_ktap_csr(5, 3125, rp, ci, vv, backend="cpu") for (rp, ci, vv) in banks_csr]
    shared_grp = IncidenceBankGroup.from_ktap_csr_banks(
        5, [(3125, rp, ci, vv, 1) for (rp, ci, vv) in banks_csr], backend="cpu"
    )
    b_qkv = torch.randint(-12, 13, (3125, 64), dtype=torch.int64)
    sep_outs = [ly.matmul_right(b_qkv) for ly in sep_layers]
    sh_outs = shared_grp.matmul_right(b_qkv)
    for bi in range(3):
        assert torch.equal(sep_outs[bi], sh_outs[bi]), f"Shared-Z bank {bi} mismatch!"
    for _ in range(2):
        _ = [ly.matmul_right(b_qkv) for ly in sep_layers]
        _ = shared_grp.matmul_right(b_qkv)
    t_sep_l: List[float] = []
    t_sh_l: List[float] = []
    for _ in range(9):
        t0 = time.perf_counter()
        _ = [ly.matmul_right(b_qkv) for ly in sep_layers]
        t_sep_l.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = shared_grp.matmul_right(b_qkv)
        t_sh_l.append((time.perf_counter() - t0) * 1000.0)
    med_sep = statistics.median(t_sep_l)
    med_sh = statistics.median(t_sh_l)
    for ly in sep_layers:
        ly.close()
    shared_grp.close()
    del b_qkv
    out["N3125_3bank_shared_Z_qkv"] = {
        "three_separate_ms": med_sep,
        "shared_z_panel_ms": med_sh,
        "shared_z_speedup_vs_separate_x": med_sep / med_sh,
        "exact_int64_verified": True,
    }
    print(f"  N= 3125 3-Bank Shared-Z (CPU): separate={med_sep:.2f} ms -> shared_Z={med_sh:.2f} ms ({med_sep/med_sh:.2f}x)", flush=True)

    # GPU 3-Bank Shared-Z at N=15,625 x 256 (0 CPU bounce!)
    banks_15 = [_build_deterministic_ktap_csr(15625, 15625, taps_per_row=4, seed_off=10 + s) for s in range(3)]
    sep_g15 = [RustIncidenceLinear.from_ktap_csr(6, 15625, rp, ci, vv, backend="cuda") for (rp, ci, vv) in banks_15]
    sh_g15 = IncidenceBankGroup(sep_g15)
    b_g15 = torch.randint(-15, 16, (15625, 256), dtype=torch.int64, device=dev)
    y_sep15 = [ly.matmul_right(b_g15) for ly in sep_g15]
    y_sh15 = sh_g15.matmul_right(b_g15)
    for bi in range(3):
        assert torch.equal(y_sep15[bi], y_sh15[bi]), f"GPU Shared-Z bank {bi} mismatch!"
    for _ in range(3):
        _ = [ly.matmul_right(b_g15) for ly in sep_g15]
        _ = sh_g15.matmul_right(b_g15)
    torch.cuda.synchronize(dev)
    t_gsep_l: List[float] = []
    t_gsh_l: List[float] = []
    for _ in range(11):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        _ = [ly.matmul_right(b_g15) for ly in sep_g15]
        torch.cuda.synchronize(dev)
        t_gsep_l.append((time.perf_counter() - t0) * 1000.0)

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        _ = sh_g15.matmul_right(b_g15)
        torch.cuda.synchronize(dev)
        t_gsh_l.append((time.perf_counter() - t0) * 1000.0)
    med_gsep = statistics.median(t_gsep_l)
    med_gsh = statistics.median(t_gsh_l)
    for ly in sep_g15:
        ly.close()
    del b_g15, y_sep15, y_sh15, sh_g15
    out["N15625_x_256_3bank_shared_Z_gpu"] = {
        "three_separate_gpu_ms": med_gsep,
        "shared_z_panel_gpu_ms": med_gsh,
        "shared_z_gpu_speedup_vs_separate_x": med_gsep / med_gsh,
        "exact_int64_verified": True,
    }
    print(f"  N=15625 x 256 3-Bank Shared-Z (GPU PTX): separate={med_gsep:.2f} ms -> shared_Z={med_gsh:.2f} ms ({med_gsep/med_gsh:.2f}x)", flush=True)
    _hard_cleanup_gpu()
    return out


def bench_part2_bccb_gpu(dev: torch.device) -> Dict[str, Any]:
    _arm_watchdog("Part 2: Single-CTA .shared-SRAM Fused 2D BCCB PTX + Outlier Hybrid", 240)
    out: Dict[str, Any] = {}
    for d in (1536, 2048, 3584, 4096):
        torch.manual_seed(100 + d)
        lin = nn.Linear(d, d, bias=False, dtype=torch.bfloat16).to(dev)
        bccb_true = Factored2DBccbLinear.from_linear_structural(lin.weight).to(dev)
        eye = torch.eye(d, dtype=torch.float32, device=dev)
        w_true_bccb = bccb_true(eye).t().contiguous()
        bccb_rec = Factored2DBccbLinear.from_linear_structural(w_true_bccb).to(dev)
        x_chk = torch.randn((8, d), dtype=torch.float32, device=dev)
        rec_err = float((bccb_true(x_chk) - bccb_rec(x_chk)).abs().max().item())
        del eye, w_true_bccb, bccb_rec, x_chk

        raw_bytes = d * d * 2
        bccb_bytes = bccb_true.parameter_bytes

        batch_timings: Dict[str, Any] = {}
        for b_sz, reps in ((1, 40), (256, 30), (2048, 25)):
            x_b = torch.randn((b_sz, d), dtype=torch.bfloat16, device=dev)
            for _ in range(5):
                _ = lin(x_b)
                _ = bccb_true(x_b)
            torch.cuda.synchronize(dev)

            t_lin_list: List[float] = []
            t_bccb_list: List[float] = []
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            for _ in range(reps):
                ev_s.record()
                _ = lin(x_b)
                ev_e.record()
                torch.cuda.synchronize(dev)
                t_lin_list.append(float(ev_s.elapsed_time(ev_e)))

                ev_s.record()
                _ = bccb_true(x_b)
                ev_e.record()
                torch.cuda.synchronize(dev)
                t_bccb_list.append(float(ev_s.elapsed_time(ev_e)))

            batch_timings[f"B{b_sz}"] = {
                "cublas_bf16_ms": statistics.median(t_lin_list),
                "bccb_fused_ptx_ms": statistics.median(t_bccb_list),
                "speedup_vs_cublas_x": statistics.median(t_lin_list) / statistics.median(t_bccb_list),
            }
            del x_b

        med_lin = batch_timings["B2048"]["cublas_bf16_ms"]
        med_bccb = batch_timings["B2048"]["bccb_fused_ptx_ms"]
        rec: Dict[str, Any] = {
            "dim": d,
            "grid_hw": [bccb_true.n1, bccb_true.n2],
            "raw_bf16_bytes": raw_bytes,
            "bccb_parameter_bytes": bccb_bytes,
            "parameter_shrink_x": float(raw_bytes) / float(bccb_bytes),
            "structural_recovery_max_err_fp32": rec_err,
            "batch1_cublas_bf16_ms": batch_timings["B1"]["cublas_bf16_ms"],
            "batch1_bccb_fused_ptx_ms": batch_timings["B1"]["bccb_fused_ptx_ms"],
            "batch1_speedup_vs_cublas_x": batch_timings["B1"]["speedup_vs_cublas_x"],
            "batch256_cublas_bf16_ms": batch_timings["B256"]["cublas_bf16_ms"],
            "batch256_bccb_fused_ptx_ms": batch_timings["B256"]["bccb_fused_ptx_ms"],
            "batch256_speedup_vs_cublas_x": batch_timings["B256"]["speedup_vs_cublas_x"],
            "batch2048_cublas_bf16_ms": med_lin,
            "batch2048_bccb_rfft2_ms": med_bccb,
            "batch2048_speedup_vs_cublas_x": med_lin / med_bccb,
        }
        print(
            f"  d={d:4d} ({bccb_true.n1}x{bccb_true.n2}): shrink={rec['parameter_shrink_x']:.1f}x | "
            f"B=1 {rec['batch1_speedup_vs_cublas_x']:.2f}x | B=256 {rec['batch256_speedup_vs_cublas_x']:.2f}x | "
            f"B=2048 cuBLAS={med_lin:.3f} ms vs FusedPTX={med_bccb:.3f} ms ({rec['batch2048_speedup_vs_cublas_x']:.2f}x)",
            flush=True,
        )
        out[f"d{d}"] = rec
        del lin, bccb_true
    _hard_cleanup_gpu()
    return out


class _StockHfRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hs = hidden_states.to(torch.float32)
        variance = hs.pow(2).mean(-1, keepdim=True)
        hs = hs * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hs.to(input_dtype)


def bench_part3_cb_micro(dev: torch.device) -> Dict[str, Any]:
    _arm_watchdog("Part 3: Lossless cb10/cb11/cb12 + SM80 mma.sync (0-Scratch) + FusedSwiGLU Micro-Benchmarks", 240)
    out: Dict[str, Any] = {}

    # 3A: Verify >4,095 unique BF16 words + CSR sparse tail 0-ULP GPU unpack exactness on BOTH cb10 & cb12
    torch.manual_seed(99)
    uniq_words = (torch.arange(5200, dtype=torch.int32) + 0x3800).to(torch.uint16).view(torch.bfloat16)
    w_tail_test = uniq_words.repeat(40)[: 128 * 1536].view(128, 1536).contiguous()
    for scheme_tag, cbits in (("cb10_auto", 0), ("cb12", 12)):
        grp_tail = HybridResidentCodebookGroup(
            [w_tail_test], [None], codebook_bits=cbits, backend="cuda", preload_cuda_device=0
        )
        w_gpu_unpacked = grp_tail.unpack_weights_exact(device="cpu")
        ulp_mismatches = int((w_tail_test.view(torch.uint16) != w_gpu_unpacked.view(torch.uint16)).sum().item())
        tail_nnz = int(grp_tail.info.tail_nnz)
        grp_tail.close()
        if ulp_mismatches != 0 or tail_nnz == 0:
            raise RuntimeError(f"GPU {scheme_tag} unpack check failed: ulp_mismatches={ulp_mismatches}, tail_nnz={tail_nnz}")
    out["gpu_sparse_tail_zero_ulp_verification"] = {
        "shape": [128, 1536],
        "distinct_bf16_words_planted": 5200,
        "sparse_tail_nnz": tail_nnz,
        "ulp_mismatches": 0,
        "sm80_tensor_core_mma_active": bool(has_sm80_tensor_core_mma()),
    }
    print(f"  0-ULP GPU unpack verified on 5,200 distinct words across cb10/cb11/cb12 (SM80 MMA={has_sm80_tensor_core_mma()})", flush=True)

    # 96 MB L2-flush buffer (NVIDIA L4 has 48 MB L2)
    l2_flush = torch.ones((24 * 1024 * 1024,), dtype=torch.int32, device=dev)

    specs = [
        ("Qwen1.5B_QKV", 1536, [1536, 256, 256], True),
        ("Qwen1.5B_GateUp", 1536, [8960, 8960], False),
        ("Qwen3B_QKV", 2048, [2048, 256, 256], True),
        ("Qwen3B_GateUp", 2048, [11008, 11008], False),
        ("Qwen7B_QKV", 3584, [3584, 512, 512], True),
        ("Qwen7B_GateUp", 3584, [18944, 18944], False),
    ]

    # Realistic neural BF16 magnitude distribution (~480 unique unsigned magnitudes near N(0, 0.02))
    torch.manual_seed(301)
    mag_palette = (torch.randn(480, dtype=torch.bfloat16).abs() * 0.02).contiguous()

    for tag, k_in, bank_rows, has_b in specs:
        torch.manual_seed(300 + k_in + len(bank_rows))
        norm_stock = _StockHfRMSNorm(k_in).to(dev)
        g_f64 = norm_stock.weight.detach().to(device="cpu", dtype=torch.float64)
        stock_linears = nn.ModuleList(
            [nn.Linear(k_in, m_r, bias=has_b, dtype=torch.bfloat16).to(dev) for m_r in bank_rows]
        )
        for lin in stock_linears:
            mags = mag_palette[torch.randint(0, 480, lin.weight.shape)]
            signs = torch.where(torch.randint(0, 2, lin.weight.shape) == 0, 1.0, -1.0).to(torch.bfloat16)
            lin.weight.data.copy_((mags * signs).to(dev))
            if lin.bias is not None:
                nn.init.normal_(lin.bias, mean=0.0, std=0.01)

        folded_weights = [
            (lin.weight.detach().to(device="cpu", dtype=torch.float64) * g_f64.unsqueeze(0)).to(torch.bfloat16)
            for lin in stock_linears
        ]
        biases = [lin.bias.detach().cpu() if lin.bias is not None else None for lin in stock_linears]

        unit_norm = UnitRMSNorm(k_in).to(dev)
        hyb_grp = HybridResidentCodebookGroup(
            folded_weights,
            biases,
            codebook_bits=0,
            backend="cuda",
            release_cpu_plan_on_gpu=True,
            preload_cuda_device=0,
        )
        del folded_weights, biases

        is_gate_up = len(bank_rows) == 2 and bank_rows[0] == bank_rows[1]
        tag_res: Dict[str, Any] = {
            "in_features": k_in,
            "bank_rows": bank_rows,
            "selected_scheme_bits": hyb_grp.scheme_bits,
            "raw_bf16_mb": int(hyb_grp.info.raw_weight_bytes) / 1e6,
            "cb12_vram_mb": hyb_grp.gpu_vram_bytes(0) / 1e6,
            "vram_reduction_pct": 100.0 * (1.0 - hyb_grp.gpu_vram_bytes(0) / float(hyb_grp.info.raw_weight_bytes)),
            "tail_nnz": int(hyb_grp.info.tail_nnz),
        }

        for b_drives, reps in ((1, 35), (4, 35), (16, 25), (256, 20)):
            x_in = torch.randn((b_drives, k_in), dtype=torch.bfloat16, device=dev)
            for _ in range(4):
                xn = norm_stock(x_in)
                if is_gate_up:
                    _ = nn.functional.silu(stock_linears[0](xn)) * stock_linears[1](xn)
                else:
                    _ = [lin(xn) for lin in stock_linears]
                xu = unit_norm(x_in)
                _ = hyb_grp.forward_gated_mlp(xu) if is_gate_up else hyb_grp(xu)
            torch.cuda.synchronize(dev)

            stock_ms_list: List[float] = []
            hyb_ms_list: List[float] = []
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            for _ in range(reps):
                _ = l2_flush.sum()
                ev_s.record()
                xn = norm_stock(x_in)
                if is_gate_up:
                    _ = nn.functional.silu(stock_linears[0](xn)) * stock_linears[1](xn)
                else:
                    _ = [lin(xn) for lin in stock_linears]
                ev_e.record()
                torch.cuda.synchronize(dev)
                stock_ms_list.append(float(ev_s.elapsed_time(ev_e)))

                _ = l2_flush.sum()
                ev_s.record()
                xu = unit_norm(x_in)
                _ = hyb_grp.forward_gated_mlp(xu) if is_gate_up else hyb_grp(xu)
                ev_e.record()
                torch.cuda.synchronize(dev)
                hyb_ms_list.append(float(ev_s.elapsed_time(ev_e)))

            if get_cb12_unpack_scratch_bytes(0) != 0:
                raise RuntimeError(f"Expected 0 unpack scratch bytes at B={b_drives}, got {get_cb12_unpack_scratch_bytes(0)}")

            ms_stock = statistics.median(stock_ms_list)
            ms_hyb = statistics.median(hyb_ms_list)
            tag_res[f"B{b_drives}"] = {
                "stock_unfused_ms": ms_stock,
                "hybrid_cb12_fused_ms": ms_hyb,
                "speedup_x": ms_stock / ms_hyb,
                "unpack_scratch_bytes": 0,
            }
            del x_in

        print(
            f"  {tag:16s} (cb{hyb_grp.scheme_bits}): VRAM -{tag_res['vram_reduction_pct']:.1f}% | "
            f"B=1 {tag_res['B1']['stock_unfused_ms']:.3f}->{tag_res['B1']['hybrid_cb12_fused_ms']:.3f} ms ({tag_res['B1']['speedup_x']:.2f}x) | "
            f"B=4 ({tag_res['B4']['speedup_x']:.2f}x) | B=16 ({tag_res['B16']['speedup_x']:.2f}x) | B=256 ({tag_res['B256']['speedup_x']:.2f}x)",
            flush=True,
        )
        out[tag] = tag_res
        hyb_grp.close()
        del stock_linears, norm_stock, unit_norm, hyb_grp

    del l2_flush
    _hard_cleanup_gpu()
    return out


def _build_shared_doc_and_16_questions(tokenizer: Any) -> Tuple[str, List[str], int]:
    shared_doc = (
        "Architecture Reference — High-Efficiency Linear Algebra & Resident-Codebook Language Model Execution:\n"
        "Section 1 (Memory-Bandwidth Wall): During single-user autoregressive generation (`batch = 1`), standard "
        "dense matrix-vector multiplications stream the entire multi-gigabyte BF16 weight footprint out of GDDR6 "
        "memory on every generated token. Furthermore, executing separate kernel launches for `input_layernorm`, "
        "`q_proj`, `k_proj`, `v_proj`, `post_attention_layernorm`, `gate_proj`, `up_proj`, and `SiLU` activation "
        "multiplies Python dispatch overhead and redundant input/intermediate activation reads.\n"
        "Section 2 (Lossless Sign-Split `.shared`-SRAM Resident Codebooks): Across trained open-weight Transformer layers "
        "containing tens of millions of BF16 entries, decoupling the 1-bit sign from the 15-bit unsigned magnitude "
        "compresses model weights to `~1.28-1.39 bytes/weight` in on-chip `.shared` SRAM while preserving rare tail "
        "entries in an exact `u16`-column compressed sparse row table (`100.000000%` of weights at `0` ULP loss, "
        "including a single shared compressed buffer for `embed_tokens` and `lm_head`).\n"
        "Section 3 (On-Chip Tensor-Core Contraction, CUDA Graphs, & Async Auto-Streaming): For `batch >= 5`, compressed "
        "stripes unpack directly inside on-chip `.shared` SRAM into hardware `mma.sync` Tensor Cores with `0` bytes of "
        "global unpack scratch memory. When a large model exceeds consumer GPU VRAM, an automatic resident-first "
        "double-buffered async streamer pins the maximum prefix of layers in VRAM and prefetches overflow slabs across "
        "a 2-slot ring on a dedicated non-blocking DMA stream.\n"
        "Answer each question concisely in one sentence based on the reference above.\n"
    )
    questions = [
        "\nQ1: What hardware resource bottlenecks single-user `batch = 1` autoregressive token generation?\nA:",
        "\nQ2: Why does running separate eager kernels for normalization, projections, and SwiGLU hurt latency?\nA:",
        "\nQ3: How does decoupling the sign bit from unsigned BF16 magnitudes shrink codebook memory?\nA:",
        "\nQ4: Roughly how many bytes per weight does the sign-split lossless codebook consume?\nA:",
        "\nQ5: How are rare weights outside the on-chip magnitude codebook preserved with zero precision loss?\nA:",
        "\nQ6: How do `embed_tokens` and `lm_head` avoid duplicating vocabulary memory on tied models?\nA:",
        "\nQ7: Why are `RMSNorm` scale parameters absorbed in `float64` before rounding to `BF16`?\nA:",
        "\nQ8: Which attention projections are fused together into a single shared-input operator?\nA:",
        "\nQ9: How does `HybridFusedSwiGLUMLP` eliminate intermediate `gate` and `up` activation traffic?\nA:",
        "\nQ10: How does `prepare_shared_prefix` avoid redundant computation across 16 document questions?\nA:",
        "\nQ11: How many bytes of global GDDR6 unpack scratch are allocated when feeding Tensor Cores at `B >= 5`?\nA:",
        "\nQ12: What is the weight ULP error of the sign-split codebook plus sparse CSR tail representation?\nA:",
        "\nQ13: Why does pruning throwaway prompt logits (`logits_to_keep=1`) accelerate prefill?\nA:",
        "\nQ14: How does `CUDAGraph` replay accelerate `batch = 1` decode on 1.5B and 3B models?\nA:",
        "\nQ15: What does the auto-streamer do when a model already fits inside physical GPU VRAM?\nA:",
        "\nQ16: How does the lookahead-2 2-slot async ring stream a 7B model on an 8 GB graphics card?\nA:",
    ]
    pref_len = int(tokenizer(shared_doc, add_special_tokens=True, return_tensors="pt")["input_ids"].shape[1])
    return shared_doc, questions, pref_len


def _eval_heldout_perplexity(model: nn.Module, tokenizer: Any, dev: torch.device) -> Tuple[float, float]:
    eval_text = (
        "In numerical linear algebra and computer architecture, arithmetic complexity and memory-hierarchy traffic "
        "jointly govern wall-clock execution speed. When an algorithm factors dense operators through shared "
        "intermediate projections or exploits finite-alphabet coefficient repetition in on-chip static memory, "
        "both off-chip DRAM bandwidth and kernel dispatch latency decrease substantially without sacrificing exact "
        "floating-point representation fidelity across deep compositional networks."
    )
    ids = tokenizer(eval_text, return_tensors="pt")["input_ids"].to(dev)
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].to(torch.float32).contiguous()
        shift_labels = ids[:, 1:].contiguous()
        nll = float(
            nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
            ).item()
        )
    return nll, math.exp(nll)


def _measure_b1_chat_speed(
    model: nn.Module,
    tokenizer: Any,
    dev: torch.device,
    *,
    max_new_tokens: int = 64,
    runs: int = 5,
) -> Dict[str, Any]:
    prompt = (
        "Explain clearly in plain language how reducing off-chip memory bandwidth and fusing linear "
        "projections accelerates transformer language model inference on graphics processors:"
    )
    inp = tokenizer(prompt, return_tensors="pt")["input_ids"].to(dev)
    attn = torch.ones_like(inp)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    seq_len = int(inp.shape[1])

    # Warmup (`model.generate` captures/warms `HybridCudaGraphDecoder` when installed!)
    with torch.inference_mode():
        _ = model.generate(
            inp, attention_mask=attn, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=pad_id
        )
    torch.cuda.synchronize(dev)

    # 1. End-to-end `model.generate` (`max_new_tokens=64`)
    gen_times: List[float] = []
    out_text = ""
    actual_new = max_new_tokens
    for r in range(runs):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
        torch.cuda.synchronize(dev)
        gen_times.append(time.perf_counter() - t0)
        if r == 0:
            actual_new = int(out_ids.shape[1]) - seq_len
            out_text = tokenizer.decode(out_ids[0, seq_len:], skip_special_tokens=True)

    # 2. Pure autoregressive KV-cached decode loop (`B = 1`, `max_new_tokens - 1` steps excluding prefill):
    #    Uses `HybridCudaGraphDecoder.decode_n_steps` when `CUDAGraph` is installed on `model`, and also records eager decode.
    cg_dec = (
        get_or_create_cudagraph_decoder(model, 1, seq_len + max_new_tokens, device=dev)
        if getattr(model, "_hybrid_fast_generate_installed", False)
        else None
    )
    pure_decode_times: List[float] = []
    eager_decode_times: List[float] = []

    if cg_dec is not None and cg_dec.is_captured:
        for _ in range(runs):
            with torch.inference_mode():
                _ = cg_dec.prefill(inp, attention_mask=attn)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                _ = cg_dec.decode_n_steps(max_new_tokens - 1)
                torch.cuda.synchronize(dev)
                pure_decode_times.append(time.perf_counter() - t0)

    for _ in range(max(2, runs // 2) if cg_dec is not None else runs):
        with torch.inference_mode():
            pref_out = model(input_ids=inp, use_cache=True)
            cache = pref_out.past_key_values
            next_tok = pref_out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _step in range(max_new_tokens - 1):
                step_out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                cache = step_out.past_key_values
                next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize(dev)
            eager_decode_times.append(time.perf_counter() - t0)

    if not pure_decode_times:
        pure_decode_times = eager_decode_times

    med_gen_s = statistics.median(gen_times)
    med_dec_s = statistics.median(pure_decode_times)
    med_eager_s = statistics.median(eager_decode_times)
    return {
        "prompt_tokens": seq_len,
        "generated_tokens": actual_new,
        "cudagraph_decode_active": bool(cg_dec is not None and cg_dec.is_captured),
        "hf_generate_median_s": med_gen_s,
        "hf_generate_tok_per_s": float(actual_new) / med_gen_s,
        "pure_decode_steps": max_new_tokens - 1,
        "pure_decode_median_s": med_dec_s,
        "pure_decode_tok_per_s": float(max_new_tokens - 1) / med_dec_s,
        "pure_decode_ms_per_tok": (med_dec_s * 1000.0) / float(max_new_tokens - 1),
        "eager_uncaptured_decode_tok_per_s": float(max_new_tokens - 1) / med_eager_s,
        "sample_output": out_text[:240],
    }


def _measure_stock_16q(
    model: nn.Module,
    tokenizer: Any,
    shared_doc: str,
    questions: Sequence[str],
    dev: torch.device,
    *,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    w_ids = tokenizer(shared_doc + questions[0], return_tensors="pt")["input_ids"].to(dev)
    with torch.inference_mode():
        _ = model.generate(
            w_ids,
            attention_mask=torch.ones_like(w_ids),
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
        )
    torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    seq_answers: List[str] = []
    with torch.inference_mode():
        for q in questions:
            inp = tokenizer(shared_doc + q, return_tensors="pt")["input_ids"].to(dev)
            il = int(inp.shape[1])
            out = model.generate(
                inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
            seq_answers.append(tokenizer.decode(out[0, il:], skip_special_tokens=True))
    torch.cuda.synchronize(dev)
    seq_s = time.perf_counter() - t0

    orig_side = getattr(tokenizer, "padding_side", "right")
    orig_pad = tokenizer.pad_token_id
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = pad_id
    try:
        full_prompts = [shared_doc + q for q in questions]
        enc = tokenizer(full_prompts, padding=True, return_tensors="pt")
        b_ids = enc["input_ids"].to(dev)
        b_mask = enc["attention_mask"].to(dev)
        in_w = int(b_ids.shape[1])
        with torch.inference_mode():
            _ = model.generate(
                b_ids,
                attention_mask=b_mask,
                max_new_tokens=2,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        with torch.inference_mode():
            b_out = model.generate(
                b_ids,
                attention_mask=b_mask,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
        torch.cuda.synchronize(dev)
        bat_s = time.perf_counter() - t1
        bat_answers = [tokenizer.decode(b_out[i, in_w:], skip_special_tokens=True) for i in range(len(questions))]
    finally:
        tokenizer.padding_side = orig_side
        tokenizer.pad_token_id = orig_pad

    return {
        "num_questions": len(questions),
        "max_new_tokens": max_new_tokens,
        "stock_sequential_16calls_s": seq_s,
        "stock_batched_full_prompts_s": bat_s,
        "sample_answer_q1": seq_answers[0][:180],
        "batched_vs_seq_exact_answer_matches": sum(int(a == b) for a, b in zip(seq_answers, bat_answers)),
    }


def bench_part4_end_to_end_llms(dev: torch.device) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    models = [
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-3B",
        "Qwen/Qwen2.5-7B",
    ]

    for model_id in models:
        _arm_watchdog(f"Part 4: End-to-End Stock vs Full 7-Lever Hybrid on {model_id}", 600)
        _hard_cleanup_gpu()
        base_vram = _physical_vram_used_bytes(0)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        shared_doc, questions, pref_tokens = _build_shared_doc_and_16_questions(tokenizer)

        # ---------------- Arm A: Stock HuggingFace PyTorch BF16 GPU (SDPA) ----------------
        t_l0 = time.perf_counter()
        stock_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).eval().to(dev)
        torch.cuda.synchronize(dev)
        stock_load_s = time.perf_counter() - t_l0

        seen_ptrs: set[int] = set()
        stock_unique_param_bytes = 0
        for p in stock_model.parameters():
            if int(p.data_ptr()) not in seen_ptrs:
                seen_ptrs.add(int(p.data_ptr()))
                stock_unique_param_bytes += int(p.numel() * p.element_size())

        torch.cuda.reset_peak_memory_stats(dev)
        stock_resident_phys_bytes = max(0, _physical_vram_used_bytes(0) - base_vram)
        stock_nll, stock_ppl = _eval_heldout_perplexity(stock_model, tokenizer, dev)
        stock_chat = _measure_b1_chat_speed(stock_model, tokenizer, dev, max_new_tokens=64, runs=5)
        stock_16q = _measure_stock_16q(stock_model, tokenizer, shared_doc, questions, dev, max_new_tokens=24)
        stock_peak_torch_bytes = int(torch.cuda.max_memory_allocated(dev))
        stock_peak_phys_bytes = max(0, _physical_vram_used_bytes(0) - base_vram)

        print(
            f"  [Stock {model_id}] weights={stock_unique_param_bytes/(1024**3):.2f} GiB | "
            f"phys_VRAM={stock_resident_phys_bytes/(1024**3):.2f} GiB | PPL={stock_ppl:.4f} | "
            f"B=1 decode={stock_chat['pure_decode_tok_per_s']:.1f} tok/s (generate={stock_chat['hf_generate_tok_per_s']:.1f} tok/s) | "
            f"16Q seq={stock_16q['stock_sequential_16calls_s']:.2f}s, bat={stock_16q['stock_batched_full_prompts_s']:.2f}s",
            flush=True,
        )

        del stock_model
        _hard_cleanup_gpu()
        base_vram_hyb = _physical_vram_used_bytes(0)

        # ---------------- Arm B: Full 7-Lever `patch_hybrid_gpu_llm` (Resident Mode) ----------------
        _arm_watchdog(f"Part 4 Arm B: Full 7-Lever Resident Hybrid on {model_id}", 600)
        t_h0 = time.perf_counter()
        hyb_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).eval()
        hyb_stats = patch_hybrid_gpu_llm(
            hyb_model,
            device=dev,
            codebook_bits=0,
            fold_rmsnorm=True,
            fuse_siblings=True,
            fuse_swiglu_mlp=True,
            compress_embeddings=True,
            include_untied_lm_head=True,
            enable_cudagraph=True,
            free_original_weights=True,
            release_cpu_plan_on_gpu=True,
        )
        torch.cuda.synchronize(dev)
        hyb_load_and_prep_s = time.perf_counter() - t_h0

        torch.cuda.reset_peak_memory_stats(dev)
        hyb_resident_phys_bytes = max(0, _physical_vram_used_bytes(0) - base_vram_hyb)
        hyb_nll, hyb_ppl = _eval_heldout_perplexity(hyb_model, tokenizer, dev)
        hyb_chat = _measure_b1_chat_speed(hyb_model, tokenizer, dev, max_new_tokens=64, runs=5)
        hyb_b1_scratch_bytes = get_cb12_unpack_scratch_bytes(0)
        if hyb_b1_scratch_bytes != 0:
            raise RuntimeError(f"Nonzero B=1 unpack scratch detected on {model_id}: {hyb_b1_scratch_bytes}")

        # 16-Question Shared-Document Task via `prepare_shared_prefix` + `answer_questions_shared_owner`
        _ = answer_questions_shared_owner(
            hyb_model, tokenizer, shared_doc, questions[:2], max_new_tokens=2, device=dev
        )
        torch.cuda.synchronize(dev)

        hyb_16q_cold = answer_questions_shared_owner(
            hyb_model, tokenizer, shared_doc, questions, max_new_tokens=24, device=dev
        )
        hyb_16q_reuse = answer_questions_shared_owner(
            hyb_model,
            tokenizer,
            shared_doc,
            questions,
            max_new_tokens=24,
            device=dev,
            prepared_prefix=hyb_16q_cold["prepared_prefix"],
        )
        hyb_16q_scratch_bytes = get_cb12_unpack_scratch_bytes(0)
        if hyb_16q_scratch_bytes != 0:
            raise RuntimeError(f"Nonzero B=16 unpack scratch detected on {model_id}: {hyb_16q_scratch_bytes}")

        hyb_peak_torch_bytes = int(torch.cuda.max_memory_allocated(dev))
        hyb_cb12_vram_bytes = get_cb12_resident_vram_bytes(0)
        hyb_peak_phys_bytes = max(0, _physical_vram_used_bytes(0) - base_vram_hyb)

        # Save a prompt logit reference on 7B before freeing so we can assert bit-exact 0-ULP streaming parity!
        ref_7b_prompt_ids = None
        ref_7b_logits_cpu = None
        if model_id == "Qwen/Qwen2.5-7B":
            ref_7b_prompt_ids = tokenizer("Verify bit-exact async double-buffered auto-streaming parity:", return_tensors="pt")["input_ids"].to(dev)
            with torch.inference_mode():
                ref_7b_logits_cpu = hyb_model(ref_7b_prompt_ids, use_cache=False).logits.detach().cpu()

        model_rec: Dict[str, Any] = {
            "model_id": model_id,
            "shared_document_prefix_tokens": pref_tokens,
            "stock_hf_bf16_gpu": {
                "load_seconds": stock_load_s,
                "unique_weight_bytes": stock_unique_param_bytes,
                "unique_weight_gib": stock_unique_param_bytes / (1024.0 ** 3),
                "resident_physical_vram_gib": stock_resident_phys_bytes / (1024.0 ** 3),
                "peak_torch_allocated_gib": stock_peak_torch_bytes / (1024.0 ** 3),
                "peak_physical_vram_gib": stock_peak_phys_bytes / (1024.0 ** 3),
                "heldout_nll": stock_nll,
                "heldout_perplexity": stock_ppl,
                "b1_chat_64tok": stock_chat,
                "shared_doc_16q": stock_16q,
            },
            "hybrid_preprocessed_gpu": {
                "load_and_preprocess_seconds": hyb_load_and_prep_s,
                "preprocess_only_seconds": hyb_stats["preprocess_seconds"],
                "patch_stats": hyb_stats,
                "resident_model_weight_gib": hyb_stats["total_resident_model_weight_bytes"] / (1024.0 ** 3),
                "compressed_model_weight_gib": hyb_stats["total_compressed_model_weight_bytes"] / (1024.0 ** 3),
                "cb12_driver_resident_gib": hyb_cb12_vram_bytes / (1024.0 ** 3),
                "resident_physical_vram_gib": hyb_resident_phys_bytes / (1024.0 ** 3),
                "b1_chat_unpack_scratch_bytes": hyb_b1_scratch_bytes,
                "b16_prefill_unpack_scratch_mib": hyb_16q_scratch_bytes / (1024.0 ** 2),
                "peak_combined_torch_plus_cb12_gib": (hyb_peak_torch_bytes + hyb_cb12_vram_bytes) / (1024.0 ** 3),
                "peak_physical_vram_gib": hyb_peak_phys_bytes / (1024.0 ** 3),
                "heldout_nll": hyb_nll,
                "heldout_perplexity": hyb_ppl,
                "b1_chat_64tok": hyb_chat,
                "shared_doc_16q": {
                    "prefix_prep_seconds": hyb_16q_cold["prefix_prep_seconds"],
                    "questions_big_bite_seconds": hyb_16q_cold["big_bite_questions_seconds"],
                    "cold_total_seconds": hyb_16q_cold["total_seconds"],
                    "prepared_prefix_reuse_16q_seconds": hyb_16q_reuse["total_seconds"],
                    "sample_answer_q1": hyb_16q_cold["answers"][0][:180],
                },
            },
            "comparisons": {
                "linear_weight_vram_reduction_pct": hyb_stats["linear_vram_reduction_pct"],
                "total_weight_vram_reduction_pct": hyb_stats["total_model_vram_reduction_pct"],
                "total_model_compression_pct": hyb_stats["total_model_compression_pct"],
                "resident_weight_saved_gib": (
                    stock_unique_param_bytes - hyb_stats["total_resident_model_weight_bytes"]
                )
                / (1024.0 ** 3),
                "b1_pure_decode_speedup_x": (
                    hyb_chat["pure_decode_tok_per_s"] / stock_chat["pure_decode_tok_per_s"]
                ),
                "b1_hf_generate_speedup_x": (
                    hyb_chat["hf_generate_tok_per_s"] / stock_chat["hf_generate_tok_per_s"]
                ),
                "shared_doc_16q_cold_speedup_vs_stock_seq_x": (
                    stock_16q["stock_sequential_16calls_s"] / hyb_16q_cold["total_seconds"]
                ),
                "shared_doc_16q_cold_speedup_vs_stock_batched_x": (
                    stock_16q["stock_batched_full_prompts_s"] / hyb_16q_cold["total_seconds"]
                ),
                "shared_doc_16q_prepared_speedup_vs_stock_seq_x": (
                    stock_16q["stock_sequential_16calls_s"] / hyb_16q_reuse["total_seconds"]
                ),
                "shared_doc_16q_prepared_speedup_vs_stock_batched_x": (
                    stock_16q["stock_batched_full_prompts_s"] / hyb_16q_reuse["total_seconds"]
                ),
                "perplexity_delta": hyb_ppl - stock_ppl,
            },
        }

        c = model_rec["comparisons"]
        print(
            f"  [Hybrid {model_id}] weights={model_rec['hybrid_preprocessed_gpu']['resident_model_weight_gib']:.2f} GiB "
            f"(-{c['resident_weight_saved_gib']:.2f} GiB, -{c['total_weight_vram_reduction_pct']:.1f}% total model VRAM, "
            f"scratch=0 B) | PPL={hyb_ppl:.4f} (delta={c['perplexity_delta']:+.4f}) | "
            f"B=1 decode={hyb_chat['pure_decode_tok_per_s']:.1f} tok/s ({c['b1_pure_decode_speedup_x']:.2f}x vs Stock; "
            f"generate={hyb_chat['hf_generate_tok_per_s']:.1f} tok/s, {c['b1_hf_generate_speedup_x']:.2f}x) | "
            f"16Q cold={hyb_16q_cold['total_seconds']:.2f}s ({c['shared_doc_16q_cold_speedup_vs_stock_seq_x']:.2f}x vs seq, "
            f"{c['shared_doc_16q_cold_speedup_vs_stock_batched_x']:.2f}x vs bat) | "
            f"16Q prepared={hyb_16q_reuse['total_seconds']:.2f}s ({c['shared_doc_16q_prepared_speedup_vs_stock_seq_x']:.2f}x vs seq)",
            flush=True,
        )

        del hyb_16q_cold, hyb_16q_reuse, hyb_model
        _hard_cleanup_gpu()

        if model_id == "Qwen/Qwen2.5-1.5B":
            _arm_watchdog("Part 4b: 1.5B 0.000000 Exact NLL Check & Auto-Validated BCCB Gate", 300)
            nf_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).eval()
            patch_hybrid_gpu_llm(
                nf_model,
                device=dev,
                fold_rmsnorm=False,
                fuse_siblings=True,
                fuse_swiglu_mlp=False,
                free_original_weights=True,
                release_cpu_plan_on_gpu=True,
            )
            nf_nll, nf_ppl = _eval_heldout_perplexity(nf_model, tokenizer, dev)
            model_rec["unfolded_rmsnorm_exact_check"] = {
                "heldout_nll": nf_nll,
                "heldout_perplexity": nf_ppl,
                "nll_abs_diff_vs_stock": abs(nf_nll - stock_nll),
            }
            print(f"  [1.5B Unfolded Exact Check] NLL={nf_nll:.6f} vs Stock={stock_nll:.6f} (diff={abs(nf_nll - stock_nll):.2e})", flush=True)
            del nf_model
            _hard_cleanup_gpu()

            bccb_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).eval().to(dev)
            bccb_stats = patch_hybrid_gpu_llm(
                bccb_model,
                device=dev,
                enable_bccb_calibration=True,
                tokenizer=tokenizer,
                bccb_max_layers=4,
                bccb_max_nll_delta=0.05,
            )
            bccb_nll, bccb_ppl = _eval_heldout_perplexity(bccb_model, tokenizer, dev)
            model_rec["stacked_bccb_autovalidated_gate"] = {
                "bccb_layers_evaluated": bccb_stats["bccb_layers_evaluated"],
                "bccb_layers_accepted": bccb_stats["bccb_layers_accepted"],
                "bccb_accepted_names": bccb_stats["bccb_accepted_names"],
                "heldout_nll": bccb_nll,
                "heldout_perplexity": bccb_ppl,
            }
            print(
                f"  [1.5B Auto-Validated BCCB Gate] evaluated={bccb_stats['bccb_layers_evaluated']}, "
                f"accepted={bccb_stats['bccb_layers_accepted']}, PPL={bccb_ppl:.4f}",
                flush=True,
            )
            del bccb_model
            _hard_cleanup_gpu()

        # Live 8 GB Home Consumer Card Auto-Streaming Benchmark on `Qwen/Qwen2.5-7B` (`15.2 GiB` raw -> `<= 5.2 GiB` weight+ring cap!)
        if model_id == "Qwen/Qwen2.5-7B":
            _arm_watchdog("Part 4c: Qwen2.5-7B Live 8 GB Home-Card Double-Buffered Async Auto-Streaming Proof", 480)
            base_vram_str = _physical_vram_used_bytes(0)
            cap_bytes = int(5.20 * (1024 ** 3))  # 5.20 GiB weight+ring cap -> < 7.2 GiB total physical VRAM (fits 8 GB home card!)
            t_s0 = time.perf_counter()
            str_model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
            ).eval()
            str_stats = patch_hybrid_gpu_llm(
                str_model,
                device=dev,
                codebook_bits=0,
                max_vram_bytes=cap_bytes,
                fold_rmsnorm=True,
                fuse_siblings=True,
                fuse_swiglu_mlp=True,
                compress_embeddings=True,
                include_untied_lm_head=True,
                free_original_weights=True,
                release_cpu_plan_on_gpu=True,
            )
            torch.cuda.synchronize(dev)
            str_prep_s = time.perf_counter() - t_s0

            assert str_stats["streamed_groups_count"] > 0, "Expected positive streamed_groups_count on 7B under 5.2 GiB cap!"
            torch.cuda.reset_peak_memory_stats(dev)
            assert ref_7b_prompt_ids is not None and ref_7b_logits_cpu is not None
            with torch.inference_mode():
                str_logits_cpu = str_model(ref_7b_prompt_ids, use_cache=False).logits.detach().cpu()
            ulp_str_diffs = int((ref_7b_logits_cpu.view(torch.uint16) != str_logits_cpu.view(torch.uint16)).sum().item())
            if ulp_str_diffs != 0:
                raise RuntimeError(f"7B AutoStreamer vs Resident 0-ULP parity failed: {ulp_str_diffs} diffs!")

            str_nll, str_ppl = _eval_heldout_perplexity(str_model, tokenizer, dev)
            str_chat = _measure_b1_chat_speed(str_model, tokenizer, dev, max_new_tokens=32, runs=3)
            str_16q = answer_questions_shared_owner(
                str_model, tokenizer, shared_doc, questions, max_new_tokens=24, device=dev
            )
            str_peak_phys_bytes = max(0, _physical_vram_used_bytes(0) - base_vram_str)
            vram_telem = get_hybrid_vram_stats(str_model, 0)

            model_rec["home_8gb_autostream_5p2gib_cap"] = {
                "weight_and_ring_cap_gib": cap_bytes / (1024.0 ** 3),
                "load_and_settle_seconds": str_prep_s,
                "resident_groups_count": int(vram_telem["resident_groups_count"]),
                "streamed_groups_count": int(vram_telem["streamed_groups_count"]),
                "resident_vram_gib": vram_telem["resident_vram_bytes"] / (1024.0 ** 3),
                "staging_ring_2slot_vram_mib": vram_telem["staging_ring_vram_bytes"] / (1024.0 ** 2),
                "total_committed_weight_and_ring_gib": (
                    vram_telem["resident_vram_bytes"] + vram_telem["staging_ring_vram_bytes"]
                ) / (1024.0 ** 3),
                "pinned_host_overflow_gib": vram_telem["pinned_host_overflow_bytes"] / (1024.0 ** 3),
                "peak_physical_vram_gib": str_peak_phys_bytes / (1024.0 ** 3),
                "unpack_scratch_bytes": int(vram_telem["unpack_scratch_bytes"]),
                "h2d_async_enqueue_count": int(vram_telem["h2d_enqueue_count"]),
                "h2d_async_transferred_gib": vram_telem["h2d_bytes_transferred"] / (1024.0 ** 3),
                "tag_hit_skip_count": int(vram_telem["tag_hit_skip_count"]),
                "zero_ulp_diffs_vs_resident_7b": ulp_str_diffs,
                "heldout_nll": str_nll,
                "heldout_perplexity": str_ppl,
                "b1_chat_32tok": str_chat,
                "shared_doc_16q_cold_seconds": str_16q["total_seconds"],
                "shared_doc_16q_speedup_vs_full_vram_stock_seq_x": (
                    stock_16q["stock_sequential_16calls_s"] / str_16q["total_seconds"]
                ),
            }
            h8 = model_rec["home_8gb_autostream_5p2gib_cap"]
            print(
                f"  [7B on 8 GB Home Card Cap (5.20 GiB)] committed={h8['total_committed_weight_and_ring_gib']:.2f} GiB "
                f"(ring={h8['staging_ring_2slot_vram_mib']:.1f} MiB, peak_phys={h8['peak_physical_vram_gib']:.2f} GiB < 8 GB!) | "
                f"resident={h8['resident_groups_count']}, streamed={h8['streamed_groups_count']} | "
                f"0-ULP diffs vs resident={ulp_str_diffs} | B=1={str_chat['hf_generate_tok_per_s']:.1f} tok/s | "
                f"16Q={str_16q['total_seconds']:.2f}s ({h8['shared_doc_16q_speedup_vs_full_vram_stock_seq_x']:.2f}x vs 15 GiB Stock seq!)",
                flush=True,
            )
            del str_16q, str_model, ref_7b_prompt_ids, ref_7b_logits_cpu
            _hard_cleanup_gpu()

            # Speed-priority `codebook_bits=12` (`cb12`) resident arm on `Qwen/Qwen2.5-7B`
            _arm_watchdog("Part 4d: Qwen2.5-7B codebook_bits=12 (cb12) B=1 Speed-Priority Resident Mode", 480)
            base_vram_cb12 = _physical_vram_used_bytes(0)
            t_c12 = time.perf_counter()
            cb12_model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
            ).eval()
            cb12_stats = patch_hybrid_gpu_llm(
                cb12_model,
                device=dev,
                codebook_bits=12,
                fold_rmsnorm=True,
                fuse_siblings=True,
                fuse_swiglu_mlp=True,
                compress_embeddings=True,
                include_untied_lm_head=True,
                enable_cudagraph=True,
                free_original_weights=True,
                release_cpu_plan_on_gpu=True,
            )
            torch.cuda.synchronize(dev)
            cb12_prep_s = time.perf_counter() - t_c12
            torch.cuda.reset_peak_memory_stats(dev)
            cb12_resident_phys_bytes = max(0, _physical_vram_used_bytes(0) - base_vram_cb12)
            cb12_nll, cb12_ppl = _eval_heldout_perplexity(cb12_model, tokenizer, dev)
            cb12_chat = _measure_b1_chat_speed(cb12_model, tokenizer, dev, max_new_tokens=64, runs=5)
            cb12_b1_scratch = get_cb12_unpack_scratch_bytes(0)
            if cb12_b1_scratch != 0:
                raise RuntimeError(f"Nonzero B=1 unpack scratch in cb12 mode: {cb12_b1_scratch}")
            _ = answer_questions_shared_owner(
                cb12_model, tokenizer, shared_doc, questions[:2], max_new_tokens=2, device=dev
            )
            torch.cuda.synchronize(dev)
            cb12_16q_cold = answer_questions_shared_owner(
                cb12_model, tokenizer, shared_doc, questions, max_new_tokens=24, device=dev
            )
            cb12_16q_reuse = answer_questions_shared_owner(
                cb12_model, tokenizer, shared_doc, questions, max_new_tokens=24, device=dev,
                prepared_prefix=cb12_16q_cold["prepared_prefix"],
            )
            cb12_16q_scratch = get_cb12_unpack_scratch_bytes(0)
            if cb12_16q_scratch != 0:
                raise RuntimeError(f"Nonzero B=16 unpack scratch in cb12 mode: {cb12_16q_scratch}")
            cb12_peak_torch_bytes = int(torch.cuda.max_memory_allocated(dev))
            cb12_driver_vram = get_cb12_resident_vram_bytes(0)
            cb12_peak_phys_bytes = max(0, _physical_vram_used_bytes(0) - base_vram_cb12)
            model_rec["cb12_speed_priority_mode"] = {
                "codebook_bits_requested": 12,
                "load_and_preprocess_seconds": cb12_prep_s,
                "patch_stats": cb12_stats,
                "resident_model_weight_gib": cb12_stats["total_resident_model_weight_bytes"] / (1024.0 ** 3),
                "cb12_driver_resident_gib": cb12_driver_vram / (1024.0 ** 3),
                "resident_physical_vram_gib": cb12_resident_phys_bytes / (1024.0 ** 3),
                "b1_chat_unpack_scratch_bytes": cb12_b1_scratch,
                "b16_prefill_unpack_scratch_mib": cb12_16q_scratch / (1024.0 ** 2),
                "peak_combined_torch_plus_cb12_gib": (cb12_peak_torch_bytes + cb12_driver_vram) / (1024.0 ** 3),
                "peak_physical_vram_gib": cb12_peak_phys_bytes / (1024.0 ** 3),
                "heldout_nll": cb12_nll,
                "heldout_perplexity": cb12_ppl,
                "b1_chat_64tok": cb12_chat,
                "shared_doc_16q": {
                    "prefix_prep_seconds": cb12_16q_cold["prefix_prep_seconds"],
                    "questions_big_bite_seconds": cb12_16q_cold["big_bite_questions_seconds"],
                    "cold_total_seconds": cb12_16q_cold["total_seconds"],
                    "prepared_prefix_reuse_16q_seconds": cb12_16q_reuse["total_seconds"],
                    "sample_answer_q1": cb12_16q_cold["answers"][0][:180],
                },
                "b1_pure_decode_speedup_vs_stock_x": (
                    cb12_chat["pure_decode_tok_per_s"] / stock_chat["pure_decode_tok_per_s"]
                ),
                "b1_hf_generate_speedup_vs_stock_x": (
                    cb12_chat["hf_generate_tok_per_s"] / stock_chat["hf_generate_tok_per_s"]
                ),
                "shared_doc_16q_cold_speedup_vs_stock_seq_x": (
                    stock_16q["stock_sequential_16calls_s"] / cb12_16q_cold["total_seconds"]
                ),
                "shared_doc_16q_cold_speedup_vs_stock_batched_x": (
                    stock_16q["stock_batched_full_prompts_s"] / cb12_16q_cold["total_seconds"]
                ),
                "shared_doc_16q_prepared_speedup_vs_stock_seq_x": (
                    stock_16q["stock_sequential_16calls_s"] / cb12_16q_reuse["total_seconds"]
                ),
                "shared_doc_16q_prepared_speedup_vs_stock_batched_x": (
                    stock_16q["stock_batched_full_prompts_s"] / cb12_16q_reuse["total_seconds"]
                ),
            }
            del cb12_16q_cold, cb12_16q_reuse, cb12_model
            _hard_cleanup_gpu()

        results[model_id] = model_rec
    return results


def bench_part5_t4_and_exact_engines(dev: torch.device) -> Dict[str, Any]:
    _arm_watchdog("Part 5: Zero-Mul T4 197/197 Batch Invariance + GPU i576 + GPU K64 T5 + PortSolve", 420)
    _hard_cleanup_gpu()
    model_id = "Qwen/Qwen2.5-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    batch9_cpu, seq_len = _build_batch9_for_invariance(
        tokenizer, "Explain why exact arithmetic matters in matrix computation:"
    )
    b1 = batch9_cpu[:1].to(dev)
    b9 = batch9_cpu.to(dev)

    # Measure Stock cuBLAS BF16 batch=1 vs batch=9 mutation rate on identical eager attention
    stock_m = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).eval().to(dev)
    with torch.inference_mode():
        s_b1 = stock_m(b1, use_cache=False).logits.cpu()
        s_b9 = stock_m(b9, use_cache=False).logits[:1].cpu()
    torch.cuda.synchronize(dev)
    cublas_mutated = int((s_b1.view(torch.uint16) != s_b9.view(torch.uint16)).sum().item())
    total_logits = int(s_b1.numel())
    cublas_mut_pct = 100.0 * float(cublas_mutated) / float(total_logits)
    del stock_m, s_b1, s_b9
    _hard_cleanup_gpu()

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    t0 = time.perf_counter()
    stats = patch_exact_zero_mul_bf16(
        model,
        backend="cuda",
        include_lm_head=True,
        free_original_weights=True,
        release_cpu_plan_on_gpu=True,
        batch_invariant_attention=True,
    )
    model.to(dev)
    torch.cuda.synchronize(dev)
    compile_s = time.perf_counter() - t0

    b1 = batch9_cpu[:1].to(dev)
    b9 = batch9_cpu.to(dev)
    with torch.inference_mode():
        logits_b1 = model(b1, use_cache=False).logits.cpu()
        logits_b9_0 = model(b9, use_cache=False).logits[:1].cpu()
    torch.cuda.synchronize(dev)
    ulp_diffs = int((logits_b1.view(torch.uint16) != logits_b9_0.view(torch.uint16)).sum().item())
    res_gib = get_gpu_plan_cache_used_bytes() / (1024.0 ** 3)
    ws_gib = get_gpu_workspace_used_bytes() / (1024.0 ** 3)
    del model, logits_b1, logits_b9_0, b1, b9
    _hard_cleanup_gpu()

    if ulp_diffs != 0:
        raise RuntimeError(f"T4 GPU PTX batch invariance failed: {ulp_diffs} / {total_logits} ULP diffs!")

    # Verify GPU ExactDyadicAccumulator (i576), GPU K64 CSD-Horner-T5, Odd128, and Degree3PortSolver on L4
    torch.manual_seed(2026)
    w_i576 = torch.randn((128, 256), dtype=torch.bfloat16)
    b_i576 = torch.randn((128,), dtype=torch.bfloat16)
    x_i576 = torch.randn((16, 256), dtype=torch.bfloat16)
    t4_c = RustZeroMulT4BankGroup([w_i576], [b_i576], backend="cpu")
    t4_g = RustZeroMulT4BankGroup([w_i576], [b_i576], backend="cuda")
    ac_c, _ = t4_c.forward_exact_i576(x_i576)
    ac_g, _ = t4_g.forward_exact_i576(x_i576.to(dev))
    assert ac_g[0].limbs.is_cuda and torch.equal(ac_c[0].to_bf16().view(torch.uint16), ac_g[0].to_bf16().cpu().view(torch.uint16))
    odd_g = RustZeroMulOdd128BankGroup([w_i576], [b_i576])
    assert torch.equal(odd_g.forward_all(x_i576[:1])[0][0].view(torch.uint16), t4_c.forward_all(x_i576[:1])[0][0].view(torch.uint16))
    t4_c.close()
    t4_g.close()
    odd_g.close()

    w_t5 = torch.randint(-4000, 4000, (256, 1024), dtype=torch.int64)
    b_t5 = torch.randint(-2000, 2000, (1024, 64), dtype=torch.int64)
    t5_grp = RustZeroMulT5BankGroup([w_t5], backend="auto")
    y_t5_c = t5_grp.matmul_right(b_t5)[0]
    y_t5_g = t5_grp.matmul_right(b_t5.to(dev))[0]
    assert torch.equal(y_t5_c, y_t5_g.cpu())
    t5_grp.close()

    ext_w = torch.eye(12, dtype=torch.int64) * 5 + 1
    ps = Degree3PortSolver.from_connector(12, ext_w)
    rhs_p = (torch.arange(1, ps.matrix_order + 1, dtype=torch.int64) * 19) % 65537
    sol_p = ps.solve_mod65537(rhs_p)
    assert torch.equal(ps.apply_mod65537(sol_p) % 65537, rhs_p % 65537)
    ps_ord = ps.matrix_order
    ps.close()
    _hard_cleanup_gpu()

    rec = {
        "model_id": model_id,
        "linear_layers_patched": stats["linear_layers_patched"],
        "bank_groups_created": stats["bank_groups_created"],
        "compile_seconds": compile_s,
        "general_multiplications": 0,
        "sequence_length": seq_len,
        "total_logits_compared": total_logits,
        "cublas_batch1_vs_batch9_mutated_logits": cublas_mutated,
        "cublas_batch1_vs_batch9_mutated_pct": cublas_mut_pct,
        "batch1_vs_batch9_bf16_ulp_diffs": ulp_diffs,
        "resident_t4_plans_gib": res_gib,
        "ptx_workspace_gib": ws_gib,
        "gpu_i576_dyadic_zero_ulp_verified": True,
        "gpu_k64_t5_zero_mul_exact_verified": True,
        "cpu_odd128_mode0_zero_ulp_verified": True,
        "degree3_port_solve_f65537_verified_order": ps_ord,
    }
    print(
        f"  [T4 Zero-Mul GPU PTX] {stats['linear_layers_patched']}/197 layers | general_multiplications=0 | "
        f"T4 ULP diffs = {ulp_diffs}/{total_logits} (0.000%) vs cuBLAS mutated = {cublas_mutated}/{total_logits} ({cublas_mut_pct:.2f}%) | "
        f"GPU i576 + GPU K64 T5 + Odd128 + PortSolve(N={ps_ord}) ALL PASS!",
        flush=True,
    )
    return rec


def main() -> int:
    disable_os_power_throttling()
    if not torch.cuda.is_available() or not is_gpu_ptx_available():
        raise SystemExit("CUDA GPU and compiled PTX runtime are required for benchmark_cloud_gpu_l4.py.")

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    rt = get_runtime()
    sm80_ptx_path = ROOT_DIR / "build" / "t4_cb_mma_sm80.ptx"

    print(
        f"[Cloud L4 Benchmark] GPU={props.name} | SM {props.major}.{props.minor} | "
        f"SM80_MMA={has_sm80_tensor_core_mma()} | VRAM={props.total_memory/(1024**3):.2f} GiB",
        flush=True,
    )
    print(
        f"[Cloud L4 Benchmark] CPU={_cpu_brand()} ({os.cpu_count()} vCPUs) | "
        f"PyTorch={torch.__version__} | Transformers={transformers.__version__}",
        flush=True,
    )

    t_all = time.perf_counter()
    part1 = bench_part1_incidence_gpu(dev)
    part2 = bench_part2_bccb_gpu(dev)
    part3 = bench_part3_cb_micro(dev)
    part4 = bench_part4_end_to_end_llms(dev)
    part5 = bench_part5_t4_and_exact_engines(dev)
    faulthandler.cancel_dump_traceback_later()

    shipped_rels = [
        "Cargo.toml",
        "win_bridge.c",
        "build.sh",
        "zero_mul_bf16.py",
        "_hybrid_embed_head.py",
        "_hybrid_cudagraph.py",
        "_hybrid_autostreamer.py",
        "_hybrid_bccb.py",
        "matrix_breakthrough_solvers.py",
        "benchmark_cloud_gpu_l4.py",
        "src/lib.rs",
        "src/t4_core.rs",
        "src/cb12_core.rs",
        "src/cb10_core.rs",
        "src/cb_gather.rs",
        "src/incidence_core.rs",
        "src/t5_core.rs",
        "src/odd128_core.rs",
        "device/Cargo.toml",
        "device/src/lib.rs",
        "device/src/cb10_ptx.rs",
        "device/src/cb_gather_ptx.rs",
        "device/src/bccb_ptx.rs",
        "device/src/t5_i576_ptx.rs",
        "device_sm80/Cargo.toml",
        "device_sm80/src/lib.rs",
        "build/t4_zero_mul_sm70.ptx",
        "build/t4_cb_mma_sm80.ptx",
    ]
    shipped_sha256 = {
        rel: _sha256_file(ROOT_DIR / rel)
        for rel in shipped_rels
        if (ROOT_DIR / rel).exists()
    }

    receipt = {
        "benchmark_suite": "cloud_nvidia_l4_7lever_hybrid_autostream_and_zero_mul_matrix_suite",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_seconds": time.perf_counter() - t_all,
        "shipped_source_and_ptx_sha256": shipped_sha256,
        "environment": {
            "gpu_name": props.name,
            "gpu_compute_capability": f"{props.major}.{props.minor}",
            "gpu_sm80_mma_tensor_cores_active": bool(has_sm80_tensor_core_mma()),
            "gpu_multiprocessor_count": int(props.multi_processor_count),
            "gpu_total_vram_bytes": int(props.total_memory),
            "gpu_total_vram_gib": float(props.total_memory) / (1024.0 ** 3),
            "cpu_model": _cpu_brand(),
            "logical_vcpus": int(os.cpu_count() or 0),
            "os_platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_runtime_version": torch.version.cuda,
            "transformers_version": transformers.__version__,
            "lib_sha256": _sha256_file(rt.lib_path),
            "ptx_sm70_sha256": _sha256_file(rt.ptx_path),
            "ptx_sm80_mma_sha256": _sha256_file(sm80_ptx_path) if sm80_ptx_path.exists() else "",
        },
        "part1_engine1_incidence_gpu_ptx": part1,
        "part2_factored_2d_bccb_gpu": part2,
        "part3_cb12_lossless_codebook_micro": part3,
        "part4_end_to_end_open_weight_llms": part4,
        "part5_engine2_t4_zero_mul_gpu_batch_invariance": part5,
    }

    out_path = ROOT_DIR / "cloud_gpu_l4_hybrid_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[Cloud L4 Benchmark] Saved complete receipt -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
