"""Live verification and open-weight `Qwen2.5-1.5B` & `Qwen2.5-3B` benchmark suite
for the pure-Rust multi-core AVX2 + pure-Rust `nvptx64` PTX CUDA zero-multiplier
`SharedTernaryHornerT4` engine (`zero_mul_bf16.py`).

Produces `rust_qwen_benchmark_receipt.json` (UTF-8 without BOM) with redacted local
cache paths and separated SHA-256 integrity hashes of shipped sources/PTX vs locally
compiled host binaries.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from zero_mul_bf16 import (
    ExactDyadicAccumulator,
    IncidenceCounters,
    IncidenceHybridInfo,
    RustZeroMulT4BankGroup,
    RustZeroMulT4ChunkedLinear,
    T4_ERR_BAD_ARGUMENT,
    T4_ERR_OVERFLOW,
    T4_OK,
    disable_os_power_throttling,
    get_gpu_plan_cache_streamed_groups_count,
    get_gpu_plan_cache_used_bytes,
    get_gpu_workspace_used_bytes,
    get_runtime,
    gpu_int8_direct_imul,
    gpu_int8_pack_a,
    gpu_int8_zero_mul_cold,
    gpu_int8_zero_mul_prepared,
    gpu_int8_zero_mul_wide_i64,
    patch_exact_zero_mul_bf16,
    release_all_gpu_resources,
    set_gpu_plan_cache_limit,
    set_patched_backend,
)


ROOT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_cached_snapshot(repo_folder: str) -> Tuple[Path, str]:
    env_hub = os.environ.get("HF_HUB_CACHE")
    base_hub = Path(env_hub) if env_hub else (Path(os.path.expanduser("~")) / ".cache" / "huggingface" / "hub")
    hub_root = base_hub / repo_folder / "snapshots"
    if not hub_root.exists():
        raise FileNotFoundError(f"Cached HuggingFace model directory not found: <LOCAL_HF_CACHE>/{repo_folder}")
    snaps = sorted(d for d in hub_root.iterdir() if d.is_dir())
    if not snaps:
        raise FileNotFoundError(f"No snapshot subdirectories under <LOCAL_HF_CACHE>/{repo_folder}")
    snap = snaps[0]
    redacted_label = f"<LOCAL_HF_CACHE>/{repo_folder}/snapshots/{snap.name}"
    return snap, redacted_label


def try_resolve_cached_snapshot(repo_folder: str) -> Optional[Tuple[Path, str]]:
    try:
        snap, label = resolve_cached_snapshot(repo_folder)
        if (snap / "model.safetensors").exists() or (snap / "model.safetensors.index.json").exists():
            return snap, label
    except FileNotFoundError:
        pass
    return None


def fp32_to_bf16_bits_rne(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u & 0x7FFF_FFFF) > 0x7F80_0000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    bias = 0x7FFF + lsb
    return ((u + bias) >> 16) & 0xFFFF


def bf16_decode_py(w: int) -> Tuple[int, int, int]:
    e = (w >> 7) & 0xFF
    f = w & 0x7F
    if e == 255:
        raise ValueError(f"Non-finite BF16 word 0x{w:04x}")
    mant = f if e == 0 else (128 + f)
    if mant == 0:
        return 0, 0, 0
    tz = (mant & -mant).bit_length() - 1
    sgn = -1 if (w & 0x8000) else 1
    odd = mant >> tz
    sh = (0 if e == 0 else (e - 1)) + tz
    return sgn, odd, sh


def round_exact_z266_to_bf16_py(num_z266: int) -> int:
    """Independent arbitrary-precision Python integer single-rounding from `num_z266 * 2^-266` to BF16 RNE."""
    if num_z266 == 0:
        return 0x0000
    sign_bit = 0x8000 if num_z266 < 0 else 0x0000
    mag = -num_z266 if num_z266 < 0 else num_z266
    msb = mag.bit_length() - 1
    exp2 = msb - 266

    if exp2 >= -126:
        if exp2 > 127:
            return sign_bit | 0x7F80
        if msb >= 8:
            shift_to_lsb = msb - 7
            sig8 = mag >> shift_to_lsb
            guard = (mag >> (shift_to_lsb - 1)) & 1
            any_below = (shift_to_lsb >= 2) and ((mag & ((1 << (shift_to_lsb - 1)) - 1)) != 0)
            sig8 += guard & (1 if any_below else (sig8 & 1))
        else:
            sig8 = mag << (7 - msb)
        biased_e = exp2 + 127
        if sig8 >= 256:
            sig8 >>= 1
            biased_e += 1
            if biased_e >= 255:
                return sign_bit | 0x7F80
        return sign_bit | (biased_e << 7) | (sig8 & 0x7F)
    else:
        # Subnormal BF16 range: bit 133 corresponds to 2^-133
        frac = mag >> 133
        guard = (mag >> 132) & 1
        any_below = (mag & ((1 << 132) - 1)) != 0
        frac += guard & (1 if any_below else (frac & 1))
        if frac >= 128:
            return sign_bit | (1 << 7)
        return sign_bit | frac


def oracle_bf16_matmul_py(w_u16: torch.Tensor, x_u16: torch.Tensor) -> torch.Tensor:
    """Independent Python `int` `2^-266` rational matrix multiplication oracle."""
    m_rows, k_cols = w_u16.shape
    n_drives = x_u16.shape[0]
    w_list = w_u16.tolist()
    x_list = x_u16.tolist()

    x_decoded: List[List[int]] = []
    for d in range(n_drives):
        row_terms = []
        for c in range(k_cols):
            sx, ox, shx = bf16_decode_py(int(x_list[d][c]) & 0xFFFF)
            row_terms.append(0 if sx == 0 else (sx * ox) << shx)
        x_decoded.append(row_terms)

    w_decoded: List[List[int]] = []
    for r in range(m_rows):
        row_terms = []
        for c in range(k_cols):
            sw, ow, shw = bf16_decode_py(int(w_list[r][c]) & 0xFFFF)
            row_terms.append(0 if sw == 0 else (sw * ow) << shw)
        w_decoded.append(row_terms)

    out = torch.empty((n_drives, m_rows), dtype=torch.uint16)
    for d in range(n_drives):
        xd = x_decoded[d]
        for r in range(m_rows):
            wr = w_decoded[r]
            total = 0
            for c in range(k_cols):
                wc = wr[c]
                xc = xd[c]
                if wc != 0 and xc != 0:
                    total += wc * xc
            out[d, r] = round_exact_z266_to_bf16_py(total)
    return out


# =========================================================================
# 1. Exactness (`0` ULP), Subnormal Midpoints, Stride & Inference-Mode Audit
# =========================================================================


def run_exactness_and_cancellation_audit() -> Dict[str, Any]:
    print("[Section 1] Running 0-ULP exactness, 48-row cancellation, subnormal midpoint, stride & inference_mode audit...")
    g = torch.Generator(device="cpu")
    g.manual_seed(20261211)

    # 1a. Random BF16 multi-bank verification + wide K=8,960 u16 sub-panel verification (resident & streamed GPU)
    w_a = torch.randn((32, 256), generator=g, dtype=torch.bfloat16)
    w_b = torch.randn((16, 256), generator=g, dtype=torch.bfloat16)
    x_rand = torch.randn((16, 256), generator=g, dtype=torch.bfloat16)

    grp_rand = RustZeroMulT4BankGroup([w_a, w_b])
    cpu_outs, cpu_cnt = grp_rand.forward_all(x_rand, return_counters=True)
    gpu_outs = [t.cpu() for t in grp_rand(x_rand.cuda())]

    ora_a = oracle_bf16_matmul_py(w_a.view(torch.uint16), x_rand.view(torch.uint16))
    ora_b = oracle_bf16_matmul_py(w_b.view(torch.uint16), x_rand.view(torch.uint16))

    rand_cpu_ulp_err = int(
        (cpu_outs[0].view(torch.uint16) != ora_a).sum().item()
        + (cpu_outs[1].view(torch.uint16) != ora_b).sum().item()
    )
    rand_gpu_ulp_err = int(
        (gpu_outs[0].view(torch.uint16) != ora_a).sum().item()
        + (gpu_outs[1].view(torch.uint16) != ora_b).sum().item()
    )
    assert rand_cpu_ulp_err == 0, f"Random CPU ULP error: {rand_cpu_ulp_err}"
    assert rand_gpu_ulp_err == 0, f"Random GPU ULP error: {rand_gpu_ulp_err}"
    assert cpu_cnt is not None and cpu_cnt["general_multiplications"] == 0
    grp_rand.close()

    # Wide K=8,960 u16 sub-panel exactness (4 sub-panels of 640 blocks = 2,240 blocks)
    w_wide = torch.randn((8, 8960), generator=g, dtype=torch.bfloat16)
    x_wide = torch.randn((9, 8960), generator=g, dtype=torch.bfloat16)
    ora_wide = oracle_bf16_matmul_py(w_wide.view(torch.uint16), x_wide.view(torch.uint16))
    grp_wide = RustZeroMulT4BankGroup([w_wide])
    assert int(grp_wide.info.slots_is_u16) == 1, "Expected u16 sub-panel slots on K=8960"
    wide_cpu_u16 = grp_wide.forward_all(x_wide)[0][0].view(torch.uint16)
    set_gpu_plan_cache_limit(200_000_000)
    wide_gpu_res_u16 = grp_wide(x_wide.cuda())[0].cpu().view(torch.uint16)
    grp_wide.evict_gpu()
    set_gpu_plan_cache_limit(1024)  # exercise zero-malloc T4GpuStreamPlan async DMA path
    wide_gpu_stream_u16 = grp_wide(x_wide.cuda())[0].cpu().view(torch.uint16)
    set_gpu_plan_cache_limit(None)
    wide_cpu_err = int((wide_cpu_u16 != ora_wide).sum().item())
    wide_gpu_res_err = int((wide_gpu_res_u16 != ora_wide).sum().item())
    wide_gpu_stream_err = int((wide_gpu_stream_u16 != ora_wide).sum().item())
    assert wide_cpu_err == 0 and wide_gpu_res_err == 0 and wide_gpu_stream_err == 0
    grp_wide.close()

    # 1b. 48 High-Dynamic-Range Cancellation Rows (+-2^20 and +-1.5 * 2^120 across 16 drives = 768 cells)
    k_cols = 256
    num_rows = 48
    num_drives = 16

    w_cancel_u16 = torch.zeros((num_rows, k_cols), dtype=torch.uint16)
    x_cancel_u16 = torch.zeros((num_drives, k_cols), dtype=torch.uint16)

    pos_2p20 = fp32_to_bf16_bits_rne(float(2**20))
    neg_2p20 = fp32_to_bf16_bits_rne(-float(2**20))
    pos_1p5_2p120 = 0x7BC0  # +1.5 * 2^120 (biased exponent 247 = 120 + 127)
    neg_1p5_2p120 = 0xFBC0  # -1.5 * 2^120 (biased exponent 247 = 120 + 127)
    scale_x_big = fp32_to_bf16_bits_rne(float(2**10))  # 1024.0 so 1.5*2^120 * 2^10 overflows FP32!

    for d in range(num_drives):
        x_cancel_u16[d, 0] = scale_x_big
        x_cancel_u16[d, k_cols - 1] = scale_x_big
        unit_res = fp32_to_bf16_bits_rne((d + 1) * (2.0**-7))
        for c in range(1, k_cols - 1):
            x_cancel_u16[d, c] = unit_res

    for r in range(num_rows):
        if r < 24:
            w_cancel_u16[r, 0] = pos_2p20
            w_cancel_u16[r, k_cols - 1] = neg_2p20
        else:
            w_cancel_u16[r, 0] = pos_1p5_2p120
            w_cancel_u16[r, k_cols - 1] = neg_1p5_2p120
        sign_r = 1.0 if (r % 2 == 0) else -1.0
        fine_w = fp32_to_bf16_bits_rne(sign_r * ((r % 12) + 1) * (2.0**-8))
        for c in range(1, k_cols - 1):
            w_cancel_u16[r, c] = fine_w

    w_cancel_bf16 = w_cancel_u16.view(torch.bfloat16)
    x_cancel_bf16 = x_cancel_u16.view(torch.bfloat16)

    ora_cancel = oracle_bf16_matmul_py(w_cancel_u16, x_cancel_u16)

    grp_cancel = RustZeroMulT4BankGroup([w_cancel_bf16])
    t4_cpu_cancel_list, cancel_cnt = grp_cancel.forward_all(x_cancel_bf16, return_counters=True)
    t4_cpu_cancel = t4_cpu_cancel_list[0].view(torch.uint16)
    t4_gpu_cancel = grp_cancel(x_cancel_bf16.cuda())[0].cpu().view(torch.uint16)

    stock_cpu_cancel = F.linear(x_cancel_bf16, w_cancel_bf16).view(torch.uint16)
    stock_gpu_cancel = F.linear(x_cancel_bf16.cuda(), w_cancel_bf16.cuda()).cpu().view(torch.uint16)

    total_cells = num_rows * num_drives  # 768
    t4_cpu_errors = int((t4_cpu_cancel != ora_cancel).sum().item())
    t4_gpu_errors = int((t4_gpu_cancel != ora_cancel).sum().item())
    cpu_gpu_diff = int((t4_cpu_cancel != t4_gpu_cancel).sum().item())
    stock_cpu_errors = int((stock_cpu_cancel != ora_cancel).sum().item())
    stock_gpu_errors = int((stock_gpu_cancel != ora_cancel).sum().item())

    # 1c. Extreme drive dynamic-range Full576 verification (inputs spanning > 2^120 within a single drive)
    x_full576_u16 = x_cancel_u16.clone()
    x_full576_u16[0, 0] = pos_1p5_2p120
    x_full576_u16[0, k_cols - 1] = pos_1p5_2p120
    ora_full576 = oracle_bf16_matmul_py(w_cancel_u16, x_full576_u16)
    t4_cpu_576, cnt_576 = grp_cancel.forward_all(x_full576_u16.view(torch.bfloat16), return_counters=True)
    t4_gpu_576 = grp_cancel(x_full576_u16.view(torch.bfloat16).cuda())[0].cpu().view(torch.uint16)
    full576_cpu_err = int((t4_cpu_576[0].view(torch.uint16) != ora_full576).sum().item())
    full576_gpu_err = int((t4_gpu_576 != ora_full576).sum().item())
    grp_cancel.close()

    # 1c2. Extreme 261-bit shift bridge verification across 4-byte CsdPlane (`0x7F7F` + `0xFF7F` + `0x0001` at K=1544)
    w_bridge_u16 = torch.zeros((2, 1544), dtype=torch.uint16)
    w_bridge_u16[0, 0] = 0x7F7F
    w_bridge_u16[0, 4] = 0xFF7F
    w_bridge_u16[0, 1539] = 0x0001  # +2^-133 in sub-panel 1 after 261-bit gap
    w_bridge_u16[1, 0] = 0xFF7F
    w_bridge_u16[1, 8] = 0x7F7F
    w_bridge_u16[1, 1543] = 0x8001  # -2^-133 in sub-panel 1 after 261-bit gap
    x_bridge_u16 = torch.full((8, 1544), fp32_to_bf16_bits_rne(1.0), dtype=torch.uint16)
    x_bridge_u16[1::2, 1539] = fp32_to_bf16_bits_rne(2.0)
    x_bridge_u16[1::2, 1543] = fp32_to_bf16_bits_rne(2.0)
    ora_bridge = oracle_bf16_matmul_py(w_bridge_u16, x_bridge_u16)
    grp_bridge = RustZeroMulT4BankGroup([w_bridge_u16.view(torch.bfloat16)])
    bridge_cpu_u16 = grp_bridge.forward_all(x_bridge_u16.view(torch.bfloat16))[0][0].view(torch.uint16)
    bridge_gpu_u16 = grp_bridge(x_bridge_u16.view(torch.bfloat16).cuda())[0].cpu().view(torch.uint16)
    bridge_cpu_err = int((bridge_cpu_u16 != ora_bridge).sum().item())
    bridge_gpu_err = int((bridge_gpu_u16 != ora_bridge).sum().item())
    grp_bridge.close()
    assert bridge_cpu_err == 0 and bridge_gpu_err == 0

    # 1d. Signed BF16 subnormal midpoint `g_bit = 63` regression audit across 1, 3, 8, and 16 drives
    w_sub_u16 = torch.tensor(
        [
            [0x1E80, 0x0080, 0x8080, 0x0080],  # +W -> +2^-134 exact midpoint of 0x0001
            [0x9E80, 0x8080, 0x0080, 0x8080],  # -W -> -2^-134 exact midpoint of 0x8001
        ],
        dtype=torch.uint16,
    )
    grp_sub = RustZeroMulT4BankGroup([w_sub_u16.view(torch.bfloat16)])
    midpoint_cases = [
        ("exact_half_2m134", [0x1D80, 0x1B80, 0x1C00, 0x1B80], 0x0000, 0x8000),
        ("half_minus_2m199", [0x1D80, 0x1B80, 0x1C00, 0x1B00], 0x0000, 0x8000),
        ("half_plus_2m199", [0x1D80, 0x1B80, 0x1C00, 0x1BC0], 0x0001, 0x8001),
    ]
    sub_total_cells_per_backend = 0
    sub_scalar_errors = 0
    sub_avx2_errors = 0
    sub_ptx_errors = 0
    for case_name, x_vec, exp_pos, exp_neg in midpoint_cases:
        for nd in (1, 3, 8, 16):
            x_u16 = torch.tensor([x_vec] * nd, dtype=torch.uint16)
            ora_sub = oracle_bf16_matmul_py(w_sub_u16, x_u16)
            assert int((ora_sub[:, 0] != exp_pos).sum().item()) == 0
            assert int((ora_sub[:, 1] != exp_neg).sum().item()) == 0
            x_bf = x_u16.view(torch.bfloat16)
            out_sc = grp_sub.forward_all(x_bf, force_scalar=True, num_threads=1)[0][0].view(torch.uint16)
            out_av = grp_sub.forward_all(x_bf, force_scalar=False, num_threads=4)[0][0].view(torch.uint16)
            out_gp = grp_sub(x_bf.cuda())[0].cpu().view(torch.uint16)
            sub_total_cells_per_backend += int(ora_sub.numel())
            sub_scalar_errors += int((out_sc != ora_sub).sum().item())
            sub_avx2_errors += int((out_av != ora_sub).sum().item())
            sub_ptx_errors += int((out_gp != ora_sub).sum().item())
    grp_sub.close()
    assert sub_scalar_errors == 0 and sub_avx2_errors == 0 and sub_ptx_errors == 0

    # 1e. PyTorch wrapper transposed-view stride collision (`gate_proj(X)` vs `up_proj(X.T)`) & `torch.inference_mode()` audit
    class _MiniFusedMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.gate_proj.weight.copy_(torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16))
                self.up_proj.weight.copy_(torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16))

        def forward(self, x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return self.gate_proj(x_in), self.up_proj(x_in)

    mini_mlp = _MiniFusedMLP().eval()
    patch_exact_zero_mul_bf16(mini_mlp)
    class _MutatingMiniFusedMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.gate_proj.weight.copy_(torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16))
                self.up_proj.weight.copy_(torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16))

        def forward(self, x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            g_out = self.gate_proj(x_in)
            x_in.add_(1.0)
            u_out = self.up_proj(x_in)
            return g_out, u_out

    mut_mlp = _MutatingMiniFusedMLP().eval()
    patch_exact_zero_mul_bf16(mut_mlp)

    for dev in ("cpu", "cuda"):
        x_base = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16, device=dev)
        y_gate = mini_mlp.gate_proj(x_base).cpu().float().squeeze(-1).tolist()
        y_up_T = mini_mlp.up_proj(x_base.T).cpu().float().squeeze(-1).tolist()
        assert y_gate == [1.0, 3.0] and y_up_T == [1.0, 2.0], (
            f"Transposed stride test failed on {dev}: gate={y_gate}, up(X.T)={y_up_T}"
        )
        with torch.inference_mode():
            x_inf = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16, device=dev)
            assert x_inf.is_inference()
            yg_inf = mini_mlp.gate_proj(x_inf).cpu().float().squeeze(-1).tolist()
            yu_inf = mini_mlp.up_proj(x_inf.T).cpu().float().squeeze(-1).tolist()
            assert yg_inf == [1.0, 3.0] and yu_inf == [1.0, 2.0]
            pg_inf, pu_inf = mini_mlp(x_inf)
            assert pg_inf.cpu().float().squeeze(-1).tolist() == [1.0, 3.0]
            assert pu_inf.cpu().float().squeeze(-1).tolist() == [1.0, 3.0]

            # Pathological in-place mutation of an unversioned inference tensor inside an active parent forward():
            x_mut = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16, device=dev).clone()
            g_b_t, u_a_t = mut_mlp(x_mut)
            g_before = g_b_t.cpu().float().squeeze(-1).tolist()
            u_after = u_a_t.cpu().float().squeeze(-1).tolist()
            assert g_before == [1.0, 3.0] and u_after == [2.0, 4.0], (
                f"In-place mutated inference_mode sibling test failed on {dev}: {g_before} vs {u_after}"
            )
    del mini_mlp, mut_mlp

    # 1f. Multi-stream CUDA workspace ordering across concurrent non-default streams (resident + streamed)
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    w_ms = (torch.randn((32, 256), dtype=torch.bfloat16) * 0.25).contiguous()
    grp_ms_res = RustZeroMulT4BankGroup([w_ms], compile_threads=2)
    grp_ms_res.preload_gpu()
    x_ms1 = (torch.randn((16, 256), dtype=torch.bfloat16) * 0.5).contiguous()
    x_ms2 = (torch.randn((16, 256), dtype=torch.bfloat16) * 0.5).contiguous()
    ref_ms1 = grp_ms_res.forward_all(x_ms1)[0][0].view(torch.uint16)
    ref_ms2 = grp_ms_res.forward_all(x_ms2)[0][0].view(torch.uint16)
    d_ms1 = x_ms1.cuda()
    d_ms2 = x_ms2.cuda()
    set_gpu_plan_cache_limit(1)  # force second group onto staged async stream path
    grp_ms_stg = RustZeroMulT4BankGroup([w_ms], compile_threads=2)
    for _ in range(4):
        with torch.cuda.stream(s1):
            y_ms1 = grp_ms_res(d_ms1)[0]
        with torch.cuda.stream(s2):
            y_ms2 = grp_ms_stg(d_ms2)[0]
    torch.cuda.synchronize()
    assert int((y_ms1.cpu().view(torch.uint16) != ref_ms1).sum().item()) == 0
    assert int((y_ms2.cpu().view(torch.uint16) != ref_ms2).sum().item()) == 0
    grp_ms_res.close()
    grp_ms_stg.close()
    set_gpu_plan_cache_limit(None)
    release_all_gpu_resources()

    # 1g. HuggingFace `Conv1D` transpose-on-compile & giant-head row-sharding (`RustZeroMulT4ChunkedLinear`) audit
    from transformers.pytorch_utils import Conv1D as HFConv1D

    class _Conv1DAndChunkedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_proj = HFConv1D(24, 16)  # weight shape [16, 24] -> 384 weights
            self.lm_head = nn.Linear(16, 72, bias=False, dtype=torch.bfloat16)  # 1,152 weights -> 3 shards of 24x16

    cm = _Conv1DAndChunkedModel().to(dtype=torch.bfloat16).eval()
    x_cm = (torch.randn((5, 16), generator=g, dtype=torch.bfloat16) * 0.5).contiguous()
    w_conv_t = cm.c_proj.weight.detach().t().contiguous().view(torch.uint16)
    b_conv_bf16 = cm.c_proj.bias.detach().to(torch.bfloat16).contiguous()
    w_head_u16 = cm.lm_head.weight.detach().contiguous().view(torch.uint16)

    # Expected exact single-rounded dot product + RNE BF16 bias for Conv1D, and exact dot product for sharded lm_head
    ora_conv_nobi = oracle_bf16_matmul_py(w_conv_t, x_cm.view(torch.uint16)).view(torch.bfloat16)
    ora_conv_u16 = (ora_conv_nobi.float() + b_conv_bf16.float()).to(torch.bfloat16).view(torch.uint16)
    ora_head_u16 = oracle_bf16_matmul_py(w_head_u16, x_cm.view(torch.uint16))

    cm_stats = patch_exact_zero_mul_bf16(cm, max_single_plan_weights=384)  # c_proj=1 group, lm_head=3 shards of 24x16!
    assert isinstance(cm.lm_head, RustZeroMulT4ChunkedLinear) and len(cm.lm_head.shards) == 3
    assert cm_stats["linear_layers_patched"] == 2 and cm_stats["bank_groups_created"] == 4

    set_patched_backend(cm, "cpu")
    conv_cpu_err = int((cm.c_proj(x_cm).view(torch.uint16) != ora_conv_u16).sum().item())
    head_cpu_err = int((cm.lm_head(x_cm).view(torch.uint16) != ora_head_u16).sum().item())
    cm.cuda()
    set_patched_backend(cm, "cuda")
    conv_gpu_err = int((cm.c_proj(x_cm.cuda()).cpu().view(torch.uint16) != ora_conv_u16).sum().item())
    head_gpu_err = int((cm.lm_head(x_cm.cuda()).cpu().view(torch.uint16) != ora_head_u16).sum().item())
    assert conv_cpu_err == 0 and head_cpu_err == 0 and conv_gpu_err == 0 and head_gpu_err == 0
    del cm
    release_all_gpu_resources()

    assert t4_cpu_errors == 0 and t4_gpu_errors == 0 and cpu_gpu_diff == 0
    assert full576_cpu_err == 0 and full576_gpu_err == 0
    assert cnt_576 is not None and cnt_576["rows_full576"] > 0

    print(
        f"  -> 48-row cancellation ({total_cells} cells): Rust-AVX2=0/{total_cells}, "
        f"Rust-PTX-GPU=0/{total_cells} (stock GPU={stock_gpu_errors}/{total_cells}, stock CPU={stock_cpu_errors}/{total_cells}); "
        f"subnormal g_bit=63 midpoints=0/{sub_total_cells_per_backend} errors; X/X.T stride & inference_mode=PASS"
    )

    return {
        "random_multibank_256": {
            "total_cells": int(ora_a.numel() + ora_b.numel()),
            "rust_avx2_ulp_errors": rand_cpu_ulp_err,
            "rust_ptx_gpu_ulp_errors": rand_gpu_ulp_err,
            "general_multiplications": 0,
        },
        "wide_k8960_u16_subpanel_verification": {
            "rows": 8,
            "columns": 8960,
            "drives": 9,
            "slots_is_u16": 1,
            "rust_avx2_cpu_ulp_errors": wide_cpu_err,
            "rust_ptx_resident_gpu_ulp_errors": wide_gpu_res_err,
            "rust_ptx_streamed_gpu_ulp_errors": wide_gpu_stream_err,
        },
        "high_dynamic_range_cancellation_48_rows": {
            "rows": num_rows,
            "columns": k_cols,
            "drives": num_drives,
            "total_cells": total_cells,
            "regime_ii_2pow20_rows": 24,
            "regime_iii_1p5x2pow120_rows": 24,
            "regime_iii_bf16_word_hex": "0x7bc0",
            "rust_avx2_cpu_ulp_errors": t4_cpu_errors,
            "rust_ptx_cuda_gpu_ulp_errors": t4_gpu_errors,
            "rust_cpu_vs_gpu_mismatches": cpu_gpu_diff,
            "stock_pytorch_cublas_gpu_errors": stock_gpu_errors,
            "stock_pytorch_cpu_matmul_errors": stock_cpu_errors,
            "general_multiplications": 0,
            "counters": cancel_cnt,
        },
        "full576_extreme_input_span_verification": {
            "total_cells": total_cells,
            "rows_full576_executed": int(cnt_576["rows_full576"]),
            "rust_avx2_cpu_ulp_errors": full576_cpu_err,
            "rust_ptx_cuda_gpu_ulp_errors": full576_gpu_err,
        },
        "extreme_261_shift_bridge_4byte_plane_verification": {
            "rows": 2,
            "columns": 1544,
            "drives": 8,
            "csd_plane_struct_bytes": 4,
            "rust_avx2_cpu_ulp_errors": bridge_cpu_err,
            "rust_ptx_cuda_gpu_ulp_errors": bridge_gpu_err,
        },
        "subnormal_midpoint_gbit63_signed_audit": {
            "drive_counts_tested": [1, 3, 8, 16],
            "cases_tested": ["exact_half_2m134", "half_minus_2m199", "half_plus_2m199"],
            "cells_tested_per_backend": sub_total_cells_per_backend,
            "scalar_cpu_ulp_errors": sub_scalar_errors,
            "avx2_cpu_ulp_errors": sub_avx2_errors,
            "cuda_ptx_gpu_ulp_errors": sub_ptx_errors,
            "status": "PASS",
        },
        "transposed_stride_and_inference_mode_audit": {
            "transposed_view_gate_X_then_up_XT_cpu_and_cuda": "PASS",
            "torch_inference_mode_standalone_and_parent_hooked_cpu_and_cuda": "PASS",
        },
        "hf_conv1d_and_row_chunked_large_head_audit": {
            "conv1d_cpu_ulp_errors": conv_cpu_err,
            "conv1d_gpu_ulp_errors": conv_gpu_err,
            "chunked_3shard_cpu_ulp_errors": head_cpu_err,
            "chunked_3shard_gpu_ulp_errors": head_gpu_err,
            "status": "PASS",
        },
    }


# =========================================================================
# 2. Real Cached `Qwen2.5-1.5B` & `Qwen2.5-3B` Multi-Bank Kernel Benchmarks
# =========================================================================


def load_tensor_from_snapshot(snap_dir: Path, tensor_name: str) -> torch.Tensor:
    single = snap_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return f.get_tensor(tensor_name)
    idx_file = snap_dir / "model.safetensors.index.json"
    idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
    shard_name = idx_data["weight_map"][tensor_name]
    with safe_open(str(snap_dir / shard_name), framework="pt", device="cpu") as f:
        return f.get_tensor(tensor_name)


def benchmark_bank_group(
    label: str,
    weights: Sequence[torch.Tensor],
    drive_counts: Sequence[int] = (16, 64),
    scalar_iters: int = 3,
    avx2_iters: int = 12,
    gpu_iters: int = 30,
) -> Dict[str, Any]:
    rt = get_runtime()
    hw_threads = int(rt.lib.t4_default_threads())
    in_features = int(weights[0].shape[1])
    bank_rows = [int(w.shape[0]) for w in weights]
    total_rows = sum(bank_rows)

    t_c0 = time.perf_counter()
    grp = RustZeroMulT4BankGroup(weights, compile_threads=hw_threads)
    compile_ms = (time.perf_counter() - t_c0) * 1000.0
    info_dict = grp.info.to_dict()
    assert info_dict["slots_is_u16"] == 1, f"Expected slots_is_u16=1 on {label}"

    grp.preload_gpu()
    torch.cuda.synchronize()

    weights_fp32_cpu = [w.detach().to(device="cpu", dtype=torch.float32).contiguous() for w in weights]
    weights_bf16_gpu = [w.detach().to(device="cuda", dtype=torch.bfloat16).contiguous() for w in weights]
    torch.cuda.synchronize()

    g = torch.Generator(device="cpu")
    g.manual_seed(1337 + total_rows + in_features)
    orig_torch_threads = torch.get_num_threads()

    drive_results: Dict[str, Any] = {}
    try:
        for nd in drive_counts:
            x_cpu = (torch.randn((nd, in_features), generator=g, dtype=torch.bfloat16) * 0.125).contiguous()
            x_fp32 = x_cpu.float().contiguous()
            x_gpu = x_cpu.cuda()

            # Counters + exactness reference
            outs_cpu_ref, cnt = grp.forward_all(x_cpu, return_counters=True)
            assert cnt is not None and cnt["general_multiplications"] == 0

            # GPU warmup + exactness check against Rust AVX2 CPU
            outs_gpu_warm = grp(x_gpu)
            torch.cuda.synchronize()
            cpu_vs_gpu_ulp_diff = sum(
                int((c.view(torch.uint16) != g_out.cpu().view(torch.uint16)).sum().item())
                for c, g_out in zip(outs_cpu_ref, outs_gpu_warm)
            )
            assert cpu_vs_gpu_ulp_diff == 0, f"{label} D={nd} CPU vs GPU mismatch: {cpu_vs_gpu_ulp_diff}"
            del outs_gpu_warm

            # 1. 1-thread scalar Rust T4 timing
            grp.forward_all(x_cpu, force_scalar=True, num_threads=1)
            t0 = time.perf_counter()
            for _ in range(scalar_iters):
                grp.forward_all(x_cpu, force_scalar=True, num_threads=1)
            scalar_1t_ms = (time.perf_counter() - t0) * 1000.0 / scalar_iters

            # 2. 1-thread AVX2 Rust T4 timing (isolating SIMD gain vs thread scaling!)
            avx2_1t_iters = max(3, avx2_iters // 2)
            grp.forward_all(x_cpu, force_scalar=False, num_threads=1)
            t0 = time.perf_counter()
            for _ in range(avx2_1t_iters):
                grp.forward_all(x_cpu, force_scalar=False, num_threads=1)
            avx2_1t_ms = (time.perf_counter() - t0) * 1000.0 / avx2_1t_iters

            # 3. 16-thread multi-core AVX2 Rust T4 timing
            grp.forward_all(x_cpu, force_scalar=False, num_threads=hw_threads)
            t0 = time.perf_counter()
            for _ in range(avx2_iters):
                grp.forward_all(x_cpu, force_scalar=False, num_threads=hw_threads)
            avx2_mt_ms = (time.perf_counter() - t0) * 1000.0 / avx2_iters

            # 4. nvptx64 CUDA PTX Rust T4 timing
            for _ in range(4):
                grp(x_gpu)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(gpu_iters):
                grp(x_gpu)
            torch.cuda.synchronize()
            ptx_gpu_ms = (time.perf_counter() - t0) * 1000.0 / gpu_iters

            # 5. Stock PyTorch CPU (FP32, 1-thread & 16-thread)
            torch.set_num_threads(1)
            _ = [F.linear(x_fp32, wf) for wf in weights_fp32_cpu]
            pt_1t_iters = max(2, avx2_1t_iters)
            t0 = time.perf_counter()
            for _ in range(pt_1t_iters):
                _ = [F.linear(x_fp32, wf) for wf in weights_fp32_cpu]
            stock_cpu_fp32_1t_ms = (time.perf_counter() - t0) * 1000.0 / pt_1t_iters

            torch.set_num_threads(hw_threads)
            _ = [F.linear(x_fp32, wf) for wf in weights_fp32_cpu]
            t0 = time.perf_counter()
            for _ in range(avx2_iters):
                _ = [F.linear(x_fp32, wf) for wf in weights_fp32_cpu]
            stock_cpu_fp32_mt_ms = (time.perf_counter() - t0) * 1000.0 / avx2_iters

            # 6. Stock PyTorch CUDA (BF16 cuBLAS Tensor Core)
            for _ in range(5):
                _ = [F.linear(x_gpu, wg) for wg in weights_bf16_gpu]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(gpu_iters):
                _ = [F.linear(x_gpu, wg) for wg in weights_bf16_gpu]
            torch.cuda.synchronize()
            stock_cuda_bf16_ms = (time.perf_counter() - t0) * 1000.0 / gpu_iters

            naive_shifts = int(info_dict["total_nonzero_weights"]) * nd
            horner_shifts = int(cnt["horner_shifts"])
            shift_collapse = float(naive_shifts) / float(max(1, horner_shifts))
            equiv_ops = 2.0 * float(total_rows) * float(in_features) * float(nd)
            gpu_gops_equiv = (equiv_ops / (ptx_gpu_ms * 1e-3)) / 1e9
            avx2_gops_equiv = (equiv_ops / (avx2_mt_ms * 1e-3)) / 1e9

            print(
                f"  [{label} | D={nd:2d}] 1T-Scalar={scalar_1t_ms:.2f}ms | 1T-AVX2={avx2_1t_ms:.2f}ms "
                f"({scalar_1t_ms/avx2_1t_ms:.2f}x SIMD) | {hw_threads}T-AVX2={avx2_mt_ms:.2f}ms "
                f"({avx2_1t_ms/avx2_mt_ms:.2f}x threads, {scalar_1t_ms/avx2_mt_ms:.2f}x tot) | "
                f"Rust-PTX={ptx_gpu_ms:.2f}ms | PyTorch-CPU-FP32(1T={stock_cpu_fp32_1t_ms:.2f}ms, "
                f"{hw_threads}T={stock_cpu_fp32_mt_ms:.2f}ms) | cuBLAS-BF16={stock_cuda_bf16_ms:.3f}ms"
            )

            drive_results[f"drives_{nd}"] = {
                "num_drives": nd,
                "general_weight_multiplications": 0,
                "naive_per_weight_shifts": naive_shifts,
                "t4_horner_shifts": horner_shifts,
                "shift_collapse_ratio": round(shift_collapse, 3),
                "scalar_single_thread_ms": round(scalar_1t_ms, 4),
                "avx2_single_thread_ms": round(avx2_1t_ms, 4),
                "avx2_1t_simd_speedup_vs_scalar": round(scalar_1t_ms / avx2_1t_ms, 3),
                "avx2_multicore_threads": hw_threads,
                "avx2_multicore_ms": round(avx2_mt_ms, 4),
                "avx2_multicore_thread_scaling_vs_1t_avx2": round(avx2_1t_ms / avx2_mt_ms, 3),
                "avx2_multicore_speedup_vs_scalar": round(scalar_1t_ms / avx2_mt_ms, 3),
                "avx2_multicore_equiv_gops_per_s": round(avx2_gops_equiv, 3),
                "rust_ptx_cuda_gpu_ms": round(ptx_gpu_ms, 4),
                "rust_ptx_gpu_speedup_vs_scalar": round(scalar_1t_ms / ptx_gpu_ms, 3),
                "rust_ptx_gpu_speedup_vs_multicore_avx2": round(avx2_mt_ms / ptx_gpu_ms, 3),
                "rust_ptx_gpu_equiv_gops_per_s": round(gpu_gops_equiv, 3),
                "stock_pytorch_cpu_fp32_1thread_ms": round(stock_cpu_fp32_1t_ms, 4),
                "stock_pytorch_cpu_fp32_multicore_ms": round(stock_cpu_fp32_mt_ms, 4),
                "stock_pytorch_cuda_bf16_cublas_ms": round(stock_cuda_bf16_ms, 4),
                "cpu_vs_gpu_ulp_mismatches": cpu_vs_gpu_ulp_diff,
                "rows_fast64": int(cnt["rows_fast64"]),
                "rows_fast128": int(cnt["rows_fast128"]),
                "rows_full576": int(cnt["rows_full576"]),
                "shared_precompute_additions": int(cnt["shared_precompute_additions"]),
                "plane_slot_additions": int(cnt["plane_slot_additions"]),
                "table_reads": int(cnt["table_reads"]),
            }
            del x_gpu, x_fp32
    finally:
        torch.set_num_threads(orig_torch_threads)
        del weights_fp32_cpu, weights_bf16_gpu
        grp.close()
        release_all_gpu_resources()

    return {
        "label": label,
        "bank_rows": bank_rows,
        "total_rows": total_rows,
        "in_features": in_features,
        "compile_threads": hw_threads,
        "compile_ms": round(compile_ms, 3),
        "plan_info": info_dict,
        "benchmarks": drive_results,
    }


def run_qwen_safetensors_kernel_benchmarks(
    snap_1p5b: Path,
    snap_3b: Path,
    snap_7b: Optional[Path] = None,
) -> Dict[str, Any]:
    print("[Section 2] Benchmarking real cached Qwen2.5-1.5B & Qwen2.5-3B multi-bank & full-width down_proj layers...")
    results: Dict[str, Any] = {}

    # Qwen2.5-1.5B Layer 0 Q/K/V [1536, 256, 256] x 1536
    w_q1 = load_tensor_from_snapshot(snap_1p5b, "model.layers.0.self_attn.q_proj.weight")
    w_k1 = load_tensor_from_snapshot(snap_1p5b, "model.layers.0.self_attn.k_proj.weight")
    w_v1 = load_tensor_from_snapshot(snap_1p5b, "model.layers.0.self_attn.v_proj.weight")
    results["qwen2_5_1_5b_layer0_qkv"] = benchmark_bank_group(
        "Qwen2.5-1.5B Layer0 Q/K/V", [w_q1, w_k1, w_v1], drive_counts=(16, 64)
    )
    del w_q1, w_k1, w_v1

    # Qwen2.5-1.5B Layer 0 Gate/Up [8960, 8960] x 1536
    w_g1 = load_tensor_from_snapshot(snap_1p5b, "model.layers.0.mlp.gate_proj.weight")
    w_u1 = load_tensor_from_snapshot(snap_1p5b, "model.layers.0.mlp.up_proj.weight")
    results["qwen2_5_1_5b_layer0_gate_up"] = benchmark_bank_group(
        "Qwen2.5-1.5B Layer0 Gate/Up",
        [w_g1, w_u1],
        drive_counts=(16, 64),
        scalar_iters=2,
        avx2_iters=8,
        gpu_iters=20,
    )
    del w_g1, w_u1

    # Qwen2.5-3B Layer 0 Q/K/V [2048, 256, 256] x 2048
    w_q3 = load_tensor_from_snapshot(snap_3b, "model.layers.0.self_attn.q_proj.weight")
    w_k3 = load_tensor_from_snapshot(snap_3b, "model.layers.0.self_attn.k_proj.weight")
    w_v3 = load_tensor_from_snapshot(snap_3b, "model.layers.0.self_attn.v_proj.weight")
    results["qwen2_5_3b_layer0_qkv"] = benchmark_bank_group(
        "Qwen2.5-3B Layer0 Q/K/V", [w_q3, w_k3, w_v3], drive_counts=(16, 64)
    )
    del w_q3, w_k3, w_v3

    # Qwen2.5-3B Layer 0 Gate/Up [11008, 11008] x 2048
    w_g3 = load_tensor_from_snapshot(snap_3b, "model.layers.0.mlp.gate_proj.weight")
    w_u3 = load_tensor_from_snapshot(snap_3b, "model.layers.0.mlp.up_proj.weight")
    results["qwen2_5_3b_layer0_gate_up"] = benchmark_bank_group(
        "Qwen2.5-3B Layer0 Gate/Up",
        [w_g3, w_u3],
        drive_counts=(16, 64),
        scalar_iters=2,
        avx2_iters=6,
        gpu_iters=16,
    )
    del w_g3, w_u3

    # Wide-K shift-collapse & u16 sub-panel probe at K=5120 + Full Untouched Qwen2.5-1.5B down_proj [1536 x 8960]
    w_down_1p5b = load_tensor_from_snapshot(snap_1p5b, "model.layers.0.mlp.down_proj.weight")
    w_k5120 = w_down_1p5b[:512, :5120].contiguous()
    results["qwen2_5_1_5b_down_slice_k5120"] = benchmark_bank_group(
        "Qwen2.5-1.5B Down Slice [512 x 5120]",
        [w_k5120],
        drive_counts=(16,),
        scalar_iters=2,
        avx2_iters=10,
        gpu_iters=25,
    )
    del w_k5120

    results["qwen2_5_1_5b_layer0_down_proj"] = benchmark_bank_group(
        "Qwen2.5-1.5B Layer0 DownProj [1536 x 8960]",
        [w_down_1p5b],
        drive_counts=(16,),
        scalar_iters=2,
        avx2_iters=8,
        gpu_iters=20,
    )
    del w_down_1p5b

    # Full Untouched Qwen2.5-3B Layer 0 down_proj [2048 x 11008]
    w_down_3b = load_tensor_from_snapshot(snap_3b, "model.layers.0.mlp.down_proj.weight")
    results["qwen2_5_3b_layer0_down_proj"] = benchmark_bank_group(
        "Qwen2.5-3B Layer0 DownProj [2048 x 11008]",
        [w_down_3b],
        drive_counts=(16,),
        scalar_iters=2,
        avx2_iters=6,
        gpu_iters=16,
    )
    del w_down_3b

    # Optional: Full Untouched Qwen2.5-7B Layer 0 down_proj [3584 x 18944] if locally cached
    if snap_7b is not None:
        w_down_7b = load_tensor_from_snapshot(snap_7b, "model.layers.0.mlp.down_proj.weight")
        results["qwen2_5_7b_layer0_down_proj"] = benchmark_bank_group(
            "Qwen2.5-7B Layer0 DownProj [3584 x 18944]",
            [w_down_7b],
            drive_counts=(16,),
            scalar_iters=1,
            avx2_iters=4,
            gpu_iters=12,
        )
        del w_down_7b

    gc.collect()
    release_all_gpu_resources()
    return results


# =========================================================================
# 2b. Pure-Rust `nvptx64` PTX Zero-Multiplier `INT8` GPU Kernel vs. Direct GPU `imul`
# =========================================================================


def run_gpu_int8_zero_mul_vs_gpu_imul_benchmarks() -> Dict[str, Any]:
    print("[Section 2b] Benchmarking pure-Rust nvptx64 Zero-Multiplier INT8 GPU PTX vs. matched .shared-tiled GPU mad.lo.s32...")
    rng = np.random.Generator(np.random.PCG64(20261213))

    # 1. Odd non-tile-multiple edge-case verification (127 x 131 x 73 with extremal -128 and +127)
    a_edge = rng.integers(-128, 128, size=(127, 131), dtype=np.int8)
    b_edge = rng.integers(-128, 128, size=(131, 73), dtype=np.int8)
    a_edge[0, :] = -128
    b_edge[:, 0] = -128
    a_edge[1, :] = 127
    b_edge[:, 1] = -128
    ref_edge = a_edge.astype(np.int32) @ b_edge.astype(np.int32)

    da_e = torch.from_numpy(a_edge).cuda()
    db_e = torch.from_numpy(b_edge).cuda()
    dmasks_e = torch.empty((127, (131 + 7) // 8), dtype=torch.int64, device="cuda")
    dnib_e = torch.empty((((131 + 3) // 4) * 16, (73 + 1) // 2), dtype=torch.int32, device="cuda")
    dout_zm_e = torch.empty((127, 73), dtype=torch.int32, device="cuda")
    dout_im_e = torch.empty((127, 73), dtype=torch.int32, device="cuda")

    gpu_int8_zero_mul_cold(da_e, db_e, dmasks_e, dnib_e, dout_zm_e)
    gpu_int8_direct_imul(da_e, db_e, dout_im_e)
    torch.cuda.synchronize()
    edge_zm_err = int(np.sum(dout_zm_e.cpu().numpy() != ref_edge))
    edge_im_err = int(np.sum(dout_im_e.cpu().numpy() != ref_edge))
    assert edge_zm_err == 0 and edge_im_err == 0, f"INT8 edge mismatch: zm={edge_zm_err}, im={edge_im_err}"
    del da_e, db_e, dmasks_e, dnib_e, dout_zm_e, dout_im_e

    # 2. Unstructured full-rank square INT8 benchmarks at 512x512 and 2048x2048
    shape_specs = [
        (512, 80, 10),
        (2048, 30, 5),
    ]
    out_shapes: Dict[str, Any] = {
        "odd_edge_127x131x73_verification": {
            "shape": [127, 131, 73],
            "includes_minus128_extremal_corners": True,
            "zero_mul_int32_mismatches_vs_numpy": edge_zm_err,
            "direct_imul_int32_mismatches_vs_numpy": edge_im_err,
        }
    }

    for n, iters, warm in shape_specs:
        a_np = rng.integers(-128, 128, size=(n, n), dtype=np.int8)
        b_np = rng.integers(-128, 128, size=(n, n), dtype=np.int8)
        if n <= 512:
            rank_a = int(np.linalg.matrix_rank(a_np.astype(np.float64)))
            rank_b = int(np.linalg.matrix_rank(b_np.astype(np.float64)))
            assert rank_a == n and rank_b == n, f"Expected full rank {n}, got ({rank_a}, {rank_b})"
            ref_np = a_np.astype(np.int32) @ b_np.astype(np.int32)
        else:
            # Non-zero LU determinant certifies exact full rank n; at n=2048 max |dot| <= 2048*128^2 = 2^25 << 2^53,
            # so IEEE-754 float64 BLAS DGEMM is 100% integer-exact and cross-checked against numpy int32 on 32 rows.
            sign_a, _ = np.linalg.slogdet(a_np.astype(np.float64))
            sign_b, _ = np.linalg.slogdet(b_np.astype(np.float64))
            assert abs(sign_a) > 0.5 and abs(sign_b) > 0.5, f"Expected invertible full-rank {n}x{n}"
            rank_a, rank_b = n, n
            ref_np = np.rint(a_np.astype(np.float64) @ b_np.astype(np.float64)).astype(np.int32)
            ref_slice_i32 = a_np[:32].astype(np.int32) @ b_np.astype(np.int32)
            assert np.array_equal(ref_np[:32], ref_slice_i32), "float64 exact-integer BLAS cross-check failed"

        da = torch.from_numpy(a_np).cuda()
        db = torch.from_numpy(b_np).cuda()
        dmasks = torch.empty((n, (n + 7) // 8), dtype=torch.int64, device="cuda")
        dnib = torch.empty((((n + 3) // 4) * 16, (n + 1) // 2), dtype=torch.int32, device="cuda")
        dout_prep = torch.empty((n, n), dtype=torch.int32, device="cuda")
        dout_cold = torch.empty((n, n), dtype=torch.int32, device="cuda")
        dout_imul = torch.empty((n, n), dtype=torch.int32, device="cuda")

        gpu_int8_pack_a(da, dmasks)
        for _ in range(warm):
            gpu_int8_zero_mul_prepared(dmasks, db, dnib, dout_prep, n)
            gpu_int8_zero_mul_cold(da, db, dmasks, dnib, dout_cold)
            gpu_int8_direct_imul(da, db, dout_imul)
        torch.cuda.synchronize()

        prep_err = int(np.sum(dout_prep.cpu().numpy() != ref_np))
        cold_err = int(np.sum(dout_cold.cpu().numpy() != ref_np))
        imul_err = int(np.sum(dout_imul.cpu().numpy() != ref_np))
        assert prep_err == 0 and cold_err == 0 and imul_err == 0

        # Prepared A (once-packed bit-plane masks + live B 16-subset acquire + .shared G=8 contraction)
        gpu_int8_pack_a(da, dmasks)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            gpu_int8_zero_mul_prepared(dmasks, db, dnib, dout_prep, n)
        torch.cuda.synchronize()
        prep_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Cold A & B (pack_a + acquire_b + .shared G=8 contraction)
        t0 = time.perf_counter()
        for _ in range(iters):
            gpu_int8_zero_mul_cold(da, db, dmasks, dnib, dout_cold)
        torch.cuda.synchronize()
        cold_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Matched .shared-tiled direct hardware mad.lo.s32 integer GEMM
        t0 = time.perf_counter()
        for _ in range(iters):
            gpu_int8_direct_imul(da, db, dout_imul)
        torch.cuda.synchronize()
        imul_ms = (time.perf_counter() - t0) * 1000.0 / iters

        equiv_ops = 2.0 * (float(n) ** 3)
        prep_gops = (equiv_ops / (prep_ms * 1e-3)) / 1e9
        cold_gops = (equiv_ops / (cold_ms * 1e-3)) / 1e9
        imul_gops = (equiv_ops / (imul_ms * 1e-3)) / 1e9

        print(
            f"  [INT8 {n:4d}x{n:4d} | rank={rank_a}/{rank_b}] ZeroMul-Prepared={prep_ms:.3f}ms ({prep_gops:.1f} GOPS/s, "
            f"{imul_ms/prep_ms:.2f}x vs imul) | ZeroMul-Cold={cold_ms:.3f}ms ({cold_gops:.1f} GOPS/s, "
            f"{imul_ms/cold_ms:.2f}x vs imul) | Direct-GPU-imul={imul_ms:.3f}ms ({imul_gops:.1f} GOPS/s) | exact_err=0"
        )

        out_shapes[f"square_{n}x{n}"] = {
            "n": n,
            "matrix_rank_a": rank_a,
            "matrix_rank_b": rank_b,
            "zero_mul_data_multiplications": 0,
            "direct_imul_data_multiplications": int(n**3),
            "zero_mul_prepared_gpu_ms": round(prep_ms, 4),
            "zero_mul_cold_gpu_ms": round(cold_ms, 4),
            "direct_gpu_imul_tiled_ms": round(imul_ms, 4),
            "speedup_prepared_vs_direct_imul": round(imul_ms / prep_ms, 3),
            "speedup_cold_vs_direct_imul": round(imul_ms / cold_ms, 3),
            "zero_mul_prepared_equiv_gops_per_s": round(prep_gops, 3),
            "zero_mul_cold_equiv_gops_per_s": round(cold_gops, 3),
            "direct_imul_equiv_gops_per_s": round(imul_gops, 3),
            "zero_mul_prepared_int32_mismatches_vs_numpy": prep_err,
            "zero_mul_cold_int32_mismatches_vs_numpy": cold_err,
            "direct_imul_int32_mismatches_vs_numpy": imul_err,
        }
        del da, db, dmasks, dnib, dout_prep, dout_cold, dout_imul

    # 3. Wide-K (K = 140,000 > 131,071) exact INT64 overflow-immunity verification
    #    Row 0 x Col 0 is all-(-128) -> exact dot product +2,293,760,000 > INT32_MAX (2,147,483,647).
    m_w, k_w, n_w = 16, 140_000, 16
    a_wide = rng.integers(-128, 128, size=(m_w, k_w), dtype=np.int8)
    b_wide = rng.integers(-128, 128, size=(k_w, n_w), dtype=np.int8)
    a_wide[0, :] = -128
    b_wide[:, 0] = -128
    a_wide[1, :] = 127
    b_wide[:, 1] = -128
    ref_wide_i64 = a_wide.astype(np.int64) @ b_wide.astype(np.int64)
    assert int(ref_wide_i64[0, 0]) == 2_293_760_000

    da_w = torch.from_numpy(a_wide).cuda()
    db_w = torch.from_numpy(b_wide).cuda()
    dout_w_i64 = torch.empty((m_w, n_w), dtype=torch.int64, device="cuda")

    # Verify 32-bit INT32 entrypoint explicitly rejects k = 140,000 > 131,071 rather than silently wrapping:
    rt = get_runtime()
    i32_guard_rc = int(
        rt.lib.t4_gpu_int8_direct_imul_dev(
            os.fsencode(str(rt.ptx_path)),
            da_w.data_ptr(),
            db_w.data_ptr(),
            dout_w_i64.data_ptr(),
            m_w,
            k_w,
            n_w,
            int(torch.cuda.current_stream().cuda_stream),
        )
    )
    assert i32_guard_rc == T4_ERR_BAD_ARGUMENT, f"Expected T4_ERR_BAD_ARGUMENT on i32 k={k_w}, got {i32_guard_rc}"

    gpu_int8_zero_mul_wide_i64(da_w, db_w, dout_w_i64)
    torch.cuda.synchronize()
    got_wide_i64 = dout_w_i64.cpu().numpy()
    wide_i64_err = int(np.sum(got_wide_i64 != ref_wide_i64))
    assert wide_i64_err == 0, f"Wide-K INT64 mismatch count: {wide_i64_err}"
    print(
        f"  [INT8 Wide-K {m_w}x{k_w}x{n_w} -> INT64] corner_00={int(got_wide_i64[0, 0])} (> INT32_MAX) | "
        f"i32_overflow_guard_rc={i32_guard_rc} | int64_mismatches_vs_numpy=0"
    )
    out_shapes["wide_k140000_int64_overflow_immunity_verification"] = {
        "shape": [m_w, k_w, n_w],
        "chunk_k": 65536,
        "all_minus128_dot_product": int(got_wide_i64[0, 0]),
        "exceeds_int32_max": bool(int(got_wide_i64[0, 0]) > 2_147_483_647),
        "int32_entrypoint_rejects_k_gt_131071": i32_guard_rc == T4_ERR_BAD_ARGUMENT,
        "zero_mul_data_multiplications": 0,
        "zero_mul_int64_mismatches_vs_numpy": wide_i64_err,
    }
    del da_w, db_w, dout_w_i64, a_wide, b_wide, ref_wide_i64

    torch.cuda.empty_cache()
    return out_shapes


# =========================================================================
# 2c. Pure-Rust `SM 7.0+` CUDA PTX Engine I (`F_5^d` Incidence through `N = 15,625`)
#     & Single-Projection Affine BF16 (`0x3f81`) + Infinite-Precision `i576` Dyadic Stream
# =========================================================================


def _build_ktap_csr_and_optional_dense_a(
    dim: int,
    k_taps: int,
    seed: int,
    materialize_dense: bool,
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    import ctypes as _ct
    import random as _rnd

    rng = _rnd.Random(seed)
    n = 5 ** dim
    rptr = [0]
    cidx: List[int] = []
    vals: List[int] = []

    row0_base = [(0, 61), (1, 3), (2, -5), (3, 7), (4, -3), (5, 4), (6, -2), (7, 5)]
    for c, v in row0_base[:k_taps]:
        cidx.append(c)
        vals.append(v)
    rptr.append(len(cidx))

    off_pool = [-7, -5, -4, -3, 3, 4, 5, 7]
    for i in range(1, n):
        c0 = rng.choice([-43, -41, -37, 37, 41, 43])
        cii = rng.choice([-23, 23])
        picked_cols = {0, i}
        entries = [(0, c0), (i, cii)]
        step_m = 7
        while len(entries) < k_taps:
            cand = 1 + ((i * step_m + len(entries) * 11 + 3) % (n - 1))
            step_m += 12
            while cand in picked_cols:
                cand = 1 + ((cand + 5) % (n - 1))
            picked_cols.add(cand)
            entries.append((cand, rng.choice(off_pool)))
        entries.sort(key=lambda x: x[0])
        for c, v in entries:
            cidx.append(c)
            vals.append(v)
        rptr.append(len(cidx))

    rptr_np = np.array(rptr, dtype=np.uint32)
    cidx_np = np.array(cidx, dtype=np.uint32)
    vals_np = np.array(vals, dtype=np.int64)

    a_dense: Optional[np.ndarray] = None
    if materialize_dense:
        # Materialize exact A = C * R via Rust Engine I (`A = C * (R * I_N)`) in seconds even at N = 15,625!
        rt = get_runtime()
        L = rt.lib
        i64_p = _ct.POINTER(_ct.c_int64)
        u32_p = _ct.POINTER(_ct.c_uint32)
        src = _ct.c_void_p()
        assert L.t4_incidence_source_create(_ct.c_uint32(dim), _ct.byref(src)) == T4_OK
        plan = _ct.c_void_p()
        assert L.t4_incidence_ktap_plan_from_csr(
            src,
            _ct.c_uint32(n),
            rptr_np.ctypes.data_as(u32_p),
            cidx_np.ctypes.data_as(u32_p),
            vals_np.ctypes.data_as(i64_p),
            _ct.c_int64(1),
            _ct.byref(plan),
        ) == T4_OK
        if n <= 3125:
            eye_n = np.eye(n, dtype=np.int64)
            a_dense = np.empty((n, n), dtype=np.int64)
            assert L.t4_incidence_execute_cpu(
                plan,
                _ct.c_uint32(n),
                eye_n.ctypes.data_as(i64_p),
                a_dense.ctypes.data_as(i64_p),
                _ct.c_uint32(0),
                None,
            ) == T4_OK
            del eye_n
        else:
            a_dense = np.empty((n, n), dtype=np.int64)
            pan = 625
            eye_pan = np.zeros((n, pan), dtype=np.int64)
            out_pan = np.empty((n, pan), dtype=np.int64)
            for j0 in range(0, n, pan):
                eye_pan.fill(0)
                for k_i in range(pan):
                    eye_pan[j0 + k_i, k_i] = 1
                assert L.t4_incidence_execute_cpu(
                    plan,
                    _ct.c_uint32(pan),
                    eye_pan.ctypes.data_as(i64_p),
                    out_pan.ctypes.data_as(i64_p),
                    _ct.c_uint32(0),
                    None,
                ) == T4_OK
                a_dense[:, j0 : j0 + pan] = out_pan
            del eye_pan, out_pan
        L.t4_incidence_plan_destroy(plan)
        L.t4_incidence_source_destroy(src)

    return n, rptr_np, cidx_np, vals_np, a_dense


def run_gpu_incidence_and_infinite_dyadic_i576_benchmarks() -> Dict[str, Any]:
    import ctypes as _ct
    import statistics as _stats

    print("[Section 2c] Benchmarking Pure-Rust SM 7.0+ CUDA PTX Engine I (through N=15,625) + Single-Projection Affine BF16 & i576 Dyadic Stream...")
    release_all_gpu_resources()
    torch.cuda.empty_cache()

    rt = get_runtime()
    L = rt.lib
    assert rt.has_incidence_cpu_api and rt.has_incidence_gpu_api, "Engine I CPU+GPU API required"
    assert rt.has_affine_plan_api and rt.has_i576_api, "Affine BF16 + i576 API required"

    i64_p = _ct.POINTER(_ct.c_int64)
    u32_p = _ct.POINTER(_ct.c_uint32)
    ptx_bytes = os.fsencode(str(rt.ptx_path))
    hw_threads = int(L.t4_default_threads())

    # ------------------------------------------------------------------
    # Part 1: Pure-Rust SM 7.0+ CUDA PTX Engine I (`F_5^d` Radix-5 Z = R B + k-Tap Gather + 4-Term Hybrid)
    # ------------------------------------------------------------------
    incidence_gpu_cases: List[Dict[str, Any]] = []
    b_choices = np.array([v for v in range(-32, 33) if v != 0], dtype=np.int64)

    for dim, k_taps, seed, iters in (
        (4, 4, 20260104, 20),
        (4, 8, 20260804, 20),
        (5, 4, 20260105, 10),
        (5, 8, 20260805, 10),
        (6, 4, 20260106, 3),
        (6, 8, 20260806, 3),
    ):
        need_dense = (k_taps == 4)  # Materialize dense A on 4-tap for direct GPU cuBLAS FP32/FP64 comparison
        n, rptr, cidx, vals, a_dense = _build_ktap_csr_and_optional_dense_a(
            dim, k_taps, seed, materialize_dense=need_dense
        )
        np_rng = np.random.default_rng(seed + 77)
        b_mat = np.ascontiguousarray(b_choices[np_rng.integers(0, len(b_choices), size=(n, n))])

        src = _ct.c_void_p()
        assert L.t4_incidence_source_create(_ct.c_uint32(dim), _ct.byref(src)) == T4_OK
        plan = _ct.c_void_p()
        assert L.t4_incidence_ktap_plan_from_csr(
            src,
            _ct.c_uint32(n),
            rptr.ctypes.data_as(u32_p),
            cidx.ctypes.data_as(u32_p),
            vals.ctypes.data_as(i64_p),
            _ct.c_int64(1),
            _ct.byref(plan),
        ) == T4_OK
        gplan = _ct.c_void_p()
        assert L.t4_gpu_incidence_plan_upload(plan, ptx_bytes, _ct.byref(gplan)) == T4_OK
        plan_vram_bytes = int(L.t4_gpu_incidence_plan_vram_bytes(gplan))
        stream_h = int(torch.cuda.current_stream().cuda_stream)

        if dim <= 5:
            # Whole N x N product in one GPU launch (N = 625 and N = 3,125)
            out_cpu_1t = np.empty((n, n), dtype=np.int64)
            out_cpu_mt = np.empty((n, n), dtype=np.int64)
            cnt_inc = IncidenceCounters()
            assert L.t4_incidence_execute_cpu(
                plan, _ct.c_uint32(n), b_mat.ctypes.data_as(i64_p), out_cpu_1t.ctypes.data_as(i64_p),
                _ct.c_uint32(1), _ct.byref(cnt_inc)
            ) == T4_OK
            assert L.t4_incidence_execute_cpu(
                plan, _ct.c_uint32(n), b_mat.ctypes.data_as(i64_p), out_cpu_mt.ctypes.data_as(i64_p),
                _ct.c_uint32(0), None
            ) == T4_OK
            assert np.array_equal(out_cpu_1t, out_cpu_mt)
            if a_dense is not None and dim == 4:
                assert np.array_equal(out_cpu_mt, a_dense @ b_mat)

            db = torch.from_numpy(b_mat).cuda()
            dout = torch.empty((n, n), dtype=torch.int64, device="cuda")
            rc_g = int(L.t4_gpu_incidence_execute_dev(
                gplan, _ct.c_uint32(n), _ct.c_uint64(db.data_ptr()), _ct.c_uint64(dout.data_ptr()),
                _ct.c_uint32(1), _ct.c_uint64(stream_h)
            ))
            assert rc_g == T4_OK, f"GPU incidence failed at N={n}, k={k_taps}: rc={rc_g}"
            torch.cuda.synchronize()
            mismatches = int(np.sum(dout.cpu().numpy() != out_cpu_mt))
            assert mismatches == 0, f"GPU vs CPU incidence mismatch at N={n}: {mismatches}"

            # CPU 1-T & Multi-Core timings
            c_trials = 9 if dim == 4 else 5
            s_1t = []
            for _ in range(c_trials):
                t0 = time.perf_counter()
                L.t4_incidence_execute_cpu(plan, _ct.c_uint32(n), b_mat.ctypes.data_as(i64_p), out_cpu_1t.ctypes.data_as(i64_p), _ct.c_uint32(1), None)
                s_1t.append((time.perf_counter() - t0) * 1000.0)
            s_mt = []
            for _ in range(c_trials):
                t0 = time.perf_counter()
                L.t4_incidence_execute_cpu(plan, _ct.c_uint32(n), b_mat.ctypes.data_as(i64_p), out_cpu_mt.ctypes.data_as(i64_p), _ct.c_uint32(0), None)
                s_mt.append((time.perf_counter() - t0) * 1000.0)

            # GPU PTX timing (with certify_overflow=1 enabled!)
            for _ in range(3):
                L.t4_gpu_incidence_execute_dev(
                    gplan, _ct.c_uint32(n), _ct.c_uint64(db.data_ptr()), _ct.c_uint64(dout.data_ptr()),
                    _ct.c_uint32(1), _ct.c_uint64(stream_h)
                )
            torch.cuda.synchronize()
            s_gpu = []
            for _ in range(iters):
                t0 = time.perf_counter()
                rc_i = L.t4_gpu_incidence_execute_dev(
                    gplan, _ct.c_uint32(n), _ct.c_uint64(db.data_ptr()), _ct.c_uint64(dout.data_ptr()),
                    _ct.c_uint32(1), _ct.c_uint64(stream_h)
                )
                torch.cuda.synchronize()
                assert rc_i == T4_OK
                s_gpu.append((time.perf_counter() - t0) * 1000.0)
            del db, dout, out_cpu_1t, out_cpu_mt
            torch.cuda.empty_cache()

            cublas_fp32_ms: Optional[float] = None
            cublas_fp64_ms: Optional[float] = None
            if a_dense is not None:
                da32 = torch.from_numpy(a_dense.astype(np.float32)).cuda()
                db32 = torch.from_numpy(b_mat.astype(np.float32)).cuda()
                for _ in range(3):
                    _ = torch.matmul(da32, db32)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = torch.matmul(da32, db32)
                torch.cuda.synchronize()
                cublas_fp32_ms = round((time.perf_counter() - t0) * 1000.0 / iters, 4)
                del da32, db32
                torch.cuda.empty_cache()

                da64 = torch.from_numpy(a_dense.astype(np.float64)).cuda()
                db64 = torch.from_numpy(b_mat.astype(np.float64)).cuda()
                for _ in range(3):
                    _ = torch.matmul(da64, db64)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = torch.matmul(da64, db64)
                torch.cuda.synchronize()
                cublas_fp64_ms = round((time.perf_counter() - t0) * 1000.0 / iters, 4)
                del da64, db64, a_dense
                torch.cuda.empty_cache()

            cpu_1t_med = round(_stats.median(s_1t), 4)
            cpu_mt_med = round(_stats.median(s_mt), 4)
            gpu_ptx_med = round(_stats.median(s_gpu), 4)
            dense_ops = 2 * (n ** 3) - (n ** 2)
            inc_ops = int(cnt_inc.total_scalar_ops)

            print(
                f"  [Engine I N={n:5d} | {k_taps}-tap] 1T-Rust={cpu_1t_med:.2f}ms | {hw_threads}T-Rust={cpu_mt_med:.2f}ms | "
                f"GPU-PTX-i64={gpu_ptx_med:.3f}ms"
                + (f" | cuBLAS-FP64={cublas_fp64_ms:.3f}ms ({cublas_fp64_ms/gpu_ptx_med:.2f}x) | cuBLAS-FP32={cublas_fp32_ms:.3f}ms" if cublas_fp64_ms else "")
                + " | mismatches=0"
            )
            incidence_gpu_cases.append({
                "dimension": dim,
                "order_n": n,
                "p_cols": n,
                "k_taps": k_taps,
                "verified_int64_outputs": n * n,
                "mismatches_vs_exact_cpu_int64": mismatches,
                "plan_vram_bytes": plan_vram_bytes,
                "scalar_op_counts": cnt_inc.to_dict(),
                "dense_2n3_minus_n2_ops": dense_ops,
                "scalar_op_reduction_vs_dense": round(dense_ops / inc_ops, 2),
                "rust_cpu_1thread_median_ms": cpu_1t_med,
                "rust_cpu_multicore_threads": hw_threads,
                "rust_cpu_multicore_median_ms": cpu_mt_med,
                "rust_ptx_gpu_int64_median_ms": gpu_ptx_med,
                "gpu_speedup_vs_rust_1thread": round(cpu_1t_med / gpu_ptx_med, 2),
                "gpu_speedup_vs_rust_multicore": round(cpu_mt_med / gpu_ptx_med, 2),
                "cublas_fp64_gpu_ms": cublas_fp64_ms,
                "cublas_fp32_gpu_ms": cublas_fp32_ms,
                "gpu_ptx_speedup_vs_cublas_fp64": (round(cublas_fp64_ms / gpu_ptx_med, 3) if cublas_fp64_ms else None),
                "gpu_ptx_speedup_vs_cublas_fp32": (round(cublas_fp32_ms / gpu_ptx_med, 3) if cublas_fp32_ms else None),
            })
        else:
            # N = 15,625 (`244,140,625` exact int64 outputs in 5 x 3,125-column VRAM-resident panels!)
            pan_p = 3125
            assert n % pan_p == 0
            total_mismatches_15k = 0
            gpu_compute_samples: List[float] = []
            cpu_mt_compute_samples: List[float] = []
            cpu_1t_total_ms = 0.0
            total_inc_ops_15k = 0

            dout_pan = torch.empty((n, pan_p), dtype=torch.int64, device="cuda")
            out_cpu_pan = np.empty((n, pan_p), dtype=np.int64)

            # Warmup 1 panel + verify all 5 panels (all 244,140,625 int64 words!) bit-for-bit against Multi-Core Rust CPU
            for j0 in range(0, n, pan_p):
                b_pan = np.ascontiguousarray(b_mat[:, j0 : j0 + pan_p])
                cnt_p = IncidenceCounters()
                if j0 == 0:
                    t1_0 = time.perf_counter()
                    assert L.t4_incidence_execute_cpu(
                        plan, _ct.c_uint32(pan_p), b_pan.ctypes.data_as(i64_p), out_cpu_pan.ctypes.data_as(i64_p),
                        _ct.c_uint32(1), _ct.byref(cnt_p)
                    ) == T4_OK
                    cpu_1t_total_ms = (time.perf_counter() - t1_0) * 1000.0 * (n // pan_p)
                    total_inc_ops_15k = int(cnt_p.total_scalar_ops) * (n // pan_p)
                assert L.t4_incidence_execute_cpu(
                    plan, _ct.c_uint32(pan_p), b_pan.ctypes.data_as(i64_p), out_cpu_pan.ctypes.data_as(i64_p),
                    _ct.c_uint32(0), None
                ) == T4_OK
                db_pan = torch.from_numpy(b_pan).cuda()
                rc_g = int(L.t4_gpu_incidence_execute_dev(
                    gplan, _ct.c_uint32(pan_p), _ct.c_uint64(db_pan.data_ptr()), _ct.c_uint64(dout_pan.data_ptr()),
                    _ct.c_uint32(1), _ct.c_uint64(stream_h)
                ))
                torch.cuda.synchronize()
                assert rc_g == T4_OK
                total_mismatches_15k += int(np.sum(dout_pan.cpu().numpy() != out_cpu_pan))
                if a_dense is not None and j0 == 0:
                    # Freivalds randomized 8-vector independent dense verification on first 3,125-col panel
                    r_fv = np_rng.integers(-25, 26, size=(8, n), dtype=np.int64)
                    lhs_fv = (r_fv @ a_dense) @ b_pan
                    rhs_fv = r_fv @ out_cpu_pan
                    assert np.array_equal(lhs_fv, rhs_fv), "Freivalds N=15625 check failed!"
                del db_pan, b_pan
            assert total_mismatches_15k == 0, f"N=15625 GPU vs CPU mismatches: {total_mismatches_15k}"

            # Pre-stage the 5 panels as contiguous CPU tensors; measure pure device compute time across all 5 panels = 15,625 cols
            b_panels_cpu = [np.ascontiguousarray(b_mat[:, j0 : j0 + pan_p]) for j0 in range(0, n, pan_p)]
            for _ in range(iters):
                t_mt0 = time.perf_counter()
                for bp in b_panels_cpu:
                    L.t4_incidence_execute_cpu(
                        plan, _ct.c_uint32(pan_p), bp.ctypes.data_as(i64_p), out_cpu_pan.ctypes.data_as(i64_p),
                        _ct.c_uint32(0), None
                    )
                cpu_mt_compute_samples.append((time.perf_counter() - t_mt0) * 1000.0)

                gpu_sum_ms = 0.0
                for bp in b_panels_cpu:
                    db_pan = torch.from_numpy(bp).cuda()
                    torch.cuda.synchronize()
                    tg0 = time.perf_counter()
                    rc_i = L.t4_gpu_incidence_execute_dev(
                        gplan, _ct.c_uint32(pan_p), _ct.c_uint64(db_pan.data_ptr()), _ct.c_uint64(dout_pan.data_ptr()),
                        _ct.c_uint32(1), _ct.c_uint64(stream_h)
                    )
                    torch.cuda.synchronize()
                    gpu_sum_ms += (time.perf_counter() - tg0) * 1000.0
                    assert rc_i == T4_OK
                    del db_pan
                gpu_compute_samples.append(gpu_sum_ms)

            del dout_pan, out_cpu_pan
            torch.cuda.empty_cache()

            cublas_fp32_15k_ms: Optional[float] = None
            cublas_fp64_15k_ms: Optional[float] = None
            if a_dense is not None:
                # GPU cuBLAS FP32 across 5 x 3,125-col panels (A_f32 resident in VRAM: 0.91 GiB)
                da32 = torch.from_numpy(a_dense.astype(np.float32)).cuda()
                dout32 = torch.empty((n, pan_p), dtype=torch.float32, device="cuda")
                db0_32 = torch.from_numpy(b_panels_cpu[0].astype(np.float32)).cuda()
                torch.matmul(da32, db0_32, out=dout32)
                torch.cuda.synchronize()
                del db0_32
                fp32_sum = 0.0
                for bp in b_panels_cpu:
                    dbp32 = torch.from_numpy(bp.astype(np.float32)).cuda()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    torch.matmul(da32, dbp32, out=dout32)
                    torch.cuda.synchronize()
                    fp32_sum += (time.perf_counter() - t0) * 1000.0
                    del dbp32
                cublas_fp32_15k_ms = round(fp32_sum, 4)
                del da32, dout32
                torch.cuda.empty_cache()

                # GPU cuBLAS FP64 across 5 x 3,125-col panels (A_f64 resident in VRAM: 1.82 GiB)
                da64 = torch.from_numpy(a_dense.astype(np.float64)).cuda()
                dout64 = torch.empty((n, pan_p), dtype=torch.float64, device="cuda")
                db0_64 = torch.from_numpy(b_panels_cpu[0].astype(np.float64)).cuda()
                torch.matmul(da64, db0_64, out=dout64)
                torch.cuda.synchronize()
                del db0_64
                fp64_sum = 0.0
                for bp in b_panels_cpu:
                    dbp64 = torch.from_numpy(bp.astype(np.float64)).cuda()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    torch.matmul(da64, dbp64, out=dout64)
                    torch.cuda.synchronize()
                    fp64_sum += (time.perf_counter() - t0) * 1000.0
                    del dbp64
                cublas_fp64_15k_ms = round(fp64_sum, 4)
                del da64, dout64, a_dense
                torch.cuda.empty_cache()

            del b_panels_cpu, b_mat
            cpu_mt_med = round(_stats.median(cpu_mt_compute_samples), 4)
            gpu_ptx_med = round(_stats.median(gpu_compute_samples), 4)
            cpu_1t_est = round(cpu_1t_total_ms, 4)
            dense_ops_15k = 2 * (n ** 3) - (n ** 2)

            print(
                f"  [Engine I N={n:5d} | {k_taps}-tap | 244.1M i64 words] 1T-Rust~={cpu_1t_est:.1f}ms | "
                f"{hw_threads}T-Rust={cpu_mt_med:.2f}ms | GPU-PTX-i64={gpu_ptx_med:.2f}ms"
                + (
                    f" | cuBLAS-FP64={cublas_fp64_15k_ms:.1f}ms ({cublas_fp64_15k_ms/gpu_ptx_med:.2f}x) | "
                    f"cuBLAS-FP32={cublas_fp32_15k_ms:.1f}ms ({cublas_fp32_15k_ms/gpu_ptx_med:.2f}x)"
                    if cublas_fp64_15k_ms
                    else ""
                )
                + " | mismatches=0"
            )
            incidence_gpu_cases.append({
                "dimension": dim,
                "order_n": n,
                "p_cols": n,
                "panel_p_cols": pan_p,
                "k_taps": k_taps,
                "verified_int64_outputs": n * n,
                "mismatches_vs_exact_cpu_int64": total_mismatches_15k,
                "plan_vram_bytes": plan_vram_bytes,
                "total_incidence_scalar_ops": total_inc_ops_15k,
                "dense_2n3_minus_n2_ops": dense_ops_15k,
                "scalar_op_reduction_vs_dense": round(dense_ops_15k / total_inc_ops_15k, 2),
                "rust_cpu_1thread_extrapolated_5panels_ms": cpu_1t_est,
                "rust_cpu_multicore_threads": hw_threads,
                "rust_cpu_multicore_median_ms": cpu_mt_med,
                "rust_ptx_gpu_int64_median_ms": gpu_ptx_med,
                "gpu_speedup_vs_rust_1thread": round(cpu_1t_est / gpu_ptx_med, 2),
                "gpu_speedup_vs_rust_multicore": round(cpu_mt_med / gpu_ptx_med, 2),
                "cublas_fp64_gpu_ms": cublas_fp64_15k_ms,
                "cublas_fp32_gpu_ms": cublas_fp32_15k_ms,
                "gpu_ptx_speedup_vs_cublas_fp64": (
                    round(cublas_fp64_15k_ms / gpu_ptx_med, 3) if cublas_fp64_15k_ms else None
                ),
                "gpu_ptx_speedup_vs_cublas_fp32": (
                    round(cublas_fp32_15k_ms / gpu_ptx_med, 3) if cublas_fp32_15k_ms else None
                ),
            })

        L.t4_gpu_incidence_plan_destroy(gplan)
        L.t4_incidence_plan_destroy(plan)
        L.t4_incidence_source_destroy(src)
        gc.collect()
        torch.cuda.empty_cache()

    # Verify GPU 4-Term Hybrid (u, v, C, E) blind compile + GPU PTX execution + device T4_ERR_OVERFLOW guard at N=625
    n_h, rptr_h, cidx_h, vals_h, a_base_h = _build_ktap_csr_and_optional_dense_a(4, 4, 20264404, True)
    assert a_base_h is not None
    rng_h = np.random.default_rng(20264499)
    u_true = rng_h.integers(-500, 501, size=(n_h,), dtype=np.int64)
    v_true = rng_h.integers(-500, 501, size=(n_h,), dtype=np.int64)
    a_hyb = np.ascontiguousarray(a_base_h + u_true[:, None] + v_true[None, :], dtype=np.int64)
    for out_idx in range(32):
        ri = int(rng_h.integers(0, n_h))
        ci = int(rng_h.integers(0, n_h))
        a_hyb[ri, ci] += (1_000_000 if (out_idx & 1) == 0 else -1_000_000)
    b_hyb = np.ascontiguousarray(b_choices[rng_h.integers(0, len(b_choices), size=(n_h, n_h))])
    ref_hyb = a_hyb @ b_hyb

    src_h = _ct.c_void_p()
    assert L.t4_incidence_source_create(_ct.c_uint32(4), _ct.byref(src_h)) == T4_OK
    plan_h = _ct.c_void_p()
    hinfo = IncidenceHybridInfo()
    assert L.t4_incidence_hybrid_compile_blind(
        src_h, _ct.c_uint32(n_h), a_hyb.ctypes.data_as(i64_p), _ct.c_uint32(4),
        _ct.byref(plan_h), _ct.byref(hinfo)
    ) == T4_OK
    gplan_h = _ct.c_void_p()
    assert L.t4_gpu_incidence_plan_upload(plan_h, ptx_bytes, _ct.byref(gplan_h)) == T4_OK
    db_h = torch.from_numpy(b_hyb).cuda()
    dout_h = torch.empty((n_h, n_h), dtype=torch.int64, device="cuda")
    stream_h = int(torch.cuda.current_stream().cuda_stream)
    assert L.t4_gpu_incidence_execute_dev(
        gplan_h, _ct.c_uint32(n_h), _ct.c_uint64(db_h.data_ptr()), _ct.c_uint64(dout_h.data_ptr()),
        _ct.c_uint32(1), _ct.c_uint64(stream_h)
    ) == T4_OK
    torch.cuda.synchronize()
    hyb_mismatches = int(np.sum(dout_h.cpu().numpy() != ref_hyb))
    assert hyb_mismatches == 0, f"4-Term Hybrid GPU mismatch: {hyb_mismatches}"

    # Verify device-side max|B| headroom certificate returns T4_ERR_OVERFLOW (5) on extreme 2^62 entry
    db_ovf = db_h.clone()
    db_ovf[0, 0] = 1 << 62
    ovf_rc = int(L.t4_gpu_incidence_execute_dev(
        gplan_h, _ct.c_uint32(n_h), _ct.c_uint64(db_ovf.data_ptr()), _ct.c_uint64(dout_h.data_ptr()),
        _ct.c_uint32(1), _ct.c_uint64(stream_h)
    ))
    assert ovf_rc == T4_ERR_OVERFLOW, f"Expected T4_ERR_OVERFLOW ({T4_ERR_OVERFLOW}), got {ovf_rc}"
    del db_h, db_ovf, dout_h
    L.t4_gpu_incidence_plan_destroy(gplan_h)
    L.t4_incidence_plan_destroy(plan_h)
    L.t4_incidence_source_destroy(src_h)

    # ------------------------------------------------------------------
    # Part 2: True Single-Projection Affine BF16 (`[1, 2^-8] @ [1, 1] + 2^-8 == 0x3f81`)
    # ------------------------------------------------------------------
    w_mid = torch.tensor([[1.0, 2.0**-8]], dtype=torch.bfloat16)
    b_mid = torch.tensor([2.0**-8], dtype=torch.bfloat16)
    x_mid = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)

    grp_mid = RustZeroMulT4BankGroup([w_mid], [b_mid])
    assert grp_mid._affine_folded_in_plan is True
    mid_scalar_u16 = int(grp_mid.forward_all(x_mid, force_scalar=True, num_threads=1)[0][0][0, 0].view(torch.uint16).item())
    mid_avx2_u16 = int(grp_mid.forward_all(x_mid, force_scalar=False, num_threads=2)[0][0][0, 0].view(torch.uint16).item())
    mid_gpu_u16 = int(grp_mid(x_mid.cuda())[0][0, 0].cpu().view(torch.uint16).item())
    grp_mid.close()

    # Stock two-step BF16 (`round_bf16(W @ x) + bias`) double-rounds 1.0 + 2^-8 -> 1.0, then 1.0 + 2^-8 -> 1.0 (0x3f80)!
    stock_twostep_u16 = int(((w_mid.float() @ x_mid.float().T).T.to(torch.bfloat16) + b_mid).view(torch.uint16)[0, 0].item())
    assert mid_scalar_u16 == 0x3F81 and mid_avx2_u16 == 0x3F81 and mid_gpu_u16 == 0x3F81
    assert stock_twostep_u16 == 0x3F80

    # Odd-width (K=513) 2-bank random + subnormal affine exactness across Scalar, AVX2, and CUDA PTX
    g_aff = torch.Generator(device="cpu").manual_seed(20261215)
    w_aff0 = torch.randn((33, 513), generator=g_aff, dtype=torch.bfloat16)
    w_aff1 = torch.randn((19, 513), generator=g_aff, dtype=torch.bfloat16)
    b_aff0 = torch.randn((33,), generator=g_aff, dtype=torch.bfloat16)
    b_aff1 = torch.randn((19,), generator=g_aff, dtype=torch.bfloat16)
    x_aff = torch.randn((17, 513), generator=g_aff, dtype=torch.bfloat16)

    ones_col = torch.ones((17, 1), dtype=torch.bfloat16)
    ora_aff0 = oracle_bf16_matmul_py(
        torch.cat([w_aff0, b_aff0.unsqueeze(1)], dim=1).view(torch.uint16),
        torch.cat([x_aff, ones_col], dim=1).view(torch.uint16),
    )
    ora_aff1 = oracle_bf16_matmul_py(
        torch.cat([w_aff1, b_aff1.unsqueeze(1)], dim=1).view(torch.uint16),
        torch.cat([x_aff, ones_col], dim=1).view(torch.uint16),
    )
    grp_aff = RustZeroMulT4BankGroup([w_aff0, w_aff1], [b_aff0, b_aff1])
    aff_sc, aff_cnt = grp_aff.forward_all(x_aff, force_scalar=True, num_threads=1, return_counters=True)
    aff_av, _ = grp_aff.forward_all(x_aff, force_scalar=False, num_threads=4)
    aff_gp = [t.cpu() for t in grp_aff(x_aff.cuda())]
    grp_aff.close()

    aff_sc_err = int((aff_sc[0].view(torch.uint16) != ora_aff0).sum() + (aff_sc[1].view(torch.uint16) != ora_aff1).sum())
    aff_av_err = int((aff_av[0].view(torch.uint16) != ora_aff0).sum() + (aff_av[1].view(torch.uint16) != ora_aff1).sum())
    aff_gp_err = int((aff_gp[0].view(torch.uint16) != ora_aff0).sum() + (aff_gp[1].view(torch.uint16) != ora_aff1).sum())
    assert aff_sc_err == 0 and aff_av_err == 0 and aff_gp_err == 0
    assert aff_cnt is not None and aff_cnt["general_multiplications"] == 0

    # ------------------------------------------------------------------
    # Part 3: Lossless Infinite-Precision `i576` (`Z * 2^-266`) 4-Layer Chained Residual-Stream Audit
    # ------------------------------------------------------------------
    res_rows = 32
    res_cols = 128
    res_drives = 8
    pos_big = 0x7BC0  # +1.5 * 2^120
    neg_big = 0xFBC0  # -1.5 * 2^120
    sub_min = 0x0001  # +2^-133 (smallest positive BF16 subnormal)
    one_bf16 = 0x3F80  # 1.0

    w1_u16 = torch.zeros((res_rows, res_cols), dtype=torch.uint16)
    w2_u16 = torch.zeros((res_rows, res_cols), dtype=torch.uint16)
    w3_u16 = torch.zeros((res_rows, res_cols), dtype=torch.uint16)
    w4_u16 = torch.randn((res_rows, res_cols), generator=g_aff, dtype=torch.bfloat16).view(torch.uint16) * 0
    b4_u16 = torch.zeros((res_rows,), dtype=torch.uint16)

    for r in range(res_rows):
        w1_u16[r, 0] = pos_big
        w1_u16[r, 1 + (r % 16)] = sub_min if (r % 2 == 0) else fp32_to_bf16_bits_rne(float((r + 1) * (2.0**-40)))
        w2_u16[r, 20 + (r % 16)] = sub_min
        w3_u16[r, 0] = neg_big
        w3_u16[r, 40 + (r % 16)] = fp32_to_bf16_bits_rne(float((-1 if (r & 1) else 1) * (2.0**-60)))
        w4_u16[r, 60 + (r % 16)] = sub_min
        b4_u16[r] = sub_min if (r % 3 == 0) else 0x0000

    x_res_u16 = torch.zeros((res_drives, res_cols), dtype=torch.uint16)
    for d_i in range(res_drives):
        x_res_u16[d_i, :] = one_bf16

    w1_bf, w2_bf, w3_bf, w4_bf = [t.view(torch.bfloat16) for t in (w1_u16, w2_u16, w3_u16, w4_u16)]
    b4_bf = b4_u16.view(torch.bfloat16)
    x_res_bf = x_res_u16.view(torch.bfloat16)

    g1 = RustZeroMulT4BankGroup([w1_bf])
    g2 = RustZeroMulT4BankGroup([w2_bf])
    g3 = RustZeroMulT4BankGroup([w3_bf])
    g4 = RustZeroMulT4BankGroup([w4_bf], [b4_bf])

    acc_stream = ExactDyadicAccumulator.zeros((res_drives, res_rows))
    total_i576_muls = 0
    for grp_step in (g1, g2, g3, g4):
        _, c_step = grp_step.forward_exact_i576(x_res_bf, accumulate_into=[acc_stream], return_counters=True)
        assert c_step is not None
        total_i576_muls += int(c_step["general_multiplications"])
    got_i576_u16 = acc_stream.to_bf16().view(torch.uint16)
    for grp_step in (g1, g2, g3, g4):
        grp_step.close()
    assert total_i576_muls == 0

    # Exact Python Z * 2^-266 sum across all 4 chained layers (+ affine bias on layer 4)
    ora_chain_u16 = torch.empty((res_drives, res_rows), dtype=torch.uint16)
    for d_i in range(res_drives):
        for r in range(res_rows):
            z_sum = 0
            for w_layer in (w1_u16, w2_u16, w3_u16, w4_u16):
                for c in range(res_cols):
                    sw, ow, shw = bf16_decode_py(int(w_layer[r, c]))
                    sx, ox, shx = bf16_decode_py(int(x_res_u16[d_i, c]))
                    if sw != 0 and sx != 0:
                        z_sum += ((sw * ow) << shw) * ((sx * ox) << shx)
            sb, ob, shb = bf16_decode_py(int(b4_u16[r]))
            if sb != 0:
                z_sum += ((sb * ob) << shb) * (128 << 126)
            ora_chain_u16[d_i, r] = round_exact_z266_to_bf16_py(z_sum)
            assert int(ora_chain_u16[d_i, r]) != 0

    i576_ulp_err = int((got_i576_u16 != ora_chain_u16).sum().item())
    assert i576_ulp_err == 0, f"ExactDyadicAccumulator 4-layer residual ULP error: {i576_ulp_err}"

    # Compare against stock per-layer BF16 & FP64 residual streams
    h_bf16 = torch.zeros((res_drives, res_rows), dtype=torch.bfloat16)
    h_fp64 = torch.zeros((res_drives, res_rows), dtype=torch.float64)
    for w_l, b_l in ((w1_bf, None), (w2_bf, None), (w3_bf, None), (w4_bf, b4_bf)):
        h_bf16 = (h_bf16 + F.linear(x_res_bf.float(), w_l.float(), None if b_l is None else b_l.float()).bfloat16()).bfloat16()
        h_fp64 = h_fp64 + F.linear(x_res_bf.double(), w_l.double(), None if b_l is None else b_l.double())
    stock_bf16_stream_err = int((h_bf16.view(torch.uint16) != ora_chain_u16).sum().item())
    stock_fp64_stream_err = int((h_fp64.to(torch.bfloat16).view(torch.uint16) != ora_chain_u16).sum().item())

    print(
        f"  [Affine BF16 & i576 Stream] [1,2^-8]@[1,1]+2^-8 -> Scalar=0x{mid_scalar_u16:04x}, "
        f"AVX2=0x{mid_avx2_u16:04x}, PTX=0x{mid_gpu_u16:04x} (stock_2step=0x{stock_twostep_u16:04x}) | "
        f"4-layer +-2^120+2^-133 i576_err={i576_ulp_err}/256 (stock_bf16_err={stock_bf16_stream_err}/256, "
        f"stock_fp64_err={stock_fp64_stream_err}/256)"
    )

    release_all_gpu_resources()
    torch.cuda.empty_cache()

    return {
        "engine1_gpu_ptx_f5d_incidence": {
            "ktap_benchmarks": incidence_gpu_cases,
            "hybrid_4term_blind_compile_and_gpu_ptx_n625": {
                "order_n": n_h,
                "hybrid_info": hinfo.to_dict(),
                "mismatches_vs_numpy_int64": hyb_mismatches,
                "device_max_abs_b_overflow_guard_rc": ovf_rc,
                "device_overflow_guard_verified": (ovf_rc == T4_ERR_OVERFLOW),
            },
        },
        "single_projection_affine_bf16_audit": {
            "canonical_midpoint_witness": "[1.0, 2^-8] @ [1.0, 1.0] + 2^-8",
            "exact_single_rounded_expected_hex": "0x3f81",
            "cpu_scalar_hex": f"0x{mid_scalar_u16:04x}",
            "cpu_avx2_hex": f"0x{mid_avx2_u16:04x}",
            "cuda_ptx_hex": f"0x{mid_gpu_u16:04x}",
            "stock_two_step_double_rounded_hex": f"0x{stock_twostep_u16:04x}",
            "odd_k513_multibank_affine_cells_tested": int(ora_aff0.numel() + ora_aff1.numel()),
            "cpu_scalar_ulp_mismatches": aff_sc_err,
            "cpu_avx2_ulp_mismatches": aff_av_err,
            "cuda_ptx_ulp_mismatches": aff_gp_err,
            "general_multiplications": 0,
        },
        "infinite_precision_i576_dyadic_residual_stream_audit": {
            "chained_layers": 4,
            "dynamic_range_span": "+-1.5 * 2^120 cancelled across layers with +2^-133 subnormal signal",
            "total_outputs_verified": res_drives * res_rows,
            "general_multiplications": total_i576_muls,
            "exact_i576_accumulator_ulp_errors": i576_ulp_err,
            "stock_bf16_per_layer_stream_errors": stock_bf16_stream_err,
            "stock_fp64_per_layer_stream_errors": stock_fp64_stream_err,
        },
    }


# =========================================================================
# 3. End-to-End 28-Layer `Qwen2.5-1.5B` Generation, CPU/GPU Parity & Batch Invariance
# =========================================================================


def build_uniform_length_batch9(tokenizer: Any, target_prompt: str) -> Tuple[torch.Tensor, int]:
    """Construct a 9-row `input_ids` tensor `[9, L]` where row 0 is `target_prompt` and rows 1..8
    are distinct unrelated sentences truncated/filled to exact length `L` (zero padding-mask differences).
    """
    ids0 = tokenizer(target_prompt, return_tensors="pt")["input_ids"]
    seq_len = int(ids0.shape[1])

    filler_texts = [
        "The quick brown fox jumps over the lazy dog near the quiet river bank at dusk today.",
        "In classical mechanics momentum conservation follows directly from spatial translation symmetry.",
        "Photosynthesis converts solar radiation into chemical energy inside plant chloroplast membranes.",
        "Database transactions guarantee atomicity consistency isolation and durability under concurrent load.",
        "Ocean currents redistribute thermal energy from equatorial waters toward high polar latitudes.",
        "Compiler register allocation maps live variable intervals onto finite architectural register files.",
        "Plate tectonics drives continental drift mountain formation and deep oceanic trench subduction.",
        "Musical harmony emerges from integer frequency ratios between vibrating acoustic wave overtones.",
    ]
    rows = [ids0[0]]
    for txt in filler_texts:
        toks = tokenizer(txt, return_tensors="pt")["input_ids"][0]
        while toks.shape[0] < seq_len:
            toks = torch.cat([toks, toks], dim=0)
        rows.append(toks[:seq_len])
    batch9 = torch.stack(rows, dim=0).contiguous()
    assert tuple(batch9.shape) == (9, seq_len)
    assert torch.equal(batch9[:1], ids0)
    return batch9, seq_len


def _audit_patched_qwen_1p5b_mode(
    snap_1p5b: Path,
    tokenizer: Any,
    batch1_cpu: torch.Tensor,
    batch9_cpu: torch.Tensor,
    seq_len: int,
    max_new_tokens: int,
    stock_new_tokens: List[int],
    stock_gen_elapsed_s: float,
    *,
    include_lm_head: bool,
    gpu_plan_cache_budget_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    mode_tag = "include_lm_head=True (197/197 layers)" if include_lm_head else "include_lm_head=False (196 block layers)"
    print(f"  [Sub-audit: {mode_tag}] Loading & compiling 100% u16 sub-panel plans...")
    release_all_gpu_resources()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(
        str(snap_1p5b),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager",
    ).eval()

    t_patch0 = time.perf_counter()
    patch_stats = patch_exact_zero_mul_bf16(
        model,
        backend="auto",
        include_lm_head=include_lm_head,
        free_original_weights=True,
        max_gpu_plan_cache_bytes=gpu_plan_cache_budget_bytes,
    )
    patch_compile_s = time.perf_counter() - t_patch0

    expected_layers = 197 if include_lm_head else 196
    expected_groups = 113 if include_lm_head else 112
    expected_standalone = 57 if include_lm_head else 56
    assert patch_stats["linear_layers_patched"] == expected_layers
    assert patch_stats["fused_3bank_groups"] == 28
    assert patch_stats["fused_2bank_groups"] == 28
    assert patch_stats["standalone_1bank_groups"] == expected_standalone
    assert patch_stats["bank_groups_created"] == expected_groups
    assert patch_stats["u16_slot_groups"] == expected_groups
    assert patch_stats["u32_slot_groups"] == 0

    model.cuda()
    torch.cuda.synchronize()

    with torch.inference_mode():
        # 1. Batch-Invariance Audit on CUDA PTX (batch=1 vs batch=9 under torch.inference_mode())
        set_patched_backend(model, "cuda")
        t4_gpu_b1 = model(batch1_cpu.cuda(), output_hidden_states=True, use_cache=False)
        t4_gpu_b9 = model(batch9_cpu.cuda(), output_hidden_states=True, use_cache=False)
        torch.cuda.synchronize()

        logits_dtype_str = str(t4_gpu_b1.logits.dtype)
        hidden_dtype_str = str(t4_gpu_b1.hidden_states[-1].dtype)
        assert t4_gpu_b1.logits.dtype == torch.bfloat16
        assert t4_gpu_b1.hidden_states[-1].dtype == torch.bfloat16

        g_h1 = t4_gpu_b1.hidden_states[-1].cpu()
        g_h9_row0 = t4_gpu_b9.hidden_states[-1][:1].cpu()
        g_l1 = t4_gpu_b1.logits.cpu()
        g_l9_row0 = t4_gpu_b9.logits[:1].cpu()
        g_all_layers_b1 = [h.cpu() for h in t4_gpu_b1.hidden_states]

        t4_gpu_hidden_mismatches = int((g_h1.view(torch.uint16) != g_h9_row0.view(torch.uint16)).sum().item())
        t4_gpu_logits_mismatches = int((g_l1.view(torch.uint16) != g_l9_row0.view(torch.uint16)).sum().item())
        t4_gpu_hidden_max_diff = float((g_h1.float() - g_h9_row0.float()).abs().max().item())
        t4_gpu_logits_max_diff = float((g_l1.float() - g_l9_row0.float()).abs().max().item())
        del t4_gpu_b1, t4_gpu_b9

        # 2. Full 28-Layer (+ lm_head) Multi-Core AVX2 CPU vs CUDA PTX Bit-Identity Audit
        set_patched_backend(model, "cpu")
        t4_cpu_b1 = model(batch1_cpu.cuda(), output_hidden_states=True, use_cache=False)
        t4_cpu_b9 = model(batch9_cpu.cuda(), output_hidden_states=True, use_cache=False)
        torch.cuda.synchronize()

        c_h1 = t4_cpu_b1.hidden_states[-1].cpu()
        c_h9_row0 = t4_cpu_b9.hidden_states[-1][:1].cpu()
        c_l1 = t4_cpu_b1.logits.cpu()
        c_l9_row0 = t4_cpu_b9.logits[:1].cpu()
        c_all_layers_b1 = [h.cpu() for h in t4_cpu_b1.hidden_states]

        t4_cpu_hidden_mismatches = int((c_h1.view(torch.uint16) != c_h9_row0.view(torch.uint16)).sum().item())
        t4_cpu_logits_mismatches = int((c_l1.view(torch.uint16) != c_l9_row0.view(torch.uint16)).sum().item())

        cpu_vs_gpu_all28_hidden_mismatches = sum(
            int((ch.view(torch.uint16) != gh.view(torch.uint16)).sum().item())
            for ch, gh in zip(c_all_layers_b1, g_all_layers_b1)
        )
        cpu_vs_gpu_logits_mismatches = int((c_l1.view(torch.uint16) != g_l1.view(torch.uint16)).sum().item())
        cpu_vs_gpu_top1_token_matches = int((c_l1.argmax(dim=-1) == g_l1.argmax(dim=-1)).sum().item())
        del t4_cpu_b1, t4_cpu_b9, g_all_layers_b1, c_all_layers_b1

        assert t4_gpu_hidden_mismatches == 0 and t4_gpu_logits_mismatches == 0
        assert t4_cpu_hidden_mismatches == 0 and t4_cpu_logits_mismatches == 0
        assert cpu_vs_gpu_all28_hidden_mismatches == 0 and cpu_vs_gpu_logits_mismatches == 0

        # 3. Timed 32-Token Autoregressive Generation (`model.generate()`) under `torch.inference_mode()`
        set_patched_backend(model, "cuda")
        b1_gpu = batch1_cpu.cuda()
        attn1_gpu = torch.ones_like(b1_gpu)
        # Warmup 2 tokens so resident plan uploads & pinned stream registrations are hot before timing
        _ = model.generate(
            b1_gpu,
            attention_mask=attn1_gpu,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()

        t_gen0 = time.perf_counter()
        t4_gen_ids = model.generate(
            b1_gpu,
            attention_mask=attn1_gpu,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        t4_gen_elapsed_s = time.perf_counter() - t_gen0

    t4_gen_text = tokenizer.decode(t4_gen_ids[0], skip_special_tokens=True)
    t4_new_tokens = t4_gen_ids[0, seq_len:].cpu().tolist()
    exact_token_match_count = sum(1 for a, b in zip(t4_new_tokens, stock_new_tokens) if a == b)

    torch_peak_bytes = int(torch.cuda.max_memory_allocated())
    plan_cache_bytes = int(get_gpu_plan_cache_used_bytes())
    ptx_workspace_bytes = int(get_gpu_workspace_used_bytes())
    streamed_groups_n = int(get_gpu_plan_cache_streamed_groups_count())
    total_device_vram_gib = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0**3)
    vram_guardrail_gib = round(total_device_vram_gib * 0.96, 3)
    combined_peak_vram_gib = float(torch_peak_bytes + plan_cache_bytes + ptx_workspace_bytes) / (1024.0**3)

    print(
        f"    -> [{mode_tag}] compile={patch_compile_s:.2f}s | packed_plans={patch_stats['packed_plan_bytes']/1e9:.3f}GB "
        f"(u16_groups={patch_stats['u16_slot_groups']}/{expected_groups}, streamed_overflow={streamed_groups_n}) | "
        f"peak_VRAM={combined_peak_vram_gib:.3f}/{total_device_vram_gib:.2f} GiB | "
        f"32-tok generate={t4_gen_elapsed_s:.2f}s (stock={stock_gen_elapsed_s:.3f}s) | "
        f"CPU==GPU hidden/logit ULP diffs=0/0 | batch1==batch9 diffs=0/0"
    )
    assert combined_peak_vram_gib <= vram_guardrail_gib, (
        f"Exceeded physical VRAM safety ceiling ({vram_guardrail_gib:.3f} GiB): {combined_peak_vram_gib:.3f} GiB"
    )

    del t4_gen_ids, model
    gc.collect()
    release_all_gpu_resources()

    return {
        "include_lm_head": include_lm_head,
        "execution_context": "torch.inference_mode()",
        "output_logits_dtype": logits_dtype_str,
        "output_hidden_states_dtype": hidden_dtype_str,
        "patch_summary": {
            **patch_stats,
            "patch_and_compile_seconds": round(patch_compile_s, 3),
        },
        "peak_gpu_vram_audit": {
            "vram_budget_mode": "auto_mem_get_info" if gpu_plan_cache_budget_bytes is None else "fixed_bytes",
            "device_total_vram_gib": round(total_device_vram_gib, 3),
            "torch_max_memory_allocated_bytes": torch_peak_bytes,
            "t4_gpu_plan_cache_resident_bytes": plan_cache_bytes,
            "t4_gpu_ptx_and_staging_workspace_bytes": ptx_workspace_bytes,
            "t4_gpu_streamed_overflow_groups": streamed_groups_n,
            "combined_peak_vram_gib": round(combined_peak_vram_gib, 3),
            "vram_guardrail_gib": vram_guardrail_gib,
            "within_vram_guardrail": combined_peak_vram_gib <= vram_guardrail_gib,
        },
        "generation_32_tokens": {
            "generated_new_tokens": max_new_tokens,
            "rust_ptx_gpu_total_generation_seconds": round(t4_gen_elapsed_s, 3),
            "rust_ptx_gpu_ms_per_new_token": round((t4_gen_elapsed_s * 1000.0) / max_new_tokens, 2),
            "stock_pytorch_cuda_total_generation_seconds": round(stock_gen_elapsed_s, 3),
            "stock_pytorch_cuda_ms_per_new_token": round((stock_gen_elapsed_s * 1000.0) / max_new_tokens, 2),
            "rust_ptx_gpu_generated_text": t4_gen_text,
            "greedy_token_exact_matches_vs_stock": exact_token_match_count,
        },
        "cpu_avx2_vs_cuda_ptx_parity": {
            "hidden_states_tensors_compared": 29,
            "total_hidden_elements_compared": int(29 * seq_len * 1536),
            "hidden_states_ulp_mismatches": cpu_vs_gpu_all28_hidden_mismatches,
            "logits_elements_compared": int(seq_len * 151936),
            "logits_ulp_mismatches": cpu_vs_gpu_logits_mismatches,
            "top1_token_matches": f"{cpu_vs_gpu_top1_token_matches}/{seq_len}",
        },
        "batch_invariance_batch1_vs_batch9": {
            "rust_zero_mul_t4_cuda_ptx": {
                "final_hidden_mismatched_elements": t4_gpu_hidden_mismatches,
                "final_hidden_max_abs_diff": t4_gpu_hidden_max_diff,
                "logits_mismatched_elements": t4_gpu_logits_mismatches,
                "logits_max_abs_diff": t4_gpu_logits_max_diff,
            },
            "rust_zero_mul_t4_cpu_avx2": {
                "final_hidden_mismatched_elements": t4_cpu_hidden_mismatches,
                "final_hidden_max_abs_diff": 0.0,
                "logits_mismatched_elements": t4_cpu_logits_mismatches,
                "logits_max_abs_diff": 0.0,
            },
        },
    }


def run_end_to_end_qwen_1p5b_suite(snap_1p5b: Path, redacted_1p5b: str) -> Dict[str, Any]:
    print("[Section 3] Running end-to-end 28-layer Qwen2.5-1.5B audit under torch.inference_mode() (both 196 & 197 layers)...")
    tokenizer = AutoTokenizer.from_pretrained(str(snap_1p5b), local_files_only=True)
    prompt = "Explain why exact arithmetic matters in matrix computation:"
    max_new_tokens = 32

    batch9_cpu, seq_len = build_uniform_length_batch9(tokenizer, prompt)
    batch1_cpu = batch9_cpu[:1].clone()

    # ------------------------------------------------------------------
    # Phase A: Measure stock unpatched PyTorch BF16 Qwen2.5-1.5B on CUDA under `torch.inference_mode()`
    # ------------------------------------------------------------------
    release_all_gpu_resources()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    stock_model = AutoModelForCausalLM.from_pretrained(
        str(snap_1p5b),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager",
    ).eval().cuda()

    with torch.inference_mode():
        b1_stock = batch1_cpu.cuda()
        attn1_stock = torch.ones_like(b1_stock)
        # Warmup 2 tokens so cuBLAS handle initialization is excluded from timed 32-token generation
        _ = stock_model.generate(
            b1_stock,
            attention_mask=attn1_stock,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()

        t_sgen0 = time.perf_counter()
        stock_gen_ids = stock_model.generate(
            b1_stock,
            attention_mask=attn1_stock,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        stock_gen_elapsed_s = time.perf_counter() - t_sgen0

        stock_gen_text = tokenizer.decode(stock_gen_ids[0], skip_special_tokens=True)
        stock_new_tokens = stock_gen_ids[0, seq_len:].cpu().tolist()

        stock_out_b1 = stock_model(batch1_cpu.cuda(), output_hidden_states=True, use_cache=False)
        stock_out_b9 = stock_model(batch9_cpu.cuda(), output_hidden_states=True, use_cache=False)
        stock_logits_dtype = str(stock_out_b1.logits.dtype)

        stock_h1 = stock_out_b1.hidden_states[-1].cpu()
        stock_h9_row0 = stock_out_b9.hidden_states[-1][:1].cpu()
        stock_l1 = stock_out_b1.logits.cpu()
        stock_l9_row0 = stock_out_b9.logits[:1].cpu()

    stock_hidden_mismatches = int((stock_h1.view(torch.uint16) != stock_h9_row0.view(torch.uint16)).sum().item())
    stock_logits_mismatches = int((stock_l1.view(torch.uint16) != stock_l9_row0.view(torch.uint16)).sum().item())
    stock_hidden_max_abs_diff = float((stock_h1.float() - stock_h9_row0.float()).abs().max().item())
    stock_logits_max_abs_diff = float((stock_l1.float() - stock_l9_row0.float()).abs().max().item())
    stock_peak_torch_bytes = int(torch.cuda.max_memory_allocated())
    stock_peak_torch_vram_gib = float(stock_peak_torch_bytes) / (1024.0**3)

    hidden_numel = int(stock_h1.numel())
    logits_numel = int(stock_l1.numel())

    del stock_out_b1, stock_out_b9, stock_gen_ids, stock_model, stock_h1, stock_h9_row0, stock_l1, stock_l9_row0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    print(
        f"  -> Stock PyTorch cuBLAS BF16: 32-tok generate={stock_gen_elapsed_s:.3f}s | peak_VRAM={stock_peak_torch_vram_gib:.3f} GiB | "
        f"batch1 vs batch9 hidden_mismatches={stock_hidden_mismatches}/{hidden_numel}, "
        f"logits_mismatches={stock_logits_mismatches}/{logits_numel}"
    )

    # ------------------------------------------------------------------
    # Phase B: 196 block linear projections (`include_lm_head=False`, auto-sized GPU VRAM cache)
    # ------------------------------------------------------------------
    audit_196 = _audit_patched_qwen_1p5b_mode(
        snap_1p5b,
        tokenizer,
        batch1_cpu,
        batch9_cpu,
        seq_len,
        max_new_tokens,
        stock_new_tokens,
        stock_gen_elapsed_s,
        include_lm_head=False,
        gpu_plan_cache_budget_bytes=None,
    )

    # ------------------------------------------------------------------
    # Phase C: All 197 model-wide linear projections (`include_lm_head=True`, auto-sized GPU VRAM cache)
    # ------------------------------------------------------------------
    audit_197 = _audit_patched_qwen_1p5b_mode(
        snap_1p5b,
        tokenizer,
        batch1_cpu,
        batch9_cpu,
        seq_len,
        max_new_tokens,
        stock_new_tokens,
        stock_gen_elapsed_s,
        include_lm_head=True,
        gpu_plan_cache_budget_bytes=None,
    )

    return {
        "model_checkpoint": redacted_1p5b,
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "execution_context": "torch.inference_mode()",
        "prompt": prompt,
        "prompt_tokens": seq_len,
        "generated_new_tokens": max_new_tokens,
        "stock_pytorch_cuda_bf16_baseline": {
            "output_logits_dtype": stock_logits_dtype,
            "torch_max_memory_allocated_bytes": stock_peak_torch_bytes,
            "peak_vram_gib": round(stock_peak_torch_vram_gib, 3),
            "total_32token_generation_seconds": round(stock_gen_elapsed_s, 3),
            "ms_per_new_token": round((stock_gen_elapsed_s * 1000.0) / max_new_tokens, 2),
            "generated_text": stock_gen_text,
            "batch1_vs_batch9_invariance": {
                "sequence_length": seq_len,
                "batch_sizes_compared": [1, 9],
                "hidden_elements_in_row0": hidden_numel,
                "logits_elements_in_row0": logits_numel,
                "final_hidden_mismatched_elements": stock_hidden_mismatches,
                "final_hidden_max_abs_diff": stock_hidden_max_abs_diff,
                "logits_mismatched_elements": stock_logits_mismatches,
                "logits_max_abs_diff": stock_logits_max_abs_diff,
            },
        },
        "patched_196_block_layers_include_lm_head_false": audit_196,
        "patched_197_model_wide_include_lm_head_true": audit_197,
    }


def collect_shipped_source_and_ptx_hashes() -> Dict[str, str]:
    shipped_rel_paths = [
        "Cargo.toml",
        "Cargo.lock",
        "src/lib.rs",
        "src/t4_core.rs",
        "src/incidence_core.rs",
        "src/t5_core.rs",
        "src/bin/qwen_safetensors_cli.rs",
        "src/bin/matrix_bench_cli.rs",
        "device/Cargo.toml",
        "device/Cargo.lock",
        "device/src/lib.rs",
        "win_bridge.c",
        "build_all.ps1",
        "build.sh",
        "pyproject.toml",
        "setup.py",
        "zero_mul_bf16.py",
        "benchmark_open_weight_qwen.py",
        "README.md",
        "build/t4_zero_mul_sm70.ptx",
    ]
    hashes: Dict[str, str] = {}
    for rp in shipped_rel_paths:
        fp = ROOT_DIR / rp
        if not fp.exists():
            raise FileNotFoundError(f"Expected shipped source/PTX file missing: {rp}")
        hashes[rp] = sha256_file(fp)
    return hashes


def collect_local_build_artifact_hashes() -> Dict[str, str]:
    local_rel_paths = [
        "build/libzero_mul_bf16_rust.so",
        "build/qwen_safetensors_cli",
        "build/matrix_bench_cli",
        "build/zero_mul_t4_core.lib",
        "build/zero_mul_bf16_rust.dll",
    ]
    hashes: Dict[str, str] = {}
    for rp in local_rel_paths:
        fp = ROOT_DIR / rp
        if fp.exists():
            hashes[rp] = sha256_file(fp)
    return hashes


def main() -> int:
    # Disable Windows 11 background EcoQoS E-core parking symmetrically at process startup
    # BEFORE any stock PyTorch or Rust benchmarks execute!
    disable_os_power_throttling()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the live CPU AVX2 + Rust-PTX CUDA benchmark suite.")

    snap_1p5b, label_1p5b = resolve_cached_snapshot("models--Qwen--Qwen2.5-1.5B")
    snap_3b, label_3b = resolve_cached_snapshot("models--Qwen--Qwen2.5-3B")
    opt_7b = try_resolve_cached_snapshot("models--Qwen--Qwen2.5-7B")
    snap_7b = opt_7b[0] if opt_7b is not None else None

    sec1 = run_exactness_and_cancellation_audit()
    sec2 = run_qwen_safetensors_kernel_benchmarks(snap_1p5b, snap_3b, snap_7b)
    sec2b = run_gpu_int8_zero_mul_vs_gpu_imul_benchmarks()
    sec2c = run_gpu_incidence_and_infinite_dyadic_i576_benchmarks()
    sec3 = run_end_to_end_qwen_1p5b_suite(snap_1p5b, label_1p5b)

    release_all_gpu_resources()

    host_env: Dict[str, Any] = {
        "os": platform.system(),
        "windows_ecoqos_power_throttling_disabled_symmetrically": True,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_compute_capability": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "cpu_logical_threads": os.cpu_count(),
        "rust_default_worker_threads": int(get_runtime().lib.t4_default_threads()),
        "qwen2_5_1_5b_source": label_1p5b,
        "qwen2_5_3b_source": label_3b,
    }
    if opt_7b is not None:
        host_env["qwen2_5_7b_source"] = opt_7b[1]

    receipt = {
        "format": "rust_zero_mul_bf16_qwen_benchmark_receipt.v3",
        "host_environment": host_env,
        "section1_exactness_and_cancellation": sec1,
        "section2_qwen_kernel_benchmarks": sec2,
        "section2b_gpu_int8_zero_mul_vs_gpu_imul": sec2b,
        "section2c_gpu_incidence_and_infinite_dyadic_i576": sec2c,
        "section3_end_to_end_qwen_1_5b": sec3,
        "shipped_source_and_ptx_sha256": collect_shipped_source_and_ptx_hashes(),
        "local_build_artifacts_sha256": collect_local_build_artifact_hashes(),
    }

    payload = json.dumps(receipt, indent=2) + "\n"
    home_probe = str(Path.home()).lower()
    assert not home_probe or (home_probe not in payload.lower() and home_probe.replace("\\", "/") not in payload.lower())
    out_path = ROOT_DIR / "rust_qwen_benchmark_receipt.json"
    out_path.write_bytes(payload.encode("utf-8"))  # guaranteed UTF-8 without BOM
    print("[DONE] Wrote verified receipt to rust_qwen_benchmark_receipt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
