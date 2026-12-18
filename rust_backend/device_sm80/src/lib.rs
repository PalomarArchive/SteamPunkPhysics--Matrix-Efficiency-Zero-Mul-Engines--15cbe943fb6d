//! Pure-Rust `#![no_std]` Hardware `SM 8.0+` BF16 Tensor-Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//! On-Chip Zero-Scratch `.shared`-SRAM Codebook GEMM & Fused `Gate + Up + SiLU * Mul` Kernels.
//!
//! 3-Gear Adaptive Schedule Inside Fixed `24,064 B` (`cb10`/`cb11`, `2` CTAs/SM!) / `30,208 B` (`cb12`) `.shared` SRAM:
//! - **Gear 1 (`num_drives <= 16`, `blockDim.x = 128` = `4` warps)**: `BM = 32, BN = 16, BK_W = 256, BK_X = 128`
//!   (`X_STRIDE_U32 = 68`, `4,352 B <= 5,120 B`). `0%` wasted warps on empty drives and only `2` sub-steps (`8` back-to-back
//!   `k=16` `mma.sync` steps per barrier) for peak `16`-question shared-document decode throughput!
//! - **Gear 2 (`17 <= num_drives <= 32`, `blockDim.x = 128` = `4` warps)**: `BM = 32, BN = 32, BK_W = 256, BK_X = 64`
//!   (`X_STRIDE_U32 = 36`, `4,608 B <= 5,120 B`). Only `4` sub-steps per `256`-column weight stripe!
//! - **Gear 3 (`num_drives > 32`, `blockDim.x = 256` = `8` warps, `16` active warps/SM across `2` CTAs!)**:
//!   `BM = 32, BN = 64, BK_W = 256, BK_X = 32` (`X_STRIDE_U32 = 20`, `5,120 B`). Unpacks `32` rows in `4` 100%-coalesced
//!   warp passes with `GROUP_M = 8` L2-cache CTA swizzling, `0` global unpack scratch, and `0` `ptxas` register spills.

#![no_std]
#![feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)]

use core::arch::asm;
use core::arch::nvptx::{_block_idx_x, _thread_idx_x};

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

const W_STRIDE_U16: usize = 264; // 132 u32s/row (132 mod 32 = 4 -> 32-lane bijection, 0 bank conflicts!)
const W_STRIDE_U32: usize = 132;

#[inline(always)]
unsafe fn syncthreads_ptx() {
    core::arch::nvptx::_syncthreads();
}

#[inline(always)]
unsafe fn block_idx_y_ptx() -> u32 {
    let out: u32;
    asm!("mov.u32 {out}, %ctaid.y;", out = out(reg32) out, options(nostack, nomem, pure));
    out
}

#[inline(always)]
unsafe fn grid_dim_x_ptx() -> u32 {
    let out: u32;
    asm!("mov.u32 {out}, %nctaid.x;", out = out(reg32) out, options(nostack, nomem, pure));
    out
}

/// L2-cache friendly `GROUP_M = 8` super-tile swizzle across both 2D `(tiles_m, tiles_n)` and 1D `(tiles_m * tiles_n, 1)` grids.
#[inline(always)]
unsafe fn resolve_tile_mn_swizzled(tiles_m: u32, tiles_n: u32) -> (u32, u32) {
    let pid = block_idx_y_ptx() * grid_dim_x_ptx() + (_block_idx_x() as u32);
    let total = tiles_m * tiles_n;
    if pid >= total {
        return (tiles_m, tiles_n);
    }
    if tiles_n <= 1 {
        return (pid, 0);
    }
    let group_m = 8u32;
    let num_pid_in_group = group_m * tiles_n;
    if num_pid_in_group == 0 {
        return (tiles_m, tiles_n);
    }
    let group_id = pid / num_pid_in_group;
    let pid_in_group = pid - group_id * num_pid_in_group;
    let first_pid_m = group_id * group_m;
    if first_pid_m >= tiles_m {
        return (tiles_m, tiles_n);
    }
    let rem_m = tiles_m - first_pid_m;
    let group_size_m = if rem_m < group_m { rem_m } else { group_m };
    if group_size_m == 0 {
        return (tiles_m, tiles_n);
    }
    let block_n = pid_in_group / group_size_m;
    let block_m = first_pid_m + (pid_in_group - block_n * group_size_m);
    (block_m, block_n)
}

#[inline(always)]
fn select_bn_gear(num_drives: u32) -> (u32, u32, usize, usize, usize) {
    // Returns (bn_u32, bn_shift, bk_x, x_stride_u32, bk_x_shift)
    if num_drives <= 16 {
        (16, 4, 128, 68, 7) // 16 * 136 * 2 = 4,352 B <= 5,120 B (68 mod 32 = 4 -> 0 bank conflicts)
    } else if num_drives <= 32 {
        (32, 5, 64, 36, 6)  // 32 * 72 * 2  = 4,608 B <= 5,120 B (36 mod 32 = 4 -> 0 bank conflicts)
    } else {
        (64, 6, 32, 20, 5)  // 64 * 40 * 2  = 5,120 B <= 5,120 B (20 mod 32 = 20 -> 0 bank conflicts)
    }
}

#[inline(always)]
fn bf16_bits_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline(always)]
fn f32_to_bf16_rne_ptx(val: f32) -> u16 {
    let bits = val.to_bits();
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    if abs_bits == 0x7F80_0000 {
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFFu32.wrapping_add(lsb);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Hardware SFU `ex2.approx.f32` + IEEE `div.rn.f32` evaluation of `SiLU(g) * u = (g / (1 + exp(-g))) * u`.
#[inline(always)]
unsafe fn silu_mul_f32_ptx(g: f32, u: f32) -> f32 {
    let neg_g_log2e = (-g * 1.4426950408889634f32).to_bits();
    let g_bits = g.to_bits();
    let u_bits = u.to_bits();
    let out_bits: u32;
    asm!(
        "{{\n\t.reg .f32 %ft, %fe, %fd, %fg, %fs, %fu, %fo;\n\tmov.b32 %ft, {t};\n\tmov.b32 %fg, {gb};\n\tmov.b32 %fu, {ub};\n\tex2.approx.f32 %fe, %ft;\n\tadd.rn.f32 %fd, %fe, 0f3F800000;\n\tdiv.rn.f32 %fs, %fg, %fd;\n\tmul.rn.f32 %fo, %fs, %fu;\n\tmov.b32 {out}, %fo;\n\t}}",
        out = out(reg32) out_bits,
        t = in(reg32) neg_g_log2e,
        gb = in(reg32) g_bits,
        ub = in(reg32) u_bits,
        options(nostack, nomem, pure)
    );
    f32::from_bits(out_bits)
}

/// Hardware `SM 8.0+` BF16 Tensor-Core warp-level `m16n8k16` matrix multiply-accumulate.
#[inline(always)]
unsafe fn mma_m16n8k16_bf16_ptx(
    d0: &mut f32,
    d1: &mut f32,
    d2: &mut f32,
    d3: &mut f32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) {
    let mut r0 = d0.to_bits();
    let mut r1 = d1.to_bits();
    let mut r2 = d2.to_bits();
    let mut r3 = d3.to_bits();
    asm!(
        "{{\n\t\
         .reg .f32 %fd0, %fd1, %fd2, %fd3;\n\t\
         mov.b32 %fd0, {r0};\n\t\
         mov.b32 %fd1, {r1};\n\t\
         mov.b32 %fd2, {r2};\n\t\
         mov.b32 %fd3, {r3};\n\t\
         mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n\t\
             {{%fd0, %fd1, %fd2, %fd3}},\n\t\
             {{{a0}, {a1}, {a2}, {a3}}},\n\t\
             {{{b0}, {b1}}},\n\t\
             {{%fd0, %fd1, %fd2, %fd3}};\n\t\
         mov.b32 {r0}, %fd0;\n\t\
         mov.b32 {r1}, %fd1;\n\t\
         mov.b32 {r2}, %fd2;\n\t\
         mov.b32 {r3}, %fd3;\n\t\
         }}",
        r0 = inout(reg32) r0,
        r1 = inout(reg32) r1,
        r2 = inout(reg32) r2,
        r3 = inout(reg32) r3,
        a0 = in(reg32) a0,
        a1 = in(reg32) a1,
        a2 = in(reg32) a2,
        a3 = in(reg32) a3,
        b0 = in(reg32) b0,
        b1 = in(reg32) b1,
        options(nostack, nomem)
    );
    *d0 = f32::from_bits(r0);
    *d1 = f32::from_bits(r1);
    *d2 = f32::from_bits(r2);
    *d3 = f32::from_bits(r3);
}

#[inline(always)]
unsafe fn read_tail_col(tail_col_ptr: *const u8, tail_cols_is_u16: u32, idx: usize) -> usize {
    if tail_cols_is_u16 != 0 {
        (*(tail_col_ptr as *const u16).add(idx)) as usize
    } else {
        (*(tail_col_ptr as *const u32).add(idx)) as usize
    }
}

#[inline(always)]
fn pack_u16x8_to_u32x4_bounded(
    u0: u16,
    u1: u16,
    u2: u16,
    u3: u16,
    u4: u16,
    u5: u16,
    u6: u16,
    u7: u16,
    col_lo: usize,
    k_us: usize,
) -> (u32, u32, u32, u32) {
    if col_lo + 8 <= k_us {
        (
            (u0 as u32) | ((u1 as u32) << 16),
            (u2 as u32) | ((u3 as u32) << 16),
            (u4 as u32) | ((u5 as u32) << 16),
            (u6 as u32) | ((u7 as u32) << 16),
        )
    } else {
        let m = |v: u16, off: usize| -> u32 {
            if col_lo + off < k_us { v as u32 } else { 0u32 }
        };
        (
            m(u0, 0) | (m(u1, 1) << 16),
            m(u2, 2) | (m(u3, 3) << 16),
            m(u4, 4) | (m(u5, 5) << 16),
            m(u6, 6) | (m(u7, 7) << 16),
        )
    }
}

#[inline(always)]
unsafe fn unpack_cb10_lane8_u16x2(
    sb: *const u32,
    lane: usize,
    smem_cb_u16: *const u16,
    is_cb11: bool,
    col_lo: usize,
    k_us: usize,
) -> (u32, u32, u32, u32) {
    let w0 = *sb.add(lane);
    let w1 = *sb.add(32 + lane);
    if !is_cb11 {
        let h2 = (*((sb.add(64) as *const u16).add(lane))) as u32;
        let rd = |j: u32, byte_val: u32| -> u16 {
            let c = (byte_val | ((h2 >> j) & 0x0100)) as usize;
            let sbit = (((h2 >> j) & 1) as u16) << 15;
            sbit | (*smem_cb_u16.add(c))
        };
        pack_u16x8_to_u32x4_bounded(
            rd(0, w0 & 0xFF),
            rd(1, (w0 >> 8) & 0xFF),
            rd(2, (w0 >> 16) & 0xFF),
            rd(3, (w0 >> 24) & 0xFF),
            rd(4, w1 & 0xFF),
            rd(5, (w1 >> 8) & 0xFF),
            rd(6, (w1 >> 16) & 0xFF),
            rd(7, (w1 >> 24) & 0xFF),
            col_lo,
            k_us,
        )
    } else {
        let s8 = (*((sb.add(64) as *const u8).add(lane))) as u32;
        let hi16 = (*((sb.add(72) as *const u16).add(lane))) as u32;
        let rd = |j: u32, byte_val: u32| -> u16 {
            let hi2 = (hi16 >> (2 * j)) & 0x3;
            let c = (byte_val | (hi2 << 8)) as usize;
            let sbit = (((s8 >> j) & 1) as u16) << 15;
            sbit | (*smem_cb_u16.add(c))
        };
        pack_u16x8_to_u32x4_bounded(
            rd(0, w0 & 0xFF),
            rd(1, (w0 >> 8) & 0xFF),
            rd(2, (w0 >> 16) & 0xFF),
            rd(3, (w0 >> 24) & 0xFF),
            rd(4, w1 & 0xFF),
            rd(5, (w1 >> 8) & 0xFF),
            rd(6, (w1 >> 16) & 0xFF),
            rd(7, (w1 >> 24) & 0xFF),
            col_lo,
            k_us,
        )
    }
}

#[inline(always)]
unsafe fn unpack_cb12_lane8_u16x2(
    sb: *const u32,
    lane: usize,
    smem_cb_u16: *const u16,
    col_lo: usize,
    k_us: usize,
) -> (u32, u32, u32, u32) {
    let w0 = *sb.add(lane);
    let w1 = *sb.add(32 + lane);
    let w2 = *sb.add(64 + lane);
    let u0 = *smem_cb_u16.add((w0 & 0xFFF) as usize);
    let u1 = *smem_cb_u16.add(((w0 >> 12) & 0xFFF) as usize);
    let u2 = *smem_cb_u16.add(((w0 >> 24) | ((w1 & 0xF) << 8)) as usize);
    let u3 = *smem_cb_u16.add(((w1 >> 4) & 0xFFF) as usize);
    let u4 = *smem_cb_u16.add(((w1 >> 16) & 0xFFF) as usize);
    let u5 = *smem_cb_u16.add(((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize);
    let u6 = *smem_cb_u16.add(((w2 >> 8) & 0xFFF) as usize);
    let u7 = *smem_cb_u16.add((w2 >> 20) as usize);
    pack_u16x8_to_u32x4_bounded(u0, u1, u2, u3, u4, u5, u6, u7, col_lo, k_us)
}

#[inline(always)]
unsafe fn load_x_smem_chunk8(
    x_bf16: *const u16,
    x_smem_u32: *mut u32,
    x_stride_u32: usize,
    drv_local: usize,
    u32_col_off: usize,
    g_drv: usize,
    nd_us: usize,
    col_lo: usize,
    k_us: usize,
) {
    let dst = x_smem_u32.add(drv_local * x_stride_u32 + u32_col_off);
    if g_drv < nd_us && col_lo < k_us {
        let src = x_bf16.add(g_drv * k_us + col_lo);
        if col_lo + 8 <= k_us && ((src as usize) & 3) == 0 {
            let p32 = src as *const u32;
            *dst = *p32;
            *dst.add(1) = *p32.add(1);
            *dst.add(2) = *p32.add(2);
            *dst.add(3) = *p32.add(3);
        } else {
            let rd = |off: usize| -> u32 {
                if col_lo + off < k_us { (*src.add(off)) as u32 } else { 0u32 }
            };
            *dst = rd(0) | (rd(1) << 16);
            *dst.add(1) = rd(2) | (rd(3) << 16);
            *dst.add(2) = rd(4) | (rd(5) << 16);
            *dst.add(3) = rd(6) | (rd(7) << 16);
        }
    } else {
        *dst = 0;
        *dst.add(1) = 0;
        *dst.add(2) = 0;
        *dst.add(3) = 0;
    }
}

/// Cooperative 100%-coalesced `X_smem[bn][bk_x]` loader across all 3 gears:
/// - Gear 1 (`bn=16, bk_x=128`, `128` threads): `16` drives x `8` threads/drive (`64` cols = `128 B` cache line per pass, `2` passes)
/// - Gear 2 (`bn=32, bk_x=64`,  `128` threads): `32` drives x `4` threads/drive (`32` cols = `64 B` per pass, `2` passes)
/// - Gear 3 (`bn=64, bk_x=32`,  `256` threads): `64` drives x `4` threads/drive (`32` cols = `64 B`, `1` single pass!)
#[inline(always)]
unsafe fn load_x_smem_adaptive(
    x_bf16: *const u16,
    x_smem_u32: *mut u32,
    bn_u32: u32,
    x_stride_u32: usize,
    tid: usize,
    cta_n: usize,
    nd_us: usize,
    k0: usize,
    k_us: usize,
) {
    if bn_u32 == 16 {
        let drv = tid >> 3;      // 0..16
        let l8 = tid & 7;        // 0..8
        let c0 = k0 + (l8 << 3); // cols 0..64
        load_x_smem_chunk8(x_bf16, x_smem_u32, x_stride_u32, drv, l8 << 2, cta_n + drv, nd_us, c0, k_us);
        load_x_smem_chunk8(x_bf16, x_smem_u32, x_stride_u32, drv, 32 + (l8 << 2), cta_n + drv, nd_us, c0 + 64, k_us);
    } else if bn_u32 == 32 {
        let drv = tid >> 2;      // 0..32
        let l4 = tid & 3;        // 0..4
        let c0 = k0 + (l4 << 3); // cols 0..32
        load_x_smem_chunk8(x_bf16, x_smem_u32, x_stride_u32, drv, l4 << 2, cta_n + drv, nd_us, c0, k_us);
        load_x_smem_chunk8(x_bf16, x_smem_u32, x_stride_u32, drv, 16 + (l4 << 2), cta_n + drv, nd_us, c0 + 32, k_us);
    } else {
        let drv = tid >> 2;      // 0..64 (across 256 threads!)
        let l4 = tid & 3;        // 0..4
        let c0 = k0 + (l4 << 3); // cols 0..32 in 1 single pass!
        load_x_smem_chunk8(x_bf16, x_smem_u32, x_stride_u32, drv, l4 << 2, cta_n + drv, nd_us, c0, k_us);
    }
}

#[inline(always)]
unsafe fn store_mma_subtile_linear(
    out_bf16: *mut u16,
    bias_u16: *const u16,
    has_bias: u32,
    m_us: usize,
    nd_us: usize,
    g_row_base: usize,
    g_drv_base: usize,
    group_id: usize,
    tid_in_grp: usize,
    acc: (f32, f32, f32, f32),
) {
    let r_top = g_row_base + group_id;
    let r_bot = r_top + 8;
    let d0 = g_drv_base + (tid_in_grp << 1);
    let d1 = d0 + 1;

    if r_top < m_us {
        let b_top = if has_bias != 0 && !bias_u16.is_null() {
            bf16_bits_to_f32(*bias_u16.add(r_top))
        } else {
            0.0f32
        };
        if d0 < nd_us {
            *out_bf16.add(d0 * m_us + r_top) = f32_to_bf16_rne_ptx(acc.0 + b_top);
        }
        if d1 < nd_us {
            *out_bf16.add(d1 * m_us + r_top) = f32_to_bf16_rne_ptx(acc.1 + b_top);
        }
    }
    if r_bot < m_us {
        let b_bot = if has_bias != 0 && !bias_u16.is_null() {
            bf16_bits_to_f32(*bias_u16.add(r_bot))
        } else {
            0.0f32
        };
        if d0 < nd_us {
            *out_bf16.add(d0 * m_us + r_bot) = f32_to_bf16_rne_ptx(acc.2 + b_bot);
        }
        if d1 < nd_us {
            *out_bf16.add(d1 * m_us + r_bot) = f32_to_bf16_rne_ptx(acc.3 + b_bot);
        }
    }
}

#[inline(always)]
unsafe fn store_mma_subtile_swiglu(
    out_bf16: *mut u16,
    bias_u16: *const u16,
    has_bias: u32,
    inter_us: usize,
    nd_us: usize,
    g_ch_base: usize,
    g_drv_base: usize,
    group_id: usize,
    tid_in_grp: usize,
    gate_acc: (f32, f32, f32, f32),
    up_acc: (f32, f32, f32, f32),
) {
    let ch_top = g_ch_base + group_id;
    let ch_bot = ch_top + 8;
    let d0 = g_drv_base + (tid_in_grp << 1);
    let d1 = d0 + 1;

    if ch_top < inter_us {
        let (gb, ub) = if has_bias != 0 && !bias_u16.is_null() {
            (
                bf16_bits_to_f32(*bias_u16.add(ch_top)),
                bf16_bits_to_f32(*bias_u16.add(inter_us + ch_top)),
            )
        } else {
            (0.0f32, 0.0f32)
        };
        if d0 < nd_us {
            *out_bf16.add(d0 * inter_us + ch_top) =
                f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gate_acc.0 + gb, up_acc.0 + ub));
        }
        if d1 < nd_us {
            *out_bf16.add(d1 * inter_us + ch_top) =
                f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gate_acc.1 + gb, up_acc.1 + ub));
        }
    }
    if ch_bot < inter_us {
        let (gb, ub) = if has_bias != 0 && !bias_u16.is_null() {
            (
                bf16_bits_to_f32(*bias_u16.add(ch_bot)),
                bf16_bits_to_f32(*bias_u16.add(inter_us + ch_bot)),
            )
        } else {
            (0.0f32, 0.0f32)
        };
        if d0 < nd_us {
            *out_bf16.add(d0 * inter_us + ch_bot) =
                f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gate_acc.2 + gb, up_acc.2 + ub));
        }
        if d1 < nd_us {
            *out_bf16.add(d1 * inter_us + ch_bot) =
                f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gate_acc.3 + gb, up_acc.3 + ub));
        }
    }
}

/// Hardware `SM 8.0+` BF16 Tensor-Core `mma.sync` zero-scratch on-chip GEMM for `cb10`/`cb11` (`scheme_bits` in `{10, 11}`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_mma_gemm_sm80_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    has_bias: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let (bn_u32, bn_shift, bk_x, x_stride_u32, bk_x_shift) = select_bn_gear(num_drives);
    let tiles_m = (((m_rows as u64) + 31) >> 5) as u32;
    let tiles_n = (((num_drives as u64) + (bn_u32 as u64) - 1) >> bn_shift) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn_swizzled(tiles_m, tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __cb10_mma_smem[24064];\n\tcvta.shared.u64 {out}, __cb10_mma_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u16 = smem_base as *mut u16;
    let w_smem_u16 = (smem_base + 2048) as *mut u16;
    let w_smem_u32 = w_smem_u16 as *mut u32;
    let x_smem_u32 = (smem_base + 18944) as *mut u32;

    let tid = _thread_idx_x() as usize;
    let n_threads: usize = if bn_u32 == 64 { 256 } else { 128 };
    let rows_per_warp: usize = if bn_u32 == 64 { 4 } else { 8 };
    let is_cb11 = scheme_bits == 11;
    let cb_cap: usize = if is_cb11 { 1024 } else { 512 };
    let mut ci = tid;
    while ci < cb_cap {
        *smem_cb_u16.add(ci) = (*mag_codebook_u16.add(ci)) & 0x7FFF;
        ci += n_threads;
    }
    syncthreads_ptx();

    let m_us = m_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let nd_us = num_drives as usize;
    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stride = ns_us * step_words;

    let cta_m = (block_m as usize) * 32;
    let cta_n = (block_n as usize) * (bn_u32 as usize);
    let warp_id = tid >> 5;
    let lane = tid & 31;

    let my_r_local = warp_id * rows_per_warp + lane;
    let my_gr = cta_m + my_r_local;
    let my_tail_owner = lane < rows_per_warp && my_gr < m_us;
    let (mut my_t_idx, my_t_end) = if my_tail_owner {
        ((*tail_row_ptr.add(my_gr)) as usize, (*tail_row_ptr.add(my_gr + 1)) as usize)
    } else {
        (0usize, 0usize)
    };

    let group_id = lane >> 2;
    let tid_in_grp = lane & 3;
    // Gear 1 (bn=16, 4 warps): wm = (warp_id>>1)*16, xn0 = (warp_id&1)*8 (1 tile/warp)
    // Gear 2 (bn=32, 4 warps): wm = (warp_id>>1)*16, xn0 = (warp_id&1)*16, xn1 = xn0 + 8 (2 tiles/warp)
    // Gear 3 (bn=64, 8 warps): wm = (warp_id>>2)*16, xn0 = (warp_id&3)*16, xn1 = xn0 + 8 (2 tiles/warp -> only 8 acc regs!)
    let (wm, xn0, has_second_n) = if bn_u32 == 16 {
        ((warp_id >> 1) * 16, (warp_id & 1) * 8, false)
    } else if bn_u32 == 32 {
        ((warp_id >> 1) * 16, (warp_id & 1) * 16, true)
    } else {
        ((warp_id >> 2) * 16, (warp_id & 3) * 16, true)
    };
    let xn1 = xn0 + 8;

    let mut acc_n0 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut acc_n1 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let k_steps_per_sub = bk_x >> 4; // 8 (bk_x=128), 4 (bk_x=64), or 2 (bk_x=32)

    let mut s = 0usize;
    while s < ns_us {
        let k_stripe = s << 8;
        let col_lo_w = k_stripe + (lane << 3);

        let mut r_off = 0usize;
        while r_off < rows_per_warp {
            let r_local = warp_id * rows_per_warp + r_off;
            let gr = cta_m + r_local;
            let dst = w_smem_u32.add(r_local * W_STRIDE_U32 + (lane << 2));
            if gr < m_us && col_lo_w < k_us {
                let sb = packed_stripes_u32.add(gr * row_stride + s * step_words);
                let (p0, p1, p2, p3) =
                    unpack_cb10_lane8_u16x2(sb, lane, smem_cb_u16, is_cb11, col_lo_w, k_us);
                *dst = p0;
                *dst.add(1) = p1;
                *dst.add(2) = p2;
                *dst.add(3) = p3;
            } else {
                *dst = 0;
                *dst.add(1) = 0;
                *dst.add(2) = 0;
                *dst.add(3) = 0;
            }
            r_off += 1;
        }
        syncthreads_ptx();

        if my_tail_owner {
            let k_hi = if k_stripe + 256 < k_us { k_stripe + 256 } else { k_us };
            while my_t_idx < my_t_end {
                let tcol = read_tail_col(tail_col_ptr, tail_cols_is_u16, my_t_idx);
                if tcol >= k_hi {
                    break;
                }
                if tcol >= k_stripe {
                    *w_smem_u16.add(my_r_local * W_STRIDE_U16 + (tcol - k_stripe)) =
                        *tail_val_u16.add(my_t_idx);
                }
                my_t_idx += 1;
            }
        }

        let rem_cols = if k_stripe < k_us { k_us - k_stripe } else { 0 };
        let stripe_cols = if rem_cols < 256 { rem_cols } else { 256 };
        let num_subs = (stripe_cols + bk_x - 1) >> bk_x_shift;

        let mut sub = 0usize;
        while sub < num_subs {
            let k0 = k_stripe + (sub << bk_x_shift);
            load_x_smem_adaptive(x_bf16, x_smem_u32, bn_u32, x_stride_u32, tid, cta_n, nd_us, k0, k_us);
            syncthreads_ptx();

            let w_u32_off = (sub << bk_x_shift) >> 1;
            let r_top = (wm + group_id) * W_STRIDE_U32 + w_u32_off;
            let r_bot = (wm + group_id + 8) * W_STRIDE_U32 + w_u32_off;
            let c0_row = (xn0 + group_id) * x_stride_u32;
            let c1_row = (xn1 + group_id) * x_stride_u32;

            let mut ks = 0usize;
            while ks < k_steps_per_sub {
                let k_u32_0 = (ks << 3) + tid_in_grp;
                let k_u32_1 = k_u32_0 + 4;
                let a0 = *w_smem_u32.add(r_top + k_u32_0);
                let a1 = *w_smem_u32.add(r_bot + k_u32_0);
                let a2 = *w_smem_u32.add(r_top + k_u32_1);
                let a3 = *w_smem_u32.add(r_bot + k_u32_1);

                let b0_0 = *x_smem_u32.add(c0_row + k_u32_0);
                let b0_1 = *x_smem_u32.add(c0_row + k_u32_1);
                mma_m16n8k16_bf16_ptx(
                    &mut acc_n0.0, &mut acc_n0.1, &mut acc_n0.2, &mut acc_n0.3,
                    a0, a1, a2, a3, b0_0, b0_1,
                );
                if has_second_n {
                    let b1_0 = *x_smem_u32.add(c1_row + k_u32_0);
                    let b1_1 = *x_smem_u32.add(c1_row + k_u32_1);
                    mma_m16n8k16_bf16_ptx(
                        &mut acc_n1.0, &mut acc_n1.1, &mut acc_n1.2, &mut acc_n1.3,
                        a0, a1, a2, a3, b1_0, b1_1,
                    );
                }
                ks += 1;
            }
            syncthreads_ptx();
            sub += 1;
        }
        s += 1;
    }

    store_mma_subtile_linear(
        out_bf16, bias_u16, has_bias, m_us, nd_us,
        cta_m + wm, cta_n + xn0, group_id, tid_in_grp, acc_n0,
    );
    if has_second_n {
        store_mma_subtile_linear(
            out_bf16, bias_u16, has_bias, m_us, nd_us,
            cta_m + wm, cta_n + xn1, group_id, tid_in_grp, acc_n1,
        );
    }
}

/// Hardware `SM 8.0+` BF16 Tensor-Core `mma.sync` zero-scratch on-chip GEMM for `12-bit` `cb12`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_mma_gemm_sm80_ptx(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    has_bias: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let (bn_u32, bn_shift, bk_x, x_stride_u32, bk_x_shift) = select_bn_gear(num_drives);
    let tiles_m = (((m_rows as u64) + 31) >> 5) as u32;
    let tiles_n = (((num_drives as u64) + (bn_u32 as u64) - 1) >> bn_shift) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn_swizzled(tiles_m, tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __cb12_mma_smem[30208];\n\tcvta.shared.u64 {out}, __cb12_mma_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u16 = smem_base as *mut u16;
    let w_smem_u16 = (smem_base + 8192) as *mut u16;
    let w_smem_u32 = w_smem_u16 as *mut u32;
    let x_smem_u32 = (smem_base + 25088) as *mut u32;

    let tid = _thread_idx_x() as usize;
    let n_threads: usize = if bn_u32 == 64 { 256 } else { 128 };
    let rows_per_warp: usize = if bn_u32 == 64 { 4 } else { 8 };
    let mut ci = tid;
    while ci < 4096 {
        *smem_cb_u16.add(ci) = *codebook_u16.add(ci);
        ci += n_threads;
    }
    syncthreads_ptx();

    let m_us = m_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let nd_us = num_drives as usize;
    let row_stride = ns_us * 96;

    let cta_m = (block_m as usize) * 32;
    let cta_n = (block_n as usize) * (bn_u32 as usize);
    let warp_id = tid >> 5;
    let lane = tid & 31;

    let my_r_local = warp_id * rows_per_warp + lane;
    let my_gr = cta_m + my_r_local;
    let my_tail_owner = lane < rows_per_warp && my_gr < m_us;
    let (mut my_t_idx, my_t_end) = if my_tail_owner {
        ((*tail_row_ptr.add(my_gr)) as usize, (*tail_row_ptr.add(my_gr + 1)) as usize)
    } else {
        (0usize, 0usize)
    };

    let group_id = lane >> 2;
    let tid_in_grp = lane & 3;
    let (wm, xn0, has_second_n) = if bn_u32 == 16 {
        ((warp_id >> 1) * 16, (warp_id & 1) * 8, false)
    } else if bn_u32 == 32 {
        ((warp_id >> 1) * 16, (warp_id & 1) * 16, true)
    } else {
        ((warp_id >> 2) * 16, (warp_id & 3) * 16, true)
    };
    let xn1 = xn0 + 8;

    let mut acc_n0 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut acc_n1 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let k_steps_per_sub = bk_x >> 4;

    let mut s = 0usize;
    while s < ns_us {
        let k_stripe = s << 8;
        let col_lo_w = k_stripe + (lane << 3);

        let mut r_off = 0usize;
        while r_off < rows_per_warp {
            let r_local = warp_id * rows_per_warp + r_off;
            let gr = cta_m + r_local;
            let dst = w_smem_u32.add(r_local * W_STRIDE_U32 + (lane << 2));
            if gr < m_us && col_lo_w < k_us {
                let sb = packed_stripes_u32.add(gr * row_stride + s * 96);
                let (p0, p1, p2, p3) =
                    unpack_cb12_lane8_u16x2(sb, lane, smem_cb_u16, col_lo_w, k_us);
                *dst = p0;
                *dst.add(1) = p1;
                *dst.add(2) = p2;
                *dst.add(3) = p3;
            } else {
                *dst = 0;
                *dst.add(1) = 0;
                *dst.add(2) = 0;
                *dst.add(3) = 0;
            }
            r_off += 1;
        }
        syncthreads_ptx();

        if my_tail_owner {
            let k_hi = if k_stripe + 256 < k_us { k_stripe + 256 } else { k_us };
            while my_t_idx < my_t_end {
                let tcol = (*tail_col_u32.add(my_t_idx)) as usize;
                if tcol >= k_hi {
                    break;
                }
                if tcol >= k_stripe {
                    *w_smem_u16.add(my_r_local * W_STRIDE_U16 + (tcol - k_stripe)) =
                        *tail_val_u16.add(my_t_idx);
                }
                my_t_idx += 1;
            }
        }

        let rem_cols = if k_stripe < k_us { k_us - k_stripe } else { 0 };
        let stripe_cols = if rem_cols < 256 { rem_cols } else { 256 };
        let num_subs = (stripe_cols + bk_x - 1) >> bk_x_shift;

        let mut sub = 0usize;
        while sub < num_subs {
            let k0 = k_stripe + (sub << bk_x_shift);
            load_x_smem_adaptive(x_bf16, x_smem_u32, bn_u32, x_stride_u32, tid, cta_n, nd_us, k0, k_us);
            syncthreads_ptx();

            let w_u32_off = (sub << bk_x_shift) >> 1;
            let r_top = (wm + group_id) * W_STRIDE_U32 + w_u32_off;
            let r_bot = (wm + group_id + 8) * W_STRIDE_U32 + w_u32_off;
            let c0_row = (xn0 + group_id) * x_stride_u32;
            let c1_row = (xn1 + group_id) * x_stride_u32;

            let mut ks = 0usize;
            while ks < k_steps_per_sub {
                let k_u32_0 = (ks << 3) + tid_in_grp;
                let k_u32_1 = k_u32_0 + 4;
                let a0 = *w_smem_u32.add(r_top + k_u32_0);
                let a1 = *w_smem_u32.add(r_bot + k_u32_0);
                let a2 = *w_smem_u32.add(r_top + k_u32_1);
                let a3 = *w_smem_u32.add(r_bot + k_u32_1);

                let b0_0 = *x_smem_u32.add(c0_row + k_u32_0);
                let b0_1 = *x_smem_u32.add(c0_row + k_u32_1);
                mma_m16n8k16_bf16_ptx(
                    &mut acc_n0.0, &mut acc_n0.1, &mut acc_n0.2, &mut acc_n0.3,
                    a0, a1, a2, a3, b0_0, b0_1,
                );
                if has_second_n {
                    let b1_0 = *x_smem_u32.add(c1_row + k_u32_0);
                    let b1_1 = *x_smem_u32.add(c1_row + k_u32_1);
                    mma_m16n8k16_bf16_ptx(
                        &mut acc_n1.0, &mut acc_n1.1, &mut acc_n1.2, &mut acc_n1.3,
                        a0, a1, a2, a3, b1_0, b1_1,
                    );
                }
                ks += 1;
            }
            syncthreads_ptx();
            sub += 1;
        }
        s += 1;
    }

    store_mma_subtile_linear(
        out_bf16, bias_u16, has_bias, m_us, nd_us,
        cta_m + wm, cta_n + xn0, group_id, tid_in_grp, acc_n0,
    );
    if has_second_n {
        store_mma_subtile_linear(
            out_bf16, bias_u16, has_bias, m_us, nd_us,
            cta_m + wm, cta_n + xn1, group_id, tid_in_grp, acc_n1,
        );
    }
}

/// Hardware `SM 8.0+` BF16 Tensor-Core `mma.sync` fused `Gate + Up + SiLU * Mul` for concatenated `[2 * inter_rows, k_cols]`
/// `cb10`/`cb11` plans (`24,064 B` `.shared`, `2` CTAs/SM, `0` global unpack scratch, `0` intermediate `[Gate; Up]` writes!).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_gated_mlp_mma_sm80_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    inter_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    has_bias: u32,
) {
    if inter_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let (bn_u32, bn_shift, bk_x, x_stride_u32, bk_x_shift) = select_bn_gear(num_drives);
    let tiles_m = (((inter_rows as u64) + 15) >> 4) as u32;
    let tiles_n = (((num_drives as u64) + (bn_u32 as u64) - 1) >> bn_shift) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn_swizzled(tiles_m, tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __cb10_gmma_smem[24064];\n\tcvta.shared.u64 {out}, __cb10_gmma_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u16 = smem_base as *mut u16;
    let w_smem_u16 = (smem_base + 2048) as *mut u16;
    let w_smem_u32 = w_smem_u16 as *mut u32;
    let x_smem_u32 = (smem_base + 18944) as *mut u32;

    let tid = _thread_idx_x() as usize;
    let n_threads: usize = if bn_u32 == 64 { 256 } else { 128 };
    let rows_per_warp: usize = if bn_u32 == 64 { 4 } else { 8 };
    let is_cb11 = scheme_bits == 11;
    let cb_cap: usize = if is_cb11 { 1024 } else { 512 };
    let mut ci = tid;
    while ci < cb_cap {
        *smem_cb_u16.add(ci) = (*mag_codebook_u16.add(ci)) & 0x7FFF;
        ci += n_threads;
    }
    syncthreads_ptx();

    let inter_us = inter_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let nd_us = num_drives as usize;
    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stride = ns_us * step_words;

    let cta_ch = (block_m as usize) * 16;
    let cta_n = (block_n as usize) * (bn_u32 as usize);
    let warp_id = tid >> 5;
    let lane = tid & 31;

    let my_r_local = warp_id * rows_per_warp + lane;
    let (my_valid, my_gr) = if lane < rows_per_warp {
        if my_r_local < 16 {
            let ch = cta_ch + my_r_local;
            (ch < inter_us, ch)
        } else {
            let ch = cta_ch + (my_r_local - 16);
            (ch < inter_us, inter_us + ch)
        }
    } else {
        (false, 0usize)
    };
    let (mut my_t_idx, my_t_end) = if my_valid {
        ((*tail_row_ptr.add(my_gr)) as usize, (*tail_row_ptr.add(my_gr + 1)) as usize)
    } else {
        (0usize, 0usize)
    };

    let group_id = lane >> 2;
    let tid_in_grp = lane & 3;
    // In all 3 gears, warp_id * 8 maps each active warp to one n=8 drive block across all 16 Gate + 16 Up channels!
    // (In Gear 1 bn=16 with 4 warps, warps 0..1 cover drives 0..16 while all 4 warps unpack 32 rows;
    //  in Gear 2 bn=32 with 4 warps, all 4 warps cover drives 0..32;
    //  in Gear 3 bn=64 with 8 warps, all 8 warps cover drives 0..64 -> ONLY 8 acc registers per thread!)
    let xn = warp_id * 8;
    let warp_active = xn < (bn_u32 as usize);

    let mut gate_acc = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut up_acc = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let k_steps_per_sub = bk_x >> 4;

    let mut s = 0usize;
    while s < ns_us {
        let k_stripe = s << 8;
        let col_lo_w = k_stripe + (lane << 3);

        let mut r_off = 0usize;
        while r_off < rows_per_warp {
            let r_local = warp_id * rows_per_warp + r_off;
            let (ch_ok, gr) = if r_local < 16 {
                let ch = cta_ch + r_local;
                (ch < inter_us, ch)
            } else {
                let ch = cta_ch + (r_local - 16);
                (ch < inter_us, inter_us + ch)
            };
            let dst = w_smem_u32.add(r_local * W_STRIDE_U32 + (lane << 2));
            if ch_ok && col_lo_w < k_us {
                let sb = packed_stripes_u32.add(gr * row_stride + s * step_words);
                let (p0, p1, p2, p3) =
                    unpack_cb10_lane8_u16x2(sb, lane, smem_cb_u16, is_cb11, col_lo_w, k_us);
                *dst = p0;
                *dst.add(1) = p1;
                *dst.add(2) = p2;
                *dst.add(3) = p3;
            } else {
                *dst = 0;
                *dst.add(1) = 0;
                *dst.add(2) = 0;
                *dst.add(3) = 0;
            }
            r_off += 1;
        }
        syncthreads_ptx();

        if my_valid {
            let k_hi = if k_stripe + 256 < k_us { k_stripe + 256 } else { k_us };
            while my_t_idx < my_t_end {
                let tcol = read_tail_col(tail_col_ptr, tail_cols_is_u16, my_t_idx);
                if tcol >= k_hi {
                    break;
                }
                if tcol >= k_stripe {
                    *w_smem_u16.add(my_r_local * W_STRIDE_U16 + (tcol - k_stripe)) =
                        *tail_val_u16.add(my_t_idx);
                }
                my_t_idx += 1;
            }
        }

        let rem_cols = if k_stripe < k_us { k_us - k_stripe } else { 0 };
        let stripe_cols = if rem_cols < 256 { rem_cols } else { 256 };
        let num_subs = (stripe_cols + bk_x - 1) >> bk_x_shift;

        let mut sub = 0usize;
        while sub < num_subs {
            let k0 = k_stripe + (sub << bk_x_shift);
            load_x_smem_adaptive(x_bf16, x_smem_u32, bn_u32, x_stride_u32, tid, cta_n, nd_us, k0, k_us);
            syncthreads_ptx();

            if warp_active {
                let w_u32_off = (sub << bk_x_shift) >> 1;
                let rg_top = group_id * W_STRIDE_U32 + w_u32_off;
                let rg_bot = (8 + group_id) * W_STRIDE_U32 + w_u32_off;
                let ru_top = (16 + group_id) * W_STRIDE_U32 + w_u32_off;
                let ru_bot = (24 + group_id) * W_STRIDE_U32 + w_u32_off;
                let c_row = (xn + group_id) * x_stride_u32;

                let mut ks = 0usize;
                while ks < k_steps_per_sub {
                    let k_u32_0 = (ks << 3) + tid_in_grp;
                    let k_u32_1 = k_u32_0 + 4;

                    let ag0 = *w_smem_u32.add(rg_top + k_u32_0);
                    let ag1 = *w_smem_u32.add(rg_bot + k_u32_0);
                    let ag2 = *w_smem_u32.add(rg_top + k_u32_1);
                    let ag3 = *w_smem_u32.add(rg_bot + k_u32_1);

                    let au0 = *w_smem_u32.add(ru_top + k_u32_0);
                    let au1 = *w_smem_u32.add(ru_bot + k_u32_0);
                    let au2 = *w_smem_u32.add(ru_top + k_u32_1);
                    let au3 = *w_smem_u32.add(ru_bot + k_u32_1);

                    let b0 = *x_smem_u32.add(c_row + k_u32_0);
                    let b1 = *x_smem_u32.add(c_row + k_u32_1);

                    mma_m16n8k16_bf16_ptx(
                        &mut gate_acc.0, &mut gate_acc.1, &mut gate_acc.2, &mut gate_acc.3,
                        ag0, ag1, ag2, ag3, b0, b1,
                    );
                    mma_m16n8k16_bf16_ptx(
                        &mut up_acc.0, &mut up_acc.1, &mut up_acc.2, &mut up_acc.3,
                        au0, au1, au2, au3, b0, b1,
                    );
                    ks += 1;
                }
            }
            syncthreads_ptx();
            sub += 1;
        }
        s += 1;
    }

    if warp_active {
        store_mma_subtile_swiglu(
            out_bf16, bias_u16, has_bias, inter_us, nd_us,
            cta_ch, cta_n + xn, group_id, tid_in_grp, gate_acc, up_acc,
        );
    }
}

/// Hardware `SM 8.0+` BF16 Tensor-Core `mma.sync` fused `Gate + Up + SiLU * Mul` for concatenated `[2 * inter_rows, k_cols]`
/// `12-bit` `cb12` plans (`30,208 B` `.shared`, `0` global unpack scratch, `0` intermediate activation writes!).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_gated_mlp_mma_sm80_ptx(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    inter_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    has_bias: u32,
) {
    if inter_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let (bn_u32, bn_shift, bk_x, x_stride_u32, bk_x_shift) = select_bn_gear(num_drives);
    let tiles_m = (((inter_rows as u64) + 15) >> 4) as u32;
    let tiles_n = (((num_drives as u64) + (bn_u32 as u64) - 1) >> bn_shift) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn_swizzled(tiles_m, tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __cb12_gmma_smem[30208];\n\tcvta.shared.u64 {out}, __cb12_gmma_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u16 = smem_base as *mut u16;
    let w_smem_u16 = (smem_base + 8192) as *mut u16;
    let w_smem_u32 = w_smem_u16 as *mut u32;
    let x_smem_u32 = (smem_base + 25088) as *mut u32;

    let tid = _thread_idx_x() as usize;
    let n_threads: usize = if bn_u32 == 64 { 256 } else { 128 };
    let rows_per_warp: usize = if bn_u32 == 64 { 4 } else { 8 };
    let mut ci = tid;
    while ci < 4096 {
        *smem_cb_u16.add(ci) = *codebook_u16.add(ci);
        ci += n_threads;
    }
    syncthreads_ptx();

    let inter_us = inter_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let nd_us = num_drives as usize;
    let row_stride = ns_us * 96;

    let cta_ch = (block_m as usize) * 16;
    let cta_n = (block_n as usize) * (bn_u32 as usize);
    let warp_id = tid >> 5;
    let lane = tid & 31;

    let my_r_local = warp_id * rows_per_warp + lane;
    let (my_valid, my_gr) = if lane < rows_per_warp {
        if my_r_local < 16 {
            let ch = cta_ch + my_r_local;
            (ch < inter_us, ch)
        } else {
            let ch = cta_ch + (my_r_local - 16);
            (ch < inter_us, inter_us + ch)
        }
    } else {
        (false, 0usize)
    };
    let (mut my_t_idx, my_t_end) = if my_valid {
        ((*tail_row_ptr.add(my_gr)) as usize, (*tail_row_ptr.add(my_gr + 1)) as usize)
    } else {
        (0usize, 0usize)
    };

    let group_id = lane >> 2;
    let tid_in_grp = lane & 3;
    let xn = warp_id * 8;
    let warp_active = xn < (bn_u32 as usize);

    let mut gate_acc = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut up_acc = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let k_steps_per_sub = bk_x >> 4;

    let mut s = 0usize;
    while s < ns_us {
        let k_stripe = s << 8;
        let col_lo_w = k_stripe + (lane << 3);

        let mut r_off = 0usize;
        while r_off < rows_per_warp {
            let r_local = warp_id * rows_per_warp + r_off;
            let (ch_ok, gr) = if r_local < 16 {
                let ch = cta_ch + r_local;
                (ch < inter_us, ch)
            } else {
                let ch = cta_ch + (r_local - 16);
                (ch < inter_us, inter_us + ch)
            };
            let dst = w_smem_u32.add(r_local * W_STRIDE_U32 + (lane << 2));
            if ch_ok && col_lo_w < k_us {
                let sb = packed_stripes_u32.add(gr * row_stride + s * 96);
                let (p0, p1, p2, p3) =
                    unpack_cb12_lane8_u16x2(sb, lane, smem_cb_u16, col_lo_w, k_us);
                *dst = p0;
                *dst.add(1) = p1;
                *dst.add(2) = p2;
                *dst.add(3) = p3;
            } else {
                *dst = 0;
                *dst.add(1) = 0;
                *dst.add(2) = 0;
                *dst.add(3) = 0;
            }
            r_off += 1;
        }
        syncthreads_ptx();

        if my_valid {
            let k_hi = if k_stripe + 256 < k_us { k_stripe + 256 } else { k_us };
            while my_t_idx < my_t_end {
                let tcol = (*tail_col_u32.add(my_t_idx)) as usize;
                if tcol >= k_hi {
                    break;
                }
                if tcol >= k_stripe {
                    *w_smem_u16.add(my_r_local * W_STRIDE_U16 + (tcol - k_stripe)) =
                        *tail_val_u16.add(my_t_idx);
                }
                my_t_idx += 1;
            }
        }

        let rem_cols = if k_stripe < k_us { k_us - k_stripe } else { 0 };
        let stripe_cols = if rem_cols < 256 { rem_cols } else { 256 };
        let num_subs = (stripe_cols + bk_x - 1) >> bk_x_shift;

        let mut sub = 0usize;
        while sub < num_subs {
            let k0 = k_stripe + (sub << bk_x_shift);
            load_x_smem_adaptive(x_bf16, x_smem_u32, bn_u32, x_stride_u32, tid, cta_n, nd_us, k0, k_us);
            syncthreads_ptx();

            if warp_active {
                let w_u32_off = (sub << bk_x_shift) >> 1;
                let rg_top = group_id * W_STRIDE_U32 + w_u32_off;
                let rg_bot = (8 + group_id) * W_STRIDE_U32 + w_u32_off;
                let ru_top = (16 + group_id) * W_STRIDE_U32 + w_u32_off;
                let ru_bot = (24 + group_id) * W_STRIDE_U32 + w_u32_off;
                let c_row = (xn + group_id) * x_stride_u32;

                let mut ks = 0usize;
                while ks < k_steps_per_sub {
                    let k_u32_0 = (ks << 3) + tid_in_grp;
                    let k_u32_1 = k_u32_0 + 4;

                    let ag0 = *w_smem_u32.add(rg_top + k_u32_0);
                    let ag1 = *w_smem_u32.add(rg_bot + k_u32_0);
                    let ag2 = *w_smem_u32.add(rg_top + k_u32_1);
                    let ag3 = *w_smem_u32.add(rg_bot + k_u32_1);

                    let au0 = *w_smem_u32.add(ru_top + k_u32_0);
                    let au1 = *w_smem_u32.add(ru_bot + k_u32_0);
                    let au2 = *w_smem_u32.add(ru_top + k_u32_1);
                    let au3 = *w_smem_u32.add(ru_bot + k_u32_1);

                    let b0 = *x_smem_u32.add(c_row + k_u32_0);
                    let b1 = *x_smem_u32.add(c_row + k_u32_1);

                    mma_m16n8k16_bf16_ptx(
                        &mut gate_acc.0, &mut gate_acc.1, &mut gate_acc.2, &mut gate_acc.3,
                        ag0, ag1, ag2, ag3, b0, b1,
                    );
                    mma_m16n8k16_bf16_ptx(
                        &mut up_acc.0, &mut up_acc.1, &mut up_acc.2, &mut up_acc.3,
                        au0, au1, au2, au3, b0, b1,
                    );
                    ks += 1;
                }
            }
            syncthreads_ptx();
            sub += 1;
        }
        s += 1;
    }

    if warp_active {
        store_mma_subtile_swiglu(
            out_bf16, bias_u16, has_bias, inter_us, nd_us,
            cta_ch, cta_n + xn, group_id, tid_in_grp, gate_acc, up_acc,
        );
    }
}
