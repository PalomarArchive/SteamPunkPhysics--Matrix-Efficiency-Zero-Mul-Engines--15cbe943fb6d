//! Pure-Rust `#![no_std]` NVIDIA PTX (`nvptx64-nvidia-cuda`, `SM 7.0+`) zero-multiplier
//! `SharedTernaryHornerT4` exact BF16 and signed-byte (`INT8`) GPU kernels.
//!
//! Zero floating-point or integer weight multiplications are executed in the `T4` BF16
//! or `INT8` shared-subset engines.
//! - For BF16: input drives decode once into a shared 36-addition 4-column signed ternary
//!   table (`T4`) in L2/global memory; zero-`.local`-spill GPU warps fold active global NAF
//!   bit-planes top-down (`acc = (acc + psum) << sh`) across certified `Fast64` and `Fast128`
//!   register lanes (with an isolated cold `Full576` kernel for extreme `>126`-bit dynamic
//!   range inputs), performing a single exact IEEE-754 round-to-nearest-even projection from
//!   `2^-266` units to BF16 (plus optional fused BF16 bias addition).
//! - For `INT8 x INT8 -> INT32`: `int8_subset8_pack_a_ptx`, `int8_nibble4_acquire_b_ptx`, and
//!   `.shared`-memory-tiled `int8_subset8_read_tiled_ptx` evaluate exact signed-byte matrix
//!   products using pure integer additions and bit shifts (`0` data multiplications), paired
//!   with a matched `.shared`-memory-tiled `mad.lo.s32` comparator (`int8_direct_imul_tiled_ptx`).

#![no_std]
#![feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)]

use core::arch::asm;
use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompiledRow {
    pub e_min: u16,
    pub max_rel_shift: u16,
    pub nnz_bits: u8,
    pub pad0: u8,
    pub pad1: u16,
    pub slot_base: u32,
    pub item_start: u32,
    pub item_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CsdPlane {
    // 4-byte header: bits [7:0] = shift_to_next (0..=255), [17:8] = slot_count (0..=1023), [31:18] = sub_panel (0..=16383)
    pub packed: u32,
}

impl CsdPlane {
    #[inline(always)]
    pub const fn shift_to_next(self) -> u32 {
        self.packed & 0xFF
    }

    #[inline(always)]
    pub const fn slot_count(self) -> usize {
        ((self.packed >> 8) & 0x3FF) as usize
    }

    #[inline(always)]
    pub const fn sub_panel(self) -> usize {
        (self.packed >> 18) as usize
    }
}

pub const T4_SUBPANEL_BLOCKS4: u32 = 640; // 2,560 cols (51,840 <= 65,535 u16 slots; K <= 2,560 single-subpanel pass!)
pub const T4_SUBPANEL_SLOTS: usize = (T4_SUBPANEL_BLOCKS4 as usize) * 81;
pub const T4_COL_FLAG_AFFINE_BIAS: u32 = 0x8000_0000;

pub const DRV_FLAG_ALL_ZERO: u32 = 1;
pub const DRV_FLAG_PANEL_OK: u32 = 2;
pub const DRV_FLAG_NONFINITE: u32 = 4;

/* ---------------- Hardware PTX Bit, Barrier & Warp-Shuffle Primitives ---------------- */

#[inline(always)]
unsafe fn syncthreads_ptx() {
    core::arch::nvptx::_syncthreads();
}

#[inline(always)]
unsafe fn clz64(x: u64) -> u32 {
    let out: u32;
    asm!(
        "clz.b64 {out}, {x};",
        out = out(reg32) out,
        x = in(reg64) x,
        options(nostack, nomem, pure)
    );
    out
}

#[inline(always)]
unsafe fn clz32(x: u32) -> u32 {
    let out: u32;
    asm!(
        "clz.b32 {out}, {x};",
        out = out(reg32) out,
        x = in(reg32) x,
        options(nostack, nomem, pure)
    );
    out
}

#[inline(always)]
unsafe fn ctz32_nonzero(x: u32) -> u32 {
    let out: u32;
    asm!(
        "{{\n\t.reg .b32 %r_rev;\n\tbrev.b32 %r_rev, {x};\n\tclz.b32 {out}, %r_rev;\n\t}}",
        out = out(reg32) out,
        x = in(reg32) x,
        options(nostack, nomem, pure)
    );
    out
}

#[inline(always)]
unsafe fn bitlen64_ptx(x: u64) -> u32 {
    if x == 0 {
        0
    } else {
        64 - clz64(x)
    }
}

#[inline(always)]
unsafe fn ceil_log2_u32_ptx(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - clz32(n - 1)
    }
}

#[inline(always)]
unsafe fn shfl_bfly_u32(val: u32, lane_mask: u32) -> u32 {
    let out: u32;
    asm!(
        "shfl.sync.bfly.b32 {out}, {val}, {mask}, 0x1f, 0xffffffff;",
        out = out(reg32) out,
        val = in(reg32) val,
        mask = in(reg32) lane_mask,
        options(nostack, nomem)
    );
    out
}

#[inline(always)]
unsafe fn shfl_bfly_i64(val: i64, lane_mask: u32) -> i64 {
    let u = val as u64;
    let lo = shfl_bfly_u32(u as u32, lane_mask);
    let hi = shfl_bfly_u32((u >> 32) as u32, lane_mask);
    (((hi as u64) << 32) | (lo as u64)) as i64
}

#[inline(always)]
fn abs_i64_u64(v: i64) -> u64 {
    if v < 0 {
        0u64.wrapping_sub(v as u64)
    } else {
        v as u64
    }
}

/* ---------------- Exact 2^-266 Single-Rounding & Fused BF16 Bias Add ---------------- */

#[inline(always)]
unsafe fn round_scaled_u64_to_bf16_ptx(mag: u64, sgn: i32, scale_shift: u32) -> u16 {
    if mag == 0 || sgn == 0 {
        return 0x0000;
    }
    let sign_bit: u16 = if sgn < 0 { 0x8000 } else { 0x0000 };
    let top_bit = 63 - clz64(mag);
    let msb = (scale_shift as i32) + (top_bit as i32);
    let exp2 = msb - 266;

    if exp2 >= -126 {
        if exp2 > 127 {
            return sign_bit | 0x7F80;
        }
        let mut sig8: u32;
        if top_bit >= 8 {
            let shift_to_lsb = top_bit - 7;
            sig8 = (mag >> shift_to_lsb) as u32;
            let guard = ((mag >> (shift_to_lsb - 1)) & 1) as u32;
            let mut any_below = false;
            if shift_to_lsb >= 2 {
                let mask = (1u64 << (shift_to_lsb - 1)) - 1;
                if (mag & mask) != 0 {
                    any_below = true;
                }
            }
            sig8 += guard & (if any_below { 1 } else { sig8 & 1 });
        } else {
            sig8 = (mag << (7 - top_bit)) as u32;
        }
        let mut biased_e = exp2 + 127;
        if sig8 >= 256 {
            sig8 >>= 1;
            biased_e += 1;
            if biased_e >= 255 {
                return sign_bit | 0x7F80;
            }
        }
        sign_bit | ((biased_e as u16) << 7) | ((sig8 as u16) & 0x7F)
    } else {
        let mut frac: u32;
        if scale_shift >= 133 {
            frac = (mag << (scale_shift - 133)) as u32;
        } else {
            let rsh = 133 - scale_shift;
            frac = if rsh >= 64 { 0 } else { (mag >> rsh) as u32 };
            let g_bit = rsh - 1;
            let guard = if g_bit >= 64 {
                0
            } else {
                ((mag >> g_bit) & 1) as u32
            };
            let any_below = if g_bit >= 64 {
                true
            } else if g_bit > 0 {
                let mask = (1u64 << g_bit) - 1u64;
                (mag & mask) != 0
            } else {
                false
            };
            frac += guard & (if any_below { 1 } else { frac & 1 });
            if frac >= 128 {
                return sign_bit | (1u16 << 7);
            }
        }
        sign_bit | (frac as u16)
    }
}

#[inline(always)]
unsafe fn round_scaled_i128_to_bf16_ptx(lo: u64, hi: i64, scale_shift: u32) -> u16 {
    if lo == 0 && hi == 0 {
        return 0x0000;
    }
    let sgn = if hi < 0 { -1 } else { 1 };
    let (mlo, mhi) = if hi < 0 {
        let nlo = (!lo).wrapping_add(1);
        let nhi = (!hi as u64).wrapping_add(if nlo == 0 { 1 } else { 0 });
        (nlo, nhi)
    } else {
        (lo, hi as u64)
    };
    if mhi == 0 {
        return round_scaled_u64_to_bf16_ptx(mlo, sgn, scale_shift);
    }
    let hi_bits = bitlen64_ptx(mhi);
    let top64 = if hi_bits == 64 {
        mhi | (if mlo != 0 { 1 } else { 0 })
    } else {
        let mut t = (mhi << (64 - hi_bits)) | (mlo >> hi_bits);
        let rem_mask = (1u64 << hi_bits) - 1;
        if (mlo & rem_mask) != 0 {
            t |= 1;
        }
        t
    };
    round_scaled_u64_to_bf16_ptx(top64, sgn, scale_shift + hi_bits)
}

/// Exact IEEE-754 RNE BF16 + BF16 addition (via exact FP32 RNE add + RNE BF16 round, zero FMA).
#[inline(always)]
unsafe fn add_bf16_bias_rne_ptx(proj_bf16: u16, bias_bf16: u16) -> u16 {
    let a_bits = (proj_bf16 as u32) << 16;
    let b_bits = (bias_bf16 as u32) << 16;
    let sum_bits: u32;
    asm!(
        "{{\n\t.reg .f32 %fa, %fb, %fs;\n\tmov.b32 %fa, {a};\n\tmov.b32 %fb, {b};\n\tadd.rn.f32 %fs, %fa, %fb;\n\tmov.b32 {out}, %fs;\n\t}}",
        out = out(reg32) sum_bits,
        a = in(reg32) a_bits,
        b = in(reg32) b_bits,
        options(nostack, nomem, pure)
    );
    if (sum_bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((sum_bits >> 16) as u16) | 0x0040;
    }
    let lsb = (sum_bits >> 16) & 1;
    let bias = 0x7FFF + lsb;
    (sum_bits.wrapping_add(bias) >> 16) as u16
}

/* ---------------- 128-bit Two-Limb Helpers (Zero compiler_builtins Intrinsics) ---------------- */

#[inline(always)]
fn i128_add_i64_and_shl(lo: &mut u64, hi: &mut i64, psum: i64, sh: u32) {
    let p_lo = psum as u64;
    let p_hi: i64 = if psum < 0 { -1 } else { 0 };
    let new_lo = (*lo).wrapping_add(p_lo);
    let carry = if new_lo < *lo { 1u64 } else { 0u64 };
    let mut cur_hi = ((*hi as u64).wrapping_add(p_hi as u64).wrapping_add(carry)) as i64;
    let mut cur_lo = new_lo;

    if sh > 0 {
        if sh < 64 {
            cur_hi = (((cur_hi as u64) << sh) | (cur_lo >> (64 - sh))) as i64;
            cur_lo <<= sh;
        } else if sh < 128 {
            cur_hi = (cur_lo << (sh - 64)) as i64;
            cur_lo = 0;
        } else {
            cur_hi = 0;
            cur_lo = 0;
        }
    }
    *lo = cur_lo;
    *hi = cur_hi;
}

/* ---------------- Bank Routing Helper (Up to 3 Fused Sibling Banks Per Launch!) ---------------- */

#[inline(always)]
unsafe fn write_fused_bank_output(
    rel_r: u32,
    drive_idx: u32,
    val_bf16: u16,
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    out0: *mut u16,
    out1: *mut u16,
    out2: *mut u16,
    bias0: *const u16,
    bias1: *const u16,
    bias2: *const u16,
) {
    if rel_r < b0_end {
        let local_r = rel_r as usize;
        let m = b0_end as usize;
        let out_val = if !bias0.is_null() {
            add_bf16_bias_rne_ptx(val_bf16, *bias0.add(local_r))
        } else {
            val_bf16
        };
        *out0.add((drive_idx as usize) * m + local_r) = out_val;
    } else if rel_r < b1_end {
        let local_r = (rel_r - b0_end) as usize;
        let m = (b1_end - b0_end) as usize;
        let out_val = if !bias1.is_null() {
            add_bf16_bias_rne_ptx(val_bf16, *bias1.add(local_r))
        } else {
            val_bf16
        };
        *out1.add((drive_idx as usize) * m + local_r) = out_val;
    } else if rel_r < b2_end {
        let local_r = (rel_r - b1_end) as usize;
        let m = (b2_end - b1_end) as usize;
        let out_val = if !bias2.is_null() {
            add_bf16_bias_rne_ptx(val_bf16, *bias2.add(local_r))
        } else {
            val_bf16
        };
        *out2.add((drive_idx as usize) * m + local_r) = out_val;
    }
}

/* ---------------- Kernel 1a: Per-Drive BF16 Exponent-Span & Headroom Scanner ---------------- */
/* Launch with gridDim.x = 1, blockDim.x = pw * 32 (pw <= 32 -> 1..32 warps in a single CTA). */

#[no_mangle]
pub unsafe extern "ptx-kernel" fn t4_scan_drives_ptx(
    x_bf16: *const u16,
    columns: u32,
    d_offset: u32,
    pw: u32,
    max_row_extra: u32,
    drv_s_min: *mut u16,
    drv_mag_bits: *mut u32,
    drv_flags: *mut u32,
    any_wide_out: *mut u32,
) {
    let tid = _thread_idx_x() as u32;
    if tid == 0 {
        *any_wide_out = 0;
    }
    syncthreads_ptx();

    let p = tid >> 5;
    let lane = tid & 31;
    if p >= pw {
        return;
    }

    let has_affine = (columns & T4_COL_FLAG_AFFINE_BIAS) != 0;
    let input_cols = columns & 0x7FFF_FFFF;
    let eff_cols = if has_affine { input_cols + 1 } else { input_cols };

    let row_ptr = x_bf16.add(((d_offset + p) as usize) * (input_cols as usize));
    let mut min_sh: u32 = 0xFFFF;
    let mut max_top: u32 = 0;
    let mut nz_any: u32 = 0;
    let mut nonfinite: u32 = 0;

    let mut j = lane;
    while j < eff_cols {
        let w = if j < input_cols {
            *row_ptr.add(j as usize)
        } else {
            0x3F80u16
        };
        let e = ((w >> 7) & 0xFF) as u32;
        if e == 255 {
            nonfinite = 1;
        } else {
            let f = (w & 0x7F) as u32;
            let mant = if e == 0 { f } else { 128 + f };
            if mant != 0 {
                nz_any = 1;
                let tz = ctz32_nonzero(mant);
                let odd = mant >> tz;
                let sh = (if e == 0 { 0 } else { e - 1 }) + tz;
                if sh < min_sh {
                    min_sh = sh;
                }
                let top = sh + (32 - clz32(odd));
                if top > max_top {
                    max_top = top;
                }
            }
        }
        j += 32;
    }

    // 32-lane warp butterfly reduction
    let mut mask = 16u32;
    while mask >= 1 {
        let o_min = shfl_bfly_u32(min_sh, mask);
        if o_min < min_sh {
            min_sh = o_min;
        }
        let o_max = shfl_bfly_u32(max_top, mask);
        if o_max > max_top {
            max_top = o_max;
        }
        nz_any |= shfl_bfly_u32(nz_any, mask);
        nonfinite |= shfl_bfly_u32(nonfinite, mask);
        mask >>= 1;
    }

    if lane == 0 {
        if nonfinite != 0 {
            *drv_s_min.add(p as usize) = 0;
            *drv_mag_bits.add(p as usize) = 0;
            *drv_flags.add(p as usize) = DRV_FLAG_NONFINITE;
        } else if nz_any == 0 {
            *drv_s_min.add(p as usize) = 0;
            *drv_mag_bits.add(p as usize) = 0;
            *drv_flags.add(p as usize) = DRV_FLAG_ALL_ZERO | DRV_FLAG_PANEL_OK;
        } else {
            let mb = max_top - min_sh;
            let max_sub_cols = T4_SUBPANEL_BLOCKS4 * 4;
            let sub_cols = if eff_cols > max_sub_cols { max_sub_cols } else { eff_cols };
            let plane_headroom = ceil_log2_u32_ptx(sub_cols + 4);
            let pok = mb <= 59
                && (mb + plane_headroom) <= 62
                && (mb + max_row_extra) <= 126;
            *drv_s_min.add(p as usize) = min_sh as u16;
            *drv_mag_bits.add(p as usize) = mb;
            if pok {
                *drv_flags.add(p as usize) = DRV_FLAG_PANEL_OK;
            } else {
                *drv_flags.add(p as usize) = 0;
                *any_wide_out = 1;
            }
        }
    }
}

/* ---------------- Kernel 1b: Parallel 36-Add Coalesced T4 Table Builder ---------------- */
/* Launch with total threads >= nb4 * pw_stride (each thread owns 1 (block4, drive_lane)). */

#[no_mangle]
pub unsafe extern "ptx-kernel" fn t4_build_table_ptx(
    x_bf16: *const u16,
    columns: u32,
    nb4: u32,
    d_offset: u32,
    pw: u32,
    pw_shift: u32, // log2(pw_stride) in {0, 2, 3, 4, 5} -> pw_stride in {1, 4, 8, 16, 32}
    drv_s_min: *const u16,
    drv_flags: *const u32,
    t4_panel: *mut i64, // [(nb4 * 81) * pw_stride]
) {
    let sh = pw_shift & 7;
    let pw_stride = 1u32 << sh;
    let tid = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32;
    let total = nb4 << sh;
    if tid >= total {
        return;
    }

    let blk = tid >> sh;
    let p = tid & (pw_stride - 1);
    let stride = pw_stride as usize;
    let blk_dst = t4_panel.add((blk as usize) * 81 * stride + (p as usize));

    let active = if p < pw {
        let fl = *drv_flags.add(p as usize);
        (fl & DRV_FLAG_ALL_ZERO) == 0 && (fl & DRV_FLAG_PANEL_OK) != 0
    } else {
        false
    };

    if !active {
        let mut c = 0usize;
        while c < 81 {
            *blk_dst.add(c * stride) = 0;
            c += 1;
        }
        return;
    }

    let has_affine = (columns & T4_COL_FLAG_AFFINE_BIAS) != 0;
    let input_cols = columns & 0x7FFF_FFFF;
    let eff_cols = if has_affine { input_cols + 1 } else { input_cols };

    let s_min = (*drv_s_min.add(p as usize)) as u32;
    let in_row = x_bf16.add(((d_offset + p) as usize) * (input_cols as usize));
    let base_col = blk * 4;

    let decode_scaled = |col: u32| -> i64 {
        if col >= eff_cols {
            return 0;
        }
        let w = if col < input_cols {
            unsafe { *in_row.add(col as usize) }
        } else {
            0x3F80u16
        };
        let e = ((w >> 7) & 0xFF) as u32;
        let f = (w & 0x7F) as u32;
        let mant = if e == 0 { f } else { 128 + f };
        if mant == 0 {
            return 0;
        }
        let tz = unsafe { ctz32_nonzero(mant) };
        let odd = (mant >> tz) as u64;
        let sh_w = (if e == 0 { 0 } else { e - 1 }) + tz;
        let mag = (odd << (sh_w - s_min)) as i64;
        if (w & 0x8000) != 0 {
            -mag
        } else {
            mag
        }
    };

    let x0 = decode_scaled(base_col);
    let x1 = decode_scaled(base_col + 1);
    let x2 = decode_scaled(base_col + 2);
    let x3 = decode_scaled(base_col + 3);

    let x0p1 = x0 + x1;
    let x0m1 = x0 - x1;
    let p01 = [-x0p1, -x1, x0m1, -x0, 0, x0, -x0m1, x1, x0p1];

    let x2p3 = x2 + x3;
    let x2m3 = x2 - x3;
    let p23 = [-x2p3, -x3, x2m3, -x2, 0, x2, -x2m3, x3, x2p3];

    *blk_dst.add(40 * stride) = 0;
    let mut c23 = 0usize;
    while c23 < 9 {
        let v23 = p23[c23];
        let mut c01 = 0usize;
        while c01 < 9 {
            let code = c01 + 9 * c23;
            if code > 40 {
                let val = if c01 == 4 {
                    v23
                } else if c23 == 4 {
                    p01[c01]
                } else {
                    p01[c01] + v23
                };
                *blk_dst.add(code * stride) = val;
                *blk_dst.add((80 - code) * stride) = -val;
            }
            c01 += 1;
        }
        c23 += 1;
    }
}

/* ---------------- Kernel 2a: Zero-Spill 8-Lane Subwarp-Cooperative Single-Drive Kernel ---------------- */
/* Launch with blockDim.x = 256 (32 rows per block, 8 threads cooperating per row; 0 .local bytes). */

#[no_mangle]
pub unsafe extern "ptx-kernel" fn t4_fold_coop8_1drive_ptx(
    rows: *const CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    slots_is_u16: u32,
    nb4: u32,
    row_base: u32,
    row_limit: u32,
    d_offset: u32,
    drv_s_min: *const u16,
    drv_mag_bits: *const u32,
    drv_flags: *const u32,
    t4_table: *const i64, // [nb4 * 81]
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    out0: *mut u16,
    out1: *mut u16,
    out2: *mut u16,
    bias0: *const u16,
    bias1: *const u16,
    bias2: *const u16,
) {
    let tid = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32;
    let sub_lane = tid & 7;
    let gr = row_base + (tid >> 3);
    if gr >= row_limit {
        return;
    }

    let fl = *drv_flags;
    // Extreme >126-bit drives are handled by the isolated cold `t4_fold_full576_fallback_ptx` kernel
    // so this hot decode kernel maintains 0 bytes of `.local` stack and peak SM 8.6 occupancy!
    if (fl & DRV_FLAG_PANEL_OK) == 0 {
        return;
    }

    let rel_r = gr - row_base;
    if (fl & DRV_FLAG_ALL_ZERO) != 0 {
        if sub_lane == 0 {
            write_fused_bank_output(
                rel_r, d_offset, 0x0000, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1,
                bias2,
            );
        }
        return;
    }

    let crow = *rows.add(gr as usize);
    if crow.item_count == 0 {
        if sub_lane == 0 {
            write_fused_bank_output(
                rel_r, d_offset, 0x0000, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1,
                bias2,
            );
        }
        return;
    }

    let is_u16 = slots_is_u16 != 0;
    let single_sp = nb4 <= T4_SUBPANEL_BLOCKS4;
    let s_min = *drv_s_min;
    let mb = *drv_mag_bits;
    let req_bits = mb + (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 2;
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;

    if req_bits <= 62 {
        let mut acc: i64 = 0;
        let mut pi = 0usize;
        while pi < p_cnt {
            let pl = *planes.add(p_start + pi);
            let t4_sp = if single_sp {
                t4_table
            } else {
                t4_table.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
            };
            let cnt = pl.slot_count();
            let base_slot = slot_cur;
            slot_cur += cnt;
            let mut partial: i64 = 0;
            let mut k = sub_lane as usize;
            if is_u16 {
                let sl = slots_u16.add(base_slot);
                while k < cnt {
                    partial += *t4_sp.add((*sl.add(k)) as usize);
                    k += 8;
                }
            } else {
                let sl = slots_u32.add(base_slot);
                while k < cnt {
                    partial += *t4_sp.add((*sl.add(k)) as usize);
                    k += 8;
                }
            }
            partial += shfl_bfly_i64(partial, 4);
            partial += shfl_bfly_i64(partial, 2);
            partial += shfl_bfly_i64(partial, 1);

            if sub_lane == 0 {
                acc = acc.wrapping_add(partial);
                let sh = pl.shift_to_next();
                if sh > 0 {
                    acc = ((acc as u64) << sh) as i64;
                }
            }
            pi += 1;
        }
        if sub_lane == 0 {
            let res = if acc == 0 {
                0x0000
            } else {
                let sc = (crow.e_min as u32) + (s_min as u32);
                round_scaled_u64_to_bf16_ptx(abs_i64_u64(acc), if acc < 0 { -1 } else { 1 }, sc)
            };
            write_fused_bank_output(
                rel_r, d_offset, res, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1, bias2,
            );
        }
    } else {
        let mut acc_lo: u64 = 0;
        let mut acc_hi: i64 = 0;
        let mut pi = 0usize;
        while pi < p_cnt {
            let pl = *planes.add(p_start + pi);
            let t4_sp = if single_sp {
                t4_table
            } else {
                t4_table.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
            };
            let cnt = pl.slot_count();
            let base_slot = slot_cur;
            slot_cur += cnt;
            let mut partial: i64 = 0;
            let mut k = sub_lane as usize;
            if is_u16 {
                let sl = slots_u16.add(base_slot);
                while k < cnt {
                    partial += *t4_sp.add((*sl.add(k)) as usize);
                    k += 8;
                }
            } else {
                let sl = slots_u32.add(base_slot);
                while k < cnt {
                    partial += *t4_sp.add((*sl.add(k)) as usize);
                    k += 8;
                }
            }
            partial += shfl_bfly_i64(partial, 4);
            partial += shfl_bfly_i64(partial, 2);
            partial += shfl_bfly_i64(partial, 1);

            if sub_lane == 0 {
                i128_add_i64_and_shl(&mut acc_lo, &mut acc_hi, partial, pl.shift_to_next());
            }
            pi += 1;
        }
        if sub_lane == 0 {
            let sc = (crow.e_min as u32) + (s_min as u32);
            let res = round_scaled_i128_to_bf16_ptx(acc_lo, acc_hi, sc);
            write_fused_bank_output(
                rel_r, d_offset, res, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1, bias2,
            );
        }
    }
}

/* ---------------- Kernel 2b: Zero-Spill Warp-Uniform Multi-Drive Panel Horner Kernel ---------------- */
/* One full 32-lane warp owns 1 matrix row (`gr = row_base + (tid >> 5)`), eliminating intra-warp row
 * divergence across `pw_stride in {4, 8, 16, 32}` (`coop = 32 / pw_stride` cooperating slot lanes per drive).
 * Zero `.local` stack bytes! */

#[no_mangle]
pub unsafe extern "ptx-kernel" fn t4_fold_panel_ptx(
    rows: *const CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    slots_is_u16: u32,
    nb4: u32,
    row_base: u32,
    row_limit: u32,
    d_offset: u32,
    pw: u32,
    pw_shift: u32, // log2(pw_stride) in {2, 3, 4, 5} -> pw_stride in {4, 8, 16, 32}
    drv_s_min: *const u16,
    drv_mag_bits: *const u32,
    drv_flags: *const u32,
    t4_panel: *const i64, // [(nb4 * 81) * pw_stride]
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    out0: *mut u16,
    out1: *mut u16,
    out2: *mut u16,
    bias0: *const u16,
    bias1: *const u16,
    bias2: *const u16,
) {
    let sh = pw_shift & 7;
    let pw_stride = 1u32 << sh;
    let coop = 32u32 >> sh;
    let tid = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32;
    let lane = tid & 31;
    let gr = row_base + (tid >> 5);
    if gr >= row_limit {
        return;
    }

    let p = lane & (pw_stride - 1);
    let sub = lane >> sh;
    let valid_p = p < pw;
    let rel_r = gr - row_base;
    let global_d = d_offset + p;

    let fl = if valid_p {
        *drv_flags.add(p as usize)
    } else {
        DRV_FLAG_ALL_ZERO | DRV_FLAG_PANEL_OK
    };
    let panel_ok = (fl & DRV_FLAG_PANEL_OK) != 0;
    let is_nonzero_panel = valid_p && panel_ok && ((fl & DRV_FLAG_ALL_ZERO) == 0);

    let mut any_active = if is_nonzero_panel { 1u32 } else { 0u32 };
    any_active |= shfl_bfly_u32(any_active, 16);
    any_active |= shfl_bfly_u32(any_active, 8);
    any_active |= shfl_bfly_u32(any_active, 4);
    any_active |= shfl_bfly_u32(any_active, 2);
    any_active |= shfl_bfly_u32(any_active, 1);

    if any_active == 0 {
        if sub == 0 && valid_p && panel_ok {
            write_fused_bank_output(
                rel_r, global_d, 0x0000, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1,
                bias2,
            );
        }
        return;
    }

    let crow = *rows.add(gr as usize);
    if crow.item_count == 0 {
        if sub == 0 && valid_p && panel_ok {
            write_fused_bank_output(
                rel_r, global_d, 0x0000, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1,
                bias2,
            );
        }
        return;
    }

    let s_min = if is_nonzero_panel { *drv_s_min.add(p as usize) } else { 0 };
    let mb = if is_nonzero_panel { *drv_mag_bits.add(p as usize) } else { 0 };

    let mut warp_max_mb = mb;
    let m16 = shfl_bfly_u32(warp_max_mb, 16);
    if m16 > warp_max_mb { warp_max_mb = m16; }
    let m8 = shfl_bfly_u32(warp_max_mb, 8);
    if m8 > warp_max_mb { warp_max_mb = m8; }
    let m4 = shfl_bfly_u32(warp_max_mb, 4);
    if m4 > warp_max_mb { warp_max_mb = m4; }
    let m2 = shfl_bfly_u32(warp_max_mb, 2);
    if m2 > warp_max_mb { warp_max_mb = m2; }
    let m1 = shfl_bfly_u32(warp_max_mb, 1);
    if m1 > warp_max_mb { warp_max_mb = m1; }

    let is_u16 = slots_is_u16 != 0;
    let single_sp = nb4 <= T4_SUBPANEL_BLOCKS4;
    let row_extra = (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 2;
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;
    let stride = pw_stride as usize;
    let tbl_lane = t4_panel.add(p as usize);
    let step = coop as usize;

    if (warp_max_mb + row_extra) <= 62 {
        let mut acc: i64 = 0;
        let mut pi = 0usize;
        if is_u16 {
            while pi < p_cnt {
                let pl = *planes.add(p_start + pi);
                let tbl_sp = if single_sp {
                    tbl_lane
                } else {
                    tbl_lane.add(pl.sub_panel() * T4_SUBPANEL_SLOTS * stride)
                };
                let cnt = pl.slot_count();
                let sl = slots_u16.add(slot_cur);
                slot_cur += cnt;

                let mut psum: i64 = 0;
                if coop == 1 {
                    let mut k = 0usize;
                    while k + 2 <= cnt {
                        let s0 = (*sl.add(k)) as usize;
                        let s1 = (*sl.add(k + 1)) as usize;
                        psum += *tbl_sp.add(s0 * stride) + *tbl_sp.add(s1 * stride);
                        k += 2;
                    }
                    if k < cnt {
                        psum += *tbl_sp.add((*sl.add(k) as usize) * stride);
                    }
                } else {
                    let mut k = sub as usize;
                    while k < cnt {
                        psum += *tbl_sp.add((*sl.add(k) as usize) * stride);
                        k += step;
                    }
                    let mut mask = 16u32;
                    while mask >= pw_stride {
                        psum = psum.wrapping_add(shfl_bfly_i64(psum, mask));
                        mask >>= 1;
                    }
                }

                if sub == 0 {
                    acc = acc.wrapping_add(psum);
                    let sh_next = pl.shift_to_next();
                    if sh_next > 0 {
                        acc = ((acc as u64) << sh_next) as i64;
                    }
                }
                pi += 1;
            }
        } else {
            while pi < p_cnt {
                let pl = *planes.add(p_start + pi);
                let tbl_sp = if single_sp {
                    tbl_lane
                } else {
                    tbl_lane.add(pl.sub_panel() * T4_SUBPANEL_SLOTS * stride)
                };
                let cnt = pl.slot_count();
                let sl = slots_u32.add(slot_cur);
                slot_cur += cnt;

                let mut psum: i64 = 0;
                let mut k = sub as usize;
                while k < cnt {
                    psum += *tbl_sp.add((*sl.add(k) as usize) * stride);
                    k += step;
                }
                let mut mask = 16u32;
                while mask >= pw_stride {
                    psum = psum.wrapping_add(shfl_bfly_i64(psum, mask));
                    mask >>= 1;
                }

                if sub == 0 {
                    acc = acc.wrapping_add(psum);
                    let sh_next = pl.shift_to_next();
                    if sh_next > 0 {
                        acc = ((acc as u64) << sh_next) as i64;
                    }
                }
                pi += 1;
            }
        }

        if sub == 0 && valid_p && panel_ok {
            let res = if !is_nonzero_panel || acc == 0 {
                0x0000
            } else {
                let sc = (crow.e_min as u32) + (s_min as u32);
                round_scaled_u64_to_bf16_ptx(abs_i64_u64(acc), if acc < 0 { -1 } else { 1 }, sc)
            };
            write_fused_bank_output(
                rel_r, global_d, res, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1,
                bias2,
            );
        }
    } else {
        let mut acc_lo: u64 = 0;
        let mut acc_hi: i64 = 0;
        let mut pi = 0usize;
        if is_u16 {
            while pi < p_cnt {
                let pl = *planes.add(p_start + pi);
                let tbl_sp = if single_sp {
                    tbl_lane
                } else {
                    tbl_lane.add(pl.sub_panel() * T4_SUBPANEL_SLOTS * stride)
                };
                let cnt = pl.slot_count();
                let sl = slots_u16.add(slot_cur);
                slot_cur += cnt;

                let mut psum: i64 = 0;
                let mut k = sub as usize;
                while k < cnt {
                    psum += *tbl_sp.add((*sl.add(k) as usize) * stride);
                    k += step;
                }
                let mut mask = 16u32;
                while mask >= pw_stride {
                    psum = psum.wrapping_add(shfl_bfly_i64(psum, mask));
                    mask >>= 1;
                }

                if sub == 0 {
                    i128_add_i64_and_shl(&mut acc_lo, &mut acc_hi, psum, pl.shift_to_next());
                }
                pi += 1;
            }
        } else {
            while pi < p_cnt {
                let pl = *planes.add(p_start + pi);
                let tbl_sp = if single_sp {
                    tbl_lane
                } else {
                    tbl_lane.add(pl.sub_panel() * T4_SUBPANEL_SLOTS * stride)
                };
                let cnt = pl.slot_count();
                let sl = slots_u32.add(slot_cur);
                slot_cur += cnt;

                let mut psum: i64 = 0;
                let mut k = sub as usize;
                while k < cnt {
                    psum += *tbl_sp.add((*sl.add(k) as usize) * stride);
                    k += step;
                }
                let mut mask = 16u32;
                while mask >= pw_stride {
                    psum = psum.wrapping_add(shfl_bfly_i64(psum, mask));
                    mask >>= 1;
                }

                if sub == 0 {
                    i128_add_i64_and_shl(&mut acc_lo, &mut acc_hi, psum, pl.shift_to_next());
                }
                pi += 1;
            }
        }

        if sub == 0 && valid_p && panel_ok {
            let res = if !is_nonzero_panel {
                0x0000
            } else {
                let sc = (crow.e_min as u32) + (s_min as u32);
                round_scaled_i128_to_bf16_ptx(acc_lo, acc_hi, sc)
            };
            write_fused_bank_output(
                rel_r, global_d, res, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1,
                bias2,
            );
        }
    }
}

/* ---------------- Kernel 2c: Isolated Cold Full576 Fallback Kernel (0-ULP Extreme >126-Bit Span, 0 .local Bytes) ---------------- */

#[derive(Clone, Copy)]
struct Reg576(u64, u64, u64, u64, u64, u64, u64, u64, u64);

impl Reg576 {
    #[inline(always)]
    const fn zero() -> Self {
        Self(0, 0, 0, 0, 0, 0, 0, 0, 0)
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> u64 {
        match idx {
            0 => self.0,
            1 => self.1,
            2 => self.2,
            3 => self.3,
            4 => self.4,
            5 => self.5,
            6 => self.6,
            7 => self.7,
            8 => self.8,
            _ => 0,
        }
    }

    #[inline(always)]
    fn set(&mut self, idx: usize, val: u64) {
        match idx {
            0 => self.0 = val,
            1 => self.1 = val,
            2 => self.2 = val,
            3 => self.3 = val,
            4 => self.4 = val,
            5 => self.5 = val,
            6 => self.6 = val,
            7 => self.7 = val,
            8 => self.8 = val,
            _ => {}
        }
    }
}

#[inline(always)]
fn tc576_add_shifted_signed(tc: &mut Reg576, mag: u64, sgn: i32, shift: u32) {
    if mag == 0 || sgn == 0 {
        return;
    }
    let w = (shift >> 6) as usize;
    let b = shift & 63;
    if w >= 9 {
        return;
    }
    let lo = mag << b;
    let hi = if b == 0 { 0 } else { mag >> (64 - b) };

    if sgn > 0 {
        let prev0 = tc.get(w);
        let s0 = prev0.wrapping_add(lo);
        let mut c = if s0 < prev0 { 1u64 } else { 0u64 };
        tc.set(w, s0);
        if w + 1 < 9 {
            let prev1 = tc.get(w + 1);
            let s1 = prev1.wrapping_add(hi);
            let c1 = if s1 < prev1 { 1u64 } else { 0u64 };
            let s2 = s1.wrapping_add(c);
            let c2 = if s2 < s1 { 1u64 } else { 0u64 };
            tc.set(w + 1, s2);
            c = c1 + c2;
            let mut k = w + 2;
            while c != 0 && k < 9 {
                let pk = tc.get(k);
                let sk = pk.wrapping_add(c);
                c = if sk < pk { 1u64 } else { 0u64 };
                tc.set(k, sk);
                k += 1;
            }
        }
    } else {
        let prev0 = tc.get(w);
        tc.set(w, prev0.wrapping_sub(lo));
        let mut brw = if prev0 < lo { 1u64 } else { 0u64 };
        if w + 1 < 9 {
            let sub1 = hi.wrapping_add(brw);
            let b1 = if sub1 < hi { 1u64 } else { 0u64 };
            let prev1 = tc.get(w + 1);
            let b2 = if prev1 < sub1 { 1u64 } else { 0u64 };
            tc.set(w + 1, prev1.wrapping_sub(sub1));
            brw = b1 | b2;
            let mut k = w + 2;
            while brw != 0 && k < 9 {
                let prev = tc.get(k);
                tc.set(k, prev.wrapping_sub(brw));
                brw = if prev < brw { 1u64 } else { 0u64 };
                k += 1;
            }
        }
    }
}

#[inline(always)]
fn tc576_shl_in_place(tc: &mut Reg576, shift: u32) {
    if shift == 0 {
        return;
    }
    if shift >= 576 {
        *tc = Reg576::zero();
        return;
    }
    let ws = (shift >> 6) as usize;
    let bs = shift & 63;
    let mut tmp = Reg576::zero();
    let mut i = 0usize;
    while i < 9 {
        let vi = tc.get(i);
        if i + ws < 9 {
            let cur = tmp.get(i + ws);
            tmp.set(i + ws, cur | (vi << bs));
        }
        if bs != 0 && i + ws + 1 < 9 {
            let cur = tmp.get(i + ws + 1);
            tmp.set(i + ws + 1, cur | (vi >> (64 - bs)));
        }
        i += 1;
    }
    *tc = tmp;
}

#[inline(always)]
unsafe fn round_tc576_to_bf16_ptx(tc: &Reg576) -> u16 {
    let is_neg = ((tc.8 >> 63) & 1) != 0;
    let mut limb = Reg576::zero();
    let mut all_z = true;
    if !is_neg {
        limb = *tc;
        if (limb.0 | limb.1 | limb.2 | limb.3 | limb.4 | limb.5 | limb.6 | limb.7 | limb.8) != 0 {
            all_z = false;
        }
    } else {
        let mut carry = 1u64;
        let mut i = 0usize;
        while i < 9 {
            let inv = !tc.get(i);
            let s = inv.wrapping_add(carry);
            carry = if s < inv { 1 } else { 0 };
            limb.set(i, s);
            if s != 0 {
                all_z = false;
            }
            i += 1;
        }
    }
    if all_z {
        return 0x0000;
    }
    let sign_bit: u16 = if is_neg { 0x8000 } else { 0x0000 };
    let mut top_limb: i32 = -1;
    let mut i = 9usize;
    while i > 0 {
        i -= 1;
        if limb.get(i) != 0 {
            top_limb = i as i32;
            break;
        }
    }
    if top_limb < 0 {
        return 0x0000;
    }
    let top_bit = 63 - clz64(limb.get(top_limb as usize));
    let msb = top_limb * 64 + (top_bit as i32);
    let exp2 = msb - 266;

    let get_bit = |p: i32| -> u32 {
        if p >= 0 && p < 576 {
            ((limb.get((p >> 6) as usize) >> (p & 63)) & 1) as u32
        } else {
            0
        }
    };

    let mut any_below = false;
    if exp2 >= -126 {
        if exp2 > 127 {
            return sign_bit | 0x7F80;
        }
        let lsb_pos = msb - 7;
        let guard_pos = msb - 8;
        let mut sig8 = 0u32;
        let mut b = 0;
        while b < 8 {
            sig8 = (sig8 << 1) | get_bit(msb - b);
            b += 1;
        }
        let guard = get_bit(guard_pos);
        if guard_pos > 0 {
            let full_limbs = ((guard_pos - 1) >> 6) as usize;
            let mut l = 0;
            while l < full_limbs {
                if limb.get(l) != 0 {
                    any_below = true;
                    break;
                }
                l += 1;
            }
            let rem_bit = (guard_pos - 1) & 63;
            if !any_below && guard_pos >= 1 {
                let mask = if rem_bit == 63 {
                    !0u64
                } else {
                    (1u64 << (rem_bit + 1)) - 1
                };
                if (limb.get(full_limbs) & mask) != 0 {
                    any_below = true;
                }
            }
        }
        let lsb = get_bit(lsb_pos);
        sig8 += guard & (if any_below { 1 } else { lsb });
        let mut biased_e = exp2 + 127;
        if sig8 >= 256 {
            sig8 >>= 1;
            biased_e += 1;
            if biased_e >= 255 {
                return sign_bit | 0x7F80;
            }
        }
        sign_bit | ((biased_e as u16) << 7) | ((sig8 as u16) & 0x7F)
    } else {
        let mut frac = 0u32;
        let mut b = 6i32;
        while b >= 0 {
            frac = (frac << 1) | get_bit(133 + b);
            b -= 1;
        }
        let guard = get_bit(132);
        if limb.0 != 0 || limb.1 != 0 || (limb.2 & 0xF) != 0 {
            any_below = true;
        }
        let lsb = frac & 1;
        frac += guard & (if any_below { 1 } else { lsb });
        if frac >= 128 {
            return sign_bit | (1u16 << 7);
        }
        sign_bit | (frac as u16)
    }
}

#[inline(always)]
unsafe fn fold_row_full576_direct_ptx(
    crow: &CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    is_u16: bool,
    x_drive: *const u16,
    input_cols: u32,
    eff_cols: u32,
) -> u16 {
    let mut acc = Reg576::zero();
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;

    let mut pi = 0usize;
    while pi < p_cnt {
        let pl = *planes.add(p_start + pi);
        let cnt = pl.slot_count();
        let base_slot = slot_cur;
        slot_cur += cnt;
        let mut k = 0usize;
        while k < cnt {
            let slot = if is_u16 {
                (*slots_u16.add(base_slot + k)) as u32
            } else {
                *slots_u32.add(base_slot + k)
            };
            let blk = (pl.sub_panel() as u32) * T4_SUBPANEL_BLOCKS4 + (slot / 81);
            let mut rem = slot % 81;
            let base_col = blk * 4;

            let mut m = 0u32;
            while m < 4 {
                let trit = ((rem % 3) as i32) - 1;
                rem /= 3;
                let col = base_col + m;
                if trit != 0 && col < eff_cols {
                    let w = if col < input_cols {
                        *x_drive.add(col as usize)
                    } else {
                        0x3F80u16
                    };
                    let e = ((w >> 7) & 0xFF) as u32;
                    let f = (w & 0x7F) as u32;
                    let mant = if e == 0 { f } else { 128 + f };
                    if mant != 0 {
                        let tz = ctz32_nonzero(mant);
                        let odd = (mant >> tz) as u64;
                        let sh = (if e == 0 { 0 } else { e - 1 }) + tz;
                        let x_sgn = if (w & 0x8000) != 0 { -1 } else { 1 };
                        tc576_add_shifted_signed(&mut acc, odd, trit * x_sgn, sh);
                    }
                }
                m += 1;
            }
            k += 1;
        }
        let sh_next = pl.shift_to_next();
        if sh_next > 0 {
            tc576_shl_in_place(&mut acc, sh_next);
        }
        pi += 1;
    }

    if crow.e_min > 0 {
        tc576_shl_in_place(&mut acc, crow.e_min as u32);
    }
    round_tc576_to_bf16_ptx(&acc)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn t4_fold_full576_fallback_ptx(
    any_wide: *const u32,
    rows: *const CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    slots_is_u16: u32,
    columns: u32,
    row_base: u32,
    row_limit: u32,
    d_offset: u32,
    pw: u32,
    x_bf16: *const u16,
    drv_flags: *const u32,
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    out0: *mut u16,
    out1: *mut u16,
    out2: *mut u16,
    bias0: *const u16,
    bias1: *const u16,
    bias2: *const u16,
) {
    if *any_wide == 0 || pw == 0 || row_limit <= row_base {
        return;
    }
    let tid = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32;
    let total_rows = row_limit - row_base;
    let total_work = (total_rows as u64) * (pw as u64);
    if (tid as u64) >= total_work {
        return;
    }
    let rel_r = tid / pw;
    let p = tid % pw;
    let fl = *drv_flags.add(p as usize);
    if (fl & DRV_FLAG_PANEL_OK) != 0 || (fl & DRV_FLAG_NONFINITE) != 0 {
        return;
    }

    let has_affine = (columns & T4_COL_FLAG_AFFINE_BIAS) != 0;
    let input_cols = columns & 0x7FFF_FFFF;
    let eff_cols = if has_affine { input_cols + 1 } else { input_cols };

    let gr = row_base + rel_r;
    let global_d = d_offset + p;
    let crow = *rows.add(gr as usize);
    let res = if (fl & DRV_FLAG_ALL_ZERO) != 0 || crow.item_count == 0 {
        0x0000
    } else {
        let x_drv = x_bf16.add((global_d as usize) * (input_cols as usize));
        fold_row_full576_direct_ptx(
            &crow,
            planes,
            slots_u16,
            slots_u32,
            slots_is_u16 != 0,
            x_drv,
            input_cols,
            eff_cols,
        )
    };
    write_fused_bank_output(
        rel_r, global_d, res, b0_end, b1_end, b2_end, out0, out1, out2, bias0, bias1, bias2,
    );
}

/* =========================================================================
 * 3. Zero-Multiplier Signed-Byte (`INT8 x INT8 -> INT32`) Shared-Table GPU Kernels
 *    vs. Matched `.shared`-Tiled Direct Hardware Integer-Multiply (`mad.lo.s32`)
 * ========================================================================= */

/// Step 1 (Left-Operand Bit-Plane Mask Pack, `0` data multiplications):
/// Transposes each 8-column group of signed `i8` row weights into one `u64` word
/// holding 8 byte-wide subset masks (one byte per two's-complement bit-plane `0..7`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn int8_subset8_pack_a_ptx(
    a: *const i8,
    masks_out: *mut u64,
    m: u32,
    k: u32,
) {
    let tid = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize;
    let groups8 = (((k as u64) + 7) >> 3) as usize;
    if k == 0 || groups8 == 0 {
        return;
    }
    let total = (m as usize) * groups8;
    if tid >= total {
        return;
    }
    let row = tid / groups8;
    let g8 = tid % groups8;
    let col0 = g8 << 3;
    let row_ptr = a.add(row * (k as usize));
    let width = 8usize.min((k as usize) - col0);

    let mut word = 0u64;
    let mut bit = 0usize;
    while bit < width {
        let w = (*row_ptr.add(col0 + bit)) as u8;
        let mut h = 0usize;
        while h < 8 {
            word |= (((w >> h) & 1) as u64) << ((h << 3) + bit);
            h += 1;
        }
        bit += 1;
    }
    *masks_out.add(tid) = word;
}

/// Step 2 (Right-Operand Biased-SWAR 2-Column 16-Subset Nibble Table Builder, `0` data muls):
/// Precomputes all 16 subset sums (`11` additions per column) once per 4-row block & column-pair of `B`,
/// biasing each sum in `[-512, +508]` by `+512` into `[0, 1020]` and packing adjacent column pairs
/// `(col 2j, col 2j+1)` into one `u32` word `[groups4][16][ceil(n/2)]` (`32 MiB` at `2048x2048`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn int8_nibble4_acquire_b_ptx(
    b: *const i8,
    nibble_table_u32: *mut u32,
    k: u32,
    n: u32,
) {
    let tid = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize;
    let n_us = n as usize;
    let pairs_n = (n_us + 1) >> 1;
    if k == 0 || n_us == 0 || pairs_n == 0 {
        return;
    }
    let groups4 = ((k as usize) + 3) >> 2;
    if tid >= groups4 * pairs_n {
        return;
    }
    let g4 = tid / pairs_n;
    let pair_j = tid % pairs_n;
    let col0 = pair_j << 1;
    let col1 = col0 + 1;
    let row0 = g4 << 2;
    let k_us = k as usize;

    let load_b = |r: usize, c: usize| -> i32 {
        if r < k_us && c < n_us {
            unsafe { (*b.add(r * n_us + c)) as i32 }
        } else {
            0
        }
    };

    let x0 = load_b(row0, col0);
    let x1 = load_b(row0 + 1, col0);
    let x2 = load_b(row0 + 2, col0);
    let x3 = load_b(row0 + 3, col0);

    let y0 = load_b(row0, col1);
    let y1 = load_b(row0 + 1, col1);
    let y2 = load_b(row0 + 2, col1);
    let y3 = load_b(row0 + 3, col1);

    let x01 = x0 + x1;
    let x02 = x0 + x2;
    let x12 = x1 + x2;
    let x012 = x01 + x2;

    let y01 = y0 + y1;
    let y02 = y0 + y2;
    let y12 = y1 + y2;
    let y012 = y01 + y2;

    let pack_pair = |sx: i32, sy: i32| -> u32 {
        let ux = ((sx + 512) as u32) & 0xFFFF;
        let uy = ((sy + 512) as u32) & 0xFFFF;
        ux | (uy << 16)
    };

    let dst = nibble_table_u32.add((g4 << 4) * pairs_n + pair_j);
    *dst = pack_pair(0, 0);
    *dst.add(pairs_n) = pack_pair(x0, y0);
    *dst.add(2 * pairs_n) = pack_pair(x1, y1);
    *dst.add(3 * pairs_n) = pack_pair(x01, y01);
    *dst.add(4 * pairs_n) = pack_pair(x2, y2);
    *dst.add(5 * pairs_n) = pack_pair(x02, y02);
    *dst.add(6 * pairs_n) = pack_pair(x12, y12);
    *dst.add(7 * pairs_n) = pack_pair(x012, y012);
    *dst.add(8 * pairs_n) = pack_pair(x3, y3);
    *dst.add(9 * pairs_n) = pack_pair(x0 + x3, y0 + y3);
    *dst.add(10 * pairs_n) = pack_pair(x1 + x3, y1 + y3);
    *dst.add(11 * pairs_n) = pack_pair(x01 + x3, y01 + y3);
    *dst.add(12 * pairs_n) = pack_pair(x2 + x3, y2 + y3);
    *dst.add(13 * pairs_n) = pack_pair(x02 + x3, y02 + y3);
    *dst.add(14 * pairs_n) = pack_pair(x12 + x3, y12 + y3);
    *dst.add(15 * pairs_n) = pack_pair(x012 + x3, y012 + y3);
}

#[inline(always)]
unsafe fn accum_row_planes8_swar(
    s: &mut (u32, u32, u32, u32, u32, u32, u32, u32),
    off_row: *const u16,
    ts_col: *const u32,
) {
    s.0 = s.0.wrapping_add(*ts_col.add((*off_row) as usize));
    s.1 = s.1.wrapping_add(*ts_col.add((*off_row.add(1)) as usize));
    s.2 = s.2.wrapping_add(*ts_col.add((*off_row.add(2)) as usize));
    s.3 = s.3.wrapping_add(*ts_col.add((*off_row.add(3)) as usize));
    s.4 = s.4.wrapping_add(*ts_col.add((*off_row.add(4)) as usize));
    s.5 = s.5.wrapping_add(*ts_col.add((*off_row.add(5)) as usize));
    s.6 = s.6.wrapping_add(*ts_col.add((*off_row.add(6)) as usize));
    s.7 = s.7.wrapping_add(*ts_col.add((*off_row.add(7)) as usize));
}

#[inline(always)]
fn fold_planes8_swar_pair(
    s: (u32, u32, u32, u32, u32, u32, u32, u32),
    bias: i32,
) -> (i32, i32) {
    let mut v0 = -((s.7 & 0xFFFF) as i32);
    v0 = (v0 << 1) + ((s.6 & 0xFFFF) as i32);
    v0 = (v0 << 1) + ((s.5 & 0xFFFF) as i32);
    v0 = (v0 << 1) + ((s.4 & 0xFFFF) as i32);
    v0 = (v0 << 1) + ((s.3 & 0xFFFF) as i32);
    v0 = (v0 << 1) + ((s.2 & 0xFFFF) as i32);
    v0 = (v0 << 1) + ((s.1 & 0xFFFF) as i32);
    v0 = (v0 << 1) + ((s.0 & 0xFFFF) as i32) + bias;

    let mut v1 = -((s.7 >> 16) as i32);
    v1 = (v1 << 1) + ((s.6 >> 16) as i32);
    v1 = (v1 << 1) + ((s.5 >> 16) as i32);
    v1 = (v1 << 1) + ((s.4 >> 16) as i32);
    v1 = (v1 << 1) + ((s.3 >> 16) as i32);
    v1 = (v1 << 1) + ((s.2 >> 16) as i32);
    v1 = (v1 << 1) + ((s.1 >> 16) as i32);
    v1 = (v1 << 1) + ((s.0 >> 16) as i32) + bias;

    (v0, v1)
}

/// Step 3 (`.shared`-SRAM-Tiled Biased-SWAR 2-Column `G=8` Contraction, `0` data multiplications):
/// Each `u32` `.shared` load + `add.u32` accumulates TWO columns simultaneously across 8 `K`-columns
/// (`0.50` `.shared` load and `0.50` `add.u32` per `(row, col, k)` triple!).
/// Launch with `blockDim.x = 512` (`BM = 64` rows x `BN = 64` cols per CTA; 16 warps, 4x2 outputs/thread)
/// and `gridDim.x = ceil(m / 64) * ceil(n / 64)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn int8_subset8_read_tiled_ptx(
    masks_a: *const u64,
    nibble_table_u32: *const u32,
    out_c: *mut i32,
    m: u32,
    k: u32,
    n: u32,
) {
    let tiles_n = (((n as u64) + 63) >> 6) as u32;
    if m == 0 || n == 0 || tiles_n == 0 {
        return;
    }
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_int8_smem[35840];\n\tcvta.shared.u64 {out}, __t4_int8_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let ts = smem_base as *mut u32;                      // [256][32] u32 = 32,768 B (0..32768)
    let lo_s = (smem_base + 32768) as *mut u32;          // [16][32]  u32 =  2,048 B (32768..34816)
    let ms_off = (smem_base + 34816) as *mut u16;        // [64][8]   u16 =  1,024 B (34816..35840)

    let tid_local = _thread_idx_x() as usize; // 0..512
    let block_id = _block_idx_x() as u32;
    let block_m = block_id / tiles_n;
    let block_n = block_id % tiles_n;
    if (block_m as u64) >= (((m as u64) + 63) >> 6) {
        return;
    }

    let row_base = block_m << 6;  // * 64 rows
    let pair_base = block_n << 5; // * 32 column-pairs (= 64 columns)
    let warp_id = tid_local >> 5; // 0..16
    let lane = tid_local & 31;    // 0..32
    let g_pair = (pair_base as usize) + lane;
    let n_us = n as usize;
    let pairs_n = (n_us + 1) >> 1;

    let mut out0_c0 = 0i32;
    let mut out0_c1 = 0i32;
    let mut out1_c0 = 0i32;
    let mut out1_c1 = 0i32;
    let mut out2_c0 = 0i32;
    let mut out2_c1 = 0i32;
    let mut out3_c0 = 0i32;
    let mut out3_c1 = 0i32;

    if k > 0 {
        let groups8 = ((k as usize) + 7) >> 3;
        let groups4 = ((k as usize) + 3) >> 2;
        let r_local0 = warp_id << 2;
        let ts_col = ts.add(lane);
        let zero_biased_pair: u32 = 512u32 | (512u32 << 16);

        let mut g8_chunk = 0usize;
        while g8_chunk < groups8 {
            let chunk_end = (g8_chunk + 32).min(groups8);
            let mut r0_s = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
            let mut r1_s = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
            let mut r2_s = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
            let mut r3_s = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32);

            let mut g8 = g8_chunk;
            while g8 < chunk_end {
                let g4_lo = g8 << 1;
                let g4_hi = g4_lo + 1;

                let v_lo = if g_pair < pairs_n {
                    *nibble_table_u32.add(((g4_lo << 4) + warp_id) * pairs_n + g_pair)
                } else {
                    zero_biased_pair
                };
                let upper = if g4_hi < groups4 && g_pair < pairs_n {
                    *nibble_table_u32.add(((g4_hi << 4) + warp_id) * pairs_n + g_pair)
                } else {
                    zero_biased_pair
                };
                *lo_s.add(tid_local) = v_lo;

                // Threads 0..63 pre-unpack row masks into pre-shifted u16 `.shared` offsets (mask << 5)
                if tid_local < 64 {
                    let g_row = row_base + (tid_local as u32);
                    let m64 = if g_row < m {
                        *masks_a.add((g_row as usize) * groups8 + g8)
                    } else {
                        0
                    };
                    let m_lo = m64 as u32;
                    let m_hi = (m64 >> 32) as u32;
                    let dst_m = ms_off.add(tid_local << 3);
                    *dst_m = ((m_lo & 255) << 5) as u16;
                    *dst_m.add(1) = (((m_lo >> 8) & 255) << 5) as u16;
                    *dst_m.add(2) = (((m_lo >> 16) & 255) << 5) as u16;
                    *dst_m.add(3) = (((m_lo >> 24) & 255) << 5) as u16;
                    *dst_m.add(4) = ((m_hi & 255) << 5) as u16;
                    *dst_m.add(5) = (((m_hi >> 8) & 255) << 5) as u16;
                    *dst_m.add(6) = (((m_hi >> 16) & 255) << 5) as u16;
                    *dst_m.add(7) = (((m_hi >> 24) & 255) << 5) as u16;
                }
                syncthreads_ptx();

                // Expand 256 packed 2-column subset sums (`16` u32 SWAR adds/thread = 32 col-entries, `0` muls)
                let dst_hi = ts.add((warp_id << 9) + lane);
                let mut l4 = 0usize;
                while l4 < 16 {
                    *dst_hi.add(l4 << 5) = upper.wrapping_add(*lo_s.add((l4 << 5) + lane));
                    l4 += 1;
                }
                syncthreads_ptx();

                let off0 = ms_off.add(r_local0 << 3);
                accum_row_planes8_swar(&mut r0_s, off0, ts_col);
                accum_row_planes8_swar(&mut r1_s, off0.add(8), ts_col);
                accum_row_planes8_swar(&mut r2_s, off0.add(16), ts_col);
                accum_row_planes8_swar(&mut r3_s, off0.add(24), ts_col);

                syncthreads_ptx();
                g8 += 1;
            }

            let bias = ((chunk_end - g8_chunk) as i32) << 10;
            let (d00, d01) = fold_planes8_swar_pair(r0_s, bias);
            let (d10, d11) = fold_planes8_swar_pair(r1_s, bias);
            let (d20, d21) = fold_planes8_swar_pair(r2_s, bias);
            let (d30, d31) = fold_planes8_swar_pair(r3_s, bias);
            out0_c0 += d00; out0_c1 += d01;
            out1_c0 += d10; out1_c1 += d11;
            out2_c0 += d20; out2_c1 += d21;
            out3_c0 += d30; out3_c1 += d31;

            g8_chunk = chunk_end;
        }
    }

    let col_even = (g_pair << 1) as u32;
    let col_odd = col_even + 1;
    let r_base_w = row_base + ((warp_id as u32) << 2);

    let store_pair = |gr: u32, v0: i32, v1: i32| {
        if gr < m {
            let row_out = unsafe { out_c.add((gr as usize) * n_us) };
            if col_even < n {
                unsafe { *row_out.add(col_even as usize) = v0 };
            }
            if col_odd < n {
                unsafe { *row_out.add(col_odd as usize) = v1 };
            }
        }
    };
    store_pair(r_base_w, out0_c0, out0_c1);
    store_pair(r_base_w + 1, out1_c0, out1_c1);
    store_pair(r_base_w + 2, out2_c0, out2_c1);
    store_pair(r_base_w + 3, out3_c0, out3_c1);
}

#[inline(always)]
unsafe fn mad_lo_s32_ptx(acc: i32, a: i32, b: i32) -> i32 {
    let out: i32;
    asm!(
        "mad.lo.s32 {out}, {a}, {b}, {acc};",
        out = out(reg32) out,
        a = in(reg32) a,
        b = in(reg32) b,
        acc = in(reg32) acc,
        options(nostack, nomem, pure)
    );
    out
}

/// Matched `.shared`-SRAM-Tiled Direct Hardware Integer-Multiply Comparator (`mad.lo.s32`):
/// Uses the exact same `BM = 64` x `BN = 64` (`blockDim.x = 512`, 16 warps, 4x2 outputs/thread)
/// CTA geometry as `int8_subset8_read_tiled_ptx`, bank-conflict-padded `As[64][33]` + `Bs[32][64]`
/// `.shared` tiles (`BK = 32`), and `0` `.local` stack bytes.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn int8_direct_imul_tiled_ptx(
    a: *const i8,
    b: *const i8,
    out_c: *mut i32,
    m: u32,
    k: u32,
    n: u32,
) {
    let tiles_n = (((n as u64) + 63) >> 6) as u32;
    if m == 0 || n == 0 || tiles_n == 0 {
        return;
    }
    // As[64][33] of i32 = 8,448 B + Bs[32][64] of i32 = 8,192 B -> 16,640 B total
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_imul_smem[16640];\n\tcvta.shared.u64 {out}, __t4_imul_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let a_s = smem_base as *mut i32;             // [64][33]
    let b_s = (smem_base + 8448) as *mut i32;    // [32][64]

    let tid_local = _thread_idx_x() as usize; // 0..512
    let block_id = _block_idx_x() as u32;
    let block_m = block_id / tiles_n;
    let block_n = block_id % tiles_n;
    if (block_m as u64) >= (((m as u64) + 63) >> 6) {
        return;
    }

    let row_base = block_m << 6;
    let col_base = block_n << 6;
    let warp_id = tid_local >> 5; // 0..16
    let lane = tid_local & 31;    // 0..32
    let g_col0 = col_base + (lane as u32);
    let g_col1 = g_col0 + 32;
    let k_us = k as usize;
    let n_us = n as usize;

    let mut acc0_c0: i32 = 0;
    let mut acc0_c1: i32 = 0;
    let mut acc1_c0: i32 = 0;
    let mut acc1_c1: i32 = 0;
    let mut acc2_c0: i32 = 0;
    let mut acc2_c1: i32 = 0;
    let mut acc3_c0: i32 = 0;
    let mut acc3_c1: i32 = 0;

    let r_local0 = warp_id << 2;
    let mut k_base = 0u32;
    while k_base < k {
        // Cooperatively load As[64][32] (2,048 elems / 512 threads = 4 coalesced loads/thread)
        let gk_a = k_base + (lane as u32);
        let mut sub_r = 0usize;
        while sub_r < 4 {
            let ar_local = r_local0 + sub_r;
            let gr = row_base + (ar_local as u32);
            let aval = if gr < m && gk_a < k {
                (*a.add((gr as usize) * k_us + (gk_a as usize))) as i32
            } else {
                0
            };
            *a_s.add(ar_local * 33 + lane) = aval;
            sub_r += 1;
        }

        // Cooperatively load Bs[32][64] (2,048 elems / 512 threads = 4 coalesced loads/thread)
        let br0 = warp_id;
        let br1 = warp_id + 16;
        let gk_b0 = k_base + (br0 as u32);
        let gk_b1 = k_base + (br1 as u32);
        *b_s.add((br0 << 6) + lane) = if gk_b0 < k && g_col0 < n {
            (*b.add((gk_b0 as usize) * n_us + (g_col0 as usize))) as i32
        } else {
            0
        };
        *b_s.add((br0 << 6) + lane + 32) = if gk_b0 < k && g_col1 < n {
            (*b.add((gk_b0 as usize) * n_us + (g_col1 as usize))) as i32
        } else {
            0
        };
        *b_s.add((br1 << 6) + lane) = if gk_b1 < k && g_col0 < n {
            (*b.add((gk_b1 as usize) * n_us + (g_col0 as usize))) as i32
        } else {
            0
        };
        *b_s.add((br1 << 6) + lane + 32) = if gk_b1 < k && g_col1 < n {
            (*b.add((gk_b1 as usize) * n_us + (g_col1 as usize))) as i32
        } else {
            0
        };

        syncthreads_ptx();

        let a_row0 = a_s.add(r_local0 * 33);
        let a_row1 = a_s.add((r_local0 + 1) * 33);
        let a_row2 = a_s.add((r_local0 + 2) * 33);
        let a_row3 = a_s.add((r_local0 + 3) * 33);

        let mut kk = 0usize;
        while kk < 32 {
            let bv0 = *b_s.add((kk << 6) + lane);
            let bv1 = *b_s.add((kk << 6) + lane + 32);
            let a0 = *a_row0.add(kk);
            let a1 = *a_row1.add(kk);
            let a2 = *a_row2.add(kk);
            let a3 = *a_row3.add(kk);
            acc0_c0 = mad_lo_s32_ptx(acc0_c0, a0, bv0);
            acc0_c1 = mad_lo_s32_ptx(acc0_c1, a0, bv1);
            acc1_c0 = mad_lo_s32_ptx(acc1_c0, a1, bv0);
            acc1_c1 = mad_lo_s32_ptx(acc1_c1, a1, bv1);
            acc2_c0 = mad_lo_s32_ptx(acc2_c0, a2, bv0);
            acc2_c1 = mad_lo_s32_ptx(acc2_c1, a2, bv1);
            acc3_c0 = mad_lo_s32_ptx(acc3_c0, a3, bv0);
            acc3_c1 = mad_lo_s32_ptx(acc3_c1, a3, bv1);
            kk += 1;
        }

        syncthreads_ptx();
        k_base += 32;
    }

    let r_base_w = row_base + ((warp_id as u32) << 2);
    let store_row_cols = |gr: u32, v0: i32, v1: i32| {
        if gr < m {
            let row_out = unsafe { out_c.add((gr as usize) * n_us) };
            if g_col0 < n {
                unsafe { *row_out.add(g_col0 as usize) = v0 };
            }
            if g_col1 < n {
                unsafe { *row_out.add(g_col1 as usize) = v1 };
            }
        }
    };
    store_row_cols(r_base_w, acc0_c0, acc0_c1);
    store_row_cols(r_base_w + 1, acc1_c0, acc1_c1);
    store_row_cols(r_base_w + 2, acc2_c0, acc2_c1);
    store_row_cols(r_base_w + 3, acc3_c0, acc3_c1);
}

/// Cold Strided Left-Operand Bit-Plane Mask Pack for Wide-`K` (`K > 131,071`) Chunked `INT64` Execution:
/// Packs `A[row, k_offset .. k_offset + k_chunk]` (row stride `a_row_stride`) directly into `masks_out`
/// (`[m, ceil(k_chunk / 8)]`, `0` data multiplications, `0` `.local` bytes).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn int8_subset8_pack_a_strided_ptx(
    a: *const i8,
    masks_out: *mut u64,
    m: u32,
    k_chunk: u32,
    a_row_stride: u32,
    k_offset: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let groups8 = (((k_chunk as u64) + 7) >> 3) as usize;
    if k_chunk == 0 || groups8 == 0 {
        return;
    }
    let total = (m as usize) * groups8;
    if tid >= total {
        return;
    }
    let row = tid / groups8;
    let g8 = tid % groups8;
    let col0 = g8 << 3;
    let row_ptr = a.add(row * (a_row_stride as usize) + (k_offset as usize));
    let width = 8usize.min((k_chunk as usize) - col0);

    let mut word = 0u64;
    let mut bit = 0usize;
    while bit < width {
        let w = (*row_ptr.add(col0 + bit)) as u8;
        let mut h = 0usize;
        while h < 8 {
            word |= (((w >> h) & 1) as u64) << ((h << 3) + bit);
            h += 1;
        }
        bit += 1;
    }
    *masks_out.add(tid) = word;
}

/// Cold Lossless `INT32 -> INT64` Chunk Accumulator for Unbounded-`K` Exact Zero-Mul `INT8` GPU GEMM:
#[no_mangle]
pub unsafe extern "ptx-kernel" fn int8_accum_i32_to_i64_ptx(
    src_i32: *const i32,
    dst_i64: *mut i64,
    len: u32,
    clear_first: u32,
) {
    let tid = (_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64);
    if tid >= (len as u64) {
        return;
    }
    let idx = tid as usize;
    let delta = (*src_i32.add(idx)) as i64;
    if clear_first != 0 {
        *dst_i64.add(idx) = delta;
    } else {
        *dst_i64.add(idx) = (*dst_i64.add(idx)).wrapping_add(delta);
    }
}

/* =========================================================================
 * 4. Engine I (`F_5^d` Pruned Radix-5 Incidence `Z = R * B` + `k`-Tap / 4-Term Hybrid)
 *    Zero-Spill (`0` `.local` bytes) Exact `INT64` CUDA PTX Kernels (`SM 7.0+`)
 * ========================================================================= */

#[inline(always)]
unsafe fn shfl_bfly_u64(val: u64, lane_mask: u32) -> u64 {
    let lo = shfl_bfly_u32(val as u32, lane_mask);
    let hi = shfl_bfly_u32((val >> 32) as u32, lane_mask);
    ((hi as u64) << 32) | (lo as u64)
}

/// Device-side `max |B[i]|` CTA reduction into `num_blocks <= 256` `u64` block maxima
/// for host/device exact `int64` overflow certification before launching Engine I PTX stages.
/// Launch with `gridDim.x = num_blocks` (`1..=256`), `blockDim.x = 256` (`0` `.local` bytes).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_max_abs_blocks_ptx(
    b_mat: *const i64,
    total_elems: u64,
    block_max_out: *mut u64,
) {
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 8 .b8 __inc_max_smem[64];\n\tcvta.shared.u64 {out}, __inc_max_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let warp_max_s = smem_base as *mut u64; // [8] u64

    let tid_local = _thread_idx_x() as u32; // 0..256
    let bid = _block_idx_x() as u32;
    let gdim = {
        let g: u32;
        asm!("mov.u32 {out}, %nctaid.x;", out = out(reg32) g, options(nostack, nomem, pure));
        g
    };

    let mut idx = (bid as u64) * 256u64 + (tid_local as u64);
    let step = (gdim as u64) * 256u64;
    let mut local_max = 0u64;
    while idx < total_elems {
        let av = abs_i64_u64(*b_mat.add(idx as usize));
        if av > local_max {
            local_max = av;
        }
        idx += step;
    }

    let mut mask = 16u32;
    while mask >= 1 {
        let other = shfl_bfly_u64(local_max, mask);
        if other > local_max {
            local_max = other;
        }
        mask >>= 1;
    }

    let warp_id = (tid_local >> 5) as usize;
    let lane = tid_local & 31;
    if lane == 0 && warp_id < 8 {
        *warp_max_s.add(warp_id) = local_max;
    }
    syncthreads_ptx();

    if warp_id == 0 {
        let mut v = if lane < 8 {
            *warp_max_s.add(lane as usize)
        } else {
            0u64
        };
        let mut m2 = 4u32;
        while m2 >= 1 {
            let o2 = shfl_bfly_u64(v, m2);
            if o2 > v {
                v = o2;
            }
            m2 >>= 1;
        }
        if lane == 0 {
            *block_max_out.add(bid as usize) = v;
        }
    }
}

/// Zero-multiply `d = 1` (`N = 5`) pruned radix-5 transform `Z = R * B_panel`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_radix5_z_d1_ptx(
    b_mat: *const i64,
    b_ld: u32,
    col_offset: u32,
    wp: u32,
    z_out: *mut i64,
    z_ld: u32,
    z_col_offset: u32,
) {
    let j = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    if j >= wp_us {
        return;
    }
    let ld = b_ld as usize;
    let col = (col_offset as usize) + j;
    let v0 = *b_mat.add(col);
    let v1 = *b_mat.add(ld + col);
    let v2 = *b_mat.add(2 * ld + col);
    let v3 = *b_mat.add(3 * ld + col);
    let v4 = *b_mat.add(4 * ld + col);

    let zld = z_ld as usize;
    let zc = (z_col_offset as usize) + j;
    *z_out.add(zc) = v0 + v1 + v2 + v3 + v4;
    *z_out.add(zld + zc) = v1;
    *z_out.add(2 * zld + zc) = v2;
    *z_out.add(3 * zld + zc) = v3;
    *z_out.add(4 * zld + zc) = v4;
}

/// Fused Init + Stage 0 (`stride = 1`, `0` multiplications) of zero-multiply pruned radix-5 `Z = R * B`
/// for `d >= 2` (`q = N / 5` groups x `wp` panel columns).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_radix5_stage0_ptx(
    b_mat: *const i64,
    b_ld: u32,
    col_offset: u32,
    wp: u32,
    q: u32,
    out_slots: *mut i64, // [N * 5 * wp]
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let q_us = q as usize;
    if wp_us == 0 || tid >= q_us * wp_us {
        return;
    }
    let g = tid / wp_us;
    let j = tid % wp_us;
    let base = g * 5;
    let ld = b_ld as usize;
    let col = (col_offset as usize) + j;

    let v0 = *b_mat.add(base * ld + col);
    let v1 = *b_mat.add((base + 1) * ld + col);
    let v2 = *b_mat.add((base + 2) * ld + col);
    let v3 = *b_mat.add((base + 3) * ld + col);
    let v4 = *b_mat.add((base + 4) * ld + col);

    let d0 = out_slots.add((base * 5) * wp_us + j);
    *d0 = v0 + v1 + v2 + v3 + v4;
    *d0.add(wp_us) = 0;
    *d0.add(2 * wp_us) = 0;
    *d0.add(3 * wp_us) = 0;
    *d0.add(4 * wp_us) = 0;

    // a = 1 (inv = 1 -> 0, 1, 2, 3, 4)
    let d1 = out_slots.add(((base + 1) * 5) * wp_us + j);
    *d1 = v0;
    *d1.add(wp_us) = v1;
    *d1.add(2 * wp_us) = v2;
    *d1.add(3 * wp_us) = v3;
    *d1.add(4 * wp_us) = v4;

    // a = 2 (inv = 3 -> 0, 3, 1, 4, 2)
    let d2 = out_slots.add(((base + 2) * 5) * wp_us + j);
    *d2 = v0;
    *d2.add(wp_us) = v3;
    *d2.add(2 * wp_us) = v1;
    *d2.add(3 * wp_us) = v4;
    *d2.add(4 * wp_us) = v2;

    // a = 3 (inv = 2 -> 0, 2, 4, 1, 3)
    let d3 = out_slots.add(((base + 3) * 5) * wp_us + j);
    *d3 = v0;
    *d3.add(wp_us) = v2;
    *d3.add(2 * wp_us) = v4;
    *d3.add(3 * wp_us) = v1;
    *d3.add(4 * wp_us) = v3;

    // a = 4 (inv = 4 -> 0, 4, 3, 2, 1)
    let d4 = out_slots.add(((base + 4) * 5) * wp_us + j);
    *d4 = v0;
    *d4.add(wp_us) = v4;
    *d4.add(2 * wp_us) = v3;
    *d4.add(3 * wp_us) = v2;
    *d4.add(4 * wp_us) = v1;
}

/// Intermediate zero-multiply radix-5 butterfly stage (`stage = 1 .. d - 2` for `d >= 3`,
/// `stride = 5^stage`, analytic `offset == 0` sparsity shortcut, `0` `.local` bytes).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_radix5_stage_ptx(
    cur_slots: *const i64,
    nxt_slots: *mut i64,
    q: u32,
    stride: u32,
    wp: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let q_us = q as usize;
    let s_us = stride as usize;
    if wp_us == 0 || s_us == 0 || tid >= q_us * wp_us {
        return;
    }
    let g = tid / wp_us;
    let j = tid % wp_us;
    let grp = g / s_us;
    let offset = g % s_us;
    let base = grp * (5 * s_us) + offset;

    let b0 = cur_slots.add((base * 5) * wp_us + j);
    let b1 = cur_slots.add(((base + s_us) * 5) * wp_us + j);
    let b2 = cur_slots.add(((base + 2 * s_us) * 5) * wp_us + j);
    let b3 = cur_slots.add(((base + 3 * s_us) * 5) * wp_us + j);
    let b4 = cur_slots.add(((base + 4 * s_us) * 5) * wp_us + j);

    if offset == 0 {
        let v0 = *b0;
        let v1 = *b1;
        let v2 = *b2;
        let v3 = *b3;
        let v4 = *b4;

        let d0 = nxt_slots.add((base * 5) * wp_us + j);
        *d0 = v0 + v1 + v2 + v3 + v4;
        *d0.add(wp_us) = 0;
        *d0.add(2 * wp_us) = 0;
        *d0.add(3 * wp_us) = 0;
        *d0.add(4 * wp_us) = 0;

        let d1 = nxt_slots.add(((base + s_us) * 5) * wp_us + j);
        *d1 = v0;
        *d1.add(wp_us) = v1;
        *d1.add(2 * wp_us) = v2;
        *d1.add(3 * wp_us) = v3;
        *d1.add(4 * wp_us) = v4;

        let d2 = nxt_slots.add(((base + 2 * s_us) * 5) * wp_us + j);
        *d2 = v0;
        *d2.add(wp_us) = v3;
        *d2.add(2 * wp_us) = v1;
        *d2.add(3 * wp_us) = v4;
        *d2.add(4 * wp_us) = v2;

        let d3 = nxt_slots.add(((base + 3 * s_us) * 5) * wp_us + j);
        *d3 = v0;
        *d3.add(wp_us) = v2;
        *d3.add(2 * wp_us) = v4;
        *d3.add(3 * wp_us) = v1;
        *d3.add(4 * wp_us) = v3;

        let d4 = nxt_slots.add(((base + 4 * s_us) * 5) * wp_us + j);
        *d4 = v0;
        *d4.add(wp_us) = v4;
        *d4.add(2 * wp_us) = v3;
        *d4.add(3 * wp_us) = v2;
        *d4.add(4 * wp_us) = v1;
    } else {
        let mut a = 0usize;
        while a < 5 {
            let da = nxt_slots.add(((base + a * s_us) * 5) * wp_us + j);
            let mut t = 0usize;
            while t < 5 {
                let s0 = *b0.add(t * wp_us);
                let s1 = *b1.add(((t + 5 - a) % 5) * wp_us);
                let s2 = *b2.add(((t + 10 - 2 * a) % 5) * wp_us);
                let s3 = *b3.add(((t + 15 - 3 * a) % 5) * wp_us);
                let s4 = *b4.add(((t + 20 - 4 * a) % 5) * wp_us);
                *da.add(t * wp_us) = s0 + s1 + s2 + s3 + s4;
                t += 1;
            }
            a += 1;
        }
    }
}

/// Final projective-pruned radix-5 butterfly stage (`stride = q = N / 5`) writing all `N` rows
/// of `z_out` directly and coalesced (`0` multiplications, `0` intermediate bucket buffer,
/// `0` `.local` bytes).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_radix5_final_z_ptx(
    cur_slots: *const i64,
    z_out: *mut i64,
    z_ld: u32,
    z_col_offset: u32,
    rep_z_row_prev: *const u32, // [q]
    rep_z_row_top: *const u32,  // [q]
    q: u32,
    wp: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let q_us = q as usize;
    if wp_us == 0 || tid >= q_us * wp_us {
        return;
    }
    let offset = tid / wp_us;
    let j = tid % wp_us;
    let zld = z_ld as usize;
    let zc = (z_col_offset as usize) + j;

    let b0 = cur_slots.add((offset * 5) * wp_us + j);
    let b1 = cur_slots.add(((offset + q_us) * 5) * wp_us + j);
    let b2 = cur_slots.add(((offset + 2 * q_us) * 5) * wp_us + j);
    let b3 = cur_slots.add(((offset + 3 * q_us) * 5) * wp_us + j);
    let b4 = cur_slots.add(((offset + 4 * q_us) * 5) * wp_us + j);

    if offset == 0 {
        let v0 = *b0;
        let v1 = *b1;
        let v2 = *b2;
        let v3 = *b3;
        let v4 = *b4;
        *z_out.add(zc) = v0 + v1 + v2 + v3 + v4;
        let z_top = *rep_z_row_top;
        if z_top != u32::MAX {
            let zt = z_top as usize;
            *z_out.add(zt * zld + zc) = v1;
            *z_out.add((zt + 1) * zld + zc) = v2;
            *z_out.add((zt + 2) * zld + zc) = v3;
            *z_out.add((zt + 3) * zld + zc) = v4;
        }
    } else {
        let z_prev = *rep_z_row_prev.add(offset);
        if z_prev != u32::MAX {
            let zp = z_prev as usize;
            let mut t = 1usize;
            while t <= 4 {
                let s0 = *b0.add(t * wp_us);
                let s1 = *b1.add(t * wp_us);
                let s2 = *b2.add(t * wp_us);
                let s3 = *b3.add(t * wp_us);
                let s4 = *b4.add(t * wp_us);
                *z_out.add((zp + t - 1) * zld + zc) = s0 + s1 + s2 + s3 + s4;
                t += 1;
            }
        }
        let z_top = *rep_z_row_top.add(offset);
        if z_top != u32::MAX {
            let zt = z_top as usize;
            let mut t = 1usize;
            while t <= 4 {
                let s0 = *b0.add(t * wp_us);
                let s1 = *b1.add(((t + 4) % 5) * wp_us);
                let s2 = *b2.add(((t + 3) % 5) * wp_us);
                let s3 = *b3.add(((t + 2) % 5) * wp_us);
                let s4 = *b4.add(((t + 1) % 5) * wp_us);
                *z_out.add((zt + t - 1) * zld + zc) = s0 + s1 + s2 + s3 + s4;
                t += 1;
            }
        }
    }
}

/// Optional column-sum (`1^T * B_panel`) and sparse `v^T * B_panel` helper for 4-term hybrid plans.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_col_sum_and_vdot_ptx(
    b_mat: *const i64,
    b_ld: u32,
    col_offset: u32,
    wp: u32,
    n_rows: u32,
    need_col_sum: u32,
    sum_b_out: *mut i64,
    v_nnz: u32,
    v_cols: *const u32,
    v_vals: *const i64,
    vb_out: *mut i64,
) {
    let j = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    if j >= (wp as usize) {
        return;
    }
    let ld = b_ld as usize;
    let col = (col_offset as usize) + j;
    if need_col_sum != 0 && !sum_b_out.is_null() {
        let mut s = 0i64;
        let mut k = 0usize;
        let n_us = n_rows as usize;
        while k < n_us {
            s += *b_mat.add(k * ld + col);
            k += 1;
        }
        *sum_b_out.add(j) = s;
    }
    if v_nnz > 0 && !vb_out.is_null() {
        let mut sv = 0i64;
        let mut idx = 0usize;
        let vn = v_nnz as usize;
        while idx < vn {
            let r = (*v_cols.add(idx)) as usize;
            let vk = *v_vals.add(idx);
            sv += vk * (*b_mat.add(r * ld + col));
            idx += 1;
        }
        *vb_out.add(j) = sv;
    }
}

/// Fast pure `k`-tap sparse incidence readout `Out[:, col_offset..+wp] = (C * Z_panel) / c_denom`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_ktap_gather_ptx(
    z_panel: *const i64,
    wp: u32,
    m_rows: u32,
    c_row_ptr: *const u32,
    c_col_idx: *const u32,
    c_values: *const i64,
    c_denom: i64,
    out_mat: *mut i64,
    out_ld: u32,
    col_offset: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let m_us = m_rows as usize;
    if wp_us == 0 || tid >= m_us * wp_us {
        return;
    }
    let i = tid / wp_us;
    let j = tid % wp_us;

    let cbeg = (*c_row_ptr.add(i)) as usize;
    let cend = (*c_row_ptr.add(i + 1)) as usize;
    let mut acc = 0i64;
    let mut idx = cbeg;
    while idx < cend {
        let ck = *c_values.add(idx);
        let zk = *z_panel.add((*c_col_idx.add(idx) as usize) * wp_us + j);
        acc += ck * zk;
        idx += 1;
    }
    if c_denom > 1 {
        acc /= c_denom;
    }
    *out_mat.add(i * (out_ld as usize) + (col_offset as usize) + j) = acc;
}

/// Full 4-term hybrid readout `Out[:, col_offset..+wp] = u * sum_b + 1 * vb + (C * Z_panel) / c_denom + E * B`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_hybrid_gather_ptx(
    b_mat: *const i64,
    b_ld: u32,
    z_panel: *const i64,
    sum_b: *const i64,
    vb: *const i64,
    wp: u32,
    m_rows: u32,
    has_u: u32,
    has_v: u32,
    has_incidence: u32,
    has_e: u32,
    u_vec: *const i64,
    c_row_ptr: *const u32,
    c_col_idx: *const u32,
    c_values: *const i64,
    c_denom: i64,
    e_row_ptr: *const u32,
    e_col_idx: *const u32,
    e_values: *const i64,
    out_mat: *mut i64,
    out_ld: u32,
    col_offset: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let m_us = m_rows as usize;
    if wp_us == 0 || tid >= m_us * wp_us {
        return;
    }
    let i = tid / wp_us;
    let j = tid % wp_us;
    let col = (col_offset as usize) + j;

    let mut total = 0i64;
    if has_u != 0 && !u_vec.is_null() && !sum_b.is_null() {
        let ui = *u_vec.add(i);
        if ui != 0 {
            total += ui * (*sum_b.add(j));
        }
    }
    if has_v != 0 && !vb.is_null() {
        total += *vb.add(j);
    }
    if has_incidence != 0 && !c_row_ptr.is_null() && !z_panel.is_null() {
        let cbeg = (*c_row_ptr.add(i)) as usize;
        let cend = (*c_row_ptr.add(i + 1)) as usize;
        if cend > cbeg {
            let mut c_acc = 0i64;
            let mut idx = cbeg;
            while idx < cend {
                let ck = *c_values.add(idx);
                let zk = *z_panel.add((*c_col_idx.add(idx) as usize) * wp_us + j);
                c_acc += ck * zk;
                idx += 1;
            }
            if c_denom > 1 {
                c_acc /= c_denom;
            }
            total += c_acc;
        }
    }
    if has_e != 0 && !e_row_ptr.is_null() && !b_mat.is_null() {
        let ebeg = (*e_row_ptr.add(i)) as usize;
        let eend = (*e_row_ptr.add(i + 1)) as usize;
        let ld = b_ld as usize;
        let mut idx = ebeg;
        while idx < eend {
            let ek = *e_values.add(idx);
            let r = (*e_col_idx.add(idx)) as usize;
            total += ek * (*b_mat.add(r * ld + col));
            idx += 1;
        }
    }
    *out_mat.add(i * (out_ld as usize) + col) = total;
}

/* =========================================================================
 * Lossless 12-Bit `.shared`-SRAM Exact BF16 Codebook + Sparse-Tail PTX Kernels
 * ========================================================================= */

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

#[inline(always)]
unsafe fn warp_reduce_sum_f32_ptx(mut v: f32) -> f32 {
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 16));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 8));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 4));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 2));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 1));
    v
}

#[inline(always)]
unsafe fn load_x8_bf16_as_f32(
    x_row: *const u16,
    k_base: usize,
    k_cols: usize,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    if k_base + 8 <= k_cols && (((x_row.add(k_base)) as usize) & 3) == 0 {
        let p32 = (x_row.add(k_base)) as *const u32;
        let u0 = *p32;
        let u1 = *p32.add(1);
        let u2 = *p32.add(2);
        let u3 = *p32.add(3);
        (
            f32::from_bits(u0 << 16),
            f32::from_bits(u0 & 0xFFFF_0000),
            f32::from_bits(u1 << 16),
            f32::from_bits(u1 & 0xFFFF_0000),
            f32::from_bits(u2 << 16),
            f32::from_bits(u2 & 0xFFFF_0000),
            f32::from_bits(u3 << 16),
            f32::from_bits(u3 & 0xFFFF_0000),
        )
    } else {
        let rd = |off: usize| -> f32 {
            let idx = k_base + off;
            if idx < k_cols {
                bf16_bits_to_f32(unsafe { *x_row.add(idx) })
            } else {
                0.0f32
            }
        };
        (rd(0), rd(1), rd(2), rd(3), rd(4), rd(5), rd(6), rd(7))
    }
}

/// Bandwidth-reduced `1.50 B/wt` `.shared`-SRAM 12-bit lossless BF16 codebook GEMV / 1..4-drive kernel.
/// Launch with `blockDim.x = 256` (`8` warps = `8` output rows per CTA), `gridDim.x = ceil(m_rows / 8)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_gemv_bf16_ptx(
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
    if m_rows == 0 || k_cols == 0 || num_drives == 0 || num_drives > 4 {
        return;
    }
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb12_f32_smem[16384];\n\tcvta.shared.u64 {out}, __t4_cb12_f32_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u32 = smem_base as *mut u32;

    let tid = _thread_idx_x() as usize; // 0..256
    let cb_u32 = codebook_u16 as *const u32;
    let mut ci32 = tid;
    while ci32 < 2048 {
        let pair = *cb_u32.add(ci32);
        let dst = ci32 << 1;
        *smem_cb_u32.add(dst) = pair << 16;
        *smem_cb_u32.add(dst + 1) = pair & 0xFFFF_0000;
        ci32 += 256;
    }
    syncthreads_ptx();

    let warp_id = tid >> 5;  // 0..8
    let lane = tid & 31;     // 0..32
    let m_us = m_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let row_stride_u32 = ns_us * 96;

    if num_drives == 1 {
        let rows_per_warp: usize = if m_rows >= 3072 { 4 } else { 2 };
        let row_base = ((_block_idx_x() as usize) * (rows_per_warp << 3)) + warp_id * rows_per_warp;
        if row_base >= m_us {
            return;
        }
        let r1_valid = row_base + 1 < m_us;
        let r2_valid = rows_per_warp == 4 && (row_base + 2 < m_us);
        let r3_valid = rows_per_warp == 4 && (row_base + 3 < m_us);

        let rs0 = packed_stripes_u32.add(row_base * row_stride_u32);
        let rs1 = if r1_valid { rs0.add(row_stride_u32) } else { rs0 };
        let rs2 = if r2_valid { rs0.add(2 * row_stride_u32) } else { rs0 };
        let rs3 = if r3_valid { rs0.add(3 * row_stride_u32) } else { rs0 };

        let mut acc_r0 = 0.0f32;
        let mut acc_r1 = 0.0f32;
        let mut acc_r2 = 0.0f32;
        let mut acc_r3 = 0.0f32;

        let mut s = 0usize;
        while s < ns_us {
            let k_base = (s << 8) + (lane << 3);
            let (x0, x1, x2, x3, x4, x5, x6, x7) = load_x8_bf16_as_f32(x_bf16, k_base, k_us);
            let s_off = s * 96;

            {
                let sb = rs0.add(s_off);
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let w2 = *sb.add(64 + lane);
                acc_r0 += f32::from_bits(*smem_cb_u32.add((w0 & 0xFFF) as usize)) * x0
                    + f32::from_bits(*smem_cb_u32.add(((w0 >> 12) & 0xFFF) as usize)) * x1
                    + f32::from_bits(*smem_cb_u32.add(((w0 >> 24) | ((w1 & 0xF) << 8)) as usize)) * x2
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 4) & 0xFFF) as usize)) * x3
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 16) & 0xFFF) as usize)) * x4
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize)) * x5
                    + f32::from_bits(*smem_cb_u32.add(((w2 >> 8) & 0xFFF) as usize)) * x6
                    + f32::from_bits(*smem_cb_u32.add((w2 >> 20) as usize)) * x7;
            }
            if r1_valid {
                let sb = rs1.add(s_off);
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let w2 = *sb.add(64 + lane);
                acc_r1 += f32::from_bits(*smem_cb_u32.add((w0 & 0xFFF) as usize)) * x0
                    + f32::from_bits(*smem_cb_u32.add(((w0 >> 12) & 0xFFF) as usize)) * x1
                    + f32::from_bits(*smem_cb_u32.add(((w0 >> 24) | ((w1 & 0xF) << 8)) as usize)) * x2
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 4) & 0xFFF) as usize)) * x3
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 16) & 0xFFF) as usize)) * x4
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize)) * x5
                    + f32::from_bits(*smem_cb_u32.add(((w2 >> 8) & 0xFFF) as usize)) * x6
                    + f32::from_bits(*smem_cb_u32.add((w2 >> 20) as usize)) * x7;
            }
            if r2_valid {
                let sb = rs2.add(s_off);
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let w2 = *sb.add(64 + lane);
                acc_r2 += f32::from_bits(*smem_cb_u32.add((w0 & 0xFFF) as usize)) * x0
                    + f32::from_bits(*smem_cb_u32.add(((w0 >> 12) & 0xFFF) as usize)) * x1
                    + f32::from_bits(*smem_cb_u32.add(((w0 >> 24) | ((w1 & 0xF) << 8)) as usize)) * x2
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 4) & 0xFFF) as usize)) * x3
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 16) & 0xFFF) as usize)) * x4
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize)) * x5
                    + f32::from_bits(*smem_cb_u32.add(((w2 >> 8) & 0xFFF) as usize)) * x6
                    + f32::from_bits(*smem_cb_u32.add((w2 >> 20) as usize)) * x7;
            }
            if r3_valid {
                let sb = rs3.add(s_off);
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let w2 = *sb.add(64 + lane);
                acc_r3 += f32::from_bits(*smem_cb_u32.add((w0 & 0xFFF) as usize)) * x0
                    + f32::from_bits(*smem_cb_u32.add(((w0 >> 12) & 0xFFF) as usize)) * x1
                    + f32::from_bits(*smem_cb_u32.add(((w0 >> 24) | ((w1 & 0xF) << 8)) as usize)) * x2
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 4) & 0xFFF) as usize)) * x3
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 16) & 0xFFF) as usize)) * x4
                    + f32::from_bits(*smem_cb_u32.add(((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize)) * x5
                    + f32::from_bits(*smem_cb_u32.add(((w2 >> 8) & 0xFFF) as usize)) * x6
                    + f32::from_bits(*smem_cb_u32.add((w2 >> 20) as usize)) * x7;
            }
            s += 1;
        }

        acc_r0 = warp_reduce_sum_f32_ptx(acc_r0);
        if r1_valid { acc_r1 = warp_reduce_sum_f32_ptx(acc_r1); }
        if r2_valid { acc_r2 = warp_reduce_sum_f32_ptx(acc_r2); }
        if r3_valid { acc_r3 = warp_reduce_sum_f32_ptx(acc_r3); }

        if lane == 0 {
            let finish_row = |r: usize, mut v: f32| {
                let tbeg = unsafe { *tail_row_ptr.add(r) } as usize;
                let tend = unsafe { *tail_row_ptr.add(r + 1) } as usize;
                let mut idx = tbeg;
                while idx < tend {
                    let col = unsafe { *tail_col_u32.add(idx) } as usize;
                    let tv = bf16_bits_to_f32(unsafe { *tail_val_u16.add(idx) });
                    v += tv * bf16_bits_to_f32(unsafe { *x_bf16.add(col) });
                    idx += 1;
                }
                if has_bias != 0 && !bias_u16.is_null() {
                    v += bf16_bits_to_f32(unsafe { *bias_u16.add(r) });
                }
                unsafe { *out_bf16.add(r) = f32_to_bf16_rne_ptx(v) };
            };
            finish_row(row_base, acc_r0);
            if r1_valid { finish_row(row_base + 1, acc_r1); }
            if r2_valid { finish_row(row_base + 2, acc_r2); }
            if r3_valid { finish_row(row_base + 3, acc_r3); }
        }
        return;
    }

    let row = ((_block_idx_x() as usize) << 3) + warp_id;
    if row >= m_us {
        return;
    }
    let row_stripes = packed_stripes_u32.add(row * row_stride_u32);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    {
        let x_d0 = x_bf16;
        let x_d1 = x_bf16.add(k_us);
        let x_d2 = if num_drives >= 3 { x_bf16.add(2 * k_us) } else { x_bf16 };
        let x_d3 = if num_drives >= 4 { x_bf16.add(3 * k_us) } else { x_bf16 };

        let mut s = 0usize;
        while s < ns_us {
            let sb = row_stripes.add(s * 96);
            let w0 = *sb.add(lane);
            let w1 = *sb.add(32 + lane);
            let w2 = *sb.add(64 + lane);

            let wf0 = f32::from_bits(*smem_cb_u32.add((w0 & 0xFFF) as usize));
            let wf1 = f32::from_bits(*smem_cb_u32.add(((w0 >> 12) & 0xFFF) as usize));
            let wf2 = f32::from_bits(*smem_cb_u32.add(((w0 >> 24) | ((w1 & 0xF) << 8)) as usize));
            let wf3 = f32::from_bits(*smem_cb_u32.add(((w1 >> 4) & 0xFFF) as usize));
            let wf4 = f32::from_bits(*smem_cb_u32.add(((w1 >> 16) & 0xFFF) as usize));
            let wf5 = f32::from_bits(*smem_cb_u32.add(((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize));
            let wf6 = f32::from_bits(*smem_cb_u32.add(((w2 >> 8) & 0xFFF) as usize));
            let wf7 = f32::from_bits(*smem_cb_u32.add((w2 >> 20) as usize));

            let k_base = (s << 8) + (lane << 3);
            let (a0, a1, a2, a3, a4, a5, a6, a7) = load_x8_bf16_as_f32(x_d0, k_base, k_us);
            acc0 += wf0 * a0 + wf1 * a1 + wf2 * a2 + wf3 * a3 + wf4 * a4 + wf5 * a5 + wf6 * a6 + wf7 * a7;

            let (b0, b1, b2, b3, b4, b5, b6, b7) = load_x8_bf16_as_f32(x_d1, k_base, k_us);
            acc1 += wf0 * b0 + wf1 * b1 + wf2 * b2 + wf3 * b3 + wf4 * b4 + wf5 * b5 + wf6 * b6 + wf7 * b7;

            if num_drives >= 3 {
                let (d20, d21, d22, d23, d24, d25, d26, d27) = load_x8_bf16_as_f32(x_d2, k_base, k_us);
                acc2 += wf0 * d20 + wf1 * d21 + wf2 * d22 + wf3 * d23 + wf4 * d24 + wf5 * d25 + wf6 * d26 + wf7 * d27;
            }
            if num_drives >= 4 {
                let (d30, d31, d32, d33, d34, d35, d36, d37) = load_x8_bf16_as_f32(x_d3, k_base, k_us);
                acc3 += wf0 * d30 + wf1 * d31 + wf2 * d32 + wf3 * d33 + wf4 * d34 + wf5 * d35 + wf6 * d36 + wf7 * d37;
            }
            s += 1;
        }

        acc0 = warp_reduce_sum_f32_ptx(acc0);
        acc1 = warp_reduce_sum_f32_ptx(acc1);
        if num_drives >= 3 {
            acc2 = warp_reduce_sum_f32_ptx(acc2);
        }
        if num_drives >= 4 {
            acc3 = warp_reduce_sum_f32_ptx(acc3);
        }

        if lane == 0 {
            let tbeg = (*tail_row_ptr.add(row)) as usize;
            let tend = (*tail_row_ptr.add(row + 1)) as usize;
            let mut idx = tbeg;
            while idx < tend {
                let col = (*tail_col_u32.add(idx)) as usize;
                let tv = bf16_bits_to_f32(*tail_val_u16.add(idx));
                acc0 += tv * bf16_bits_to_f32(*x_d0.add(col));
                acc1 += tv * bf16_bits_to_f32(*x_d1.add(col));
                if num_drives >= 3 {
                    acc2 += tv * bf16_bits_to_f32(*x_d2.add(col));
                }
                if num_drives >= 4 {
                    acc3 += tv * bf16_bits_to_f32(*x_d3.add(col));
                }
                idx += 1;
            }
            let bv = if has_bias != 0 && !bias_u16.is_null() {
                bf16_bits_to_f32(*bias_u16.add(row))
            } else {
                0.0f32
            };
            *out_bf16.add(row) = f32_to_bf16_rne_ptx(acc0 + bv);
            *out_bf16.add(m_us + row) = f32_to_bf16_rne_ptx(acc1 + bv);
            if num_drives >= 3 {
                *out_bf16.add(2 * m_us + row) = f32_to_bf16_rne_ptx(acc2 + bv);
            }
            if num_drives >= 4 {
                *out_bf16.add(3 * m_us + row) = f32_to_bf16_rne_ptx(acc3 + bv);
            }
        }
    }
}

/// Fast `.shared`-SRAM 12-bit -> `[M, K]` BF16 VRAM scratch unpacker feeding Tensor Cores at `B >= 5`.
/// Launch with `blockDim.x = 256` (`8` warps = `8` rows per CTA), `gridDim.x = ceil(m_rows / 8)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_unpack_bf16_ptx(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    out_w_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
) {
    if m_rows == 0 || k_cols == 0 {
        return;
    }
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb12_u16_smem[8192];\n\tcvta.shared.u64 {out}, __t4_cb12_u16_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u16 = smem_base as *mut u16;

    let tid = _thread_idx_x() as usize;
    let mut ci = tid;
    while ci < 4096 {
        *smem_cb_u16.add(ci) = *codebook_u16.add(ci);
        ci += 256;
    }
    syncthreads_ptx();

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let row = ((_block_idx_x() as usize) << 3) + warp_id;
    if row >= (m_rows as usize) {
        return;
    }

    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let row_stripes = packed_stripes_u32.add(row * ns_us * 96);
    let out_row = out_w_bf16.add(row * k_us);

    let mut s = 0usize;
    while s < ns_us {
        let k_base = (s << 8) + (lane << 3);
        if k_base < k_us {
            let sb = row_stripes.add(s * 96);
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

            let dst_p = out_row.add(k_base);
            if k_base + 8 <= k_us && ((dst_p as usize) & 3) == 0 {
                let p32 = dst_p as *mut u32;
                *p32 = (u0 as u32) | ((u1 as u32) << 16);
                *p32.add(1) = (u2 as u32) | ((u3 as u32) << 16);
                *p32.add(2) = (u4 as u32) | ((u5 as u32) << 16);
                *p32.add(3) = (u6 as u32) | ((u7 as u32) << 16);
            } else {
                if k_base < k_us { *dst_p = u0; }
                if k_base + 1 < k_us { *dst_p.add(1) = u1; }
                if k_base + 2 < k_us { *dst_p.add(2) = u2; }
                if k_base + 3 < k_us { *dst_p.add(3) = u3; }
                if k_base + 4 < k_us { *dst_p.add(4) = u4; }
                if k_base + 5 < k_us { *dst_p.add(5) = u5; }
                if k_base + 6 < k_us { *dst_p.add(6) = u6; }
                if k_base + 7 < k_us { *dst_p.add(7) = u7; }
            }
        }
        s += 1;
    }

    // Ensure all 32 warp lanes finish global stripe stores before applying sparse tail exceptions!
    asm!("membar.cta;\nbar.warp.sync 0xffffffff;", options(nostack));
    let tbeg = (*tail_row_ptr.add(row)) as usize;
    let tend = (*tail_row_ptr.add(row + 1)) as usize;
    let mut idx = tbeg + lane;
    while idx < tend {
        let col = (*tail_col_u32.add(idx)) as usize;
        *out_row.add(col) = *tail_val_u16.add(idx);
        idx += 32;
    }
}

pub mod bccb_ptx;
pub mod cb10_ptx;
pub mod cb_gather_ptx;
pub mod proj_prefix_ptx;
pub mod t5_i576_ptx;
