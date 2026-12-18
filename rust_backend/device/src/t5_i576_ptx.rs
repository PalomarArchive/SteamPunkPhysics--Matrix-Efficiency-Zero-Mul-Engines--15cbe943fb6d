//! Pure-Rust `#![no_std]` NVIDIA PTX (`nvptx64-nvidia-cuda`, `SM 7.0+`) zero-`.local`-spill
//! GPU kernels for:
//! 1. Unrounded infinite-precision BF16 dyadic accumulation over `Z * 2^-266` (`9`-limb
//!    two's-complement `i576`: `i576_add_bf16_ptx`, `i576_check_bf16_finite_ptx`,
//!    `i576_add_inplace_ptx`, `i576_project_to_bf16_ptx`, `t4_fold_to_i576_ptx`, and
//!    `t4_fold_full576_to_i576_fallback_ptx`), eliminating all `.cpu()` tensor round-trips
//!    on `ExactDyadicAccumulator`.
//! 2. Zero-multiplier `K64` 5-column signed-ternary Horner integer matrix contraction
//!    (`CSD-Horner-T5`: `t5_k64_build_table_i64_ptx` and `t5_k64_fold_i64_ptx`), eliminating
//!    `.cpu()` tensor round-trips on `RustZeroMulT5BankGroup` (`0` data multiplications).
//!
//! Every 576-bit and 128-bit intermediate resides strictly in virtual PTX scalar registers
//! (`Reg576` tuple struct and `(u64, i64)` pairs), emitting `0` `.local` stack bytes.

use core::arch::asm;
use core::arch::nvptx::{_block_dim_x, _block_idx_x, _grid_dim_x, _thread_idx_x};

use crate::{
    CompiledRow, CsdPlane, DRV_FLAG_ALL_ZERO, DRV_FLAG_NONFINITE, DRV_FLAG_PANEL_OK,
    T4_COL_FLAG_AFFINE_BIAS, T4_SUBPANEL_BLOCKS4, T4_SUBPANEL_SLOTS,
};

/* ---------------- Exact T5 Plan Descriptors Matching `src/t5_core.rs` `#[repr(C)]` Layout ---------------- */

#[repr(C)]
#[derive(Clone, Copy)]
pub struct T5BankDesc {
    pub num_rows: u32,
    pub row_start: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct T5RowDesc {
    pub plane_start: u32,
    pub plane_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct T5PlaneDesc {
    pub entry_start: u32,
    pub entry_count: u32,
    pub positive_count: u32,
    pub plane: u8,
}

/* ---------------- Low-Level PTX Register & Warp-Shuffle Primitives ---------------- */

#[inline(always)]
unsafe fn clz64_ptx(x: u64) -> u32 {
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
unsafe fn ctz32_nonzero_ptx(x: u32) -> u32 {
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
unsafe fn shfl_bfly_u32_ptx(val: u32, lane_mask: u32) -> u32 {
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
unsafe fn shfl_bfly_u64_ptx(val: u64, lane_mask: u32) -> u64 {
    let lo = shfl_bfly_u32_ptx(val as u32, lane_mask);
    let hi = shfl_bfly_u32_ptx((val >> 32) as u32, lane_mask);
    ((hi as u64) << 32) | (lo as u64)
}

#[inline(always)]
unsafe fn shfl_bfly_i64_ptx(val: i64, lane_mask: u32) -> i64 {
    shfl_bfly_u64_ptx(val as u64, lane_mask) as i64
}

#[inline(always)]
unsafe fn atomic_or_u32_ptx(dst: *mut u32, val: u32) {
    let _prev: u32;
    asm!(
        "atom.global.or.b32 {prev}, [{dst}], {val};",
        prev = out(reg32) _prev,
        dst = in(reg64) dst,
        val = in(reg32) val,
        options(nostack)
    );
}

#[inline(always)]
fn shl_i64_safe(x: i64, sh: u32) -> i64 {
    if sh == 0 {
        x
    } else if sh < 64 {
        ((x as u64) << sh) as i64
    } else {
        0
    }
}

/* ---------------- Zero-Spill 9-Limb (`576`-Bit) Register Arithmetic (`Z * 2^-266`) ---------------- */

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
unsafe fn load_reg576(p: *const u64) -> Reg576 {
    Reg576(
        *p,
        *p.add(1),
        *p.add(2),
        *p.add(3),
        *p.add(4),
        *p.add(5),
        *p.add(6),
        *p.add(7),
        *p.add(8),
    )
}

#[inline(always)]
unsafe fn store_reg576(p: *mut u64, r: &Reg576) {
    *p = r.0;
    *p.add(1) = r.1;
    *p.add(2) = r.2;
    *p.add(3) = r.3;
    *p.add(4) = r.4;
    *p.add(5) = r.5;
    *p.add(6) = r.6;
    *p.add(7) = r.7;
    *p.add(8) = r.8;
}

#[inline(always)]
fn add_limb_carry(a: u64, b: u64, carry_in: u64) -> (u64, u64) {
    let (s1, c1) = a.overflowing_add(b);
    let (s2, c2) = s1.overflowing_add(carry_in);
    (s2, (c1 as u64) + (c2 as u64))
}

#[inline(always)]
fn tc576_add_reg(dst: &mut Reg576, src: &Reg576) {
    let (r0, c0) = add_limb_carry(dst.0, src.0, 0);
    let (r1, c1) = add_limb_carry(dst.1, src.1, c0);
    let (r2, c2) = add_limb_carry(dst.2, src.2, c1);
    let (r3, c3) = add_limb_carry(dst.3, src.3, c2);
    let (r4, c4) = add_limb_carry(dst.4, src.4, c3);
    let (r5, c5) = add_limb_carry(dst.5, src.5, c4);
    let (r6, c6) = add_limb_carry(dst.6, src.6, c5);
    let (r7, c7) = add_limb_carry(dst.7, src.7, c6);
    let (r8, _) = add_limb_carry(dst.8, src.8, c7);
    dst.0 = r0;
    dst.1 = r1;
    dst.2 = r2;
    dst.3 = r3;
    dst.4 = r4;
    dst.5 = r5;
    dst.6 = r6;
    dst.7 = r7;
    dst.8 = r8;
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
fn tc576_add_bf16_word(tc: &mut Reg576, w: u16) {
    let e = ((w >> 7) & 0xFF) as u32;
    if e >= 255 {
        return;
    }
    let f = (w & 0x7F) as u32;
    let mant = if e == 0 { f } else { 128 + f };
    if mant == 0 {
        return;
    }
    let sgn = if (w & 0x8000) != 0 { -1 } else { 1 };
    let base_e = if e == 0 { 0 } else { e - 1 };
    tc576_add_shifted_signed(tc, mant as u64, sgn, base_e + 133);
}

#[inline(always)]
fn tc576_from_scaled_i64_reg(val: i64, scale_shift: u32) -> Reg576 {
    let mut tc = Reg576::zero();
    if val == 0 {
        return tc;
    }
    let sgn = if val < 0 { -1 } else { 1 };
    let mag = if val < 0 {
        0u64.wrapping_sub(val as u64)
    } else {
        val as u64
    };
    tc576_add_shifted_signed(&mut tc, mag, sgn, scale_shift);
    tc
}

#[inline(always)]
fn tc576_from_scaled_i128_reg(lo: u64, hi: i64, scale_shift: u32) -> Reg576 {
    let mut tc = Reg576::zero();
    if lo == 0 && hi == 0 {
        return tc;
    }
    let is_neg = hi < 0;
    let sgn = if is_neg { -1 } else { 1 };
    let (mlo, mhi) = if is_neg {
        let nlo = (!lo).wrapping_add(1);
        let nhi = (!hi as u64).wrapping_add(if nlo == 0 { 1 } else { 0 });
        (nlo, nhi)
    } else {
        (lo, hi as u64)
    };
    if mlo != 0 {
        tc576_add_shifted_signed(&mut tc, mlo, sgn, scale_shift);
    }
    if mhi != 0 {
        tc576_add_shifted_signed(&mut tc, mhi, sgn, scale_shift + 64);
    }
    tc
}

/// Bit-exact IEEE-754 RNE single-rounding projection from 9-limb two's-complement `2^-266`
/// integer to BF16 `u16` (matching `t4_project_i576_to_bf16_impl` in `src/t4_core.rs` bit-for-bit).
#[inline(always)]
unsafe fn round_tc576_to_bf16_exact_ptx(tc: &Reg576) -> u16 {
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
    let top_bit = 63 - clz64_ptx(limb.get(top_limb as usize));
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

/* =========================================================================
 * 1. Device-Resident `ExactDyadicAccumulator` (`i576`) Kernels (`0` `.local` Bytes)
 * ========================================================================= */

/// Pre-validation kernel setting `*any_nonfinite_out |= 1` if any BF16 word has `exp == 255`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn i576_check_bf16_finite_ptx(
    bf16_words: *const u16,
    count: u64,
    any_nonfinite_out: *mut u32,
) {
    let mut idx =
        (_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64);
    let stride = (_grid_dim_x() as u64) * (_block_dim_x() as u64);
    if stride == 0 {
        return;
    }
    let mut bad = false;
    while idx < count {
        let w = *bf16_words.add(idx as usize);
        if ((w >> 7) & 0xFF) == 255 {
            bad = true;
            break;
        }
        idx += stride;
    }
    if bad {
        atomic_or_u32_ptx(any_nonfinite_out, 1);
    }
}

/// Converts each finite BF16 word `u16` into its exact signed two's-complement 9-limb
/// (`576`-bit, units of `2^-266`) representation in registers and adds (when `accumulate != 0`)
/// or overwrites (when `accumulate == 0`) into `acc_i576[idx * 9 .. idx * 9 + 9]` on GPU.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn i576_add_bf16_ptx(
    acc_i576: *mut u64,
    bf16_words: *const u16,
    count: u64,
    accumulate: u32,
) {
    let mut idx =
        (_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64);
    let stride = (_grid_dim_x() as u64) * (_block_dim_x() as u64);
    if stride == 0 {
        return;
    }
    let do_accum = accumulate != 0;
    while idx < count {
        let w = *bf16_words.add(idx as usize);
        let dst = acc_i576.add((idx as usize) * 9);
        let e = ((w >> 7) & 0xFF) as u32;
        let f = (w & 0x7F) as u32;
        let mant = if e == 0 { f } else { 128 + f };

        if !do_accum {
            let mut acc = Reg576::zero();
            if e < 255 && mant != 0 {
                let sgn = if (w & 0x8000) != 0 { -1 } else { 1 };
                let base_e = if e == 0 { 0 } else { e - 1 };
                tc576_add_shifted_signed(&mut acc, mant as u64, sgn, base_e + 133);
            }
            store_reg576(dst, &acc);
        } else if e < 255 && mant != 0 {
            let mut acc = load_reg576(dst);
            let sgn = if (w & 0x8000) != 0 { -1 } else { 1 };
            let base_e = if e == 0 { 0 } else { e - 1 };
            tc576_add_shifted_signed(&mut acc, mant as u64, sgn, base_e + 133);
            store_reg576(dst, &acc);
        }
        idx += stride;
    }
}

/// Exact 9-limb `576`-bit two's-complement in-place addition `dst_i576 += src_i576` on GPU.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn i576_add_inplace_ptx(
    dst_i576: *mut u64,
    src_i576: *const u64,
    count: u64,
) {
    let mut idx =
        (_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64);
    let stride = (_grid_dim_x() as u64) * (_block_dim_x() as u64);
    if stride == 0 {
        return;
    }
    while idx < count {
        let off = (idx as usize) * 9;
        let dst_ptr = dst_i576.add(off);
        let src_ptr = src_i576.add(off);
        let mut a = load_reg576(dst_ptr);
        let b = load_reg576(src_ptr);
        tc576_add_reg(&mut a, &b);
        store_reg576(dst_ptr, &a);
        idx += stride;
    }
}

/// Exact single-rounding IEEE-754 RNE projection from 9-limb `2^-266` integer to BF16 `u16` on GPU.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn i576_project_to_bf16_ptx(
    acc_i576: *const u64,
    out_bf16: *mut u16,
    count: u64,
) {
    let mut idx =
        (_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64);
    let stride = (_grid_dim_x() as u64) * (_block_dim_x() as u64);
    if stride == 0 {
        return;
    }
    while idx < count {
        let tc = load_reg576(acc_i576.add((idx as usize) * 9));
        *out_bf16.add(idx as usize) = round_tc576_to_bf16_exact_ptx(&tc);
        idx += stride;
    }
}

/* =========================================================================
 * 2. Direct `T4GpuPlan` Contraction into Unrounded `i576` (`[num_drives, m_rows, 9]`)
 * ========================================================================= */

#[inline(always)]
fn i128_add_i64_and_shl_pair(lo: &mut u64, hi: &mut i64, psum: i64, sh: u32) {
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

#[inline(always)]
unsafe fn write_or_accum_fused_bank_i576(
    rel_r: u32,
    drive_idx: u32,
    mut val_tc: Reg576,
    accumulate: bool,
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    acc0: *mut u64,
    acc1: *mut u64,
    acc2: *mut u64,
    bias0: *const u16,
    bias1: *const u16,
    bias2: *const u16,
) {
    let (dst_base, local_r, m, bias_ptr) = if rel_r < b0_end {
        (acc0, rel_r as usize, b0_end as usize, bias0)
    } else if rel_r < b1_end {
        (
            acc1,
            (rel_r - b0_end) as usize,
            (b1_end - b0_end) as usize,
            bias1,
        )
    } else if rel_r < b2_end {
        (
            acc2,
            (rel_r - b1_end) as usize,
            (b2_end - b1_end) as usize,
            bias2,
        )
    } else {
        return;
    };

    if dst_base.is_null() {
        return;
    }
    if !bias_ptr.is_null() {
        tc576_add_bf16_word(&mut val_tc, *bias_ptr.add(local_r));
    }

    let dst = dst_base.add(((drive_idx as usize) * m + local_r) * 9);
    if accumulate {
        let mut cur = load_reg576(dst);
        tc576_add_reg(&mut cur, &val_tc);
        store_reg576(dst, &cur);
    } else {
        store_reg576(dst, &val_tc);
    }
}

/// Zero-spill warp-uniform `T4` Horner folding kernel storing unrounded `2^-266` 9-limb `i576`
/// directly into `acc0`/`acc1`/`acc2` across `1..=3` fused sibling banks and `pw_shift in {0, 2, 3, 4, 5}`
/// (`pw_stride in {1, 4, 8, 16, 32}`, 1 full 32-lane warp per matrix row).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn t4_fold_to_i576_ptx(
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
    pw_shift: u32,
    drv_s_min: *const u16,
    drv_mag_bits: *const u32,
    drv_flags: *const u32,
    t4_panel: *const i64,
    accumulate: u32,
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    acc0: *mut u64,
    acc1: *mut u64,
    acc2: *mut u64,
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
    let do_accum = accumulate != 0;

    let fl = if valid_p {
        *drv_flags.add(p as usize)
    } else {
        DRV_FLAG_ALL_ZERO | DRV_FLAG_PANEL_OK
    };
    let panel_ok = (fl & DRV_FLAG_PANEL_OK) != 0;
    let is_nonzero_panel = valid_p && panel_ok && ((fl & DRV_FLAG_ALL_ZERO) == 0);

    let mut any_active = if is_nonzero_panel { 1u32 } else { 0u32 };
    any_active |= shfl_bfly_u32_ptx(any_active, 16);
    any_active |= shfl_bfly_u32_ptx(any_active, 8);
    any_active |= shfl_bfly_u32_ptx(any_active, 4);
    any_active |= shfl_bfly_u32_ptx(any_active, 2);
    any_active |= shfl_bfly_u32_ptx(any_active, 1);

    if any_active == 0 {
        if sub == 0 && valid_p && panel_ok {
            write_or_accum_fused_bank_i576(
                rel_r,
                global_d,
                Reg576::zero(),
                do_accum,
                b0_end,
                b1_end,
                b2_end,
                acc0,
                acc1,
                acc2,
                bias0,
                bias1,
                bias2,
            );
        }
        return;
    }

    let crow = *rows.add(gr as usize);
    if crow.item_count == 0 {
        if sub == 0 && valid_p && panel_ok {
            write_or_accum_fused_bank_i576(
                rel_r,
                global_d,
                Reg576::zero(),
                do_accum,
                b0_end,
                b1_end,
                b2_end,
                acc0,
                acc1,
                acc2,
                bias0,
                bias1,
                bias2,
            );
        }
        return;
    }

    let s_min = if is_nonzero_panel {
        *drv_s_min.add(p as usize)
    } else {
        0
    };
    let mb = if is_nonzero_panel {
        *drv_mag_bits.add(p as usize)
    } else {
        0
    };

    let mut warp_max_mb = mb;
    let m16 = shfl_bfly_u32_ptx(warp_max_mb, 16);
    if m16 > warp_max_mb {
        warp_max_mb = m16;
    }
    let m8 = shfl_bfly_u32_ptx(warp_max_mb, 8);
    if m8 > warp_max_mb {
        warp_max_mb = m8;
    }
    let m4 = shfl_bfly_u32_ptx(warp_max_mb, 4);
    if m4 > warp_max_mb {
        warp_max_mb = m4;
    }
    let m2 = shfl_bfly_u32_ptx(warp_max_mb, 2);
    if m2 > warp_max_mb {
        warp_max_mb = m2;
    }
    let m1 = shfl_bfly_u32_ptx(warp_max_mb, 1);
    if m1 > warp_max_mb {
        warp_max_mb = m1;
    }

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
        while pi < p_cnt {
            let pl = *planes.add(p_start + pi);
            let tbl_sp = if single_sp {
                tbl_lane
            } else {
                tbl_lane.add(pl.sub_panel() * T4_SUBPANEL_SLOTS * stride)
            };
            let cnt = pl.slot_count();
            let base_slot = slot_cur;
            slot_cur += cnt;

            let mut psum: i64 = 0;
            let mut k = sub as usize;
            if is_u16 {
                let sl = slots_u16.add(base_slot);
                while k < cnt {
                    psum = psum.wrapping_add(*tbl_sp.add((*sl.add(k) as usize) * stride));
                    k += step;
                }
            } else {
                let sl = slots_u32.add(base_slot);
                while k < cnt {
                    psum = psum.wrapping_add(*tbl_sp.add((*sl.add(k) as usize) * stride));
                    k += step;
                }
            }
            let mut mask = 16u32;
            while mask >= pw_stride {
                psum = psum.wrapping_add(shfl_bfly_i64_ptx(psum, mask));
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

        if sub == 0 && valid_p && panel_ok {
            let tc = if !is_nonzero_panel || acc == 0 {
                Reg576::zero()
            } else {
                let sc = (crow.e_min as u32) + (s_min as u32);
                tc576_from_scaled_i64_reg(acc, sc)
            };
            write_or_accum_fused_bank_i576(
                rel_r,
                global_d,
                tc,
                do_accum,
                b0_end,
                b1_end,
                b2_end,
                acc0,
                acc1,
                acc2,
                bias0,
                bias1,
                bias2,
            );
        }
    } else {
        let mut acc_lo: u64 = 0;
        let mut acc_hi: i64 = 0;
        let mut pi = 0usize;
        while pi < p_cnt {
            let pl = *planes.add(p_start + pi);
            let tbl_sp = if single_sp {
                tbl_lane
            } else {
                tbl_lane.add(pl.sub_panel() * T4_SUBPANEL_SLOTS * stride)
            };
            let cnt = pl.slot_count();
            let base_slot = slot_cur;
            slot_cur += cnt;

            let mut psum: i64 = 0;
            let mut k = sub as usize;
            if is_u16 {
                let sl = slots_u16.add(base_slot);
                while k < cnt {
                    psum = psum.wrapping_add(*tbl_sp.add((*sl.add(k) as usize) * stride));
                    k += step;
                }
            } else {
                let sl = slots_u32.add(base_slot);
                while k < cnt {
                    psum = psum.wrapping_add(*tbl_sp.add((*sl.add(k) as usize) * stride));
                    k += step;
                }
            }
            let mut mask = 16u32;
            while mask >= pw_stride {
                psum = psum.wrapping_add(shfl_bfly_i64_ptx(psum, mask));
                mask >>= 1;
            }

            if sub == 0 {
                i128_add_i64_and_shl_pair(&mut acc_lo, &mut acc_hi, psum, pl.shift_to_next());
            }
            pi += 1;
        }

        if sub == 0 && valid_p && panel_ok {
            let tc = if !is_nonzero_panel {
                Reg576::zero()
            } else {
                let sc = (crow.e_min as u32) + (s_min as u32);
                tc576_from_scaled_i128_reg(acc_lo, acc_hi, sc)
            };
            write_or_accum_fused_bank_i576(
                rel_r,
                global_d,
                tc,
                do_accum,
                b0_end,
                b1_end,
                b2_end,
                acc0,
                acc1,
                acc2,
                bias0,
                bias1,
                bias2,
            );
        }
    }
}

#[inline(always)]
unsafe fn fold_row_full576_direct_tc_reg(
    crow: &CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    is_u16: bool,
    x_drive: *const u16,
    input_cols: u32,
    eff_cols: u32,
) -> Reg576 {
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
                        let tz = ctz32_nonzero_ptx(mant);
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
    acc
}

/// Isolated cold `Full576` fallback storing exact 9-limb `i576` outputs for `>126`-bit dynamic
/// range drives/rows (1-read instant exit when `*any_wide == 0`, `0` `.local` bytes).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn t4_fold_full576_to_i576_fallback_ptx(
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
    accumulate: u32,
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    acc0: *mut u64,
    acc1: *mut u64,
    acc2: *mut u64,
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
    let tc = if (fl & DRV_FLAG_ALL_ZERO) != 0 || crow.item_count == 0 {
        Reg576::zero()
    } else {
        let x_drv = x_bf16.add((global_d as usize) * (input_cols as usize));
        fold_row_full576_direct_tc_reg(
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
    write_or_accum_fused_bank_i576(
        rel_r,
        global_d,
        tc,
        accumulate != 0,
        b0_end,
        b1_end,
        b2_end,
        acc0,
        acc1,
        acc2,
        bias0,
        bias1,
        bias2,
    );
}

/* =========================================================================
 * 3. Zero-Multiplier `K64` `CSD-Horner-T5` Exact Integer GPU Kernels (`0` `.local` Bytes)
 * ========================================================================= */

/// Builds the 121-entry positive 5-column signed-ternary response table (`codes 1..=121`,
/// `116` pure additions/subtractions per 5-row block of `B`, `0` multiplications, `0` `.local` bytes)
/// for `num_blocks` 5-row blocks starting at `first_block` across `pw` (`<= 32`) columns of `B`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn t5_k64_build_table_i64_ptx(
    b_mat: *const i64,
    n_inner: u32,
    p_cols: u32,
    first_block: u32,
    num_blocks: u32,
    col0: u32,
    pw: u32,
    pw_shift: u32,
    table_i64: *mut i64,
) {
    let sh = pw_shift & 7;
    let pw_stride = 1u32 << sh;
    let tid = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32;
    let total = num_blocks << sh;
    if tid >= total {
        return;
    }

    let blk = tid >> sh;
    let p = tid & (pw_stride - 1);
    let stride = pw_stride as usize;
    let bt = table_i64.add((blk as usize) * 122 * stride + (p as usize));

    if p >= pw || (col0 + p) >= p_cols {
        let mut c = 0usize;
        while c < 122 {
            *bt.add(c * stride) = 0;
            c += 1;
        }
        return;
    }

    let start = ((first_block + blk) as usize) * 5;
    let n_us = n_inner as usize;
    let p_us = p_cols as usize;
    let col = (col0 + p) as usize;
    let length = if start >= n_us {
        0usize
    } else {
        (n_us - start).min(5)
    };

    *bt = 0;
    if length == 0 {
        return;
    }

    let x0 = *b_mat.add(start * p_us + col);
    *bt.add(stride) = x0;

    if length >= 2 {
        let x1 = *b_mat.add((start + 1) * p_us + col);
        *bt.add(3 * stride) = x1;
        *bt.add(2 * stride) = x1.wrapping_sub(x0);
        *bt.add(4 * stride) = x1.wrapping_add(x0);
    }

    if length >= 3 {
        let x2 = *b_mat.add((start + 2) * p_us + col);
        *bt.add(9 * stride) = x2;
        let mut u = 1usize;
        while u <= 4 {
            let pv = *bt.add(u * stride);
            *bt.add((9 - u) * stride) = x2.wrapping_sub(pv);
            *bt.add((9 + u) * stride) = x2.wrapping_add(pv);
            u += 1;
        }
    }

    if length >= 4 {
        let x3 = *b_mat.add((start + 3) * p_us + col);
        *bt.add(27 * stride) = x3;
        let mut u = 1usize;
        while u <= 13 {
            let pv = *bt.add(u * stride);
            *bt.add((27 - u) * stride) = x3.wrapping_sub(pv);
            *bt.add((27 + u) * stride) = x3.wrapping_add(pv);
            u += 1;
        }
    }

    if length >= 5 {
        let x4 = *b_mat.add((start + 4) * p_us + col);
        *bt.add(81 * stride) = x4;
        let mut u = 1usize;
        while u <= 40 {
            let pv = *bt.add(u * stride);
            *bt.add((81 - u) * stride) = x4.wrapping_sub(pv);
            *bt.add((81 + u) * stride) = x4.wrapping_add(pv);
            u += 1;
        }
    }
}

#[inline(always)]
fn i128_pair_add(a_lo: u64, a_hi: i64, b_lo: u64, b_hi: i64) -> (u64, i64) {
    let lo = a_lo.wrapping_add(b_lo);
    let c = if lo < a_lo { 1u64 } else { 0u64 };
    let hi = ((a_hi as u64).wrapping_add(b_hi as u64).wrapping_add(c)) as i64;
    (lo, hi)
}

#[inline(always)]
fn i128_pair_add_i64(a_lo: u64, a_hi: i64, v: i64) -> (u64, i64) {
    i128_pair_add(a_lo, a_hi, v as u64, if v < 0 { -1 } else { 0 })
}

#[inline(always)]
fn i128_pair_sub_i64(a_lo: u64, a_hi: i64, v: i64) -> (u64, i64) {
    let b_lo = v as u64;
    let b_hi: u64 = if v < 0 { !0u64 } else { 0 };
    let brw = if a_lo < b_lo { 1u64 } else { 0u64 };
    let lo = a_lo.wrapping_sub(b_lo);
    let hi = ((a_hi as u64).wrapping_sub(b_hi).wrapping_sub(brw)) as i64;
    (lo, hi)
}

#[inline(always)]
fn i128_pair_shl(lo: u64, hi: i64, sh: u32) -> (u64, i64) {
    if sh == 0 {
        (lo, hi)
    } else if sh < 64 {
        let nhi = (((hi as u64) << sh) | (lo >> (64 - sh))) as i64;
        (lo << sh, nhi)
    } else if sh < 128 {
        (0, (lo << (sh - 64)) as i64)
    } else {
        (0, 0)
    }
}

#[inline(always)]
fn i128_pair_div_pos_i64(lo: u64, hi: i64, denom: i64) -> i64 {
    if denom <= 1 {
        return lo as i64;
    }
    let is_neg = hi < 0;
    let (mlo, mhi) = if is_neg {
        let nlo = (!lo).wrapping_add(1);
        let nhi = (!hi as u64).wrapping_add(if nlo == 0 { 1 } else { 0 });
        (nlo, nhi)
    } else {
        (lo, hi as u64)
    };
    let ud = denom as u64;
    let mut rem = mhi % ud;
    let mut qlo = 0u64;
    let mut bit = 64u32;
    while bit > 0 {
        bit -= 1;
        let top = (rem >> 63) & 1;
        rem = (rem << 1) | ((mlo >> bit) & 1);
        if top != 0 || rem >= ud {
            rem = rem.wrapping_sub(ud);
            qlo |= 1u64 << bit;
        }
    }
    if is_neg {
        0i64.wrapping_sub(qlo as i64)
    } else {
        qlo as i64
    }
}

#[inline(always)]
unsafe fn write_fused_t5_bank_output(
    rel_r: u32,
    p_cols: u32,
    global_col: u32,
    val: i64,
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    out0: *mut i64,
    out1: *mut i64,
    out2: *mut i64,
) {
    let p_us = p_cols as usize;
    let c_us = global_col as usize;
    if rel_r < b0_end {
        if !out0.is_null() {
            *out0.add((rel_r as usize) * p_us + c_us) = val;
        }
    } else if rel_r < b1_end {
        if !out1.is_null() {
            *out1.add(((rel_r - b0_end) as usize) * p_us + c_us) = val;
        }
    } else if rel_r < b2_end && !out2.is_null() {
        *out2.add(((rel_r - b1_end) as usize) * p_us + c_us) = val;
    }
}

#[inline(always)]
unsafe fn read_t5_single_offset(
    offsets32: *const u32,
    offsets64: *const u64,
    offset_bytes: u32,
    ei: usize,
) -> usize {
    if offset_bytes == 4 {
        (*offsets32.add(ei)) as usize
    } else {
        (*offsets64.add(ei)) as usize
    }
}

/// Zero-multiplier, zero-`.local`-spill `CSD-Horner-T5` bit-plane folding kernel for
/// `CsdHornerT5RustPlan` (supporting both `K64` packed `u16` sub-panels `num_subpanels > 0`
/// and single-panel `u32`/`u64` plans `num_subpanels == 0`, certified `i64` and `i128` lanes,
/// exact division by `denominator`, and `1..=3` fused sibling banks per launch).
///
/// Launch with 1 full 32-lane warp per matrix row (`total_threads = (row_limit - row_base) * 32`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn t5_k64_fold_i64_ptx(
    rows: *const T5RowDesc,
    planes: *const T5PlaneDesc,
    offsets16: *const u16,
    offsets32: *const u32,
    offsets64: *const u64,
    offset_bytes: u32,
    subpanel_positive: *const u8,
    subpanel_negative: *const u8,
    subpanel_row_entry_start: *const u32,
    total_rows_plan: u32,
    num_planes_plan: u32,
    subpanel_blocks: u32,
    num_subpanels: u32,
    denominator: i64,
    use_i128: u32,
    row_base: u32,
    row_limit: u32,
    p_cols: u32,
    col0: u32,
    pw: u32,
    pw_shift: u32,
    table_i64: *const i64,
    b0_end: u32,
    b1_end: u32,
    b2_end: u32,
    out0: *mut i64,
    out1: *mut i64,
    out2: *mut i64,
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
    let valid_p = p < pw && (col0 + p) < p_cols;
    let rel_r = gr - row_base;
    let global_col = col0 + p;

    let rd = *rows.add(gr as usize);
    if rd.plane_count == 0 {
        if sub == 0 && valid_p {
            write_fused_t5_bank_output(
                rel_r, p_cols, global_col, 0, b0_end, b1_end, b2_end, out0, out1, out2,
            );
        }
        return;
    }

    let p_start = rd.plane_start as usize;
    let p_cnt = rd.plane_count as usize;
    let stride = pw_stride as usize;
    let step = coop as usize;

    if use_i128 == 0 {
        let mut row_total: i64 = 0;

        if num_subpanels != 0 {
            let tot_r = total_rows_plan as usize;
            let tot_p = num_planes_plan as usize;
            let sp_blks = subpanel_blocks as usize;
            let mut sp = 0usize;
            while sp < (num_subpanels as usize) {
                let sp_table = table_i64.add(sp * sp_blks * 122 * stride + (p as usize));
                let mut cursor =
                    (*subpanel_row_entry_start.add(sp * tot_r + (gr as usize))) as usize;
                let pos_arr = subpanel_positive.add(sp * tot_p);
                let neg_arr = subpanel_negative.add(sp * tot_p);

                let mut sub_total: i64 = 0;
                let mut previous: u32 = 0;
                let mut has_any = false;
                let mut pi = 0usize;
                while pi < p_cnt {
                    let gp = p_start + pi;
                    let pc = (*pos_arr.add(gp)) as usize;
                    let nc = (*neg_arr.add(gp)) as usize;
                    if pc != 0 || nc != 0 {
                        let pl_val = (*planes.add(gp)).plane as u32;
                        let pos_begin = cursor;
                        let neg_begin = cursor + pc;
                        let end = neg_begin + nc;
                        cursor = end;

                        let mut psum: i64 = 0;
                        let mut ei = pos_begin + (sub as usize);
                        while ei < neg_begin {
                            let off = (*offsets16.add(ei)) as usize;
                            psum = psum.wrapping_add(*sp_table.add(off * stride));
                            ei += step;
                        }
                        let mut nei = neg_begin + (sub as usize);
                        while nei < end {
                            let off = (*offsets16.add(nei)) as usize;
                            psum = psum.wrapping_sub(*sp_table.add(off * stride));
                            nei += step;
                        }
                        let mut mask = 16u32;
                        while mask >= pw_stride {
                            psum = psum.wrapping_add(shfl_bfly_i64_ptx(psum, mask));
                            mask >>= 1;
                        }

                        if sub == 0 {
                            if !has_any {
                                sub_total = psum;
                                has_any = true;
                            } else {
                                sub_total =
                                    shl_i64_safe(sub_total, previous - pl_val).wrapping_add(psum);
                            }
                            previous = pl_val;
                        }
                    }
                    pi += 1;
                }
                if sub == 0 && has_any {
                    if previous != 0 {
                        sub_total = shl_i64_safe(sub_total, previous);
                    }
                    row_total = row_total.wrapping_add(sub_total);
                }
                sp += 1;
            }
        } else {
            let tbl_lane = table_i64.add(p as usize);
            let mut previous: u32 = 0;
            let mut pi = 0usize;
            while pi < p_cnt {
                let pd = *planes.add(p_start + pi);
                let begin = pd.entry_start as usize;
                let pos_end = begin + (pd.positive_count as usize);
                let end = begin + (pd.entry_count as usize);

                let mut psum: i64 = 0;
                let mut ei = begin + (sub as usize);
                while ei < pos_end {
                    let off = read_t5_single_offset(offsets32, offsets64, offset_bytes, ei);
                    psum = psum.wrapping_add(*tbl_lane.add(off * stride));
                    ei += step;
                }
                let mut nei = pos_end + (sub as usize);
                while nei < end {
                    let off = read_t5_single_offset(offsets32, offsets64, offset_bytes, nei);
                    psum = psum.wrapping_sub(*tbl_lane.add(off * stride));
                    nei += step;
                }
                let mut mask = 16u32;
                while mask >= pw_stride {
                    psum = psum.wrapping_add(shfl_bfly_i64_ptx(psum, mask));
                    mask >>= 1;
                }

                if sub == 0 {
                    let pl_val = pd.plane as u32;
                    if pi == 0 {
                        row_total = psum;
                    } else {
                        row_total = shl_i64_safe(row_total, previous - pl_val).wrapping_add(psum);
                    }
                    previous = pl_val;
                }
                pi += 1;
            }
            if sub == 0 && previous != 0 {
                row_total = shl_i64_safe(row_total, previous);
            }
        }

        if sub == 0 && valid_p {
            let out_val = if denominator <= 1 {
                row_total
            } else {
                row_total / denominator
            };
            write_fused_t5_bank_output(
                rel_r, p_cols, global_col, out_val, b0_end, b1_end, b2_end, out0, out1, out2,
            );
        }
    } else {
        let mut row_lo: u64 = 0;
        let mut row_hi: i64 = 0;

        if num_subpanels != 0 {
            let tot_r = total_rows_plan as usize;
            let tot_p = num_planes_plan as usize;
            let sp_blks = subpanel_blocks as usize;
            let mut sp = 0usize;
            while sp < (num_subpanels as usize) {
                let sp_table = table_i64.add(sp * sp_blks * 122 * stride + (p as usize));
                let mut cursor =
                    (*subpanel_row_entry_start.add(sp * tot_r + (gr as usize))) as usize;
                let pos_arr = subpanel_positive.add(sp * tot_p);
                let neg_arr = subpanel_negative.add(sp * tot_p);

                let mut sub_lo: u64 = 0;
                let mut sub_hi: i64 = 0;
                let mut previous: u32 = 0;
                let mut has_any = false;
                let mut pi = 0usize;
                while pi < p_cnt {
                    let gp = p_start + pi;
                    let pc = (*pos_arr.add(gp)) as usize;
                    let nc = (*neg_arr.add(gp)) as usize;
                    if pc != 0 || nc != 0 {
                        let pl_val = (*planes.add(gp)).plane as u32;
                        let pos_begin = cursor;
                        let neg_begin = cursor + pc;
                        let end = neg_begin + nc;
                        cursor = end;

                        let mut p_lo: u64 = 0;
                        let mut p_hi: i64 = 0;
                        let mut ei = pos_begin + (sub as usize);
                        while ei < neg_begin {
                            let off = (*offsets16.add(ei)) as usize;
                            let v = *sp_table.add(off * stride);
                            let (nlo, nhi) = i128_pair_add_i64(p_lo, p_hi, v);
                            p_lo = nlo;
                            p_hi = nhi;
                            ei += step;
                        }
                        let mut nei = neg_begin + (sub as usize);
                        while nei < end {
                            let off = (*offsets16.add(nei)) as usize;
                            let v = *sp_table.add(off * stride);
                            let (nlo, nhi) = i128_pair_sub_i64(p_lo, p_hi, v);
                            p_lo = nlo;
                            p_hi = nhi;
                            nei += step;
                        }
                        let mut mask = 16u32;
                        while mask >= pw_stride {
                            let o_lo = shfl_bfly_u64_ptx(p_lo, mask);
                            let o_hi = shfl_bfly_i64_ptx(p_hi, mask);
                            let (nlo, nhi) = i128_pair_add(p_lo, p_hi, o_lo, o_hi);
                            p_lo = nlo;
                            p_hi = nhi;
                            mask >>= 1;
                        }

                        if sub == 0 {
                            if !has_any {
                                sub_lo = p_lo;
                                sub_hi = p_hi;
                                has_any = true;
                            } else {
                                let (slo, shi) = i128_pair_shl(sub_lo, sub_hi, previous - pl_val);
                                let (nlo, nhi) = i128_pair_add(slo, shi, p_lo, p_hi);
                                sub_lo = nlo;
                                sub_hi = nhi;
                            }
                            previous = pl_val;
                        }
                    }
                    pi += 1;
                }
                if sub == 0 && has_any {
                    if previous != 0 {
                        let (slo, shi) = i128_pair_shl(sub_lo, sub_hi, previous);
                        sub_lo = slo;
                        sub_hi = shi;
                    }
                    let (rlo, rhi) = i128_pair_add(row_lo, row_hi, sub_lo, sub_hi);
                    row_lo = rlo;
                    row_hi = rhi;
                }
                sp += 1;
            }
        } else {
            let tbl_lane = table_i64.add(p as usize);
            let mut previous: u32 = 0;
            let mut pi = 0usize;
            while pi < p_cnt {
                let pd = *planes.add(p_start + pi);
                let begin = pd.entry_start as usize;
                let pos_end = begin + (pd.positive_count as usize);
                let end = begin + (pd.entry_count as usize);

                let mut p_lo: u64 = 0;
                let mut p_hi: i64 = 0;
                let mut ei = begin + (sub as usize);
                while ei < pos_end {
                    let off = read_t5_single_offset(offsets32, offsets64, offset_bytes, ei);
                    let v = *tbl_lane.add(off * stride);
                    let (nlo, nhi) = i128_pair_add_i64(p_lo, p_hi, v);
                    p_lo = nlo;
                    p_hi = nhi;
                    ei += step;
                }
                let mut nei = pos_end + (sub as usize);
                while nei < end {
                    let off = read_t5_single_offset(offsets32, offsets64, offset_bytes, nei);
                    let v = *tbl_lane.add(off * stride);
                    let (nlo, nhi) = i128_pair_sub_i64(p_lo, p_hi, v);
                    p_lo = nlo;
                    p_hi = nhi;
                    nei += step;
                }
                let mut mask = 16u32;
                while mask >= pw_stride {
                    let o_lo = shfl_bfly_u64_ptx(p_lo, mask);
                    let o_hi = shfl_bfly_i64_ptx(p_hi, mask);
                    let (nlo, nhi) = i128_pair_add(p_lo, p_hi, o_lo, o_hi);
                    p_lo = nlo;
                    p_hi = nhi;
                    mask >>= 1;
                }

                if sub == 0 {
                    let pl_val = pd.plane as u32;
                    if pi == 0 {
                        row_lo = p_lo;
                        row_hi = p_hi;
                    } else {
                        let (slo, shi) = i128_pair_shl(row_lo, row_hi, previous - pl_val);
                        let (nlo, nhi) = i128_pair_add(slo, shi, p_lo, p_hi);
                        row_lo = nlo;
                        row_hi = nhi;
                    }
                    previous = pl_val;
                }
                pi += 1;
            }
            if sub == 0 && previous != 0 {
                let (slo, shi) = i128_pair_shl(row_lo, row_hi, previous);
                row_lo = slo;
                row_hi = shi;
            }
        }

        if sub == 0 && valid_p {
            let out_val = i128_pair_div_pos_i64(row_lo, row_hi, denominator);
            write_fused_t5_bank_output(
                rel_r, p_cols, global_col, out_val, b0_end, b1_end, b2_end, out0, out1, out2,
            );
        }
    }
}
