//! Pure `#![no_std]` zero-multiplier `SharedTernaryHornerT4` exact BF16 matrix engine.
//!
//! All BF16 products are evaluated over the exact rational grid `Z * 2^-266` using
//! canonical non-adjacent form (NAF) weight recoding, shared 36-addition 4-column
//! signed ternary input tables (`T4`), certified `Fast64` / `Fast128` / `Full576`
//! accumulator lanes, multi-drive AVX2 SIMD Horner bit-plane folding, and a single
//! final IEEE-754 round-to-nearest-even (RNE) projection to BF16 (`0` general
//! weight multiplications, `0` ULP error across all finite BF16 inputs).

use core::ffi::c_void;
use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicU32, Ordering};

pub const T4_OK: i32 = 0;
pub const T4_ERR_BAD_ARGUMENT: i32 = 1;
pub const T4_ERR_ALLOCATION_FAILED: i32 = 2;
pub const T4_ERR_NONFINITE: i32 = 3;

pub const T4_OUT_LIMBS: usize = 9;
pub const T4_SUBPANEL_BLOCKS4: u32 = 640; // 2,560 cols (51,840 <= 65,535 u16 slots; K <= 2,560 single-subpanel pass!)
pub const T4_SUBPANEL_SLOTS: usize = (T4_SUBPANEL_BLOCKS4 as usize) * 81;
pub const T4_COL_FLAG_AFFINE_BIAS: u32 = 0x8000_0000;

/// Runtime CPUID + OS XCR0 gate for AVX2 SIMD execution.
/// Verifies both hardware AVX/AVX2/XSAVE/OSXSAVE support AND OS XMM/YMM register preservation
/// (`_xgetbv(0) & 6 == 6`), falling back cleanly to scalar on pre-AVX2 x86-64 hosts instead of `SIGILL`.
pub fn cpu_has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVAILABLE: AtomicU32 = AtomicU32::new(0);
        let known = AVAILABLE.load(Ordering::Relaxed);
        if known != 0 {
            return known == 2;
        }
        let available = unsafe {
            use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
            let max_leaf = __cpuid(0).eax;
            if max_leaf < 7 {
                false
            } else {
                let leaf1_ecx = __cpuid(1).ecx;
                // Bits 26 (XSAVE), 27 (OSXSAVE), 28 (AVX)
                let req_ecx = (1u32 << 26) | (1u32 << 27) | (1u32 << 28);
                (leaf1_ecx & req_ecx) == req_ecx
                    && (_xgetbv(0) & 6) == 6
                    && (__cpuid_count(7, 0).ebx & (1u32 << 5)) != 0
            }
        };
        AVAILABLE.store(if available { 2 } else { 1 }, Ordering::Relaxed);
        available
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

#[inline(always)]
unsafe fn c_alloc_zeroed<T>(count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let n = if count == 0 { 1 } else { count };
    let Some(bytes) = n.checked_mul(elem) else {
        return ptr::null_mut();
    };
    let p = malloc(bytes) as *mut u8;
    if !p.is_null() {
        ptr::write_bytes(p, 0, bytes);
    }
    p as *mut T
}

#[inline(always)]
unsafe fn c_alloc_uninit<T>(count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let n = if count == 0 { 1 } else { count };
    let Some(bytes) = n.checked_mul(elem) else {
        return ptr::null_mut();
    };
    malloc(bytes) as *mut T
}

#[inline(always)]
unsafe fn c_realloc<T>(old: *mut T, count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let n = if count == 0 { 1 } else { count };
    let Some(bytes) = n.checked_mul(elem) else {
        return ptr::null_mut();
    };
    realloc(old as *mut c_void, bytes) as *mut T
}

#[inline(always)]
unsafe fn c_free<T>(p: *mut T) {
    if !p.is_null() {
        free(p as *mut c_void);
    }
}

/// Portable 64-byte-aligned heap buffer backed by plain C `malloc`/`free`.
struct AlignedI64Buf {
    raw: *mut u8,
    ptr: *mut i64,
}

impl AlignedI64Buf {
    unsafe fn new(len_i64: usize) -> Option<Self> {
        let n = if len_i64 == 0 { 1 } else { len_i64 };
        let bytes = n.checked_mul(core::mem::size_of::<i64>())?.checked_add(64)?;
        let raw = malloc(bytes) as *mut u8;
        if raw.is_null() {
            return None;
        }
        let addr = (raw as usize + 63) & !63usize;
        Some(Self {
            raw,
            ptr: addr as *mut i64,
        })
    }
}

impl Drop for AlignedI64Buf {
    fn drop(&mut self) {
        unsafe {
            if !self.raw.is_null() {
                free(self.raw as *mut c_void);
                self.raw = ptr::null_mut();
                self.ptr = ptr::null_mut();
            }
        }
    }
}

/// Parallel-for callback supplied by Linux `std::thread` pool or Windows C11 thread pool.
pub type WorkerChunkFn = unsafe extern "C" fn(task_idx: u32, num_tasks: u32, arg: *mut u8);
pub type ParallelForFn =
    unsafe extern "C" fn(pool_ctx: *mut u8, num_tasks: u32, func: WorkerChunkFn, arg: *mut u8);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompiledBank {
    pub num_rows: u32,
    pub row_start: u32,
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
    pub const fn pack(shift_to_next: u8, slot_count: u16, sub_panel: u16) -> Self {
        Self {
            packed: (shift_to_next as u32)
                | (((slot_count as u32) & 0x3FF) << 8)
                | (((sub_panel as u32) & 0x3FFF) << 18),
        }
    }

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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct T4PlanInfo {
    pub num_banks: u32,
    pub total_rows: u32,
    pub columns: u32,
    pub num_blocks4: u32,
    pub slots_is_u16: u32,
    pub num_planes: u32,
    pub num_slots: u32,
    pub min_nonempty_row_extra: u32,
    pub max_nonempty_row_extra: u32,
    pub pad_u32: u32,
    pub raw_weight_bytes: u64,
    pub packed_plan_bytes: u64,
    pub allocated_struct_bytes: u64,
    pub shared_table_additions_per_drive: u64,
    pub reused_trit_merges: u64,
    pub total_nonzero_weights: u64,
    pub total_active_planes: u64,
    pub multi_col_slots: u64,
    pub single_col_slots: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct T4Counters {
    pub input_words_decoded: u64,
    pub input_nonzero_words: u64,
    pub shared_precompute_additions: u64,
    pub plane_slot_additions: u64,
    pub table_reads: u64,
    pub horner_shifts: u64,
    pub plane_fold_additions: u64,
    pub final_scale_shifts: u64,
    pub general_multiplications: u64,
    pub rows_fast64: u64,
    pub rows_fast128: u64,
    pub rows_full576: u64,
}

/// Exported view of internal plan arrays so CUDA PTX uploader can copy resident plan arrays to VRAM.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct T4PlanDeviceView {
    pub num_banks: u32,
    pub total_rows: u32,
    pub columns: u32,
    pub eff_columns: u32,
    pub has_affine_bias: u32,
    pub num_blocks4: u32,
    pub slots_is_u16: u32,
    pub has_nonempty_row: u32,
    pub min_nonempty_row_extra: u32,
    pub max_nonempty_row_extra: u32,
    pub num_planes: u32,
    pub num_slots: u32,
    pub banks_ptr: *const CompiledBank,
    pub rows_ptr: *const CompiledRow,
    pub planes_ptr: *const CsdPlane,
    pub slots_u16_ptr: *const u16,
    pub slots_u32_ptr: *const u32,
}

#[repr(C)]
pub struct T4Plan {
    pub num_banks: u32,
    pub total_rows: u32,
    pub columns: u32,
    pub eff_columns: u32,
    pub has_affine_bias: u32,
    pub num_blocks4: u32,
    pub has_nonempty_row: u32,
    pub min_nonempty_row_extra: u32,
    pub max_nonempty_row_extra: u32,
    pub slots_is_u16: u32,
    pub banks: *mut CompiledBank,
    pub rows: *mut CompiledRow,
    pub csd_planes: *mut CsdPlane,
    pub num_csd_planes: u32,
    pub csd_slots_u16: *mut u16,
    pub csd_slots_u32: *mut u32,
    pub num_csd_slots: u32,
    pub info: T4PlanInfo,
}

#[inline(always)]
pub fn ceil_log2_u32(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    }
}

#[inline(always)]
pub fn bitlen64(x: u64) -> u32 {
    if x == 0 {
        0
    } else {
        64 - x.leading_zeros()
    }
}

#[inline(always)]
pub fn abs_i64_to_u64(v: i64) -> u64 {
    if v < 0 {
        (0u64).wrapping_sub(v as u64)
    } else {
        v as u64
    }
}

#[inline(always)]
pub fn bf16_decode(w: u16) -> Result<(i32, u8, u16), i32> {
    let e = ((w >> 7) & 0xFF) as u32;
    let f = (w & 0x7F) as u32;
    if e == 255 {
        return Err(T4_ERR_NONFINITE);
    }
    let mant = if e == 0 { f } else { 128 + f };
    if mant == 0 {
        return Ok((0, 0, 0));
    }
    let tz = mant.trailing_zeros();
    let sign = if (w & 0x8000) != 0 { -1 } else { 1 };
    let odd = (mant >> tz) as u8;
    let base_e = if e == 0 { 0 } else { e - 1 };
    let shift_u133 = (base_e + tz) as u16;
    Ok((sign, odd, shift_u133))
}

/// Exact single-rounding IEEE-754 RNE BF16 from `(sgn * mag * 2^scale_shift) * 2^-266`.
#[inline(always)]
pub fn round_scaled_u64_to_bf16(mag: u64, sgn: i32, scale_shift: u32) -> u16 {
    if mag == 0 || sgn == 0 {
        return 0x0000;
    }
    let sign_bit: u16 = if sgn < 0 { 0x8000 } else { 0x0000 };
    let top_bit = 63 - mag.leading_zeros();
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
pub fn round_scaled_i128_to_bf16(lo: u64, hi: i64, scale_shift: u32) -> u16 {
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
        return round_scaled_u64_to_bf16(mlo, sgn, scale_shift);
    }
    let hi_bits = bitlen64(mhi);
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
    round_scaled_u64_to_bf16(top64, sgn, scale_shift + hi_bits)
}

/// Exact IEEE-754 RNE BF16 + BF16 bias addition (promote to FP32, IEEE-754 RNE add, RNE round to BF16).
#[inline(always)]
pub fn add_bf16_bias_rne(proj_bf16: u16, bias_bf16: u16) -> u16 {
    let fa = f32::from_bits((proj_bf16 as u32) << 16);
    let fb = f32::from_bits((bias_bf16 as u32) << 16);
    let sum_bits = (fa + fb).to_bits();
    if (sum_bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((sum_bits >> 16) as u16) | 0x0040;
    }
    let lsb = (sum_bits >> 16) & 1;
    let bias = 0x7FFF + lsb;
    (sum_bits.wrapping_add(bias) >> 16) as u16
}

/* ---------------- Full576 Exact Wide Fallback Arithmetic ---------------- */

#[derive(Clone, Copy)]
pub struct Big576 {
    pub limb: [u64; T4_OUT_LIMBS],
    pub sign: i32,
}

impl Big576 {
    #[inline(always)]
    pub const fn zero() -> Self {
        Self {
            limb: [0u64; T4_OUT_LIMBS],
            sign: 0,
        }
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        let mut i = 0;
        while i < T4_OUT_LIMBS {
            if self.limb[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }

    #[inline(always)]
    pub fn from_u64(mag: u64, sign: i32) -> Self {
        let mut r = Self::zero();
        if mag != 0 && sign != 0 {
            r.limb[0] = mag;
            r.sign = sign;
        }
        r
    }

    #[inline(always)]
    pub fn neg_copy(&self) -> Self {
        let mut r = *self;
        r.sign = -self.sign;
        r
    }

    #[inline(always)]
    fn cmp_mag(a: &[u64; T4_OUT_LIMBS], b: &[u64; T4_OUT_LIMBS]) -> i32 {
        let mut i = T4_OUT_LIMBS;
        while i > 0 {
            i -= 1;
            if a[i] > b[i] {
                return 1;
            }
            if a[i] < b[i] {
                return -1;
            }
        }
        0
    }

    #[inline(always)]
    fn add_mag_in_place(dst: &mut [u64; T4_OUT_LIMBS], b: &[u64; T4_OUT_LIMBS]) {
        let mut carry = 0u64;
        for i in 0..T4_OUT_LIMBS {
            let (s1, c1) = dst[i].overflowing_add(b[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            dst[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
        }
    }

    #[inline(always)]
    fn sub_mag(
        a: &[u64; T4_OUT_LIMBS],
        b: &[u64; T4_OUT_LIMBS],
    ) -> [u64; T4_OUT_LIMBS] {
        let mut out = [0u64; T4_OUT_LIMBS];
        let mut borrow = 0u64;
        for i in 0..T4_OUT_LIMBS {
            let (bi, b1) = b[i].overflowing_add(borrow);
            let b2 = a[i] < bi;
            out[i] = a[i].wrapping_sub(bi);
            borrow = (b1 as u64) | (b2 as u64);
        }
        out
    }

    #[inline(always)]
    pub fn add_signed(&mut self, term: &Big576, term_mul_sign: i32) {
        let ts = term.sign * term_mul_sign;
        if ts == 0 {
            return;
        }
        if self.sign == 0 {
            self.limb = term.limb;
            self.sign = ts;
            return;
        }
        if self.sign == ts {
            Self::add_mag_in_place(&mut self.limb, &term.limb);
        } else {
            let cmp = Self::cmp_mag(&self.limb, &term.limb);
            if cmp == 0 {
                *self = Self::zero();
            } else if cmp > 0 {
                self.limb = Self::sub_mag(&self.limb, &term.limb);
            } else {
                self.limb = Self::sub_mag(&term.limb, &self.limb);
                self.sign = ts;
            }
        }
    }

    #[inline(always)]
    pub fn shl(&self, shift: u32) -> Self {
        if self.sign == 0 {
            return Self::zero();
        }
        if shift == 0 {
            return *self;
        }
        let word_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        let mut out = Self::zero();
        for i in 0..T4_OUT_LIMBS {
            if i + word_shift < T4_OUT_LIMBS {
                out.limb[i + word_shift] |= self.limb[i] << bit_shift;
            }
            if bit_shift != 0 && (i + word_shift + 1) < T4_OUT_LIMBS {
                out.limb[i + word_shift + 1] |= self.limb[i] >> (64 - bit_shift);
            }
        }
        out.sign = if out.is_zero() { 0 } else { self.sign };
        out
    }
}

pub fn round_exact_big576_to_bf16(val: &Big576) -> u16 {
    if val.sign == 0 || val.is_zero() {
        return 0x0000;
    }
    let sign_bit: u16 = if val.sign < 0 { 0x8000 } else { 0x0000 };
    let mut top_limb: i32 = -1;
    let mut i = T4_OUT_LIMBS;
    while i > 0 {
        i -= 1;
        if val.limb[i] != 0 {
            top_limb = i as i32;
            break;
        }
    }
    if top_limb < 0 {
        return 0x0000;
    }
    let top_bit = bitlen64(val.limb[top_limb as usize]) - 1;
    let msb = top_limb * 64 + (top_bit as i32);
    let exp2 = msb - 266;

    let get_bit = |p: i32| -> u32 {
        if p >= 0 && p < (T4_OUT_LIMBS as i32) * 64 {
            ((val.limb[(p >> 6) as usize] >> (p & 63)) & 1) as u32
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
        for b in 0..8 {
            sig8 = (sig8 << 1) | get_bit(msb - b);
        }
        let guard = get_bit(guard_pos);
        if guard_pos > 0 {
            let full_limbs = ((guard_pos - 1) >> 6) as usize;
            for l in 0..full_limbs {
                if val.limb[l] != 0 {
                    any_below = true;
                    break;
                }
            }
            let rem_bit = (guard_pos - 1) & 63;
            if !any_below && guard_pos >= 1 {
                let mask = if rem_bit == 63 {
                    !0u64
                } else {
                    (1u64 << (rem_bit + 1)) - 1
                };
                if (val.limb[full_limbs] & mask) != 0 {
                    any_below = true;
                }
            }
        }
        let lsb = get_bit(lsb_pos);
        let round_up = guard & (if any_below { 1 } else { lsb });
        sig8 += round_up;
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
        if val.limb[0] != 0 || val.limb[1] != 0 || (val.limb[2] & 0xF) != 0 {
            any_below = true;
        }
        let lsb = frac & 1;
        let round_up = guard & (if any_below { 1 } else { lsb });
        frac += round_up;
        if frac >= 128 {
            return sign_bit | (1u16 << 7);
        }
        sign_bit | (frac as u16)
    }
}

/* ---------------- Plan Compilation (Parallel Row Chunks) ---------------- */

#[derive(Clone, Copy)]
struct TempCsdTrit {
    plane: u16,
    block4: u32,
    pos4: u8,
    trit: i8,
}

#[inline(always)]
unsafe fn recode_naf_u32(
    odd_mag: u32,
    sgn: i32,
    base_shift: u16,
    col: u32,
    dst: *mut TempCsdTrit,
    io_h_min: &mut u16,
    io_h_max: &mut u16,
) -> usize {
    let mut v = odd_mag;
    let mut pos = base_shift;
    let mut count = 0usize;
    while v > 0 {
        if (v & 1) != 0 {
            let d = 2 - ((v & 3) as i32);
            let final_trit = (sgn * d) as i8;
            if pos < *io_h_min {
                *io_h_min = pos;
            }
            if pos > *io_h_max {
                *io_h_max = pos;
            }
            let out = dst.add(count);
            (*out).plane = pos;
            (*out).block4 = col >> 2;
            (*out).pos4 = (col & 3) as u8;
            (*out).trit = final_trit;
            count += 1;
            v = ((v as i32) - d) as u32;
        }
        v >>= 1;
        pos += 1;
    }
    count
}

struct CompileChunkResult {
    status: i32,
    r_begin: u32,
    r_end: u32,
    planes: *mut CsdPlane,
    num_planes: u32,
    slots_u16: *mut u16,
    slots_u32: *mut u32,
    num_slots: u32,
    total_nnz: u64,
    active_planes: u64,
    multi_col_slots: u64,
    single_col_slots: u64,
    reused_trit_merges: u64,
    plane_base: u32,
    slot_base: u32,
}

struct CompileSharedCtx {
    num_banks: u32,
    total_rows: u32,
    input_columns: u32,
    eff_columns: u32,
    has_affine_bias: bool,
    nb4: u32,
    use_u16: bool,
    col_bits: u32,
    num_chunks: u32,
    next_chunk: AtomicU32,
    banks: *const CompiledBank,
    bank_weights: *const *const u16,
    bank_biases: *const *const u16,
    rows: *mut CompiledRow,
    chunks: *mut CompileChunkResult,
}

unsafe fn compile_one_chunk(
    ctx: &CompileSharedCtx,
    c_idx: u32,
    trit_buf: *mut TempCsdTrit,
    sorted_trit: *mut TempCsdTrit,
) {
    let chunk = &mut *ctx.chunks.add(c_idx as usize);
    let total = ctx.total_rows;
    let n_chunks = ctx.num_chunks;
    let r_begin = ((c_idx as u64 * total as u64) / (n_chunks as u64)) as u32;
    let r_end = (((c_idx as u64 + 1) * total as u64) / (n_chunks as u64)) as u32;
    chunk.r_begin = r_begin;
    chunk.r_end = r_end;
    if r_begin >= r_end {
        chunk.status = T4_OK;
        return;
    }
    if trit_buf.is_null() || sorted_trit.is_null() {
        chunk.status = T4_ERR_ALLOCATION_FAILED;
        return;
    }

    let chunk_rows = (r_end - r_begin) as usize;
    let input_columns = ctx.input_columns as usize;
    let eff_columns = ctx.eff_columns as usize;
    let mut planes_cap = chunk_rows.saturating_mul(24).saturating_add(32).min(1 << 29);
    let mut slots_cap = chunk_rows
        .saturating_mul(ctx.nb4 as usize)
        .saturating_mul(2)
        .saturating_add(64)
        .min(1 << 29);

    let mut planes_ptr = c_alloc_uninit::<CsdPlane>(planes_cap);
    let mut slots16_ptr: *mut u16 = ptr::null_mut();
    let mut slots32_ptr: *mut u32 = ptr::null_mut();
    if ctx.use_u16 {
        slots16_ptr = c_alloc_uninit::<u16>(slots_cap);
    } else {
        slots32_ptr = c_alloc_uninit::<u32>(slots_cap);
    }

    if planes_ptr.is_null()
        || (ctx.use_u16 && slots16_ptr.is_null())
        || (!ctx.use_u16 && slots32_ptr.is_null())
    {
        c_free(planes_ptr);
        c_free(slots16_ptr);
        c_free(slots32_ptr);
        chunk.status = T4_ERR_ALLOCATION_FAILED;
        return;
    }

    let mut num_planes = 0usize;
    let mut num_slots = 0usize;
    let mut total_nnz = 0u64;
    let mut active_planes = 0u64;
    let mut multi_col_slots = 0u64;
    let mut single_col_slots = 0u64;
    let mut reused_trit_merges = 0u64;

    let banks = slice::from_raw_parts(ctx.banks, ctx.num_banks as usize);
    for (b_idx, bank) in banks.iter().enumerate() {
        let b_start = bank.row_start;
        let b_end = b_start + bank.num_rows;
        let seg_start = r_begin.max(b_start);
        let seg_end = r_end.min(b_end);
        if seg_start >= seg_end {
            continue;
        }
        let w_mat = *ctx.bank_weights.add(b_idx);
        let b_bias = if ctx.has_affine_bias && !ctx.bank_biases.is_null() {
            *ctx.bank_biases.add(b_idx)
        } else {
            ptr::null()
        };
        for gr in seg_start..seg_end {
            let local_r = (gr - b_start) as usize;
            let w_row = w_mat.add(local_r * input_columns);
            let mut nnz = 0u32;
            let mut ntrits = 0usize;
            let mut h_min: u16 = 0xFFFF;
            let mut h_max: u16 = 0;

            for c in 0..eff_columns {
                let word = if c < input_columns {
                    *w_row.add(c)
                } else if !b_bias.is_null() {
                    *b_bias.add(local_r)
                } else {
                    0x0000
                };
                match bf16_decode(word) {
                    Ok((0, _, _)) => {}
                    Ok((sgn, odd, sh)) => {
                        nnz += 1;
                        ntrits += recode_naf_u32(
                            odd as u32,
                            sgn,
                            sh,
                            c as u32,
                            trit_buf.add(ntrits),
                            &mut h_min,
                            &mut h_max,
                        );
                    }
                    Err(code) => {
                        c_free(planes_ptr);
                        c_free(slots16_ptr);
                        c_free(slots32_ptr);
                        chunk.status = code;
                        return;
                    }
                }
            }

            let crow = &mut *ctx.rows.add(gr as usize);
            crow.nnz_bits = (ctx.col_bits + 2) as u8;
            crow.pad0 = 0;
            crow.pad1 = 0;
            crow.slot_base = num_slots as u32;
            crow.item_start = num_planes as u32;

            if ntrits == 0 {
                crow.e_min = 0;
                crow.max_rel_shift = 0;
                crow.item_count = 0;
                continue;
            }

            total_nnz += nnz as u64;
            crow.e_min = h_min;
            crow.max_rel_shift = h_max - h_min;

            // Counting-sort trits by plane descending (preserving ascending column/block4 order!)
            // Max NAF plane for finite BF16 is shift_u133 <= 260 + 8 = 268 < 272.
            let mut plane_cnt = [0u32; 272];
            let mut plane_off = [0u32; 272];
            for ti in 0..ntrits {
                let pl = (*trit_buf.add(ti)).plane as usize;
                plane_cnt[pl] += 1;
            }
            let mut running = 0u32;
            let mut hp = h_max as i32;
            while hp >= (h_min as i32) {
                plane_off[hp as usize] = running;
                running += plane_cnt[hp as usize];
                hp -= 1;
            }
            for ti in 0..ntrits {
                let t = *trit_buf.add(ti);
                let dst_idx = plane_off[t.plane as usize] as usize;
                plane_off[t.plane as usize] += 1;
                *sorted_trit.add(dst_idx) = t;
            }

            let mut idx = 0usize;
            let mut row_planes_added = 0u32;
            while idx < ntrits {
                let cur_h = (*sorted_trit.add(idx)).plane;
                let mut emitted_for_h = 0u32;

                while idx < ntrits && (*sorted_trit.add(idx)).plane == cur_h {
                    let sp = ((*sorted_trit.add(idx)).block4 / T4_SUBPANEL_BLOCKS4) as u16;
                    let sp_blk_base = (sp as u32) * T4_SUBPANEL_BLOCKS4;
                    let sp_blk_limit = sp_blk_base + T4_SUBPANEL_BLOCKS4;
                    let mut slot_cnt = 0u32;

                    while idx < ntrits
                        && (*sorted_trit.add(idx)).plane == cur_h
                        && (*sorted_trit.add(idx)).block4 < sp_blk_limit
                    {
                        let blk = (*sorted_trit.add(idx)).block4;
                        let mut d = [0i8; 4];
                        let mut active_in_blk = 0u32;
                        while idx < ntrits
                            && (*sorted_trit.add(idx)).plane == cur_h
                            && (*sorted_trit.add(idx)).block4 == blk
                        {
                            let t = *sorted_trit.add(idx);
                            d[t.pos4 as usize] = t.trit;
                            active_in_blk += 1;
                            idx += 1;
                        }
                        let code = ((d[0] as i32 + 1)
                            + 3 * (d[1] as i32 + 1)
                            + 9 * (d[2] as i32 + 1)
                            + 27 * (d[3] as i32 + 1)) as u32;
                        if code != 40 {
                            let local_blk = blk - sp_blk_base;
                            let slot_val = local_blk * 81 + code;
                            if num_slots >= slots_cap {
                                if slots_cap > (u32::MAX as usize / 2) {
                                    c_free(planes_ptr);
                                    c_free(slots16_ptr);
                                    c_free(slots32_ptr);
                                    chunk.status = T4_ERR_ALLOCATION_FAILED;
                                    return;
                                }
                                slots_cap *= 2;
                                if ctx.use_u16 {
                                    let ns = c_realloc(slots16_ptr, slots_cap);
                                    if ns.is_null() {
                                        c_free(planes_ptr);
                                        c_free(slots16_ptr);
                                        chunk.status = T4_ERR_ALLOCATION_FAILED;
                                        return;
                                    }
                                    slots16_ptr = ns;
                                } else {
                                    let ns = c_realloc(slots32_ptr, slots_cap);
                                    if ns.is_null() {
                                        c_free(planes_ptr);
                                        c_free(slots32_ptr);
                                        chunk.status = T4_ERR_ALLOCATION_FAILED;
                                        return;
                                    }
                                    slots32_ptr = ns;
                                }
                            }
                            if ctx.use_u16 {
                                *slots16_ptr.add(num_slots) = slot_val as u16;
                            } else {
                                *slots32_ptr.add(num_slots) = slot_val;
                            }
                            num_slots += 1;
                            slot_cnt += 1;
                            if active_in_blk > 1 {
                                multi_col_slots += 1;
                                reused_trit_merges += (active_in_blk - 1) as u64;
                            } else {
                                single_col_slots += 1;
                            }
                        }
                    }

                    let still_same_h = idx < ntrits && (*sorted_trit.add(idx)).plane == cur_h;
                    let shift_after_segment = if still_same_h {
                        0u16
                    } else {
                        let next_h = if idx < ntrits {
                            (*sorted_trit.add(idx)).plane
                        } else {
                            h_min
                        };
                        cur_h - next_h
                    };
                    if num_planes + 4 >= planes_cap {
                        if planes_cap > (u32::MAX as usize / 2) {
                            c_free(planes_ptr);
                            c_free(slots16_ptr);
                            c_free(slots32_ptr);
                            chunk.status = T4_ERR_ALLOCATION_FAILED;
                            return;
                        }
                        planes_cap = (planes_cap * 2).max(num_planes + 8);
                        let np = c_realloc(planes_ptr, planes_cap);
                        if np.is_null() {
                            c_free(planes_ptr);
                            c_free(slots16_ptr);
                            c_free(slots32_ptr);
                            chunk.status = T4_ERR_ALLOCATION_FAILED;
                            return;
                        }
                        planes_ptr = np;
                    }
                    let first_sh = if shift_after_segment > 255 {
                        255u8
                    } else {
                        shift_after_segment as u8
                    };
                    *planes_ptr.add(num_planes) = CsdPlane::pack(first_sh, slot_cnt as u16, sp);
                    num_planes += 1;
                    row_planes_added += 1;
                    emitted_for_h += 1;

                    let mut rem_sh = shift_after_segment - (first_sh as u16);
                    while rem_sh > 0 {
                        let step_sh = if rem_sh > 255 { 255u8 } else { rem_sh as u8 };
                        *planes_ptr.add(num_planes) = CsdPlane::pack(step_sh, 0, 0);
                        num_planes += 1;
                        row_planes_added += 1;
                        rem_sh -= step_sh as u16;
                    }
                }
                if emitted_for_h > 0 {
                    active_planes += 1;
                }
            }
            crow.item_count = row_planes_added;
        }
    }

    chunk.status = T4_OK;
    chunk.planes = planes_ptr;
    chunk.num_planes = num_planes as u32;
    chunk.slots_u16 = slots16_ptr;
    chunk.slots_u32 = slots32_ptr;
    chunk.num_slots = num_slots as u32;
    chunk.total_nnz = total_nnz;
    chunk.active_planes = active_planes;
    chunk.multi_col_slots = multi_col_slots;
    chunk.single_col_slots = single_col_slots;
    chunk.reused_trit_merges = reused_trit_merges;
}

unsafe extern "C" fn compile_chunk_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const CompileSharedCtx);
    let first_idx = ctx.next_chunk.fetch_add(1, Ordering::Relaxed);
    if first_idx >= ctx.num_chunks {
        return;
    }
    let eff_columns = ctx.eff_columns as usize;
    let trit_buf = c_alloc_uninit::<TempCsdTrit>(eff_columns * 5 + 8);
    let sorted_trit = c_alloc_uninit::<TempCsdTrit>(eff_columns * 5 + 8);

    compile_one_chunk(ctx, first_idx, trit_buf, sorted_trit);
    loop {
        let c_idx = ctx.next_chunk.fetch_add(1, Ordering::Relaxed);
        if c_idx >= ctx.num_chunks {
            break;
        }
        compile_one_chunk(ctx, c_idx, trit_buf, sorted_trit);
    }

    c_free(trit_buf);
    c_free(sorted_trit);
}

unsafe extern "C" fn merge_chunk_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let plan = &*(arg as *const MergeSharedCtx);
    loop {
        let c_idx = plan.next_chunk.fetch_add(1, Ordering::Relaxed);
        if c_idx >= plan.num_chunks {
            break;
        }
        let chunk = &*plan.chunks.add(c_idx as usize);
        if chunk.r_begin >= chunk.r_end {
            continue;
        }
        let p_base = chunk.plane_base;
        let s_base = chunk.slot_base;

        for gr in chunk.r_begin..chunk.r_end {
            let crow = &mut *plan.rows.add(gr as usize);
            crow.item_start += p_base;
            crow.slot_base += s_base;
        }

        if chunk.num_planes > 0 {
            ptr::copy_nonoverlapping(
                chunk.planes,
                plan.dst_planes.add(p_base as usize),
                chunk.num_planes as usize,
            );
        }
        if chunk.num_slots > 0 {
            if plan.use_u16 {
                ptr::copy_nonoverlapping(
                    chunk.slots_u16,
                    plan.dst_slots16.add(s_base as usize),
                    chunk.num_slots as usize,
                );
            } else {
                ptr::copy_nonoverlapping(
                    chunk.slots_u32,
                    plan.dst_slots32.add(s_base as usize),
                    chunk.num_slots as usize,
                );
            }
        }
    }
}

struct MergeSharedCtx {
    use_u16: bool,
    num_chunks: u32,
    next_chunk: AtomicU32,
    rows: *mut CompiledRow,
    chunks: *const CompileChunkResult,
    dst_planes: *mut CsdPlane,
    dst_slots16: *mut u16,
    dst_slots32: *mut u32,
}

pub unsafe fn t4_plan_destroy_impl(plan: *mut T4Plan) {
    if plan.is_null() {
        return;
    }
    c_free((*plan).banks);
    c_free((*plan).rows);
    c_free((*plan).csd_planes);
    c_free((*plan).csd_slots_u16);
    c_free((*plan).csd_slots_u32);
    c_free(plan);
}

pub unsafe fn t4_plan_create_impl(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut T4Plan,
) -> i32 {
    t4_plan_create_affine_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        ptr::null(),
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

pub unsafe fn t4_plan_create_affine_impl(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut T4Plan,
) -> i32 {
    if out_plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_plan = ptr::null_mut();
    if num_banks == 0
        || num_banks > (1 << 24)
        || bank_rows.is_null()
        || columns == 0
        || columns > (1 << 24)
        || bank_weights.is_null()
    {
        return T4_ERR_BAD_ARGUMENT;
    }

    let mut total_rows64 = 0u64;
    let mut has_affine_bias = false;
    for b in 0..(num_banks as usize) {
        let br = *bank_rows.add(b);
        if br > (1 << 24) {
            return T4_ERR_BAD_ARGUMENT;
        }
        if br > 0 && (*bank_weights.add(b)).is_null() {
            return T4_ERR_BAD_ARGUMENT;
        }
        if br > 0 && !bank_biases.is_null() && !(*bank_biases.add(b)).is_null() {
            has_affine_bias = true;
        }
        total_rows64 += br as u64;
        if total_rows64 > (1 << 24) {
            return T4_ERR_BAD_ARGUMENT;
        }
    }
    let eff_columns = if has_affine_bias { columns + 1 } else { columns };
    if total_rows64 == 0
        || total_rows64
            .saturating_mul(eff_columns as u64)
            > ((u32::MAX as u64) / 3)
    {
        return T4_ERR_BAD_ARGUMENT;
    }
    let total_rows = total_rows64 as u32;
    let nb4 = (eff_columns + 3) / 4;
    // Sub-panel chunking (640 blocks = 2,560 columns per sub-panel, 640 * 81 = 51,840 <= 65,535)
    // guarantees 100% uint16_t slot encoding and 14-bit sub_panel in 4-byte CsdPlane headers!
    let use_u16 = ((nb4 + T4_SUBPANEL_BLOCKS4 - 1) / T4_SUBPANEL_BLOCKS4) <= 16383;

    let plan = c_alloc_zeroed::<T4Plan>(1);
    if plan.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    (*plan).num_banks = num_banks;
    (*plan).total_rows = total_rows;
    (*plan).columns = columns;
    (*plan).eff_columns = eff_columns;
    (*plan).has_affine_bias = if has_affine_bias { 1 } else { 0 };
    (*plan).num_blocks4 = nb4;
    (*plan).slots_is_u16 = if use_u16 { 1 } else { 0 };
    (*plan).banks = c_alloc_zeroed::<CompiledBank>(num_banks as usize);
    (*plan).rows = c_alloc_zeroed::<CompiledRow>(total_rows as usize);
    if (*plan).banks.is_null() || (*plan).rows.is_null() {
        t4_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut row_cursor = 0u32;
    for b in 0..(num_banks as usize) {
        let br = *bank_rows.add(b);
        (*(*plan).banks.add(b)).num_rows = br;
        (*(*plan).banks.add(b)).row_start = row_cursor;
        row_cursor += br;
    }

    let tasks = if par_fn.is_some() && num_threads > 1 && total_rows >= 32 {
        num_threads.min(total_rows / 8).max(1)
    } else {
        1
    };
    let num_chunks = if tasks > 1 {
        (tasks * 4).min(total_rows / 4).max(tasks)
    } else {
        1
    };

    let chunks = c_alloc_zeroed::<CompileChunkResult>(num_chunks as usize);
    if chunks.is_null() {
        t4_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut cctx = CompileSharedCtx {
        num_banks,
        total_rows,
        input_columns: columns,
        eff_columns,
        has_affine_bias,
        nb4,
        use_u16,
        col_bits: ceil_log2_u32(eff_columns),
        num_chunks,
        next_chunk: AtomicU32::new(0),
        banks: (*plan).banks,
        bank_weights,
        bank_biases,
        rows: (*plan).rows,
        chunks,
    };

    if tasks > 1 {
        if let Some(pf) = par_fn {
            pf(
                pool_ctx,
                tasks,
                compile_chunk_worker,
                (&mut cctx as *mut CompileSharedCtx) as *mut u8,
            );
        }
    } else {
        compile_chunk_worker(0, 1, (&mut cctx as *mut CompileSharedCtx) as *mut u8);
    }

    let mut tot_planes64 = 0u64;
    let mut tot_active_planes64 = 0u64;
    let mut tot_slots64 = 0u64;
    let mut tot_nnz = 0u64;
    let mut tot_multi = 0u64;
    let mut tot_single = 0u64;
    let mut tot_merges = 0u64;
    let mut first_err = T4_OK;

    for t in 0..(num_chunks as usize) {
        let ch = &mut *chunks.add(t);
        if ch.status != T4_OK && first_err == T4_OK {
            first_err = ch.status;
        }
        ch.plane_base = tot_planes64 as u32;
        ch.slot_base = tot_slots64 as u32;
        tot_planes64 += ch.num_planes as u64;
        tot_active_planes64 += ch.active_planes;
        tot_slots64 += ch.num_slots as u64;
        tot_nnz += ch.total_nnz;
        tot_multi += ch.multi_col_slots;
        tot_single += ch.single_col_slots;
        tot_merges += ch.reused_trit_merges;
    }

    if first_err != T4_OK || tot_planes64 > (u32::MAX as u64) || tot_slots64 > (u32::MAX as u64) {
        for t in 0..(num_chunks as usize) {
            let ch = &*chunks.add(t);
            c_free(ch.planes);
            c_free(ch.slots_u16);
            c_free(ch.slots_u32);
        }
        c_free(chunks);
        t4_plan_destroy_impl(plan);
        return if first_err != T4_OK {
            first_err
        } else {
            T4_ERR_ALLOCATION_FAILED
        };
    }

    let tot_planes = tot_planes64 as usize;
    let tot_slots = tot_slots64 as usize;
    (*plan).csd_planes = c_alloc_uninit::<CsdPlane>(tot_planes.max(1));
    if use_u16 {
        (*plan).csd_slots_u16 = c_alloc_uninit::<u16>(tot_slots.max(1));
    } else {
        (*plan).csd_slots_u32 = c_alloc_uninit::<u32>(tot_slots.max(1));
    }

    if (*plan).csd_planes.is_null()
        || (use_u16 && (*plan).csd_slots_u16.is_null())
        || (!use_u16 && (*plan).csd_slots_u32.is_null())
    {
        for t in 0..(num_chunks as usize) {
            let ch = &*chunks.add(t);
            c_free(ch.planes);
            c_free(ch.slots_u16);
            c_free(ch.slots_u32);
        }
        c_free(chunks);
        t4_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut mctx = MergeSharedCtx {
        use_u16,
        num_chunks,
        next_chunk: AtomicU32::new(0),
        rows: (*plan).rows,
        chunks,
        dst_planes: (*plan).csd_planes,
        dst_slots16: (*plan).csd_slots_u16,
        dst_slots32: (*plan).csd_slots_u32,
    };

    if tasks > 1 {
        if let Some(pf) = par_fn {
            pf(
                pool_ctx,
                tasks,
                merge_chunk_worker,
                (&mut mctx as *mut MergeSharedCtx) as *mut u8,
            );
        }
    } else {
        merge_chunk_worker(0, 1, (&mut mctx as *mut MergeSharedCtx) as *mut u8);
    }

    for t in 0..(num_chunks as usize) {
        let ch = &*chunks.add(t);
        c_free(ch.planes);
        c_free(ch.slots_u16);
        c_free(ch.slots_u32);
    }
    c_free(chunks);

    (*plan).num_csd_planes = tot_planes as u32;
    (*plan).num_csd_slots = tot_slots as u32;

    let mut min_extra = u32::MAX;
    let mut max_extra = 0u32;
    let mut any_nonempty = false;
    for r in 0..(total_rows as usize) {
        let crow = &*(*plan).rows.add(r);
        if crow.item_count > 0 {
            let extra = (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 2;
            if !any_nonempty || extra < min_extra {
                min_extra = extra;
            }
            if !any_nonempty || extra > max_extra {
                max_extra = extra;
            }
            any_nonempty = true;
        }
    }
    (*plan).has_nonempty_row = if any_nonempty { 1 } else { 0 };
    (*plan).min_nonempty_row_extra = if any_nonempty { min_extra } else { 0 };
    (*plan).max_nonempty_row_extra = if any_nonempty { max_extra } else { 0 };

    let slot_bytes = if use_u16 { 2u64 } else { 3u64 };
    let packed_bytes = 32u64
        + 8u64 * (num_banks as u64)
        + 6u64 * (total_rows as u64)
        + 4u64 * (tot_planes as u64)
        + (tot_slots as u64) * slot_bytes;
    let struct_slot_elem = if use_u16 { 2u64 } else { 4u64 };
    let struct_bytes = (core::mem::size_of::<T4Plan>() as u64)
        + (num_banks as u64) * (core::mem::size_of::<CompiledBank>() as u64)
        + (total_rows as u64) * (core::mem::size_of::<CompiledRow>() as u64)
        + (tot_planes.max(1) as u64) * (core::mem::size_of::<CsdPlane>() as u64)
        + (tot_slots.max(1) as u64) * struct_slot_elem;

    let raw_bias_bytes = if has_affine_bias {
        let mut bb = 0u64;
        for b in 0..(num_banks as usize) {
            if !bank_biases.is_null() && !(*bank_biases.add(b)).is_null() {
                bb += 2u64 * (*bank_rows.add(b) as u64);
            }
        }
        bb
    } else {
        0u64
    };

    (*plan).info = T4PlanInfo {
        num_banks,
        total_rows,
        columns,
        num_blocks4: nb4,
        slots_is_u16: if use_u16 { 1 } else { 0 },
        num_planes: tot_planes as u32,
        num_slots: tot_slots as u32,
        min_nonempty_row_extra: (*plan).min_nonempty_row_extra,
        max_nonempty_row_extra: (*plan).max_nonempty_row_extra,
        pad_u32: (*plan).has_affine_bias,
        raw_weight_bytes: 2u64 * (total_rows as u64) * (columns as u64) + raw_bias_bytes,
        packed_plan_bytes: packed_bytes,
        allocated_struct_bytes: struct_bytes,
        shared_table_additions_per_drive: (nb4 as u64) * 36u64,
        reused_trit_merges: tot_merges,
        total_nonzero_weights: tot_nnz,
        total_active_planes: tot_active_planes64,
        multi_col_slots: tot_multi,
        single_col_slots: tot_single,
    };

    *out_plan = plan;
    T4_OK
}

/* ---------------- Shared T4 Table Builders (Scalar & AVX2) ---------------- */

pub unsafe fn build_t4_table_1drive_i64(x_i64: *const i64, columns: usize, nb4: usize, t4_out: *mut i64) {
    for b in 0..nb4 {
        let base = b * 4;
        let x0 = if base < columns { *x_i64.add(base) } else { 0 };
        let x1 = if base + 1 < columns { *x_i64.add(base + 1) } else { 0 };
        let x2 = if base + 2 < columns { *x_i64.add(base + 2) } else { 0 };
        let x3 = if base + 3 < columns { *x_i64.add(base + 3) } else { 0 };

        let x0p1 = x0 + x1;
        let x0m1 = x0 - x1;
        let p01 = [-x0p1, -x1, x0m1, -x0, 0, x0, -x0m1, x1, x0p1];

        let x2p3 = x2 + x3;
        let x2m3 = x2 - x3;
        let p23 = [-x2p3, -x3, x2m3, -x2, 0, x2, -x2m3, x3, x2p3];

        let dst = t4_out.add(b * 81);
        *dst.add(40) = 0;
        for c23 in 0..9usize {
            let v23 = p23[c23];
            for c01 in 0..9usize {
                let code = c01 + 9 * c23;
                if code <= 40 {
                    continue;
                }
                let val = if c01 == 4 {
                    v23
                } else if c23 == 4 {
                    p01[c01]
                } else {
                    p01[c01] + v23
                };
                *dst.add(code) = val;
                *dst.add(80 - code) = -val;
            }
        }
    }
}

pub unsafe fn build_t4_table_big576(x_big: *const Big576, columns: usize, nb4: usize, t4_out: *mut Big576) {
    let z = Big576::zero();
    for b in 0..nb4 {
        let base = b * 4;
        let x0 = if base < columns { *x_big.add(base) } else { z };
        let x1 = if base + 1 < columns { *x_big.add(base + 1) } else { z };
        let x2 = if base + 2 < columns { *x_big.add(base + 2) } else { z };
        let x3 = if base + 3 < columns { *x_big.add(base + 3) } else { z };

        let mut x0p1 = x0;
        x0p1.add_signed(&x1, 1);
        let mut x0m1 = x0;
        x0m1.add_signed(&x1, -1);
        let p01 = [
            x0p1.neg_copy(),
            x1.neg_copy(),
            x0m1,
            x0.neg_copy(),
            z,
            x0,
            x0m1.neg_copy(),
            x1,
            x0p1,
        ];

        let mut x2p3 = x2;
        x2p3.add_signed(&x3, 1);
        let mut x2m3 = x2;
        x2m3.add_signed(&x3, -1);
        let p23 = [
            x2p3.neg_copy(),
            x3.neg_copy(),
            x2m3,
            x2.neg_copy(),
            z,
            x2,
            x2m3.neg_copy(),
            x3,
            x2p3,
        ];

        let dst = t4_out.add(b * 81);
        *dst.add(40) = z;
        for c23 in 0..9usize {
            for c01 in 0..9usize {
                let code = c01 + 9 * c23;
                if code <= 40 {
                    continue;
                }
                let val = if c01 == 4 {
                    p23[c23]
                } else if c23 == 4 {
                    p01[c01]
                } else {
                    let mut s = p01[c01];
                    s.add_signed(&p23[c23], 1);
                    s
                };
                *dst.add(code) = val;
                *dst.add(80 - code) = val.neg_copy();
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn build_t4_panel4_avx2(
    x_col_major4: *const i64, // [columns][4], 32-byte aligned
    columns: usize,
    nb4: usize,
    t4_panel4: *mut i64, // [nb4 * 81][4], 32-byte aligned
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    for b in 0..nb4 {
        let base = b * 4;
        let x0 = if base < columns {
            _mm256_load_si256(x_col_major4.add(base * 4) as *const __m256i)
        } else {
            zero
        };
        let x1 = if base + 1 < columns {
            _mm256_load_si256(x_col_major4.add((base + 1) * 4) as *const __m256i)
        } else {
            zero
        };
        let x2 = if base + 2 < columns {
            _mm256_load_si256(x_col_major4.add((base + 2) * 4) as *const __m256i)
        } else {
            zero
        };
        let x3 = if base + 3 < columns {
            _mm256_load_si256(x_col_major4.add((base + 3) * 4) as *const __m256i)
        } else {
            zero
        };

        let x0p1 = _mm256_add_epi64(x0, x1);
        let x0m1 = _mm256_sub_epi64(x0, x1);
        let p01 = [
            _mm256_sub_epi64(zero, x0p1),
            _mm256_sub_epi64(zero, x1),
            x0m1,
            _mm256_sub_epi64(zero, x0),
            zero,
            x0,
            _mm256_sub_epi64(zero, x0m1),
            x1,
            x0p1,
        ];

        let x2p3 = _mm256_add_epi64(x2, x3);
        let x2m3 = _mm256_sub_epi64(x2, x3);
        let p23 = [
            _mm256_sub_epi64(zero, x2p3),
            _mm256_sub_epi64(zero, x3),
            x2m3,
            _mm256_sub_epi64(zero, x2),
            zero,
            x2,
            _mm256_sub_epi64(zero, x2m3),
            x3,
            x2p3,
        ];

        let dst = (t4_panel4 as *mut __m256i).add(b * 81);
        _mm256_store_si256(dst.add(40), zero);
        for c23 in 0..9usize {
            let v23 = p23[c23];
            for c01 in 0..9usize {
                let code = c01 + 9 * c23;
                if code <= 40 {
                    continue;
                }
                let val = if c01 == 4 {
                    v23
                } else if c23 == 4 {
                    p01[c01]
                } else {
                    _mm256_add_epi64(p01[c01], v23)
                };
                _mm256_store_si256(dst.add(code), val);
                _mm256_store_si256(dst.add(80 - code), _mm256_sub_epi64(zero, val));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn build_t4_panel8_avx2(
    x_col_major8: *const i64, // [columns][8], 64-byte aligned
    columns: usize,
    nb4: usize,
    t4_panel8: *mut i64, // [nb4 * 81][8], 64-byte aligned
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    for b in 0..nb4 {
        let base = b * 4;
        let load_pair = |col: usize| -> (__m256i, __m256i) {
            if col < columns {
                let p = x_col_major8.add(col * 8) as *const __m256i;
                (_mm256_load_si256(p), _mm256_load_si256(p.add(1)))
            } else {
                (zero, zero)
            }
        };
        let (x0a, x0b) = load_pair(base);
        let (x1a, x1b) = load_pair(base + 1);
        let (x2a, x2b) = load_pair(base + 2);
        let (x3a, x3b) = load_pair(base + 3);

        let x0p1a = _mm256_add_epi64(x0a, x1a);
        let x0p1b = _mm256_add_epi64(x0b, x1b);
        let x0m1a = _mm256_sub_epi64(x0a, x1a);
        let x0m1b = _mm256_sub_epi64(x0b, x1b);
        let p01a = [
            _mm256_sub_epi64(zero, x0p1a),
            _mm256_sub_epi64(zero, x1a),
            x0m1a,
            _mm256_sub_epi64(zero, x0a),
            zero,
            x0a,
            _mm256_sub_epi64(zero, x0m1a),
            x1a,
            x0p1a,
        ];
        let p01b = [
            _mm256_sub_epi64(zero, x0p1b),
            _mm256_sub_epi64(zero, x1b),
            x0m1b,
            _mm256_sub_epi64(zero, x0b),
            zero,
            x0b,
            _mm256_sub_epi64(zero, x0m1b),
            x1b,
            x0p1b,
        ];

        let x2p3a = _mm256_add_epi64(x2a, x3a);
        let x2p3b = _mm256_add_epi64(x2b, x3b);
        let x2m3a = _mm256_sub_epi64(x2a, x3a);
        let x2m3b = _mm256_sub_epi64(x2b, x3b);
        let p23a = [
            _mm256_sub_epi64(zero, x2p3a),
            _mm256_sub_epi64(zero, x3a),
            x2m3a,
            _mm256_sub_epi64(zero, x2a),
            zero,
            x2a,
            _mm256_sub_epi64(zero, x2m3a),
            x3a,
            x2p3a,
        ];
        let p23b = [
            _mm256_sub_epi64(zero, x2p3b),
            _mm256_sub_epi64(zero, x3b),
            x2m3b,
            _mm256_sub_epi64(zero, x2b),
            zero,
            x2b,
            _mm256_sub_epi64(zero, x2m3b),
            x3b,
            x2p3b,
        ];

        let dst = (t4_panel8 as *mut __m256i).add(b * 81 * 2);
        _mm256_store_si256(dst.add(40 * 2), zero);
        _mm256_store_si256(dst.add(40 * 2 + 1), zero);

        for c23 in 0..9usize {
            for c01 in 0..9usize {
                let code = c01 + 9 * c23;
                if code <= 40 {
                    continue;
                }
                let (va, vb) = if c01 == 4 {
                    (p23a[c23], p23b[c23])
                } else if c23 == 4 {
                    (p01a[c01], p01b[c01])
                } else {
                    (
                        _mm256_add_epi64(p01a[c01], p23a[c23]),
                        _mm256_add_epi64(p01b[c01], p23b[c23]),
                    )
                };
                _mm256_store_si256(dst.add(code * 2), va);
                _mm256_store_si256(dst.add(code * 2 + 1), vb);
                let mir = (80 - code) * 2;
                _mm256_store_si256(dst.add(mir), _mm256_sub_epi64(zero, va));
                _mm256_store_si256(dst.add(mir + 1), _mm256_sub_epi64(zero, vb));
            }
        }
    }
}

/* ---------------- Row Horner Folding Kernels (1-Drive, 4-Drive AVX2, 8-Drive AVX2) ---------------- */

#[inline(always)]
unsafe fn fold_row_1drive_fast64(
    crow: &CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    is_u16: bool,
    single_subpanel: bool,
    t4: *const i64,
    s_min: u16,
) -> u16 {
    let mut acc: i64 = 0;
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;
    if is_u16 {
        for pi in 0..p_cnt {
            let pl = *planes.add(p_start + pi);
            let t4_sp = if single_subpanel {
                t4
            } else {
                t4.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
            };
            let sl = slots_u16.add(slot_cur);
            let cnt = pl.slot_count();
            slot_cur += cnt;
            let mut s0 = 0i64;
            let mut s1 = 0i64;
            let mut s2 = 0i64;
            let mut s3 = 0i64;
            let mut k = 0usize;
            while k + 4 <= cnt {
                s0 += *t4_sp.add(*sl.add(k) as usize);
                s1 += *t4_sp.add(*sl.add(k + 1) as usize);
                s2 += *t4_sp.add(*sl.add(k + 2) as usize);
                s3 += *t4_sp.add(*sl.add(k + 3) as usize);
                k += 4;
            }
            let mut psum = (s0 + s1) + (s2 + s3);
            while k < cnt {
                psum += *t4_sp.add(*sl.add(k) as usize);
                k += 1;
            }
            acc = acc.wrapping_add(psum);
            let sh = pl.shift_to_next();
            if sh > 0 {
                acc = ((acc as u64) << sh) as i64;
            }
        }
    } else {
        for pi in 0..p_cnt {
            let pl = *planes.add(p_start + pi);
            let t4_sp = if single_subpanel {
                t4
            } else {
                t4.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
            };
            let sl = slots_u32.add(slot_cur);
            let cnt = pl.slot_count();
            slot_cur += cnt;
            let mut s0 = 0i64;
            let mut s1 = 0i64;
            let mut s2 = 0i64;
            let mut s3 = 0i64;
            let mut k = 0usize;
            while k + 4 <= cnt {
                s0 += *t4_sp.add(*sl.add(k) as usize);
                s1 += *t4_sp.add(*sl.add(k + 1) as usize);
                s2 += *t4_sp.add(*sl.add(k + 2) as usize);
                s3 += *t4_sp.add(*sl.add(k + 3) as usize);
                k += 4;
            }
            let mut psum = (s0 + s1) + (s2 + s3);
            while k < cnt {
                psum += *t4_sp.add(*sl.add(k) as usize);
                k += 1;
            }
            acc = acc.wrapping_add(psum);
            let sh = pl.shift_to_next();
            if sh > 0 {
                acc = ((acc as u64) << sh) as i64;
            }
        }
    }
    if acc == 0 {
        0x0000
    } else {
        let sc = (crow.e_min as u32) + (s_min as u32);
        round_scaled_u64_to_bf16(abs_i64_to_u64(acc), if acc < 0 { -1 } else { 1 }, sc)
    }
}

#[inline(always)]
unsafe fn fold_row_1drive_fast128(
    crow: &CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    is_u16: bool,
    single_subpanel: bool,
    fast_plane_i64: bool,
    t4: *const i64,
    s_min: u16,
) -> u16 {
    let mut acc: i128 = 0;
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;
    for pi in 0..p_cnt {
        let pl = *planes.add(p_start + pi);
        let t4_sp = if single_subpanel {
            t4
        } else {
            t4.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
        };
        let cnt = pl.slot_count();
        let base_slot = slot_cur;
        slot_cur += cnt;
        let psum: i128 = if fast_plane_i64 {
            let mut s0 = 0i64;
            let mut s1 = 0i64;
            let mut s2 = 0i64;
            let mut s3 = 0i64;
            let mut k = 0usize;
            if is_u16 {
                let sl = slots_u16.add(base_slot);
                while k + 4 <= cnt {
                    s0 += *t4_sp.add(*sl.add(k) as usize);
                    s1 += *t4_sp.add(*sl.add(k + 1) as usize);
                    s2 += *t4_sp.add(*sl.add(k + 2) as usize);
                    s3 += *t4_sp.add(*sl.add(k + 3) as usize);
                    k += 4;
                }
                let mut s = (s0 + s1) + (s2 + s3);
                while k < cnt {
                    s += *t4_sp.add(*sl.add(k) as usize);
                    k += 1;
                }
                s as i128
            } else {
                let sl = slots_u32.add(base_slot);
                while k + 4 <= cnt {
                    s0 += *t4_sp.add(*sl.add(k) as usize);
                    s1 += *t4_sp.add(*sl.add(k + 1) as usize);
                    s2 += *t4_sp.add(*sl.add(k + 2) as usize);
                    s3 += *t4_sp.add(*sl.add(k + 3) as usize);
                    k += 4;
                }
                let mut s = (s0 + s1) + (s2 + s3);
                while k < cnt {
                    s += *t4_sp.add(*sl.add(k) as usize);
                    k += 1;
                }
                s as i128
            }
        } else if is_u16 {
            let sl = slots_u16.add(base_slot);
            let mut s = 0i128;
            for k in 0..cnt {
                s += (*t4_sp.add(*sl.add(k) as usize)) as i128;
            }
            s
        } else {
            let sl = slots_u32.add(base_slot);
            let mut s = 0i128;
            for k in 0..cnt {
                s += (*t4_sp.add(*sl.add(k) as usize)) as i128;
            }
            s
        };
        acc = acc.wrapping_add(psum);
        let sh = pl.shift_to_next();
        if sh > 0 {
            acc = ((acc as u128) << sh) as i128;
        }
    }
    let sc = (crow.e_min as u32) + (s_min as u32);
    let u = acc as u128;
    round_scaled_i128_to_bf16(u as u64, (u >> 64) as i64, sc)
}

#[inline(always)]
unsafe fn fold_row_1drive_full576(
    crow: &CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    is_u16: bool,
    t4_big: *const Big576,
    s_min: u16,
) -> u16 {
    let mut acc = Big576::zero();
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;
    for pi in 0..p_cnt {
        let pl = *planes.add(p_start + pi);
        let t4_big_sp = t4_big.add(pl.sub_panel() * T4_SUBPANEL_SLOTS);
        let cnt = pl.slot_count();
        let base_slot = slot_cur;
        slot_cur += cnt;
        let mut psum = Big576::zero();
        if is_u16 {
            let sl = slots_u16.add(base_slot);
            for k in 0..cnt {
                psum.add_signed(&*t4_big_sp.add(*sl.add(k) as usize), 1);
            }
        } else {
            let sl = slots_u32.add(base_slot);
            for k in 0..cnt {
                psum.add_signed(&*t4_big_sp.add(*sl.add(k) as usize), 1);
            }
        }
        acc.add_signed(&psum, 1);
        let sh = pl.shift_to_next();
        if sh > 0 {
            acc = acc.shl(sh);
        }
    }
    let sc = (crow.e_min as u32) + (s_min as u32);
    let final_exact = acc.shl(sc);
    round_exact_big576_to_bf16(&final_exact)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_i128_add_i64_and_shl(
    acc_lo: &mut core::arch::x86_64::__m256i,
    acc_hi: &mut core::arch::x86_64::__m256i,
    psum: core::arch::x86_64::__m256i,
    sh: u32,
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let sign_flip = _mm256_set1_epi64x(i64::MIN);
    let p_hi = _mm256_cmpgt_epi64(zero, psum);
    let new_lo = _mm256_add_epi64(*acc_lo, psum);
    let carry_mask = _mm256_cmpgt_epi64(
        _mm256_xor_si256(*acc_lo, sign_flip),
        _mm256_xor_si256(new_lo, sign_flip),
    );
    let mut hi = _mm256_sub_epi64(_mm256_add_epi64(*acc_hi, p_hi), carry_mask);
    let mut lo = new_lo;

    if sh > 0 {
        if sh < 64 {
            let sv = _mm_cvtsi32_si128(sh as i32);
            let rv = _mm_cvtsi32_si128((64 - sh) as i32);
            hi = _mm256_or_si256(_mm256_sll_epi64(hi, sv), _mm256_srl_epi64(lo, rv));
            lo = _mm256_sll_epi64(lo, sv);
        } else if sh < 128 {
            let sv = _mm_cvtsi32_si128((sh - 64) as i32);
            hi = _mm256_sll_epi64(lo, sv);
            lo = zero;
        } else {
            hi = zero;
            lo = zero;
        }
    }
    *acc_lo = lo;
    *acc_hi = hi;
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum_plane_slots_panel4_u16(
    tbl_sp: *const core::arch::x86_64::__m256i,
    sl: *const u16,
    cnt: usize,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let mut sa = _mm256_setzero_si256();
    let mut sb = _mm256_setzero_si256();
    let mut k = 0usize;
    while k + 2 <= cnt {
        sa = _mm256_add_epi64(sa, _mm256_load_si256(tbl_sp.add(*sl.add(k) as usize)));
        sb = _mm256_add_epi64(sb, _mm256_load_si256(tbl_sp.add(*sl.add(k + 1) as usize)));
        k += 2;
    }
    let mut psum = _mm256_add_epi64(sa, sb);
    if k < cnt {
        psum = _mm256_add_epi64(psum, _mm256_load_si256(tbl_sp.add(*sl.add(k) as usize)));
    }
    psum
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum_plane_slots_panel4_u32(
    tbl_sp: *const core::arch::x86_64::__m256i,
    sl: *const u32,
    cnt: usize,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let mut sa = _mm256_setzero_si256();
    let mut sb = _mm256_setzero_si256();
    let mut k = 0usize;
    while k + 2 <= cnt {
        sa = _mm256_add_epi64(sa, _mm256_load_si256(tbl_sp.add(*sl.add(k) as usize)));
        sb = _mm256_add_epi64(sb, _mm256_load_si256(tbl_sp.add(*sl.add(k + 1) as usize)));
        k += 2;
    }
    let mut psum = _mm256_add_epi64(sa, sb);
    if k < cnt {
        psum = _mm256_add_epi64(psum, _mm256_load_si256(tbl_sp.add(*sl.add(k) as usize)));
    }
    psum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_row_panel4_avx2(
    crow: &CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    is_u16: bool,
    single_subpanel: bool,
    use_fast64: bool,
    t4_panel4: *const i64, // 32-byte aligned [slot][4]
    s_mins: &[u16; 4],
    out4: &mut [u16; 4],
) {
    use core::arch::x86_64::*;
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;
    let tbl = t4_panel4 as *const __m256i;

    if use_fast64 {
        let mut acc = _mm256_setzero_si256();
        if is_u16 {
            if single_subpanel {
                for pi in 0..p_cnt {
                    let pl = *planes.add(p_start + pi);
                    let cnt = pl.slot_count();
                    let psum = sum_plane_slots_panel4_u16(tbl, slots_u16.add(slot_cur), cnt);
                    slot_cur += cnt;
                    acc = _mm256_add_epi64(acc, psum);
                    let sh = pl.shift_to_next() as i32;
                    if sh > 0 {
                        acc = _mm256_sll_epi64(acc, _mm_cvtsi32_si128(sh));
                    }
                }
            } else {
                for pi in 0..p_cnt {
                    let pl = *planes.add(p_start + pi);
                    let tbl_sp = tbl.add(pl.sub_panel() * T4_SUBPANEL_SLOTS);
                    let cnt = pl.slot_count();
                    let psum = sum_plane_slots_panel4_u16(tbl_sp, slots_u16.add(slot_cur), cnt);
                    slot_cur += cnt;
                    acc = _mm256_add_epi64(acc, psum);
                    let sh = pl.shift_to_next() as i32;
                    if sh > 0 {
                        acc = _mm256_sll_epi64(acc, _mm_cvtsi32_si128(sh));
                    }
                }
            }
        } else {
            for pi in 0..p_cnt {
                let pl = *planes.add(p_start + pi);
                let tbl_sp = if single_subpanel {
                    tbl
                } else {
                    tbl.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
                };
                let cnt = pl.slot_count();
                let psum = sum_plane_slots_panel4_u32(tbl_sp, slots_u32.add(slot_cur), cnt);
                slot_cur += cnt;
                acc = _mm256_add_epi64(acc, psum);
                let sh = pl.shift_to_next() as i32;
                if sh > 0 {
                    acc = _mm256_sll_epi64(acc, _mm_cvtsi32_si128(sh));
                }
            }
        }
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        for p in 0..4 {
            let v = lanes[p];
            out4[p] = if v == 0 {
                0x0000
            } else {
                let sc = (crow.e_min as u32) + (s_mins[p] as u32);
                round_scaled_u64_to_bf16(abs_i64_to_u64(v), if v < 0 { -1 } else { 1 }, sc)
            };
        }
    } else {
        let mut acc_lo = _mm256_setzero_si256();
        let mut acc_hi = _mm256_setzero_si256();
        if is_u16 {
            for pi in 0..p_cnt {
                let pl = *planes.add(p_start + pi);
                let tbl_sp = if single_subpanel {
                    tbl
                } else {
                    tbl.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
                };
                let cnt = pl.slot_count();
                let psum = sum_plane_slots_panel4_u16(tbl_sp, slots_u16.add(slot_cur), cnt);
                slot_cur += cnt;
                avx2_i128_add_i64_and_shl(&mut acc_lo, &mut acc_hi, psum, pl.shift_to_next());
            }
        } else {
            for pi in 0..p_cnt {
                let pl = *planes.add(p_start + pi);
                let tbl_sp = if single_subpanel {
                    tbl
                } else {
                    tbl.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
                };
                let cnt = pl.slot_count();
                let psum = sum_plane_slots_panel4_u32(tbl_sp, slots_u32.add(slot_cur), cnt);
                slot_cur += cnt;
                avx2_i128_add_i64_and_shl(&mut acc_lo, &mut acc_hi, psum, pl.shift_to_next());
            }
        }
        let mut lo_arr = [0u64; 4];
        let mut hi_arr = [0i64; 4];
        _mm256_storeu_si256(lo_arr.as_mut_ptr() as *mut __m256i, acc_lo);
        _mm256_storeu_si256(hi_arr.as_mut_ptr() as *mut __m256i, acc_hi);
        for p in 0..4 {
            let sc = (crow.e_min as u32) + (s_mins[p] as u32);
            out4[p] = round_scaled_i128_to_bf16(lo_arr[p], hi_arr[p], sc);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum_plane_slots_panel8_u16(
    tbl_sp: *const core::arch::x86_64::__m256i,
    sl: *const u16,
    cnt: usize,
) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
    use core::arch::x86_64::*;
    let mut s0a = _mm256_setzero_si256();
    let mut s1a = _mm256_setzero_si256();
    let mut s0b = _mm256_setzero_si256();
    let mut s1b = _mm256_setzero_si256();
    let mut k = 0usize;
    while k + 2 <= cnt {
        let idx0 = (*sl.add(k) as usize) << 1;
        let idx1 = (*sl.add(k + 1) as usize) << 1;
        s0a = _mm256_add_epi64(s0a, _mm256_load_si256(tbl_sp.add(idx0)));
        s1a = _mm256_add_epi64(s1a, _mm256_load_si256(tbl_sp.add(idx0 + 1)));
        s0b = _mm256_add_epi64(s0b, _mm256_load_si256(tbl_sp.add(idx1)));
        s1b = _mm256_add_epi64(s1b, _mm256_load_si256(tbl_sp.add(idx1 + 1)));
        k += 2;
    }
    let mut p0 = _mm256_add_epi64(s0a, s0b);
    let mut p1 = _mm256_add_epi64(s1a, s1b);
    if k < cnt {
        let idx = (*sl.add(k) as usize) << 1;
        p0 = _mm256_add_epi64(p0, _mm256_load_si256(tbl_sp.add(idx)));
        p1 = _mm256_add_epi64(p1, _mm256_load_si256(tbl_sp.add(idx + 1)));
    }
    (p0, p1)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum_plane_slots_panel8_u32(
    tbl_sp: *const core::arch::x86_64::__m256i,
    sl: *const u32,
    cnt: usize,
) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
    use core::arch::x86_64::*;
    let mut s0a = _mm256_setzero_si256();
    let mut s1a = _mm256_setzero_si256();
    let mut s0b = _mm256_setzero_si256();
    let mut s1b = _mm256_setzero_si256();
    let mut k = 0usize;
    while k + 2 <= cnt {
        let idx0 = (*sl.add(k) as usize) << 1;
        let idx1 = (*sl.add(k + 1) as usize) << 1;
        s0a = _mm256_add_epi64(s0a, _mm256_load_si256(tbl_sp.add(idx0)));
        s1a = _mm256_add_epi64(s1a, _mm256_load_si256(tbl_sp.add(idx0 + 1)));
        s0b = _mm256_add_epi64(s0b, _mm256_load_si256(tbl_sp.add(idx1)));
        s1b = _mm256_add_epi64(s1b, _mm256_load_si256(tbl_sp.add(idx1 + 1)));
        k += 2;
    }
    let mut p0 = _mm256_add_epi64(s0a, s0b);
    let mut p1 = _mm256_add_epi64(s1a, s1b);
    if k < cnt {
        let idx = (*sl.add(k) as usize) << 1;
        p0 = _mm256_add_epi64(p0, _mm256_load_si256(tbl_sp.add(idx)));
        p1 = _mm256_add_epi64(p1, _mm256_load_si256(tbl_sp.add(idx + 1)));
    }
    (p0, p1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_row_panel8_avx2(
    crow: &CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    is_u16: bool,
    single_subpanel: bool,
    fast64_lo: bool,
    fast64_hi: bool,
    t4_panel8: *const i64, // 64-byte aligned [slot][8] (2 x __m256i per slot!)
    s_mins: &[u16; 8],
    out8: &mut [u16; 8],
) {
    use core::arch::x86_64::*;
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;
    let tbl = t4_panel8 as *const __m256i;

    if fast64_lo && fast64_hi {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        if is_u16 {
            if single_subpanel {
                for pi in 0..p_cnt {
                    let pl = *planes.add(p_start + pi);
                    let cnt = pl.slot_count();
                    let (p0, p1) = sum_plane_slots_panel8_u16(tbl, slots_u16.add(slot_cur), cnt);
                    slot_cur += cnt;
                    acc0 = _mm256_add_epi64(acc0, p0);
                    acc1 = _mm256_add_epi64(acc1, p1);
                    let sh = pl.shift_to_next() as i32;
                    if sh > 0 {
                        let sv = _mm_cvtsi32_si128(sh);
                        acc0 = _mm256_sll_epi64(acc0, sv);
                        acc1 = _mm256_sll_epi64(acc1, sv);
                    }
                }
            } else {
                for pi in 0..p_cnt {
                    let pl = *planes.add(p_start + pi);
                    let tbl_sp = tbl.add((pl.sub_panel() * T4_SUBPANEL_SLOTS) << 1);
                    let cnt = pl.slot_count();
                    let (p0, p1) = sum_plane_slots_panel8_u16(tbl_sp, slots_u16.add(slot_cur), cnt);
                    slot_cur += cnt;
                    acc0 = _mm256_add_epi64(acc0, p0);
                    acc1 = _mm256_add_epi64(acc1, p1);
                    let sh = pl.shift_to_next() as i32;
                    if sh > 0 {
                        let sv = _mm_cvtsi32_si128(sh);
                        acc0 = _mm256_sll_epi64(acc0, sv);
                        acc1 = _mm256_sll_epi64(acc1, sv);
                    }
                }
            }
        } else {
            for pi in 0..p_cnt {
                let pl = *planes.add(p_start + pi);
                let tbl_sp = if single_subpanel {
                    tbl
                } else {
                    tbl.add((pl.sub_panel() * T4_SUBPANEL_SLOTS) << 1)
                };
                let cnt = pl.slot_count();
                let (p0, p1) = sum_plane_slots_panel8_u32(tbl_sp, slots_u32.add(slot_cur), cnt);
                slot_cur += cnt;
                acc0 = _mm256_add_epi64(acc0, p0);
                acc1 = _mm256_add_epi64(acc1, p1);
                let sh = pl.shift_to_next() as i32;
                if sh > 0 {
                    let sv = _mm_cvtsi32_si128(sh);
                    acc0 = _mm256_sll_epi64(acc0, sv);
                    acc1 = _mm256_sll_epi64(acc1, sv);
                }
            }
        }
        let mut lanes = [0i64; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc0);
        _mm256_storeu_si256((lanes.as_mut_ptr() as *mut __m256i).add(1), acc1);
        for p in 0..8 {
            let v = lanes[p];
            out8[p] = if v == 0 {
                0x0000
            } else {
                let sc = (crow.e_min as u32) + (s_mins[p] as u32);
                round_scaled_u64_to_bf16(abs_i64_to_u64(v), if v < 0 { -1 } else { 1 }, sc)
            };
        }
    } else {
        // Mixed or dual Fast128 path: independent Fast64 vs Fast128 per 4-drive half!
        let mut acc0_64 = _mm256_setzero_si256();
        let mut acc1_64 = _mm256_setzero_si256();
        let mut acc0_lo = _mm256_setzero_si256();
        let mut acc0_hi = _mm256_setzero_si256();
        let mut acc1_lo = _mm256_setzero_si256();
        let mut acc1_hi = _mm256_setzero_si256();

        for pi in 0..p_cnt {
            let pl = *planes.add(p_start + pi);
            let tbl_sp = if single_subpanel {
                tbl
            } else {
                tbl.add((pl.sub_panel() * T4_SUBPANEL_SLOTS) << 1)
            };
            let cnt = pl.slot_count();
            let (p0, p1) = if is_u16 {
                sum_plane_slots_panel8_u16(tbl_sp, slots_u16.add(slot_cur), cnt)
            } else {
                sum_plane_slots_panel8_u32(tbl_sp, slots_u32.add(slot_cur), cnt)
            };
            slot_cur += cnt;

            let sh = pl.shift_to_next();
            if fast64_lo {
                acc0_64 = _mm256_add_epi64(acc0_64, p0);
                if sh > 0 {
                    acc0_64 = _mm256_sll_epi64(acc0_64, _mm_cvtsi32_si128(sh as i32));
                }
            } else {
                avx2_i128_add_i64_and_shl(&mut acc0_lo, &mut acc0_hi, p0, sh);
            }

            if fast64_hi {
                acc1_64 = _mm256_add_epi64(acc1_64, p1);
                if sh > 0 {
                    acc1_64 = _mm256_sll_epi64(acc1_64, _mm_cvtsi32_si128(sh as i32));
                }
            } else {
                avx2_i128_add_i64_and_shl(&mut acc1_lo, &mut acc1_hi, p1, sh);
            }
        }

        if fast64_lo {
            let mut lanes0 = [0i64; 4];
            _mm256_storeu_si256(lanes0.as_mut_ptr() as *mut __m256i, acc0_64);
            for p in 0..4 {
                let v = lanes0[p];
                out8[p] = if v == 0 {
                    0x0000
                } else {
                    let sc = (crow.e_min as u32) + (s_mins[p] as u32);
                    round_scaled_u64_to_bf16(abs_i64_to_u64(v), if v < 0 { -1 } else { 1 }, sc)
                };
            }
        } else {
            let mut lo0 = [0u64; 4];
            let mut hi0 = [0i64; 4];
            _mm256_storeu_si256(lo0.as_mut_ptr() as *mut __m256i, acc0_lo);
            _mm256_storeu_si256(hi0.as_mut_ptr() as *mut __m256i, acc0_hi);
            for p in 0..4 {
                let sc = (crow.e_min as u32) + (s_mins[p] as u32);
                out8[p] = round_scaled_i128_to_bf16(lo0[p], hi0[p], sc);
            }
        }

        if fast64_hi {
            let mut lanes1 = [0i64; 4];
            _mm256_storeu_si256(lanes1.as_mut_ptr() as *mut __m256i, acc1_64);
            for p in 0..4 {
                let v = lanes1[p];
                out8[4 + p] = if v == 0 {
                    0x0000
                } else {
                    let sc = (crow.e_min as u32) + (s_mins[4 + p] as u32);
                    round_scaled_u64_to_bf16(abs_i64_to_u64(v), if v < 0 { -1 } else { 1 }, sc)
                };
            }
        } else {
            let mut lo1 = [0u64; 4];
            let mut hi1 = [0i64; 4];
            _mm256_storeu_si256(lo1.as_mut_ptr() as *mut __m256i, acc1_lo);
            _mm256_storeu_si256(hi1.as_mut_ptr() as *mut __m256i, acc1_hi);
            for p in 0..4 {
                let sc = (crow.e_min as u32) + (s_mins[4 + p] as u32);
                out8[4 + p] = round_scaled_i128_to_bf16(lo1[p], hi1[p], sc);
            }
        }
    }
}

/* ---------------- Multi-Threaded Lock-Free Work-Stealing Super-Panel CPU Execution ---------------- */

const MAX_SUPER_PANELS: usize = 4; // up to 4 panels of 8 drives (32 drives per DRAM weight-plan pass)

#[derive(Clone, Copy)]
struct PanelDesc {
    drive_indices: [u32; 8],
    valid_drives: u8, // 1..=8
    width_lanes: u8,  // 4 or 8
    max_mag_bits_lo4: u32,
    max_mag_bits_hi4: u32,
    s_mins: [u16; 8],
    table_ptr: *const i64,
}

struct ExecSuperCtx {
    plan: *const T4Plan,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    num_panels: usize,
    chunk_rows: u32,
    next_row: AtomicU32,
    panels: [PanelDesc; MAX_SUPER_PANELS],
}

#[inline(always)]
unsafe fn maybe_apply_bias(val: u16, bank_bias: *const u16, local_r: usize) -> u16 {
    if bank_bias.is_null() {
        val
    } else {
        add_bf16_bias_rne(val, *bank_bias.add(local_r))
    }
}

unsafe extern "C" fn exec_super_panel_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const ExecSuperCtx);
    let plan = &*ctx.plan;
    let total = plan.total_rows;
    let chunk = ctx.chunk_rows;
    let is_u16 = plan.slots_is_u16 != 0;
    let single_subpanel = plan.num_blocks4 <= T4_SUBPANEL_BLOCKS4;
    let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);

    loop {
        let tile_start = ctx.next_row.fetch_add(chunk, Ordering::Relaxed);
        if tile_start >= total {
            break;
        }
        let tile_end = (tile_start + chunk).min(total);

        // Keep one 8-drive T4 panel hot in private L2 across the entire stolen row tile!
        for pi in 0..ctx.num_panels {
            let pd = &ctx.panels[pi];
            for (b_idx, bank) in banks.iter().enumerate() {
                let b_start = bank.row_start;
                let b_end = b_start + bank.num_rows;
                let seg_start = tile_start.max(b_start);
                let seg_end = tile_end.min(b_end);
                if seg_start >= seg_end {
                    continue;
                }
                let m_rows = bank.num_rows as usize;
                let bank_out = *ctx.bank_outputs.add(b_idx);
                let bank_bias = if ctx.bank_biases.is_null() {
                    ptr::null()
                } else {
                    *ctx.bank_biases.add(b_idx)
                };

                for gr in seg_start..seg_end {
                    let local_r = (gr - b_start) as usize;
                    let crow = &*plan.rows.add(gr as usize);

                    if crow.item_count == 0 {
                        let z = maybe_apply_bias(0x0000, bank_bias, local_r);
                        for p in 0..(pd.valid_drives as usize) {
                            let d = pd.drive_indices[p] as usize;
                            *bank_out.add(d * m_rows + local_r) = z;
                        }
                        continue;
                    }

                    #[cfg(target_arch = "x86_64")]
                    {
                        let row_extra = (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 2;
                        let fast64_lo = (pd.max_mag_bits_lo4 + row_extra) <= 62;

                        if pd.width_lanes == 8 {
                            let fast64_hi = (pd.max_mag_bits_hi4 + row_extra) <= 62;
                            let mut out8 = [0u16; 8];
                            fold_row_panel8_avx2(
                                crow,
                                plan.csd_planes,
                                plan.csd_slots_u16,
                                plan.csd_slots_u32,
                                is_u16,
                                single_subpanel,
                                fast64_lo,
                                fast64_hi,
                                pd.table_ptr,
                                &pd.s_mins,
                                &mut out8,
                            );
                            for p in 0..(pd.valid_drives as usize) {
                                let d = pd.drive_indices[p] as usize;
                                *bank_out.add(d * m_rows + local_r) =
                                    maybe_apply_bias(out8[p], bank_bias, local_r);
                            }
                        } else {
                            let s4 = [pd.s_mins[0], pd.s_mins[1], pd.s_mins[2], pd.s_mins[3]];
                            let mut out4 = [0u16; 4];
                            fold_row_panel4_avx2(
                                crow,
                                plan.csd_planes,
                                plan.csd_slots_u16,
                                plan.csd_slots_u32,
                                is_u16,
                                single_subpanel,
                                fast64_lo,
                                pd.table_ptr,
                                &s4,
                                &mut out4,
                            );
                            for p in 0..(pd.valid_drives as usize) {
                                let d = pd.drive_indices[p] as usize;
                                *bank_out.add(d * m_rows + local_r) =
                                    maybe_apply_bias(out4[p], bank_bias, local_r);
                            }
                        }
                    }

                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let _ = (is_u16, single_subpanel);
                    }
                }
            }
        }
    }
}

struct ExecSingleDriveCtx {
    plan: *const T4Plan,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    drive_idx: usize,
    s_min: u16,
    mag_bits: u32,
    fast_source_valid: bool,
    fast_plane_i64: bool,
    chunk_rows: u32,
    next_row: AtomicU32,
    t4_i64: *const i64,
    t4_big: *const Big576,
}

unsafe extern "C" fn exec_single_drive_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const ExecSingleDriveCtx);
    let plan = &*ctx.plan;
    let total = plan.total_rows;
    let chunk = ctx.chunk_rows;
    let is_u16 = plan.slots_is_u16 != 0;
    let single_subpanel = plan.num_blocks4 <= T4_SUBPANEL_BLOCKS4;
    let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);

    loop {
        let r_begin = ctx.next_row.fetch_add(chunk, Ordering::Relaxed);
        if r_begin >= total {
            break;
        }
        let r_end = (r_begin + chunk).min(total);

        for (b_idx, bank) in banks.iter().enumerate() {
            let b_start = bank.row_start;
            let b_end = b_start + bank.num_rows;
            let seg_start = r_begin.max(b_start);
            let seg_end = r_end.min(b_end);
            if seg_start >= seg_end {
                continue;
            }
            let m_rows = bank.num_rows as usize;
            let out_ptr = (*ctx.bank_outputs.add(b_idx)).add(ctx.drive_idx * m_rows);
            let bank_bias = if ctx.bank_biases.is_null() {
                ptr::null()
            } else {
                *ctx.bank_biases.add(b_idx)
            };

            for gr in seg_start..seg_end {
                let local_r = (gr - b_start) as usize;
                let crow = &*plan.rows.add(gr as usize);
                if crow.item_count == 0 {
                    *out_ptr.add(local_r) = maybe_apply_bias(0x0000, bank_bias, local_r);
                    continue;
                }
                let req_bits =
                    ctx.mag_bits + (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 2;
                let bf16 = if ctx.fast_source_valid && req_bits <= 62 {
                    fold_row_1drive_fast64(
                        crow,
                        plan.csd_planes,
                        plan.csd_slots_u16,
                        plan.csd_slots_u32,
                        is_u16,
                        single_subpanel,
                        ctx.t4_i64,
                        ctx.s_min,
                    )
                } else if ctx.fast_source_valid && req_bits <= 126 {
                    fold_row_1drive_fast128(
                        crow,
                        plan.csd_planes,
                        plan.csd_slots_u16,
                        plan.csd_slots_u32,
                        is_u16,
                        single_subpanel,
                        ctx.fast_plane_i64,
                        ctx.t4_i64,
                        ctx.s_min,
                    )
                } else {
                    fold_row_1drive_full576(
                        crow,
                        plan.csd_planes,
                        plan.csd_slots_u16,
                        plan.csd_slots_u32,
                        is_u16,
                        ctx.t4_big,
                        ctx.s_min,
                    )
                };
                *out_ptr.add(local_r) = maybe_apply_bias(bf16, bank_bias, local_r);
            }
        }
    }
}

unsafe fn accumulate_exact_counters(
    plan: &T4Plan,
    num_drives: usize,
    drv_all_zero: *const u8,
    drv_mag_bits: *const u32,
    drv_fast_valid: *const u8,
    total_nz_words: u64,
    counters: *mut T4Counters,
) {
    if counters.is_null() {
        return;
    }
    let c = &mut *counters;
    let cols = plan.columns as u64;
    let nb4 = plan.num_blocks4 as u64;
    c.input_words_decoded += cols * (num_drives as u64);
    c.input_nonzero_words += total_nz_words;

    let mut active_drives = 0u64;
    for d in 0..num_drives {
        if *drv_all_zero.add(d) == 0 && plan.has_nonempty_row != 0 {
            active_drives += 1;
        }
    }
    c.shared_precompute_additions += active_drives * nb4 * 36u64;

    if active_drives == 0 {
        return;
    }

    let mut per_drive_reads = 0u64;
    let mut per_drive_slot_adds = 0u64;
    let mut per_drive_fold_adds = 0u64;
    let mut per_drive_shifts = 0u64;

    for r in 0..(plan.total_rows as usize) {
        let crow = &*plan.rows.add(r);
        if crow.item_count == 0 {
            continue;
        }
        let p_start = crow.item_start as usize;
        let mut nonempty_items = 0u64;
        for pi in 0..(crow.item_count as usize) {
            let pl = *plan.csd_planes.add(p_start + pi);
            let scnt = pl.slot_count() as u64;
            if scnt > 0 {
                nonempty_items += 1;
                per_drive_reads += scnt;
                if scnt > 1 {
                    per_drive_slot_adds += scnt - 1;
                }
            }
            if pl.shift_to_next() > 0 {
                per_drive_shifts += 1;
            }
        }
        if nonempty_items > 1 {
            per_drive_fold_adds += nonempty_items - 1;
        }
        let row_extra = (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 2;
        for d in 0..num_drives {
            if *drv_all_zero.add(d) != 0 {
                continue;
            }
            let fv = *drv_fast_valid.add(d) != 0;
            let req = *drv_mag_bits.add(d) + row_extra;
            if fv && req <= 62 {
                c.rows_fast64 += 1;
            } else if fv && req <= 126 {
                c.rows_fast128 += 1;
            } else {
                c.rows_full576 += 1;
            }
        }
    }

    c.table_reads += per_drive_reads * active_drives;
    c.plane_slot_additions += per_drive_slot_adds * active_drives;
    c.plane_fold_additions += per_drive_fold_adds * active_drives;
    c.horner_shifts += per_drive_shifts * active_drives;
}

pub unsafe fn t4_execute_cpu_impl(
    plan_ptr: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    t4_execute_cpu_ex_impl(
        plan_ptr,
        num_drives,
        drives_row_major,
        bank_outputs,
        ptr::null(),
        num_threads,
        false,
        par_fn,
        pool_ctx,
        counters,
    )
}

#[inline(always)]
unsafe fn fill_zero_drive_outputs(
    plan: &T4Plan,
    drive_idx: usize,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
) {
    for b in 0..(plan.num_banks as usize) {
        let m = (*plan.banks.add(b)).num_rows as usize;
        let out_ptr = (*bank_outputs.add(b)).add(drive_idx * m);
        let bias_ptr = if bank_biases.is_null() {
            ptr::null()
        } else {
            *bank_biases.add(b)
        };
        if bias_ptr.is_null() {
            ptr::write_bytes(out_ptr, 0, m);
        } else {
            for r in 0..m {
                *out_ptr.add(r) = add_bf16_bias_rne(0x0000, *bias_ptr.add(r));
            }
        }
    }
}

pub unsafe fn t4_execute_cpu_ex_impl(
    plan_ptr: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    force_scalar: bool,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    if plan_ptr.is_null() || drives_row_major.is_null() || bank_outputs.is_null() || num_drives == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let plan = &*plan_ptr;
    if plan.has_affine_bias != 0 && !bank_biases.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let input_cols = plan.columns as usize;
    let eff_cols = plan.eff_columns as usize;
    let nb4 = plan.num_blocks4 as usize;
    let nd = num_drives as usize;

    for b in 0..(plan.num_banks as usize) {
        if (*plan.banks.add(b)).num_rows > 0 && (*bank_outputs.add(b)).is_null() {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    let drv_s_min = c_alloc_uninit::<u16>(nd);
    let drv_mag_bits = c_alloc_uninit::<u32>(nd);
    let drv_all_zero = c_alloc_uninit::<u8>(nd);
    let drv_fast_valid = c_alloc_uninit::<u8>(nd);
    let fast_drives = c_alloc_uninit::<u32>(nd);
    let wide_drives = c_alloc_uninit::<u32>(nd);

    let free_meta = || {
        c_free(drv_s_min);
        c_free(drv_mag_bits);
        c_free(drv_all_zero);
        c_free(drv_fast_valid);
        c_free(fast_drives);
        c_free(wide_drives);
    };

    if drv_s_min.is_null()
        || drv_mag_bits.is_null()
        || drv_all_zero.is_null()
        || drv_fast_valid.is_null()
        || fast_drives.is_null()
        || wide_drives.is_null()
    {
        free_meta();
        return T4_ERR_ALLOCATION_FAILED;
    }

    let sub_cols = plan.eff_columns.min(T4_SUBPANEL_BLOCKS4 * 4);
    let plane_headroom = ceil_log2_u32(sub_cols + 4);
    let mut total_nz_words = 0u64;
    let mut fast_count = 0usize;
    let mut wide_count = 0usize;

    for d in 0..nd {
        let in_row = drives_row_major.add(d * input_cols);
        let mut s_min: u16 = 0xFFFF;
        let mut s_max_top: u32 = 0;
        let mut nz_cnt: u64 = 0;
        let mut caller_nz_cnt: u64 = 0;
        for j in 0..eff_cols {
            let w = if j < input_cols {
                *in_row.add(j)
            } else {
                0x3F80u16
            };
            let e = ((w >> 7) & 0xFF) as u32;
            if e == 255 {
                free_meta();
                return T4_ERR_NONFINITE;
            }
            let f = (w & 0x7F) as u32;
            let mant = if e == 0 { f } else { 128 + f };
            if mant != 0 {
                nz_cnt += 1;
                if j < input_cols {
                    caller_nz_cnt += 1;
                }
                let tz = mant.trailing_zeros();
                let odd = mant >> tz;
                let sh = ((if e == 0 { 0 } else { e - 1 }) + tz) as u16;
                if sh < s_min {
                    s_min = sh;
                }
                let top = (sh as u32) + (32 - odd.leading_zeros());
                if top > s_max_top {
                    s_max_top = top;
                }
            }
        }
        if nz_cnt == 0 {
            *drv_s_min.add(d) = 0;
            *drv_mag_bits.add(d) = 0;
            *drv_all_zero.add(d) = 1;
            *drv_fast_valid.add(d) = 1;
        } else {
            total_nz_words += caller_nz_cnt;
            let mb = s_max_top - (s_min as u32);
            let fv = mb <= 59;
            let pok = fv
                && (mb + plane_headroom) <= 62
                && (mb + plan.max_nonempty_row_extra) <= 126;
            *drv_s_min.add(d) = s_min;
            *drv_mag_bits.add(d) = mb;
            *drv_all_zero.add(d) = 0;
            *drv_fast_valid.add(d) = if fv { 1 } else { 0 };
            if pok {
                *fast_drives.add(fast_count) = d as u32;
                fast_count += 1;
            } else {
                *wide_drives.add(wide_count) = d as u32;
                wide_count += 1;
            }
        }
    }

    if !counters.is_null() {
        accumulate_exact_counters(
            plan,
            nd,
            drv_all_zero,
            drv_mag_bits,
            drv_fast_valid,
            total_nz_words,
            counters,
        );
    }

    if plan.has_nonempty_row == 0 || (fast_count == 0 && wide_count == 0) {
        for d in 0..nd {
            fill_zero_drive_outputs(plan, d, bank_outputs, bank_biases);
        }
        free_meta();
        return T4_OK;
    }

    for d in 0..nd {
        if *drv_all_zero.add(d) != 0 {
            fill_zero_drive_outputs(plan, d, bank_outputs, bank_biases);
        }
    }

    let tasks = if par_fn.is_some() && num_threads > 1 && plan.total_rows >= 16 {
        num_threads.min(plan.total_rows / 4).max(1)
    } else {
        1
    };
    let steal_chunk_rows = if tasks > 1 {
        (plan.total_rows / (tasks * 4)).clamp(4, 32)
    } else {
        plan.total_rows.max(1)
    };

    // Partitioned Fast AVX2 Super-Panel Path: runs all `fast_drives` (`panel_ok == true`)
    // at full 4/8-drive AVX2 SIMD speed even when `wide_drives` contains extreme >126-bit outliers!
    if cpu_has_avx2() && !force_scalar && fast_count >= 2 {
        let max_panels = if nb4 > 1280 {
            1usize
        } else if nb4 > 384 {
            2usize
        } else {
            MAX_SUPER_PANELS
        };
        let super_drives = max_panels * 8;
        let Some(x_col_buf) = AlignedI64Buf::new(eff_cols * 8) else {
            free_meta();
            return T4_ERR_ALLOCATION_FAILED;
        };
        let Some(t4_super_buf) = AlignedI64Buf::new(max_panels * nb4 * 81 * 8) else {
            free_meta();
            return T4_ERR_ALLOCATION_FAILED;
        };

        let mut f_super = 0usize;
        while f_super < fast_count {
            let sub_end = (f_super + super_drives).min(fast_count);
            let mut f_cur = f_super;
            let mut num_panels = 0usize;
            let mut panels = [PanelDesc {
                drive_indices: [0u32; 8],
                valid_drives: 0,
                width_lanes: 0,
                max_mag_bits_lo4: 0,
                max_mag_bits_hi4: 0,
                s_mins: [0u16; 8],
                table_ptr: ptr::null(),
            }; MAX_SUPER_PANELS];

            while f_cur < sub_end {
                let rem = sub_end - f_cur;
                let valid = rem.min(8);
                let width = if valid <= 4 { 4usize } else { 8usize };
                let tbl_ptr = t4_super_buf.ptr.add(num_panels * nb4 * 81 * 8);

                ptr::write_bytes(x_col_buf.ptr, 0, eff_cols * width);
                let mut drv_ids = [0u32; 8];
                let mut s_mins = [0u16; 8];
                let mut max_lo4 = 0u32;
                let mut max_hi4 = 0u32;

                for p in 0..valid {
                    let d = *fast_drives.add(f_cur + p) as usize;
                    drv_ids[p] = d as u32;
                    s_mins[p] = *drv_s_min.add(d);
                    let mb = *drv_mag_bits.add(d);
                    if p < 4 {
                        if mb > max_lo4 {
                            max_lo4 = mb;
                        }
                    } else if mb > max_hi4 {
                        max_hi4 = mb;
                    }
                    let sm = s_mins[p] as u32;
                    let in_row = drives_row_major.add(d * input_cols);
                    for j in 0..eff_cols {
                        let w = if j < input_cols {
                            *in_row.add(j)
                        } else {
                            0x3F80u16
                        };
                        let e = ((w >> 7) & 0xFF) as u32;
                        let f = (w & 0x7F) as u32;
                        let mant = if e == 0 { f } else { 128 + f };
                        if mant != 0 {
                            let tz = mant.trailing_zeros();
                            let odd = (mant >> tz) as u64;
                            let sh = (if e == 0 { 0 } else { e - 1 }) + tz;
                            let mag = (odd << (sh - sm)) as i64;
                            *x_col_buf.ptr.add(j * width + p) =
                                if (w & 0x8000) != 0 { -mag } else { mag };
                        }
                    }
                }

                #[cfg(target_arch = "x86_64")]
                {
                    if width == 8 {
                        build_t4_panel8_avx2(x_col_buf.ptr, eff_cols, nb4, tbl_ptr);
                    } else {
                        build_t4_panel4_avx2(x_col_buf.ptr, eff_cols, nb4, tbl_ptr);
                    }
                }

                panels[num_panels] = PanelDesc {
                    drive_indices: drv_ids,
                    valid_drives: valid as u8,
                    width_lanes: width as u8,
                    max_mag_bits_lo4: max_lo4,
                    max_mag_bits_hi4: max_hi4,
                    s_mins,
                    table_ptr: tbl_ptr,
                };
                num_panels += 1;
                f_cur += valid;
            }

            let mut sctx = ExecSuperCtx {
                plan: plan_ptr,
                bank_outputs,
                bank_biases,
                num_panels,
                chunk_rows: steal_chunk_rows,
                next_row: AtomicU32::new(0),
                panels,
            };

            if tasks > 1 {
                if let Some(pf) = par_fn {
                    pf(
                        pool_ctx,
                        tasks,
                        exec_super_panel_worker,
                        (&mut sctx as *mut ExecSuperCtx) as *mut u8,
                    );
                }
            } else {
                exec_super_panel_worker(0, 1, (&mut sctx as *mut ExecSuperCtx) as *mut u8);
            }

            f_super = sub_end;
        }
    } else {
        for i in 0..fast_count {
            *wide_drives.add(wide_count) = *fast_drives.add(i);
            wide_count += 1;
        }
    }

    if wide_count > 0 {
        let mut x_i64: *mut i64 = ptr::null_mut();
        let mut t4_i64: *mut i64 = ptr::null_mut();
        let mut x_big: *mut Big576 = ptr::null_mut();
        let mut t4_big: *mut Big576 = ptr::null_mut();

        for wi in 0..wide_count {
            let d = *wide_drives.add(wi) as usize;
            let s_min = *drv_s_min.add(d);
            let mb = *drv_mag_bits.add(d);
            let fv = *drv_fast_valid.add(d) != 0;
            let needs_narrow = fv && (mb + plan.min_nonempty_row_extra) <= 126;
            let needs_wide = (!fv) || (mb + plan.max_nonempty_row_extra) > 126;
            let in_row = drives_row_major.add(d * input_cols);

            if needs_narrow {
                if x_i64.is_null() {
                    x_i64 = c_alloc_uninit::<i64>(eff_cols);
                    t4_i64 = c_alloc_uninit::<i64>(nb4 * 81);
                    if x_i64.is_null() || t4_i64.is_null() {
                        c_free(x_i64);
                        c_free(t4_i64);
                        c_free(x_big);
                        c_free(t4_big);
                        free_meta();
                        return T4_ERR_ALLOCATION_FAILED;
                    }
                }
                for j in 0..eff_cols {
                    let w = if j < input_cols {
                        *in_row.add(j)
                    } else {
                        0x3F80u16
                    };
                    let (sgn, odd, sh) = bf16_decode(w).unwrap_or((0, 0, 0));
                    if sgn == 0 {
                        *x_i64.add(j) = 0;
                    } else {
                        let mag = ((odd as u64) << ((sh - s_min) as u32)) as i64;
                        *x_i64.add(j) = if sgn < 0 { -mag } else { mag };
                    }
                }
                build_t4_table_1drive_i64(x_i64, eff_cols, nb4, t4_i64);
            }

            if needs_wide {
                if x_big.is_null() {
                    x_big = c_alloc_zeroed::<Big576>(eff_cols);
                    t4_big = c_alloc_zeroed::<Big576>(nb4 * 81);
                    if x_big.is_null() || t4_big.is_null() {
                        c_free(x_i64);
                        c_free(t4_i64);
                        c_free(x_big);
                        c_free(t4_big);
                        free_meta();
                        return T4_ERR_ALLOCATION_FAILED;
                    }
                }
                for j in 0..eff_cols {
                    let w = if j < input_cols {
                        *in_row.add(j)
                    } else {
                        0x3F80u16
                    };
                    let (sgn, odd, sh) = bf16_decode(w).unwrap_or((0, 0, 0));
                    if sgn == 0 {
                        *x_big.add(j) = Big576::zero();
                    } else {
                        let base = Big576::from_u64(odd as u64, sgn);
                        *x_big.add(j) = base.shl((sh - s_min) as u32);
                    }
                }
                build_t4_table_big576(x_big, eff_cols, nb4, t4_big);
            }

            let mut dctx = ExecSingleDriveCtx {
                plan: plan_ptr,
                bank_outputs,
                bank_biases,
                drive_idx: d,
                s_min,
                mag_bits: mb,
                fast_source_valid: fv,
                fast_plane_i64: (mb + plane_headroom) <= 62,
                chunk_rows: steal_chunk_rows,
                next_row: AtomicU32::new(0),
                t4_i64,
                t4_big,
            };

            if tasks > 1 {
                if let Some(pf) = par_fn {
                    pf(
                        pool_ctx,
                        tasks,
                        exec_single_drive_worker,
                        (&mut dctx as *mut ExecSingleDriveCtx) as *mut u8,
                    );
                }
            } else {
                exec_single_drive_worker(0, 1, (&mut dctx as *mut ExecSingleDriveCtx) as *mut u8);
            }
        }

        c_free(x_i64);
        c_free(t4_i64);
        c_free(x_big);
        c_free(t4_big);
    }

    free_meta();
    T4_OK
}

/* =========================================================================
 * Lossless Infinite-Precision Dyadic Accumulator API (`Z * 2^-266`, 9-Limb Two's-Complement `i576`)
 * ========================================================================= */

#[inline(always)]
pub fn big576_to_tc576(val: &Big576) -> [u64; T4_OUT_LIMBS] {
    if val.sign == 0 || val.is_zero() {
        return [0u64; T4_OUT_LIMBS];
    }
    if val.sign > 0 {
        val.limb
    } else {
        let mut tc = [0u64; T4_OUT_LIMBS];
        let mut carry = 1u64;
        for i in 0..T4_OUT_LIMBS {
            let inv = !val.limb[i];
            let (s, c) = inv.overflowing_add(carry);
            tc[i] = s;
            carry = c as u64;
        }
        tc
    }
}

#[inline(always)]
pub fn tc576_to_big576(tc: &[u64; T4_OUT_LIMBS]) -> Big576 {
    let is_neg = ((tc[T4_OUT_LIMBS - 1] >> 63) & 1) != 0;
    if !is_neg {
        let mut limb = [0u64; T4_OUT_LIMBS];
        let mut nz = false;
        for i in 0..T4_OUT_LIMBS {
            limb[i] = tc[i];
            if tc[i] != 0 {
                nz = true;
            }
        }
        Big576 {
            limb,
            sign: if nz { 1 } else { 0 },
        }
    } else {
        let mut limb = [0u64; T4_OUT_LIMBS];
        let mut carry = 1u64;
        let mut nz = false;
        for i in 0..T4_OUT_LIMBS {
            let inv = !tc[i];
            let (s, c) = inv.overflowing_add(carry);
            limb[i] = s;
            carry = c as u64;
            if s != 0 {
                nz = true;
            }
        }
        Big576 {
            limb,
            sign: if nz { -1 } else { 0 },
        }
    }
}

#[inline(always)]
pub fn tc576_add_assign(dst: &mut [u64; T4_OUT_LIMBS], src: &[u64; T4_OUT_LIMBS]) {
    let mut carry = 0u64;
    for i in 0..T4_OUT_LIMBS {
        let (s1, c1) = dst[i].overflowing_add(src[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        dst[i] = s2;
        carry = (c1 as u64) + (c2 as u64);
    }
}

#[inline(always)]
fn tc576_from_scaled_i128(val: i128, scale_shift: u32) -> [u64; T4_OUT_LIMBS] {
    if val == 0 {
        return [0u64; T4_OUT_LIMBS];
    }
    let sgn = if val < 0 { -1 } else { 1 };
    let u_abs = if val < 0 {
        (0u128).wrapping_sub(val as u128)
    } else {
        val as u128
    };
    let mut b = Big576::zero();
    b.limb[0] = u_abs as u64;
    b.limb[1] = (u_abs >> 64) as u64;
    b.sign = sgn;
    let shifted = b.shl(scale_shift);
    big576_to_tc576(&shifted)
}

unsafe fn fold_row_1drive_exact_tc576(
    crow: &CompiledRow,
    planes: *const CsdPlane,
    slots_u16: *const u16,
    slots_u32: *const u32,
    is_u16: bool,
    single_subpanel: bool,
    fast_source_valid: bool,
    fast_plane_i64: bool,
    mag_bits: u32,
    t4_i64: *const i64,
    t4_big: *const Big576,
    s_min: u16,
) -> [u64; T4_OUT_LIMBS] {
    if crow.item_count == 0 {
        return [0u64; T4_OUT_LIMBS];
    }
    let req_bits = mag_bits + (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 2;
    let sc = (crow.e_min as u32) + (s_min as u32);
    let p_start = crow.item_start as usize;
    let p_cnt = crow.item_count as usize;
    let mut slot_cur = crow.slot_base as usize;

    if fast_source_valid && req_bits <= 62 {
        let mut acc: i64 = 0;
        for pi in 0..p_cnt {
            let pl = *planes.add(p_start + pi);
            let t4_sp = if single_subpanel {
                t4_i64
            } else {
                t4_i64.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
            };
            let cnt = pl.slot_count();
            let mut psum = 0i64;
            if is_u16 {
                let sl = slots_u16.add(slot_cur);
                for k in 0..cnt {
                    psum += *t4_sp.add(*sl.add(k) as usize);
                }
            } else {
                let sl = slots_u32.add(slot_cur);
                for k in 0..cnt {
                    psum += *t4_sp.add(*sl.add(k) as usize);
                }
            }
            slot_cur += cnt;
            acc = acc.wrapping_add(psum);
            let sh = pl.shift_to_next();
            if sh > 0 {
                acc = ((acc as u64) << sh) as i64;
            }
        }
        tc576_from_scaled_i128(acc as i128, sc)
    } else if fast_source_valid && req_bits <= 126 {
        let mut acc: i128 = 0;
        for pi in 0..p_cnt {
            let pl = *planes.add(p_start + pi);
            let t4_sp = if single_subpanel {
                t4_i64
            } else {
                t4_i64.add(pl.sub_panel() * T4_SUBPANEL_SLOTS)
            };
            let cnt = pl.slot_count();
            let psum: i128 = if fast_plane_i64 {
                let mut s = 0i64;
                if is_u16 {
                    let sl = slots_u16.add(slot_cur);
                    for k in 0..cnt {
                        s += *t4_sp.add(*sl.add(k) as usize);
                    }
                } else {
                    let sl = slots_u32.add(slot_cur);
                    for k in 0..cnt {
                        s += *t4_sp.add(*sl.add(k) as usize);
                    }
                }
                s as i128
            } else if is_u16 {
                let sl = slots_u16.add(slot_cur);
                let mut s = 0i128;
                for k in 0..cnt {
                    s += (*t4_sp.add(*sl.add(k) as usize)) as i128;
                }
                s
            } else {
                let sl = slots_u32.add(slot_cur);
                let mut s = 0i128;
                for k in 0..cnt {
                    s += (*t4_sp.add(*sl.add(k) as usize)) as i128;
                }
                s
            };
            slot_cur += cnt;
            acc = acc.wrapping_add(psum);
            let sh = pl.shift_to_next();
            if sh > 0 {
                acc = ((acc as u128) << sh) as i128;
            }
        }
        tc576_from_scaled_i128(acc, sc)
    } else {
        let mut acc = Big576::zero();
        for pi in 0..p_cnt {
            let pl = *planes.add(p_start + pi);
            let t4_big_sp = t4_big.add(pl.sub_panel() * T4_SUBPANEL_SLOTS);
            let cnt = pl.slot_count();
            let mut psum = Big576::zero();
            if is_u16 {
                let sl = slots_u16.add(slot_cur);
                for k in 0..cnt {
                    psum.add_signed(&*t4_big_sp.add(*sl.add(k) as usize), 1);
                }
            } else {
                let sl = slots_u32.add(slot_cur);
                for k in 0..cnt {
                    psum.add_signed(&*t4_big_sp.add(*sl.add(k) as usize), 1);
                }
            }
            slot_cur += cnt;
            acc.add_signed(&psum, 1);
            let sh = pl.shift_to_next();
            if sh > 0 {
                acc = acc.shl(sh);
            }
        }
        let final_exact = acc.shl(sc);
        big576_to_tc576(&final_exact)
    }
}

struct ExecExactI576DriveCtx {
    plan: *const T4Plan,
    bank_acc_i576: *const *mut u64,
    accumulate: bool,
    drive_idx: usize,
    s_min: u16,
    mag_bits: u32,
    fast_source_valid: bool,
    fast_plane_i64: bool,
    chunk_rows: u32,
    next_row: AtomicU32,
    t4_i64: *const i64,
    t4_big: *const Big576,
}

unsafe extern "C" fn exec_exact_i576_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const ExecExactI576DriveCtx);
    let plan = &*ctx.plan;
    let total = plan.total_rows;
    let chunk = ctx.chunk_rows;
    let is_u16 = plan.slots_is_u16 != 0;
    let single_subpanel = plan.num_blocks4 <= T4_SUBPANEL_BLOCKS4;
    let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);

    loop {
        let r_begin = ctx.next_row.fetch_add(chunk, Ordering::Relaxed);
        if r_begin >= total {
            break;
        }
        let r_end = (r_begin + chunk).min(total);
        for (b_idx, bank) in banks.iter().enumerate() {
            let b_start = bank.row_start;
            let b_end = b_start + bank.num_rows;
            let seg_start = r_begin.max(b_start);
            let seg_end = r_end.min(b_end);
            if seg_start >= seg_end {
                continue;
            }
            let m_rows = bank.num_rows as usize;
            let acc_base = (*ctx.bank_acc_i576.add(b_idx))
                .add((ctx.drive_idx * m_rows) * T4_OUT_LIMBS);
            for gr in seg_start..seg_end {
                let local_r = (gr - b_start) as usize;
                let crow = &*plan.rows.add(gr as usize);
                let row_tc = fold_row_1drive_exact_tc576(
                    crow,
                    plan.csd_planes,
                    plan.csd_slots_u16,
                    plan.csd_slots_u32,
                    is_u16,
                    single_subpanel,
                    ctx.fast_source_valid,
                    ctx.fast_plane_i64,
                    ctx.mag_bits,
                    ctx.t4_i64,
                    ctx.t4_big,
                    ctx.s_min,
                );
                let dst = &mut *(acc_base.add(local_r * T4_OUT_LIMBS)
                    as *mut [u64; T4_OUT_LIMBS]);
                if ctx.accumulate {
                    tc576_add_assign(dst, &row_tc);
                } else {
                    *dst = row_tc;
                }
            }
        }
    }
}

pub unsafe fn t4_execute_exact_i576_impl(
    plan_ptr: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_acc_i576: *const *mut u64, // per bank: `[num_drives * bank_rows[b] * 9]` little-endian tc576 u64 limbs
    accumulate: bool,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    if plan_ptr.is_null()
        || drives_row_major.is_null()
        || bank_acc_i576.is_null()
        || num_drives == 0
    {
        return T4_ERR_BAD_ARGUMENT;
    }
    let plan = &*plan_ptr;
    let input_cols = plan.columns as usize;
    let eff_cols = plan.eff_columns as usize;
    let nb4 = plan.num_blocks4 as usize;
    let nd = num_drives as usize;

    for b in 0..(plan.num_banks as usize) {
        if (*plan.banks.add(b)).num_rows > 0 && (*bank_acc_i576.add(b)).is_null() {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    let drv_s_min = c_alloc_uninit::<u16>(nd);
    let drv_mag_bits = c_alloc_uninit::<u32>(nd);
    let drv_all_zero = c_alloc_uninit::<u8>(nd);
    let drv_fast_valid = c_alloc_uninit::<u8>(nd);
    if drv_s_min.is_null()
        || drv_mag_bits.is_null()
        || drv_all_zero.is_null()
        || drv_fast_valid.is_null()
    {
        c_free(drv_s_min);
        c_free(drv_mag_bits);
        c_free(drv_all_zero);
        c_free(drv_fast_valid);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let sub_cols = plan.eff_columns.min(T4_SUBPANEL_BLOCKS4 * 4);
    let plane_headroom = ceil_log2_u32(sub_cols + 4);
    let mut total_nz_words = 0u64;

    for d in 0..nd {
        let in_row = drives_row_major.add(d * input_cols);
        let mut s_min: u16 = 0xFFFF;
        let mut s_max_top: u32 = 0;
        let mut nz_cnt: u64 = 0;
        let mut caller_nz_cnt: u64 = 0;
        for j in 0..eff_cols {
            let w = if j < input_cols {
                *in_row.add(j)
            } else {
                0x3F80u16
            };
            let e = ((w >> 7) & 0xFF) as u32;
            if e == 255 {
                c_free(drv_s_min);
                c_free(drv_mag_bits);
                c_free(drv_all_zero);
                c_free(drv_fast_valid);
                return T4_ERR_NONFINITE;
            }
            let f = (w & 0x7F) as u32;
            let mant = if e == 0 { f } else { 128 + f };
            if mant != 0 {
                nz_cnt += 1;
                if j < input_cols {
                    caller_nz_cnt += 1;
                }
                let tz = mant.trailing_zeros();
                let odd = mant >> tz;
                let sh = ((if e == 0 { 0 } else { e - 1 }) + tz) as u16;
                if sh < s_min {
                    s_min = sh;
                }
                let top = (sh as u32) + (32 - odd.leading_zeros());
                if top > s_max_top {
                    s_max_top = top;
                }
            }
        }
        if nz_cnt == 0 {
            *drv_s_min.add(d) = 0;
            *drv_mag_bits.add(d) = 0;
            *drv_all_zero.add(d) = 1;
            *drv_fast_valid.add(d) = 1;
        } else {
            total_nz_words += caller_nz_cnt;
            let mb = s_max_top - (s_min as u32);
            *drv_s_min.add(d) = s_min;
            *drv_mag_bits.add(d) = mb;
            *drv_all_zero.add(d) = 0;
            *drv_fast_valid.add(d) = if mb <= 59 { 1 } else { 0 };
        }
    }

    if !counters.is_null() {
        accumulate_exact_counters(
            plan,
            nd,
            drv_all_zero,
            drv_mag_bits,
            drv_fast_valid,
            total_nz_words,
            counters,
        );
    }

    let tasks = if par_fn.is_some() && num_threads > 1 && plan.total_rows >= 16 {
        num_threads.min(plan.total_rows / 4).max(1)
    } else {
        1
    };
    let steal_chunk_rows = if tasks > 1 {
        (plan.total_rows / (tasks * 4)).clamp(4, 32)
    } else {
        plan.total_rows.max(1)
    };

    let mut x_i64: *mut i64 = ptr::null_mut();
    let mut t4_i64: *mut i64 = ptr::null_mut();
    let mut x_big: *mut Big576 = ptr::null_mut();
    let mut t4_big: *mut Big576 = ptr::null_mut();

    for d in 0..nd {
        if *drv_all_zero.add(d) != 0 || plan.has_nonempty_row == 0 {
            if !accumulate {
                for b in 0..(plan.num_banks as usize) {
                    let m = (*plan.banks.add(b)).num_rows as usize;
                    if m > 0 {
                        let out_ptr = (*bank_acc_i576.add(b)).add(d * m * T4_OUT_LIMBS);
                        ptr::write_bytes(out_ptr, 0, m * T4_OUT_LIMBS);
                    }
                }
            }
            continue;
        }

        let s_min = *drv_s_min.add(d);
        let mb = *drv_mag_bits.add(d);
        let fv = *drv_fast_valid.add(d) != 0;
        let needs_narrow = fv && (mb + plan.min_nonempty_row_extra) <= 126;
        let needs_wide = (!fv) || (mb + plan.max_nonempty_row_extra) > 126;
        let in_row = drives_row_major.add(d * input_cols);

        if needs_narrow {
            if x_i64.is_null() {
                x_i64 = c_alloc_uninit::<i64>(eff_cols);
                t4_i64 = c_alloc_uninit::<i64>(nb4 * 81);
                if x_i64.is_null() || t4_i64.is_null() {
                    c_free(x_i64);
                    c_free(t4_i64);
                    c_free(x_big);
                    c_free(t4_big);
                    c_free(drv_s_min);
                    c_free(drv_mag_bits);
                    c_free(drv_all_zero);
                    c_free(drv_fast_valid);
                    return T4_ERR_ALLOCATION_FAILED;
                }
            }
            for j in 0..eff_cols {
                let w = if j < input_cols {
                    *in_row.add(j)
                } else {
                    0x3F80u16
                };
                let (sgn, odd, sh) = bf16_decode(w).unwrap_or((0, 0, 0));
                if sgn == 0 {
                    *x_i64.add(j) = 0;
                } else {
                    let mag = ((odd as u64) << ((sh - s_min) as u32)) as i64;
                    *x_i64.add(j) = if sgn < 0 { -mag } else { mag };
                }
            }
            build_t4_table_1drive_i64(x_i64, eff_cols, nb4, t4_i64);
        }

        if needs_wide {
            if x_big.is_null() {
                x_big = c_alloc_zeroed::<Big576>(eff_cols);
                t4_big = c_alloc_zeroed::<Big576>(nb4 * 81);
                if x_big.is_null() || t4_big.is_null() {
                    c_free(x_i64);
                    c_free(t4_i64);
                    c_free(x_big);
                    c_free(t4_big);
                    c_free(drv_s_min);
                    c_free(drv_mag_bits);
                    c_free(drv_all_zero);
                    c_free(drv_fast_valid);
                    return T4_ERR_ALLOCATION_FAILED;
                }
            }
            for j in 0..eff_cols {
                let w = if j < input_cols {
                    *in_row.add(j)
                } else {
                    0x3F80u16
                };
                let (sgn, odd, sh) = bf16_decode(w).unwrap_or((0, 0, 0));
                if sgn == 0 {
                    *x_big.add(j) = Big576::zero();
                } else {
                    let base = Big576::from_u64(odd as u64, sgn);
                    *x_big.add(j) = base.shl((sh - s_min) as u32);
                }
            }
            build_t4_table_big576(x_big, eff_cols, nb4, t4_big);
        }

        let mut dctx = ExecExactI576DriveCtx {
            plan: plan_ptr,
            bank_acc_i576,
            accumulate,
            drive_idx: d,
            s_min,
            mag_bits: mb,
            fast_source_valid: fv,
            fast_plane_i64: (mb + plane_headroom) <= 62,
            chunk_rows: steal_chunk_rows,
            next_row: AtomicU32::new(0),
            t4_i64,
            t4_big,
        };

        if tasks > 1 {
            if let Some(pf) = par_fn {
                pf(
                    pool_ctx,
                    tasks,
                    exec_exact_i576_worker,
                    (&mut dctx as *mut ExecExactI576DriveCtx) as *mut u8,
                );
            }
        } else {
            exec_exact_i576_worker(0, 1, (&mut dctx as *mut ExecExactI576DriveCtx) as *mut u8);
        }
    }

    c_free(x_i64);
    c_free(t4_i64);
    c_free(x_big);
    c_free(t4_big);
    c_free(drv_s_min);
    c_free(drv_mag_bits);
    c_free(drv_all_zero);
    c_free(drv_fast_valid);
    T4_OK
}

pub unsafe fn t4_i576_add_bf16_impl(
    acc_i576: *mut u64,
    bf16_words: *const u16,
    count: usize,
    accumulate: bool,
) -> i32 {
    if count == 0 {
        return T4_OK;
    }
    if acc_i576.is_null() || bf16_words.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    // Validate all BF16 words are finite before mutating `acc_i576`!
    for i in 0..count {
        let e = ((*bf16_words.add(i)) >> 7) & 0xFF;
        if e == 255 {
            return T4_ERR_NONFINITE;
        }
    }
    for i in 0..count {
        let (sgn, odd, sh) = bf16_decode(*bf16_words.add(i)).unwrap_or((0, 0, 0));
        let tc = if sgn == 0 {
            [0u64; T4_OUT_LIMBS]
        } else {
            let b = Big576::from_u64(odd as u64, sgn).shl((sh as u32) + 133);
            big576_to_tc576(&b)
        };
        let dst = &mut *(acc_i576.add(i * T4_OUT_LIMBS) as *mut [u64; T4_OUT_LIMBS]);
        if accumulate {
            tc576_add_assign(dst, &tc);
        } else {
            *dst = tc;
        }
    }
    T4_OK
}

pub unsafe fn t4_i576_add_inplace_impl(
    dst_i576: *mut u64,
    src_i576: *const u64,
    count: usize,
) -> i32 {
    if count == 0 {
        return T4_OK;
    }
    if dst_i576.is_null() || src_i576.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    for i in 0..count {
        let dst = &mut *(dst_i576.add(i * T4_OUT_LIMBS) as *mut [u64; T4_OUT_LIMBS]);
        let src = &*(src_i576.add(i * T4_OUT_LIMBS) as *const [u64; T4_OUT_LIMBS]);
        tc576_add_assign(dst, src);
    }
    T4_OK
}

pub unsafe fn t4_project_i576_to_bf16_impl(
    acc_i576: *const u64,
    out_bf16: *mut u16,
    count: usize,
) -> i32 {
    if count == 0 {
        return T4_OK;
    }
    if acc_i576.is_null() || out_bf16.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    for i in 0..count {
        let tc = &*(acc_i576.add(i * T4_OUT_LIMBS) as *const [u64; T4_OUT_LIMBS]);
        let big = tc576_to_big576(tc);
        *out_bf16.add(i) = round_exact_big576_to_bf16(&big);
    }
    T4_OK
}
