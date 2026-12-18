//! Pure `#![no_std]`-compatible multi-core **Engine I**: Projective-Pruned `F_5^d`
//! Affine-Hyperplane Incidence (`Z = R * B`, `0` multiplications), Sparse `k`-Tap
//! Readout (`Out = C * Z / q`), and 4-Term Hybrid Contraction
//! (`A = u * 1^T + 1 * v^T + (C * R) / c_denom + E`).

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use crate::t4_core::{
    abs_i64_to_u64, bitlen64, ceil_log2_u32, cpu_has_avx2, ParallelForFn, T4_ERR_ALLOCATION_FAILED,
    T4_ERR_BAD_ARGUMENT, T4_OK,
};

pub const T4_ERR_OVERFLOW: i32 = 5;

const INV_MOD5: [u32; 5] = [0, 1, 3, 2, 4];

const fn build_projective_slot_lut() -> [[[u8; 5]; 5]; 5] {
    let inv = [1u32, 1, 3, 2, 4];
    let mut lut = [[[0u8; 5]; 5]; 5];
    let mut c = 0usize;
    while c < 5 {
        let mut t = 0usize;
        while t < 5 {
            let mut r = 0usize;
            while r < 5 {
                lut[c][t][r] = if c == 0 {
                    t as u8
                } else {
                    ((inv[c] * ((t + 5 - r) as u32)) % 5) as u8
                };
                r += 1;
            }
            t += 1;
        }
        c += 1;
    }
    lut
}

const PROJECTIVE_SLOT_LUT: [[[u8; 5]; 5]; 5] = build_projective_slot_lut();

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

#[inline(always)]
unsafe fn inc_alloc_zeroed<T>(count: usize) -> *mut T {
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
unsafe fn inc_alloc_uninit<T>(count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let n = if count == 0 { 1 } else { count };
    let Some(bytes) = n.checked_mul(elem) else {
        return ptr::null_mut();
    };
    malloc(bytes) as *mut T
}

#[inline(always)]
unsafe fn inc_free<T>(p: *mut T) {
    if !p.is_null() {
        free(p as *mut c_void);
    }
}

/* ---------------- Portable 128/256-bit Exact Integer Helpers (Zero __divti3 Linker Deps) ---------------- */

#[inline(always)]
fn mul_u64_full(a: u64, b: u64) -> (u64, u64) {
    let p = (a as u128) * (b as u128);
    (p as u64, (p >> 64) as u64)
}

/// Divide unsigned 128-bit `(hi, lo)` by positive `d > 0`, returning `(quot_hi, quot_lo, rem)`.
#[inline(always)]
pub fn udivrem_u128_by_u64(hi: u64, lo: u64, d: u64) -> (u64, u64, u64) {
    if hi == 0 {
        return (0, lo / d, lo % d);
    }
    let mut q_hi = 0u64;
    let mut rem;
    if hi >= d {
        q_hi = hi / d;
        rem = hi % d;
    } else {
        rem = hi;
    }
    let mut q_lo = 0u64;
    let mut bit = 64u32;
    while bit > 0 {
        bit -= 1;
        let in_bit = (lo >> bit) & 1;
        let top = rem >> 63;
        rem = (rem << 1) | in_bit;
        if top != 0 || rem >= d {
            rem = rem.wrapping_sub(d);
            q_lo |= 1u64 << bit;
        }
    }
    (q_hi, q_lo, rem)
}

#[inline(always)]
pub fn abs_i128_parts(v: i128) -> (bool, u64, u64) {
    if v < 0 {
        let u = (0u128).wrapping_sub(v as u128);
        (true, (u >> 64) as u64, u as u64)
    } else {
        let u = v as u128;
        (false, (u >> 64) as u64, u as u64)
    }
}

/// Truncating C-semantics signed division `v / denom` and `v % denom` for `denom > 0`.
#[inline(always)]
pub fn divrem_i128_pos_i64(v: i128, denom: i64) -> (i128, i64) {
    let d = denom as u64;
    let (neg, hi, lo) = abs_i128_parts(v);
    let (q_hi, q_lo, rem) = udivrem_u128_by_u64(hi, lo, d);
    let q_u = ((q_hi as u128) << 64) | (q_lo as u128);
    let q = if neg {
        (0u128).wrapping_sub(q_u) as i128
    } else {
        q_u as i128
    };
    let r = if neg { -(rem as i64) } else { rem as i64 };
    (q, r)
}

#[inline(always)]
pub fn i128_to_i64_checked(v: i128) -> Option<i64> {
    if v < (i64::MIN as i128) || v > (i64::MAX as i128) {
        None
    } else {
        Some(v as i64)
    }
}

#[inline(always)]
pub fn i128_mag_bitlen(v: i128) -> u32 {
    let (_, hi, lo) = abs_i128_parts(v);
    if hi != 0 {
        64 + bitlen64(hi)
    } else {
        bitlen64(lo)
    }
}

#[inline(always)]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline(always)]
fn gcd_pos_i64_i128(g: i64, v: i128) -> i64 {
    if v == 0 {
        return g;
    }
    let ug = g as u64;
    let (_, hi, lo) = abs_i128_parts(v);
    let (_, _, rem) = udivrem_u128_by_u64(hi, lo, ug);
    gcd_u64(ug, rem) as i64
}

/// Signed two's-complement 256-bit integer for wide-lane exact cancellation.
#[derive(Clone, Copy, Default)]
pub struct I256 {
    pub w: [u64; 4],
}

impl I256 {
    #[inline(always)]
    pub const fn zero() -> Self {
        Self { w: [0; 4] }
    }

    #[inline(always)]
    pub fn from_i64(v: i64) -> Self {
        let ext = if v < 0 { !0u64 } else { 0u64 };
        Self {
            w: [v as u64, ext, ext, ext],
        }
    }

    #[inline(always)]
    pub fn from_i128(v: i128) -> Self {
        let u = v as u128;
        let ext = if v < 0 { !0u64 } else { 0u64 };
        Self {
            w: [u as u64, (u >> 64) as u64, ext, ext],
        }
    }

    #[inline(always)]
    pub fn is_neg(&self) -> bool {
        (self.w[3] >> 63) != 0
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        let mut out = [0u64; 4];
        let mut carry = 1u64;
        for i in 0..4 {
            let inv = !self.w[i];
            let (s, c) = inv.overflowing_add(carry);
            out[i] = s;
            carry = c as u64;
        }
        Self { w: out }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        let mut out = [0u64; 4];
        let mut carry = 0u64;
        for i in 0..4 {
            let (s1, c1) = self.w[i].overflowing_add(rhs.w[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            out[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
        }
        Self { w: out }
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline(always)]
    pub fn shl(self, shift: u32) -> Self {
        if shift == 0 {
            return self;
        }
        if shift >= 256 {
            return Self::zero();
        }
        let ws = (shift >> 6) as usize;
        let bs = shift & 63;
        let mut out = [0u64; 4];
        for i in 0..4 {
            if i + ws < 4 {
                out[i + ws] |= self.w[i] << bs;
            }
            if bs != 0 && i + ws + 1 < 4 {
                out[i + ws + 1] |= self.w[i] >> (64 - bs);
            }
        }
        Self { w: out }
    }

    #[inline(always)]
    pub fn mul_i128(a: i128, b: i128) -> Self {
        if a == 0 || b == 0 {
            return Self::zero();
        }
        let (na, ahi, alo) = abs_i128_parts(a);
        let (nb, bhi, blo) = abs_i128_parts(b);
        let aa = [alo, ahi];
        let bb = [blo, bhi];
        let mut mag = [0u64; 4];
        for i in 0..2 {
            let mut carry = 0u64;
            for j in 0..2 {
                let (lo, hi) = mul_u64_full(aa[i], bb[j]);
                let (s1, c1) = mag[i + j].overflowing_add(lo);
                let (s2, c2) = s1.overflowing_add(carry);
                mag[i + j] = s2;
                carry = hi + (c1 as u64) + (c2 as u64);
            }
            mag[i + 2] = mag[i + 2].wrapping_add(carry);
        }
        let res = Self { w: mag };
        if na ^ nb {
            res.neg()
        } else {
            res
        }
    }

    #[inline(always)]
    pub fn div_pos_i64(self, denom: i64) -> Self {
        if denom <= 1 {
            return self;
        }
        let neg = self.is_neg();
        let mag = if neg { self.neg() } else { self };
        let d = denom as u64;
        let mut q = [0u64; 4];
        let mut rem = 0u64;
        for idx in (0..4).rev() {
            let (_, q_lo, r_new) = udivrem_u128_by_u64(rem, mag.w[idx], d);
            q[idx] = q_lo;
            rem = r_new;
        }
        let res = Self { w: q };
        if neg {
            res.neg()
        } else {
            res
        }
    }

    #[inline(always)]
    pub fn to_i64_checked(self) -> Option<i64> {
        let ext = if (self.w[0] >> 63) != 0 { !0u64 } else { 0u64 };
        if self.w[1] != ext || self.w[2] != ext || self.w[3] != ext {
            None
        } else {
            Some(self.w[0] as i64)
        }
    }
}

/* ---------------- C-ABI Structs for Engine I ---------------- */

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IncidenceCounters {
    pub multiplications: u64,
    pub additions: u64,
    pub divisions: u64,
    pub total_scalar_ops: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IncidenceHybridInfo {
    pub dimension: u32,
    pub m_rows: u32,
    pub n_cols: u32,
    pub pad0: u32,
    pub retained_u_nnz: u64,
    pub unique_u_magnitudes: u64,
    pub retained_v_nnz: u64,
    pub retained_incidence_taps: u64,
    pub retained_exceptions: u64,
    pub total_retained_parameters: u64,
    pub c_denominator: i64,
    pub response_adds_per_col: u64,
}

/// Device-uploadable view of an Engine I (`k`-tap or 4-term hybrid) operator plan.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IncidenceDeviceView {
    pub dimension: u32,
    pub n_cols: u32,
    pub q_slice: u32,
    pub m_rows: u32,
    pub has_u: u32,
    pub has_v: u32,
    pub has_incidence: u32,
    pub has_e: u32,
    pub all_params_fit_i64: u32,
    pub max_row_bound_bits: u32,
    pub v_nnz: u32,
    pub c_nnz: u32,
    pub e_nnz: u32,
    pub pad_u32: u32,
    pub c_denom: i64,
    pub fast_b_bound: u64,
    pub rep_z_row_prev_ptr: *const u32, // [q_slice]
    pub rep_z_row_top_ptr: *const u32,  // [q_slice]
    pub u_vec_ptr: *const i64,          // [m_rows]
    pub v_cols_ptr: *const u32,         // [v_nnz]
    pub v_vals_ptr: *const i64,         // [v_nnz]
    pub c_row_ptr: *const u32,          // [m_rows + 1]
    pub c_col_idx: *const u32,          // [c_nnz]
    pub c_values: *const i64,           // [c_nnz]
    pub e_row_ptr: *const u32,          // [m_rows + 1]
    pub e_col_idx: *const u32,          // [e_nnz]
    pub e_values: *const i64,           // [e_nnz]
    pub i32_b_bound: u64,
    pub stage_id_off: [u32; 8],
    pub stage_row_idx_ptr: *const u32,  // [stage_id_off[dimension] * 5]
}

#[repr(C)]
pub struct IncidenceSource {
    pub dimension: u32,
    pub n: u32,
    pub q: u32,
    pub mu: u32,
    pub num_reps: u32,
    pub response_adds_per_vec: u64,
    pub reps: *mut u32,                // [num_reps]
    pub is_prev_rep: *mut u8,          // [q]
    pub coord_p: *mut u32,             // [n]
    pub coord_t: *mut u8,              // [n]
    pub rep_z_row_prev: *mut u32,      // [q], u32::MAX if not prev rep else 1 + 4*r
    pub rep_z_row_top: *mut u32,       // [q], 1 + 4*r for rep = offset + q
    pub stage_id_off: [u32; 8],        // stage -> start index inside stage_row_idx
    pub stage_row_idx: *mut [u32; 5],  // precomputed (1 + id * lanes) per (stage, j, c)
}

#[repr(C)]
pub struct IncidenceZPanel {
    pub src: *const IncidenceSource,
    pub n_rows: u32,
    pub p_cols: u32,
    pub max_b_abs: u64,
    pub has_i64: u32,
    pub z_i64: *mut i64,
    pub z_i128: *mut i128,
}

#[repr(C)]
pub struct IncidenceHybridPlan {
    pub src: *const IncidenceSource,
    pub m_rows: u32,
    pub n_cols: u32,
    pub has_u: u32,
    pub has_v: u32,
    pub has_incidence: u32,
    pub has_e: u32,
    pub all_params_fit_i64: u32,
    pub max_row_bound_bits: u32,
    pub u_nnz: u32,
    pub u_unique_count: u32,
    pub v_nnz: u32,
    pub c_nnz: u32,
    pub e_nnz: u32,
    pub c_denom: i64,
    pub u_vec: *mut i64,        // [m_rows]
    pub u_first_row: *mut u32,  // [m_rows]
    pub u_rel_sign: *mut i8,    // [m_rows]
    pub v_vec: *mut i64,        // [n_cols]
    pub v_cols: *mut u32,       // [v_nnz]
    pub v_vals: *mut i64,       // [v_nnz]
    pub c_row_ptr: *mut u32,    // [m_rows + 1]
    pub c_col_idx: *mut u32,    // [c_nnz]
    pub c_values: *mut i64,     // [c_nnz]
    pub c_values_128: *mut i128,// [c_nnz]
    pub e_row_ptr: *mut u32,    // [m_rows + 1]
    pub e_col_idx: *mut u32,    // [e_nnz]
    pub e_values: *mut i64,     // [e_nnz]
    pub info: IncidenceHybridInfo,
}

/* ---------------- Base-5 Projective Geometry Builders ---------------- */

#[inline(always)]
fn decode_base5(mut index: u32, dim: u32, digits: &mut [u8; 16]) {
    for s in 0..(dim as usize) {
        digits[s] = (index % 5) as u8;
        index /= 5;
    }
}

#[inline(always)]
fn encode_base5(digits: &[u8; 16], dim: u32) -> u32 {
    let mut acc = 0u32;
    let mut p5 = 1u32;
    for s in 0..(dim as usize) {
        acc += (digits[s] as u32) * p5;
        p5 *= 5;
    }
    acc
}

unsafe fn build_projective_reps(
    dim: u32,
    n_pow5: u32,
    out_reps: *mut u32,
    out_flag: *mut u8,
) -> i32 {
    if dim == 0 || dim > 15 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let seen = inc_alloc_zeroed::<u8>(n_pow5 as usize);
    if seen.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    if !out_flag.is_null() {
        ptr::write_bytes(out_flag, 0, n_pow5 as usize);
    }
    let mut digits = [0u8; 16];
    let mut scaled = [0u8; 16];
    let mut count = 0usize;
    for p in 1..n_pow5 {
        if *seen.add(p as usize) == 0 {
            decode_base5(p, dim, &mut digits);
            for k in 1..=4u32 {
                for s in 0..(dim as usize) {
                    scaled[s] = (((digits[s] as u32) * k) % 5) as u8;
                }
                let idx = encode_base5(&scaled, dim) as usize;
                *seen.add(idx) = 1;
            }
            if !out_reps.is_null() {
                *out_reps.add(count) = p;
            }
            if !out_flag.is_null() {
                *out_flag.add(p as usize) = 1;
            }
            count += 1;
        }
    }
    inc_free(seen);
    T4_OK
}

#[inline(always)]
fn scaled_base5(mut p: u32, c: u32) -> u32 {
    let mut out = 0u32;
    let mut radix = 1u32;
    while p != 0 {
        out += radix * (((p % 5) * c) % 5);
        p /= 5;
        radix *= 5;
    }
    out
}

pub fn pruned_radix5_adds_per_vec(d: u32) -> u64 {
    if d <= 1 {
        return 4;
    }
    let mut n = 1u64;
    for _ in 0..d {
        n *= 5;
    }
    ((20 * (d as u64) - 25) * n + 41) / 4
}

pub unsafe fn incidence_source_destroy_impl(src: *mut IncidenceSource) {
    if src.is_null() {
        return;
    }
    inc_free((*src).reps);
    inc_free((*src).is_prev_rep);
    inc_free((*src).coord_p);
    inc_free((*src).coord_t);
    inc_free((*src).rep_z_row_prev);
    inc_free((*src).rep_z_row_top);
    inc_free((*src).stage_row_idx);
    inc_free(src);
}

pub unsafe fn incidence_source_create_impl(
    dimension: u32,
    out_src: *mut *mut IncidenceSource,
) -> i32 {
    if out_src.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_src = ptr::null_mut();
    if !(1..=7).contains(&dimension) {
        return T4_ERR_BAD_ARGUMENT;
    }
    let mut n = 1u32;
    for _ in 0..dimension {
        n *= 5;
    }
    let q = n / 5;
    let mu = (q - 1) / 4;
    let num_reps = (n - 1) / 4;

    let src = inc_alloc_zeroed::<IncidenceSource>(1);
    if src.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    (*src).dimension = dimension;
    (*src).n = n;
    (*src).q = q;
    (*src).mu = mu;
    (*src).num_reps = num_reps;
    (*src).response_adds_per_vec = pruned_radix5_adds_per_vec(dimension);

    let mut span_s = 1u32;
    let mut total_stage_groups = 0u32;
    for s in 0..(dimension as usize) {
        (*src).stage_id_off[s] = total_stage_groups;
        total_stage_groups += (span_s - 1) / 4;
        span_s *= 5;
    }
    (*src).stage_id_off[dimension as usize] = total_stage_groups;

    (*src).reps = inc_alloc_uninit::<u32>(num_reps as usize);
    (*src).is_prev_rep = inc_alloc_zeroed::<u8>(q as usize);
    (*src).coord_p = inc_alloc_uninit::<u32>(n as usize);
    (*src).coord_t = inc_alloc_uninit::<u8>(n as usize);
    (*src).rep_z_row_prev = inc_alloc_uninit::<u32>(q as usize);
    (*src).rep_z_row_top = inc_alloc_uninit::<u32>(q as usize);
    (*src).stage_row_idx = inc_alloc_uninit::<[u32; 5]>((total_stage_groups as usize).max(1));

    if (*src).reps.is_null()
        || (*src).is_prev_rep.is_null()
        || (*src).coord_p.is_null()
        || (*src).coord_t.is_null()
        || (*src).rep_z_row_prev.is_null()
        || (*src).rep_z_row_top.is_null()
        || (*src).stage_row_idx.is_null()
    {
        incidence_source_destroy_impl(src);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let st = build_projective_reps(dimension, n, (*src).reps, ptr::null_mut());
    if st != T4_OK {
        incidence_source_destroy_impl(src);
        return st;
    }
    if dimension >= 2 {
        let st2 = build_projective_reps(dimension - 1, q, ptr::null_mut(), (*src).is_prev_rep);
        if st2 != T4_OK {
            incidence_source_destroy_impl(src);
            return st2;
        }
    }

    span_s = 1u32;
    for s in 0..(dimension as usize) {
        let last = if s + 1 == (dimension as usize) { 1u32 } else { 0u32 };
        let lanes = 5u32 - last;
        let groups = (span_s - 1) / 4;
        let base_off = (*src).stage_id_off[s] as usize;
        for j in 0..(groups as usize) {
            let p_rep = *(*src).reps.add(j);
            let id0 = j as u32;
            let id1 = groups + scaled_base5(p_rep, 1);
            let id2 = groups + scaled_base5(p_rep, 2);
            let id3 = groups + scaled_base5(p_rep, 3);
            let id4 = groups + scaled_base5(p_rep, 4);
            *(*src).stage_row_idx.add(base_off + j) = [
                1 + id0 * lanes,
                1 + id1 * lanes,
                1 + id2 * lanes,
                1 + id3 * lanes,
                1 + id4 * lanes,
            ];
        }
        span_s *= 5;
    }

    for off in 0..(q as usize) {
        *(*src).rep_z_row_prev.add(off) = u32::MAX;
        *(*src).rep_z_row_top.add(off) = u32::MAX;
    }

    *(*src).coord_p.add(0) = 0;
    *(*src).coord_t.add(0) = 0;
    for r in 0..(num_reps as usize) {
        let rep = *(*src).reps.add(r);
        let z_base = (1 + 4 * r) as u32;
        if rep < q {
            *(*src).rep_z_row_prev.add(rep as usize) = z_base;
        } else if rep < 2 * q {
            *(*src).rep_z_row_top.add((rep - q) as usize) = z_base;
        }
        for t in 1..=4u32 {
            let k = 1 + 4 * r + ((t - 1) as usize);
            *(*src).coord_p.add(k) = rep;
            *(*src).coord_t.add(k) = t as u8;
        }
    }

    *out_src = src;
    T4_OK
}

/* ---------------- Zero-Multiply Pruned Forward Radix-5 Chunk Kernels ---------------- */

unsafe fn forward_pruned_chunk_i64(
    src: &IncidenceSource,
    wp: usize,
    x_panel: *const i64,
    ld_x: usize,
    need_slice_zero_on_reps: bool,
    mut cur_slots: *mut i64,
    mut nxt_slots: *mut i64,
    out_buckets: *mut i64,
) -> u64 {
    let d = src.dimension;
    let n = src.n as usize;
    let q = src.q as usize;
    let mut adds_per_col = 0u64;

    if d == 1 {
        let v0 = x_panel;
        let v1 = x_panel.add(ld_x);
        let v2 = x_panel.add(2 * ld_x);
        let v3 = x_panel.add(3 * ld_x);
        let v4 = x_panel.add(4 * ld_x);
        for j in 0..wp {
            *out_buckets.add(j) = *v0.add(j) + *v1.add(j) + *v2.add(j) + *v3.add(j) + *v4.add(j);
        }
        adds_per_col += 4;
        ptr::copy_nonoverlapping(v0, out_buckets.add(5 * wp), wp);
        ptr::copy_nonoverlapping(v1, out_buckets.add(6 * wp), wp);
        ptr::copy_nonoverlapping(v2, out_buckets.add(7 * wp), wp);
        ptr::copy_nonoverlapping(v3, out_buckets.add(8 * wp), wp);
        ptr::copy_nonoverlapping(v4, out_buckets.add(9 * wp), wp);
        return adds_per_col;
    }

    for i in 0..n {
        let dst = cur_slots.add(i * 5 * wp);
        ptr::copy_nonoverlapping(x_panel.add(i * ld_x), dst, wp);
        ptr::write_bytes(dst.add(wp), 0, 4 * wp);
    }

    let mut stride = 1usize;
    for _stage in 0..((d - 1) as usize) {
        let step = 5 * stride;
        let mut start = 0usize;
        while start < n {
            for offset in 0..stride {
                let base = start + offset;
                let i0 = base;
                let i1 = base + stride;
                let i2 = base + 2 * stride;
                let i3 = base + 3 * stride;
                let i4 = base + 4 * stride;

                // Analytic sparsity law: after `stage` stages, slot 1..4 are zero iff `offset == 0`!
                if offset == 0 {
                    let v = [
                        cur_slots.add(i0 * 5 * wp),
                        cur_slots.add(i1 * 5 * wp),
                        cur_slots.add(i2 * 5 * wp),
                        cur_slots.add(i3 * 5 * wp),
                        cur_slots.add(i4 * 5 * wp),
                    ];
                    let d0 = nxt_slots.add(base * 5 * wp);
                    for j in 0..wp {
                        *d0.add(j) = *v[0].add(j)
                            + *v[1].add(j)
                            + *v[2].add(j)
                            + *v[3].add(j)
                            + *v[4].add(j);
                    }
                    ptr::write_bytes(d0.add(wp), 0, 4 * wp);
                    adds_per_col += 4;

                    for a in 1..5usize {
                        let inv = INV_MOD5[a] as usize;
                        let da = nxt_slots.add((base + a * stride) * 5 * wp);
                        for t in 0..5usize {
                            let k_src = (t * inv) % 5;
                            ptr::copy_nonoverlapping(v[k_src], da.add(t * wp), wp);
                        }
                    }
                } else {
                    let blk = [
                        cur_slots.add(i0 * 5 * wp),
                        cur_slots.add(i1 * 5 * wp),
                        cur_slots.add(i2 * 5 * wp),
                        cur_slots.add(i3 * 5 * wp),
                        cur_slots.add(i4 * 5 * wp),
                    ];
                    for a in 0..5usize {
                        let da = nxt_slots.add((base + a * stride) * 5 * wp);
                        for t in 0..5usize {
                            let p0 = blk[0].add(t * wp);
                            let p1 = blk[1].add(((t + 5 - a) % 5) * wp);
                            let p2 = blk[2].add(((t + 10 - 2 * a) % 5) * wp);
                            let p3 = blk[3].add(((t + 15 - 3 * a) % 5) * wp);
                            let p4 = blk[4].add(((t + 20 - 4 * a) % 5) * wp);
                            let dt = da.add(t * wp);
                            for j in 0..wp {
                                *dt.add(j) =
                                    *p0.add(j) + *p1.add(j) + *p2.add(j) + *p3.add(j) + *p4.add(j);
                            }
                        }
                        adds_per_col += 20;
                    }
                }
            }
            start += step;
        }
        core::mem::swap(&mut cur_slots, &mut nxt_slots);
        stride *= 5;
    }

    let t_begin = if need_slice_zero_on_reps { 0usize } else { 1usize };
    let adds_branch = if need_slice_zero_on_reps { 20u64 } else { 16u64 };

    for offset in 0..q {
        let i0 = offset;
        let i1 = offset + q;
        let i2 = offset + 2 * q;
        let i3 = offset + 3 * q;
        let i4 = offset + 4 * q;

        if offset == 0 {
            let v0 = cur_slots.add(i0 * 5 * wp);
            let v1 = cur_slots.add(i1 * 5 * wp);
            let v2 = cur_slots.add(i2 * 5 * wp);
            let v3 = cur_slots.add(i3 * 5 * wp);
            let v4 = cur_slots.add(i4 * 5 * wp);
            for j in 0..wp {
                *out_buckets.add(j) =
                    *v0.add(j) + *v1.add(j) + *v2.add(j) + *v3.add(j) + *v4.add(j);
            }
            adds_per_col += 4;
            let dq = out_buckets.add(q * 5 * wp);
            ptr::copy_nonoverlapping(v0, dq, wp);
            ptr::copy_nonoverlapping(v1, dq.add(wp), wp);
            ptr::copy_nonoverlapping(v2, dq.add(2 * wp), wp);
            ptr::copy_nonoverlapping(v3, dq.add(3 * wp), wp);
            ptr::copy_nonoverlapping(v4, dq.add(4 * wp), wp);
        } else {
            let blk = [
                cur_slots.add(i0 * 5 * wp),
                cur_slots.add(i1 * 5 * wp),
                cur_slots.add(i2 * 5 * wp),
                cur_slots.add(i3 * 5 * wp),
                cur_slots.add(i4 * 5 * wp),
            ];
            if *src.is_prev_rep.add(offset) != 0 {
                let d0 = out_buckets.add(offset * 5 * wp);
                for t in t_begin..5 {
                    let p0 = blk[0].add(t * wp);
                    let p1 = blk[1].add(t * wp);
                    let p2 = blk[2].add(t * wp);
                    let p3 = blk[3].add(t * wp);
                    let p4 = blk[4].add(t * wp);
                    let dt = d0.add(t * wp);
                    for j in 0..wp {
                        *dt.add(j) =
                            *p0.add(j) + *p1.add(j) + *p2.add(j) + *p3.add(j) + *p4.add(j);
                    }
                }
                adds_per_col += adds_branch;
            }
            let d1 = out_buckets.add((offset + q) * 5 * wp);
            for t in t_begin..5 {
                let p0 = blk[0].add(t * wp);
                let p1 = blk[1].add(((t + 4) % 5) * wp);
                let p2 = blk[2].add(((t + 3) % 5) * wp);
                let p3 = blk[3].add(((t + 2) % 5) * wp);
                let p4 = blk[4].add(((t + 1) % 5) * wp);
                let dt = d1.add(t * wp);
                for j in 0..wp {
                    *dt.add(j) = *p0.add(j) + *p1.add(j) + *p2.add(j) + *p3.add(j) + *p4.add(j);
                }
            }
            adds_per_col += adds_branch;
        }
    }
    adds_per_col
}

unsafe fn forward_pruned_chunk_i128(
    src: &IncidenceSource,
    wp: usize,
    x_panel: *const i64,
    ld_x: usize,
    need_slice_zero_on_reps: bool,
    mut cur_slots: *mut i128,
    mut nxt_slots: *mut i128,
    out_buckets: *mut i128,
) -> u64 {
    let d = src.dimension;
    let n = src.n as usize;
    let q = src.q as usize;
    let mut adds_per_col = 0u64;

    if d == 1 {
        for j in 0..wp {
            let mut s = 0i128;
            for t in 0..5 {
                let v = (*x_panel.add(t * ld_x + j)) as i128;
                *out_buckets.add((5 + t) * wp + j) = v;
                s += v;
            }
            *out_buckets.add(j) = s;
        }
        return 4;
    }

    for i in 0..n {
        let dst = cur_slots.add(i * 5 * wp);
        let xr = x_panel.add(i * ld_x);
        for j in 0..wp {
            *dst.add(j) = (*xr.add(j)) as i128;
        }
        ptr::write_bytes(dst.add(wp), 0, 4 * wp);
    }

    let mut stride = 1usize;
    for _stage in 0..((d - 1) as usize) {
        let step = 5 * stride;
        let mut start = 0usize;
        while start < n {
            for offset in 0..stride {
                let base = start + offset;
                let i0 = base;
                let i1 = base + stride;
                let i2 = base + 2 * stride;
                let i3 = base + 3 * stride;
                let i4 = base + 4 * stride;

                if offset == 0 {
                    let v = [
                        cur_slots.add(i0 * 5 * wp),
                        cur_slots.add(i1 * 5 * wp),
                        cur_slots.add(i2 * 5 * wp),
                        cur_slots.add(i3 * 5 * wp),
                        cur_slots.add(i4 * 5 * wp),
                    ];
                    let d0 = nxt_slots.add(base * 5 * wp);
                    for j in 0..wp {
                        *d0.add(j) = *v[0].add(j)
                            + *v[1].add(j)
                            + *v[2].add(j)
                            + *v[3].add(j)
                            + *v[4].add(j);
                    }
                    ptr::write_bytes(d0.add(wp), 0, 4 * wp);
                    adds_per_col += 4;

                    for a in 1..5usize {
                        let inv = INV_MOD5[a] as usize;
                        let da = nxt_slots.add((base + a * stride) * 5 * wp);
                        for t in 0..5usize {
                            let k_src = (t * inv) % 5;
                            ptr::copy_nonoverlapping(v[k_src], da.add(t * wp), wp);
                        }
                    }
                } else {
                    let blk = [
                        cur_slots.add(i0 * 5 * wp),
                        cur_slots.add(i1 * 5 * wp),
                        cur_slots.add(i2 * 5 * wp),
                        cur_slots.add(i3 * 5 * wp),
                        cur_slots.add(i4 * 5 * wp),
                    ];
                    for a in 0..5usize {
                        let da = nxt_slots.add((base + a * stride) * 5 * wp);
                        for t in 0..5usize {
                            let p0 = blk[0].add(t * wp);
                            let p1 = blk[1].add(((t + 5 - a) % 5) * wp);
                            let p2 = blk[2].add(((t + 10 - 2 * a) % 5) * wp);
                            let p3 = blk[3].add(((t + 15 - 3 * a) % 5) * wp);
                            let p4 = blk[4].add(((t + 20 - 4 * a) % 5) * wp);
                            let dt = da.add(t * wp);
                            for j in 0..wp {
                                *dt.add(j) =
                                    *p0.add(j) + *p1.add(j) + *p2.add(j) + *p3.add(j) + *p4.add(j);
                            }
                        }
                        adds_per_col += 20;
                    }
                }
            }
            start += step;
        }
        core::mem::swap(&mut cur_slots, &mut nxt_slots);
        stride *= 5;
    }

    let t_begin = if need_slice_zero_on_reps { 0usize } else { 1usize };
    let adds_branch = if need_slice_zero_on_reps { 20u64 } else { 16u64 };

    for offset in 0..q {
        let i0 = offset;
        let i1 = offset + q;
        let i2 = offset + 2 * q;
        let i3 = offset + 3 * q;
        let i4 = offset + 4 * q;

        if offset == 0 {
            let v0 = cur_slots.add(i0 * 5 * wp);
            let v1 = cur_slots.add(i1 * 5 * wp);
            let v2 = cur_slots.add(i2 * 5 * wp);
            let v3 = cur_slots.add(i3 * 5 * wp);
            let v4 = cur_slots.add(i4 * 5 * wp);
            for j in 0..wp {
                *out_buckets.add(j) =
                    *v0.add(j) + *v1.add(j) + *v2.add(j) + *v3.add(j) + *v4.add(j);
            }
            adds_per_col += 4;
            let dq = out_buckets.add(q * 5 * wp);
            ptr::copy_nonoverlapping(v0, dq, wp);
            ptr::copy_nonoverlapping(v1, dq.add(wp), wp);
            ptr::copy_nonoverlapping(v2, dq.add(2 * wp), wp);
            ptr::copy_nonoverlapping(v3, dq.add(3 * wp), wp);
            ptr::copy_nonoverlapping(v4, dq.add(4 * wp), wp);
        } else {
            let blk = [
                cur_slots.add(i0 * 5 * wp),
                cur_slots.add(i1 * 5 * wp),
                cur_slots.add(i2 * 5 * wp),
                cur_slots.add(i3 * 5 * wp),
                cur_slots.add(i4 * 5 * wp),
            ];
            if *src.is_prev_rep.add(offset) != 0 {
                let d0 = out_buckets.add(offset * 5 * wp);
                for t in t_begin..5 {
                    let p0 = blk[0].add(t * wp);
                    let p1 = blk[1].add(t * wp);
                    let p2 = blk[2].add(t * wp);
                    let p3 = blk[3].add(t * wp);
                    let p4 = blk[4].add(t * wp);
                    let dt = d0.add(t * wp);
                    for j in 0..wp {
                        *dt.add(j) =
                            *p0.add(j) + *p1.add(j) + *p2.add(j) + *p3.add(j) + *p4.add(j);
                    }
                }
                adds_per_col += adds_branch;
            }
            let d1 = out_buckets.add((offset + q) * 5 * wp);
            for t in t_begin..5 {
                let p0 = blk[0].add(t * wp);
                let p1 = blk[1].add(((t + 4) % 5) * wp);
                let p2 = blk[2].add(((t + 3) % 5) * wp);
                let p3 = blk[3].add(((t + 2) % 5) * wp);
                let p4 = blk[4].add(((t + 1) % 5) * wp);
                let dt = d1.add(t * wp);
                for j in 0..wp {
                    *dt.add(j) = *p0.add(j) + *p1.add(j) + *p2.add(j) + *p3.add(j) + *p4.add(j);
                }
            }
            adds_per_col += adds_branch;
        }
    }
    adds_per_col
}

/* ---------------- Multi-Core Parallel Z = R * B Panel Preparation ---------------- */

#[inline(always)]
unsafe fn max_abs_slice_i64(ptr: *const i64, len: usize) -> u64 {
    let mut m = 0u64;
    for i in 0..len {
        let a = abs_i64_to_u64(*ptr.add(i));
        if a > m {
            m = a;
        }
    }
    m
}

#[inline(always)]
unsafe fn sum5_i32_slices(
    z: *mut i32,
    a: *const i32,
    b: *const i32,
    c: *const i32,
    d: *const i32,
    e: *const i32,
    cols: usize,
) {
    let zs = core::slice::from_raw_parts_mut(z, cols);
    let as_ = core::slice::from_raw_parts(a, cols);
    let bs = core::slice::from_raw_parts(b, cols);
    let cs = core::slice::from_raw_parts(c, cols);
    let ds = core::slice::from_raw_parts(d, cols);
    let es = core::slice::from_raw_parts(e, cols);
    for j in 0..cols {
        zs[j] = as_[j]
            .wrapping_add(bs[j])
            .wrapping_add(cs[j])
            .wrapping_add(ds[j])
            .wrapping_add(es[j]);
    }
}

#[inline(always)]
unsafe fn sum5_i32_to_i64_slices(
    z: *mut i64,
    a: *const i32,
    b: *const i32,
    c: *const i32,
    d: *const i32,
    e: *const i32,
    cols: usize,
) {
    let zs = core::slice::from_raw_parts_mut(z, cols);
    let as_ = core::slice::from_raw_parts(a, cols);
    let bs = core::slice::from_raw_parts(b, cols);
    let cs = core::slice::from_raw_parts(c, cols);
    let ds = core::slice::from_raw_parts(d, cols);
    let es = core::slice::from_raw_parts(e, cols);
    for j in 0..cols {
        let s = as_[j]
            .wrapping_add(bs[j])
            .wrapping_add(cs[j])
            .wrapping_add(ds[j])
            .wrapping_add(es[j]);
        zs[j] = s as i64;
    }
}

#[inline(always)]
unsafe fn widen_i32_to_i64_slice(dst: *mut i64, src: *const i32, cols: usize) {
    let ds = core::slice::from_raw_parts_mut(dst, cols);
    let ss = core::slice::from_raw_parts(src, cols);
    for j in 0..cols {
        ds[j] = ss[j] as i64;
    }
}

#[inline(always)]
unsafe fn sum5_i64_slices(
    z: *mut i64,
    a: *const i64,
    b: *const i64,
    c: *const i64,
    d: *const i64,
    e: *const i64,
    cols: usize,
) {
    let zs = core::slice::from_raw_parts_mut(z, cols);
    let as_ = core::slice::from_raw_parts(a, cols);
    let bs = core::slice::from_raw_parts(b, cols);
    let cs = core::slice::from_raw_parts(c, cols);
    let ds = core::slice::from_raw_parts(d, cols);
    let es = core::slice::from_raw_parts(e, cols);
    for j in 0..cols {
        zs[j] = as_[j]
            .wrapping_add(bs[j])
            .wrapping_add(cs[j])
            .wrapping_add(ds[j])
            .wrapping_add(es[j]);
    }
}

#[inline(always)]
unsafe fn sum5_i128_slices(
    z: *mut i128,
    a: *const i128,
    b: *const i128,
    c: *const i128,
    d: *const i128,
    e: *const i128,
    cols: usize,
) {
    let zs = core::slice::from_raw_parts_mut(z, cols);
    let as_ = core::slice::from_raw_parts(a, cols);
    let bs = core::slice::from_raw_parts(b, cols);
    let cs = core::slice::from_raw_parts(c, cols);
    let ds = core::slice::from_raw_parts(d, cols);
    let es = core::slice::from_raw_parts(e, cols);
    for j in 0..cols {
        zs[j] = as_[j]
            .wrapping_add(bs[j])
            .wrapping_add(cs[j])
            .wrapping_add(ds[j])
            .wrapping_add(es[j]);
    }
}

#[inline]
unsafe fn forward_projective_prefix_i32_body(
    src: &IncidenceSource,
    width: usize,
    cols: usize,
    x_col0: *const i64,
    z_col0: *mut i64,
    work_a: *mut i32,
    work_b: *mut i32,
) {
    let d = src.dimension as usize;
    let n = src.n as usize;

    if d == 1 {
        let f0 = core::slice::from_raw_parts(x_col0, cols);
        let f1 = core::slice::from_raw_parts(x_col0.add(width), cols);
        let f2 = core::slice::from_raw_parts(x_col0.add(2 * width), cols);
        let f3 = core::slice::from_raw_parts(x_col0.add(3 * width), cols);
        let f4 = core::slice::from_raw_parts(x_col0.add(4 * width), cols);
        for t in 1..5usize {
            ptr::copy(x_col0.add(t * width), z_col0.add(t * width), cols);
        }
        let z0 = core::slice::from_raw_parts_mut(z_col0, cols);
        for j in 0..cols {
            let s = (f0[j] as i32)
                .wrapping_add(f1[j] as i32)
                .wrapping_add(f2[j] as i32)
                .wrapping_add(f3[j] as i32)
                .wrapping_add(f4[j] as i32);
            z0[j] = s as i64;
        }
        return;
    }

    // Stage 0 (span = 1, groups = 0, lanes = 5): narrow i64 -> i32 once into work_a
    for tail in 0..(n / 5) {
        let f_base = x_col0.add(tail * 5 * width);
        let out = work_a.add(tail * 6 * cols);
        let f0 = core::slice::from_raw_parts(f_base, cols);
        let f1 = core::slice::from_raw_parts(f_base.add(width), cols);
        let f2 = core::slice::from_raw_parts(f_base.add(2 * width), cols);
        let f3 = core::slice::from_raw_parts(f_base.add(3 * width), cols);
        let f4 = core::slice::from_raw_parts(f_base.add(4 * width), cols);
        let out_s = core::slice::from_raw_parts_mut(out, 6 * cols);
        for j in 0..cols {
            let v0 = f0[j] as i32;
            let v1 = f1[j] as i32;
            let v2 = f2[j] as i32;
            let v3 = f3[j] as i32;
            let v4 = f4[j] as i32;
            out_s[j] = v0
                .wrapping_add(v1)
                .wrapping_add(v2)
                .wrapping_add(v3)
                .wrapping_add(v4);
            out_s[cols + j] = v0;
            out_s[2 * cols + j] = v1;
            out_s[3 * cols + j] = v2;
            out_s[4 * cols + j] = v3;
            out_s[5 * cols + j] = v4;
        }
    }

    // Intermediate stages 1 .. d - 1 purely in i32
    let mut span = 5usize;
    for stage in 1..(d - 1) {
        let groups = (span - 1) / 4;
        let prev = (1 + 5 * groups) * cols;
        let next = (1 + 5 * (groups + span)) * cols;
        let cur: *const i32 = if (stage & 1) == 1 { work_a } else { work_b };
        let dest: *mut i32 = if (stage & 1) == 1 { work_b } else { work_a };
        let stage_tbl = src.stage_row_idx.add(src.stage_id_off[stage] as usize);
        let tails = n / (5 * span);

        for tail in 0..tails {
            let f = cur.add(tail * 5 * prev);
            let out = dest.add(tail * next);
            sum5_i32_slices(
                out,
                f,
                f.add(prev),
                f.add(2 * prev),
                f.add(3 * prev),
                f.add(4 * prev),
                cols,
            );
            for t in 0..5usize {
                ptr::copy_nonoverlapping(
                    f.add(t * prev),
                    out.add((1 + groups * 5 + t) * cols),
                    cols,
                );
            }
            for j in 0..groups {
                let base = f.add((1 + 5 * j) * cols);
                let row_ids = *stage_tbl.add(j);
                for c in 0..5usize {
                    let y = out.add((row_ids[c] as usize) * cols);
                    let lut_c = &PROJECTIVE_SLOT_LUT[c];
                    for t in 0..5usize {
                        let sl = &lut_c[t];
                        sum5_i32_slices(
                            y.add(t * cols),
                            base.add((sl[0] as usize) * cols),
                            base.add(prev + (sl[1] as usize) * cols),
                            base.add(2 * prev + (sl[2] as usize) * cols),
                            base.add(3 * prev + (sl[3] as usize) * cols),
                            base.add(4 * prev + (sl[4] as usize) * cols),
                            cols,
                        );
                    }
                }
            }
        }
        span *= 5;
    }

    // Final stage (stage = d - 1, last = 1, lanes = 4, tails = 1): emit directly into z_col0
    let groups = (span - 1) / 4;
    let prev = (1 + 5 * groups) * cols;
    let cur: *const i32 = if ((d - 1) & 1) == 1 { work_a } else { work_b };
    let stage_tbl = src.stage_row_idx.add(src.stage_id_off[d - 1] as usize);

    sum5_i32_to_i64_slices(
        z_col0,
        cur,
        cur.add(prev),
        cur.add(2 * prev),
        cur.add(3 * prev),
        cur.add(4 * prev),
        cols,
    );
    for t in 1..5usize {
        widen_i32_to_i64_slice(
            z_col0.add((1 + groups * 4 + (t - 1)) * width),
            cur.add(t * prev),
            cols,
        );
    }
    for j in 0..groups {
        let base = cur.add((1 + 5 * j) * cols);
        let row_ids = *stage_tbl.add(j);
        for c in 0..5usize {
            let y = z_col0.add((row_ids[c] as usize) * width);
            let lut_c = &PROJECTIVE_SLOT_LUT[c];
            for t in 1..5usize {
                let sl = &lut_c[t];
                sum5_i32_to_i64_slices(
                    y.add((t - 1) * width),
                    base.add((sl[0] as usize) * cols),
                    base.add(prev + (sl[1] as usize) * cols),
                    base.add(2 * prev + (sl[2] as usize) * cols),
                    base.add(3 * prev + (sl[3] as usize) * cols),
                    base.add(4 * prev + (sl[4] as usize) * cols),
                    cols,
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_projective_prefix_i32_avx2(
    src: &IncidenceSource,
    width: usize,
    cols: usize,
    x_col0: *const i64,
    z_col0: *mut i64,
    work_a: *mut i32,
    work_b: *mut i32,
) {
    forward_projective_prefix_i32_body(src, width, cols, x_col0, z_col0, work_a, work_b);
}

#[inline]
unsafe fn forward_projective_prefix_i32(
    src: &IncidenceSource,
    width: usize,
    cols: usize,
    x_col0: *const i64,
    z_col0: *mut i64,
    work_a: *mut i32,
    work_b: *mut i32,
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        forward_projective_prefix_i32_avx2(src, width, cols, x_col0, z_col0, work_a, work_b);
        return;
    }
    let _ = use_avx2;
    forward_projective_prefix_i32_body(src, width, cols, x_col0, z_col0, work_a, work_b);
}

#[inline]
unsafe fn forward_projective_prefix_i64_body(
    src: &IncidenceSource,
    width: usize,
    cols: usize,
    x_col0: *const i64,
    z_col0: *mut i64,
    work_a: *mut i64,
    work_b: *mut i64,
) {
    let d = src.dimension as usize;
    let n = src.n as usize;

    if d == 1 {
        let f0 = core::slice::from_raw_parts(x_col0, cols);
        let f1 = core::slice::from_raw_parts(x_col0.add(width), cols);
        let f2 = core::slice::from_raw_parts(x_col0.add(2 * width), cols);
        let f3 = core::slice::from_raw_parts(x_col0.add(3 * width), cols);
        let f4 = core::slice::from_raw_parts(x_col0.add(4 * width), cols);
        for t in 1..5usize {
            ptr::copy(x_col0.add(t * width), z_col0.add(t * width), cols);
        }
        let z0 = core::slice::from_raw_parts_mut(z_col0, cols);
        for j in 0..cols {
            z0[j] = f0[j]
                .wrapping_add(f1[j])
                .wrapping_add(f2[j])
                .wrapping_add(f3[j])
                .wrapping_add(f4[j]);
        }
        return;
    }

    let mut cur: *const i64 = x_col0;
    let mut span = 1usize;
    for stage in 0..d {
        let last = usize::from(stage + 1 == d);
        let lanes = 5usize - last;
        let groups = (span - 1) / 4;
        let prev = (1 + 5 * groups) * if stage == 0 { width } else { cols };
        let pitch = if last != 0 { width } else { cols };
        let next = (1 + lanes * (groups + span)) * pitch;
        let dest: *mut i64 = if last != 0 {
            z_col0
        } else if (stage & 1) == 1 {
            work_b
        } else {
            work_a
        };
        let stage_tbl = src.stage_row_idx.add(src.stage_id_off[stage] as usize);
        let tails = n / (5 * span);

        for tail in 0..tails {
            let f = cur.add(tail * 5 * prev);
            let out = dest.add(tail * next);
            sum5_i64_slices(
                out,
                f,
                f.add(prev),
                f.add(2 * prev),
                f.add(3 * prev),
                f.add(4 * prev),
                cols,
            );
            for t in last..5usize {
                ptr::copy_nonoverlapping(
                    f.add(t * prev),
                    out.add((1 + groups * lanes + (t - last)) * pitch),
                    cols,
                );
            }
            for j in 0..groups {
                let base = f.add((1 + 5 * j) * cols);
                let row_ids = *stage_tbl.add(j);
                for c in 0..5usize {
                    let y = out.add((row_ids[c] as usize) * pitch);
                    let lut_c = &PROJECTIVE_SLOT_LUT[c];
                    for t in last..5usize {
                        let sl = &lut_c[t];
                        sum5_i64_slices(
                            y.add((t - last) * pitch),
                            base.add((sl[0] as usize) * cols),
                            base.add(prev + (sl[1] as usize) * cols),
                            base.add(2 * prev + (sl[2] as usize) * cols),
                            base.add(3 * prev + (sl[3] as usize) * cols),
                            base.add(4 * prev + (sl[4] as usize) * cols),
                            cols,
                        );
                    }
                }
            }
        }
        cur = dest;
        span *= 5;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_projective_prefix_i64_avx2(
    src: &IncidenceSource,
    width: usize,
    cols: usize,
    x_col0: *const i64,
    z_col0: *mut i64,
    work_a: *mut i64,
    work_b: *mut i64,
) {
    forward_projective_prefix_i64_body(src, width, cols, x_col0, z_col0, work_a, work_b);
}

#[inline]
unsafe fn forward_projective_prefix_i64(
    src: &IncidenceSource,
    width: usize,
    cols: usize,
    x_col0: *const i64,
    z_col0: *mut i64,
    work_a: *mut i64,
    work_b: *mut i64,
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        forward_projective_prefix_i64_avx2(src, width, cols, x_col0, z_col0, work_a, work_b);
        return;
    }
    let _ = use_avx2;
    forward_projective_prefix_i64_body(src, width, cols, x_col0, z_col0, work_a, work_b);
}

unsafe fn forward_projective_prefix_i128(
    src: &IncidenceSource,
    width: usize,
    cols: usize,
    x_col0: *const i64,
    z_i128_col0: *mut i128,
    z_i64_col0: *mut i64,
    work_a: *mut i128,
    work_b: *mut i128,
    status: &AtomicI32,
) {
    let d = src.dimension as usize;
    let n = src.n as usize;

    if d == 1 {
        if !z_i128_col0.is_null() {
            for j in 0..cols {
                let v0 = (*x_col0.add(j)) as i128;
                let v1 = (*x_col0.add(width + j)) as i128;
                let v2 = (*x_col0.add(2 * width + j)) as i128;
                let v3 = (*x_col0.add(3 * width + j)) as i128;
                let v4 = (*x_col0.add(4 * width + j)) as i128;
                *z_i128_col0.add(j) = v0 + v1 + v2 + v3 + v4;
                *z_i128_col0.add(width + j) = v1;
                *z_i128_col0.add(2 * width + j) = v2;
                *z_i128_col0.add(3 * width + j) = v3;
                *z_i128_col0.add(4 * width + j) = v4;
            }
        } else {
            for t in 1..5usize {
                ptr::copy(x_col0.add(t * width), z_i64_col0.add(t * width), cols);
            }
            for j in 0..cols {
                let s = ((*x_col0.add(j)) as i128)
                    + ((*x_col0.add(width + j)) as i128)
                    + ((*x_col0.add(2 * width + j)) as i128)
                    + ((*x_col0.add(3 * width + j)) as i128)
                    + ((*x_col0.add(4 * width + j)) as i128);
                match i128_to_i64_checked(s) {
                    Some(v64) => *z_i64_col0.add(j) = v64,
                    None => status.store(T4_ERR_OVERFLOW, Ordering::Relaxed),
                }
            }
        }
        return;
    }

    // Stage 0: widen i64 -> i128 into work_a
    for tail in 0..(n / 5) {
        let f_base = x_col0.add(tail * 5 * width);
        let out = work_a.add(tail * 6 * cols);
        for j in 0..cols {
            let v0 = (*f_base.add(j)) as i128;
            let v1 = (*f_base.add(width + j)) as i128;
            let v2 = (*f_base.add(2 * width + j)) as i128;
            let v3 = (*f_base.add(3 * width + j)) as i128;
            let v4 = (*f_base.add(4 * width + j)) as i128;
            *out.add(j) = v0 + v1 + v2 + v3 + v4;
            *out.add(cols + j) = v0;
            *out.add(2 * cols + j) = v1;
            *out.add(3 * cols + j) = v2;
            *out.add(4 * cols + j) = v3;
            *out.add(5 * cols + j) = v4;
        }
    }

    let mut span = 5usize;
    for stage in 1..(d - 1) {
        let groups = (span - 1) / 4;
        let prev = (1 + 5 * groups) * cols;
        let next = (1 + 5 * (groups + span)) * cols;
        let cur: *const i128 = if (stage & 1) == 1 { work_a } else { work_b };
        let dest: *mut i128 = if (stage & 1) == 1 { work_b } else { work_a };
        let stage_tbl = src.stage_row_idx.add(src.stage_id_off[stage] as usize);
        let tails = n / (5 * span);

        for tail in 0..tails {
            let f = cur.add(tail * 5 * prev);
            let out = dest.add(tail * next);
            sum5_i128_slices(
                out,
                f,
                f.add(prev),
                f.add(2 * prev),
                f.add(3 * prev),
                f.add(4 * prev),
                cols,
            );
            for t in 0..5usize {
                ptr::copy_nonoverlapping(
                    f.add(t * prev),
                    out.add((1 + groups * 5 + t) * cols),
                    cols,
                );
            }
            for j in 0..groups {
                let base = f.add((1 + 5 * j) * cols);
                let row_ids = *stage_tbl.add(j);
                for c in 0..5usize {
                    let y = out.add((row_ids[c] as usize) * cols);
                    let lut_c = &PROJECTIVE_SLOT_LUT[c];
                    for t in 0..5usize {
                        let sl = &lut_c[t];
                        sum5_i128_slices(
                            y.add(t * cols),
                            base.add((sl[0] as usize) * cols),
                            base.add(prev + (sl[1] as usize) * cols),
                            base.add(2 * prev + (sl[2] as usize) * cols),
                            base.add(3 * prev + (sl[3] as usize) * cols),
                            base.add(4 * prev + (sl[4] as usize) * cols),
                            cols,
                        );
                    }
                }
            }
        }
        span *= 5;
    }

    let groups = (span - 1) / 4;
    let prev = (1 + 5 * groups) * cols;
    let cur: *const i128 = if ((d - 1) & 1) == 1 { work_a } else { work_b };
    let stage_tbl = src.stage_row_idx.add(src.stage_id_off[d - 1] as usize);

    if !z_i128_col0.is_null() {
        sum5_i128_slices(
            z_i128_col0,
            cur,
            cur.add(prev),
            cur.add(2 * prev),
            cur.add(3 * prev),
            cur.add(4 * prev),
            cols,
        );
        for t in 1..5usize {
            ptr::copy_nonoverlapping(
                cur.add(t * prev),
                z_i128_col0.add((1 + groups * 4 + (t - 1)) * width),
                cols,
            );
        }
        for j in 0..groups {
            let base = cur.add((1 + 5 * j) * cols);
            let row_ids = *stage_tbl.add(j);
            for c in 0..5usize {
                let y = z_i128_col0.add((row_ids[c] as usize) * width);
                let lut_c = &PROJECTIVE_SLOT_LUT[c];
                for t in 1..5usize {
                    let sl = &lut_c[t];
                    sum5_i128_slices(
                        y.add((t - 1) * width),
                        base.add((sl[0] as usize) * cols),
                        base.add(prev + (sl[1] as usize) * cols),
                        base.add(2 * prev + (sl[2] as usize) * cols),
                        base.add(3 * prev + (sl[3] as usize) * cols),
                        base.add(4 * prev + (sl[4] as usize) * cols),
                        cols,
                    );
                }
            }
        }
    } else {
        let store_checked = |dst: *mut i64, val: i128| match i128_to_i64_checked(val) {
            Some(v64) => *dst = v64,
            None => status.store(T4_ERR_OVERFLOW, Ordering::Relaxed),
        };
        for j in 0..cols {
            let s = (*cur.add(j))
                + (*cur.add(prev + j))
                + (*cur.add(2 * prev + j))
                + (*cur.add(3 * prev + j))
                + (*cur.add(4 * prev + j));
            store_checked(z_i64_col0.add(j), s);
        }
        for t in 1..5usize {
            let src_r = cur.add(t * prev);
            let dst_r = z_i64_col0.add((1 + groups * 4 + (t - 1)) * width);
            for j in 0..cols {
                store_checked(dst_r.add(j), *src_r.add(j));
            }
        }
        for j in 0..groups {
            let base = cur.add((1 + 5 * j) * cols);
            let row_ids = *stage_tbl.add(j);
            for c in 0..5usize {
                let y = z_i64_col0.add((row_ids[c] as usize) * width);
                let lut_c = &PROJECTIVE_SLOT_LUT[c];
                for t in 1..5usize {
                    let sl = &lut_c[t];
                    let dst_r = y.add((t - 1) * width);
                    for col in 0..cols {
                        let s = (*base.add((sl[0] as usize) * cols + col))
                            + (*base.add(prev + (sl[1] as usize) * cols + col))
                            + (*base.add(2 * prev + (sl[2] as usize) * cols + col))
                            + (*base.add(3 * prev + (sl[3] as usize) * cols + col))
                            + (*base.add(4 * prev + (sl[4] as usize) * cols + col));
                        store_checked(dst_r.add(col), s);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ZPrefixLane {
    FastI32,
    FastI64,
    WideI128,
}

#[inline]
fn select_projective_tile_cols(
    n: usize,
    p: usize,
    lane: ZPrefixLane,
    num_threads: u32,
    has_pool: bool,
) -> usize {
    let l2_cap = if n >= 15625 {
        match lane {
            ZPrefixLane::FastI32 => 16usize,
            ZPrefixLane::FastI64 => 8usize,
            ZPrefixLane::WideI128 => 4usize,
        }
    } else if n >= 3125 {
        match lane {
            ZPrefixLane::FastI32 => 64usize,
            ZPrefixLane::FastI64 => 32usize,
            ZPrefixLane::WideI128 => 16usize,
        }
    } else {
        64usize
    };
    let mut tile = l2_cap.min(p);
    if has_pool && num_threads > 1 && p > 8 {
        let nt = num_threads as usize;
        let per_thread = (p + nt - 1) / nt;
        let simd_aligned = ((per_thread + 7) / 8 * 8).max(8);
        if simd_aligned < tile {
            tile = simd_aligned.min(p);
        }
    }
    tile.max(1)
}

struct ZTransformSharedCtx {
    src: *const IncidenceSource,
    p_cols: usize,
    tile_cols: usize,
    lane: ZPrefixLane,
    use_avx2: bool,
    b_mat: *const i64,
    z_i64: *mut i64,
    z_i128: *mut i128,
    next_col: AtomicU32,
    status: AtomicI32,
}

unsafe extern "C" fn z_transform_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const ZTransformSharedCtx);
    let src = &*ctx.src;
    let d = src.dimension;
    let n = src.n as usize;
    let p_cols = ctx.p_cols;
    let tile = ctx.tile_cols;

    let first_col = ctx.next_col.fetch_add(tile as u32, Ordering::Relaxed) as usize;
    if first_col >= p_cols {
        return;
    }

    let work_elems = (n + n / 4) * tile;

    match ctx.lane {
        ZPrefixLane::FastI32 => {
            let work_a = if d >= 2 {
                inc_alloc_uninit::<i32>(work_elems)
            } else {
                ptr::null_mut()
            };
            let work_b = if d >= 3 {
                inc_alloc_uninit::<i32>(work_elems)
            } else {
                ptr::null_mut()
            };
            if (d >= 2 && work_a.is_null()) || (d >= 3 && work_b.is_null()) {
                inc_free(work_a);
                inc_free(work_b);
                ctx.status.store(T4_ERR_ALLOCATION_FAILED, Ordering::Relaxed);
                return;
            }
            let mut col0 = first_col;
            loop {
                let wp = (p_cols - col0).min(tile);
                forward_projective_prefix_i32(
                    src,
                    p_cols,
                    wp,
                    ctx.b_mat.add(col0),
                    ctx.z_i64.add(col0),
                    work_a,
                    work_b,
                    ctx.use_avx2,
                );
                col0 = ctx.next_col.fetch_add(tile as u32, Ordering::Relaxed) as usize;
                if col0 >= p_cols {
                    break;
                }
            }
            inc_free(work_a);
            inc_free(work_b);
        }
        ZPrefixLane::FastI64 => {
            let work_a = if d >= 2 {
                inc_alloc_uninit::<i64>(work_elems)
            } else {
                ptr::null_mut()
            };
            let work_b = if d >= 3 {
                inc_alloc_uninit::<i64>(work_elems)
            } else {
                ptr::null_mut()
            };
            if (d >= 2 && work_a.is_null()) || (d >= 3 && work_b.is_null()) {
                inc_free(work_a);
                inc_free(work_b);
                ctx.status.store(T4_ERR_ALLOCATION_FAILED, Ordering::Relaxed);
                return;
            }
            let mut col0 = first_col;
            loop {
                let wp = (p_cols - col0).min(tile);
                forward_projective_prefix_i64(
                    src,
                    p_cols,
                    wp,
                    ctx.b_mat.add(col0),
                    ctx.z_i64.add(col0),
                    work_a,
                    work_b,
                    ctx.use_avx2,
                );
                col0 = ctx.next_col.fetch_add(tile as u32, Ordering::Relaxed) as usize;
                if col0 >= p_cols {
                    break;
                }
            }
            inc_free(work_a);
            inc_free(work_b);
        }
        ZPrefixLane::WideI128 => {
            let work_a = if d >= 2 {
                inc_alloc_uninit::<i128>(work_elems)
            } else {
                ptr::null_mut()
            };
            let work_b = if d >= 3 {
                inc_alloc_uninit::<i128>(work_elems)
            } else {
                ptr::null_mut()
            };
            if (d >= 2 && work_a.is_null()) || (d >= 3 && work_b.is_null()) {
                inc_free(work_a);
                inc_free(work_b);
                ctx.status.store(T4_ERR_ALLOCATION_FAILED, Ordering::Relaxed);
                return;
            }
            let mut col0 = first_col;
            loop {
                let wp = (p_cols - col0).min(tile);
                let z128_ptr = if !ctx.z_i128.is_null() {
                    ctx.z_i128.add(col0)
                } else {
                    ptr::null_mut()
                };
                let z64_ptr = if !ctx.z_i64.is_null() {
                    ctx.z_i64.add(col0)
                } else {
                    ptr::null_mut()
                };
                forward_projective_prefix_i128(
                    src,
                    p_cols,
                    wp,
                    ctx.b_mat.add(col0),
                    z128_ptr,
                    z64_ptr,
                    work_a,
                    work_b,
                    &ctx.status,
                );
                col0 = ctx.next_col.fetch_add(tile as u32, Ordering::Relaxed) as usize;
                if col0 >= p_cols {
                    break;
                }
            }
            inc_free(work_a);
            inc_free(work_b);
        }
    }
}

/// Reference prior bucket-scatter transform preserved for regression parity checks across `d = 1..6`.
pub unsafe fn incidence_transform_z_legacy_pruned_reference(
    src_ptr: *const IncidenceSource,
    p_cols: u32,
    b_mat: *const i64,
    z_out: *mut i64,
) -> i32 {
    if src_ptr.is_null() || b_mat.is_null() || z_out.is_null() || p_cols == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let src = &*src_ptr;
    let n = src.n as usize;
    let q = src.q as usize;
    let p = p_cols as usize;
    let tile = 32usize.min(p);
    let cur_slots = inc_alloc_uninit::<i64>(n * 5 * tile);
    let nxt_slots = inc_alloc_uninit::<i64>(n * 5 * tile);
    let buckets = inc_alloc_zeroed::<i64>((2 * q * 5).max(10) * tile);
    if cur_slots.is_null() || nxt_slots.is_null() || buckets.is_null() {
        inc_free(cur_slots);
        inc_free(nxt_slots);
        inc_free(buckets);
        return T4_ERR_ALLOCATION_FAILED;
    }
    let mut col0 = 0usize;
    while col0 < p {
        let wp = (p - col0).min(tile);
        forward_pruned_chunk_i64(
            src,
            wp,
            b_mat.add(col0),
            p,
            false,
            cur_slots,
            nxt_slots,
            buckets,
        );
        for k in 0..n {
            let a = (*src.coord_p.add(k)) as usize;
            let t = (*src.coord_t.add(k)) as usize;
            let src_row = buckets.add((a * 5 + t) * wp);
            ptr::copy_nonoverlapping(src_row, z_out.add(k * p + col0), wp);
        }
        col0 += wp;
    }
    inc_free(cur_slots);
    inc_free(nxt_slots);
    inc_free(buckets);
    T4_OK
}

pub unsafe fn incidence_transform_z_impl(
    src_ptr: *const IncidenceSource,
    p_cols: u32,
    b_mat: *const i64,
    z_out: *mut i64,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut IncidenceCounters,
) -> i32 {
    if src_ptr.is_null() || b_mat.is_null() || z_out.is_null() || p_cols == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let src = &*src_ptr;
    let n = src.n as usize;
    let p = p_cols as usize;
    let max_b = max_abs_slice_i64(b_mat, n * p);
    let i32_bound = (i32::MAX as u64) / (src.n as u64);
    let fast_bound = (i64::MAX as u64) / (4u64 * (src.n as u64));

    if !counters.is_null() {
        let total_adds = src.response_adds_per_vec * (p_cols as u64);
        (*counters) = IncidenceCounters {
            multiplications: 0,
            additions: total_adds,
            divisions: 0,
            total_scalar_ops: total_adds,
        };
    }

    if max_b == 0 {
        ptr::write_bytes(z_out, 0, n * p);
        return T4_OK;
    }

    let lane = if max_b <= i32_bound {
        ZPrefixLane::FastI32
    } else if max_b <= fast_bound {
        ZPrefixLane::FastI64
    } else {
        ZPrefixLane::WideI128
    };
    let tile_cols = select_projective_tile_cols(n, p, lane, num_threads, par_fn.is_some());
    let num_tiles = ((p + tile_cols - 1) / tile_cols) as u32;
    let tasks = if par_fn.is_some() && num_threads > 1 && num_tiles > 1 {
        num_threads.min(num_tiles)
    } else {
        1
    };

    let mut ctx = ZTransformSharedCtx {
        src: src_ptr,
        p_cols: p,
        tile_cols,
        lane,
        use_avx2: cpu_has_avx2(),
        b_mat,
        z_i64: z_out,
        z_i128: ptr::null_mut(),
        next_col: AtomicU32::new(0),
        status: AtomicI32::new(T4_OK),
    };

    if tasks > 1 {
        if let Some(pf) = par_fn {
            pf(
                pool_ctx,
                tasks,
                z_transform_worker,
                (&mut ctx as *mut ZTransformSharedCtx) as *mut u8,
            );
        }
    } else {
        z_transform_worker(0, 1, (&mut ctx as *mut ZTransformSharedCtx) as *mut u8);
    }
    ctx.status.load(Ordering::Relaxed)
}

pub unsafe fn incidence_panel_destroy_impl(panel: *mut IncidenceZPanel) {
    if panel.is_null() {
        return;
    }
    inc_free((*panel).z_i64);
    inc_free((*panel).z_i128);
    inc_free(panel);
}

pub unsafe fn incidence_panel_prepare_impl(
    src_ptr: *const IncidenceSource,
    p_cols: u32,
    b_mat: *const i64,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_panel: *mut *mut IncidenceZPanel,
    counters: *mut IncidenceCounters,
) -> i32 {
    if out_panel.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_panel = ptr::null_mut();
    if src_ptr.is_null() || b_mat.is_null() || p_cols == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let src = &*src_ptr;
    let n = src.n as usize;
    let p = p_cols as usize;
    let max_b = max_abs_slice_i64(b_mat, n * p);
    let i32_bound = (i32::MAX as u64) / (src.n as u64);
    let fast_bound = (i64::MAX as u64) / (4u64 * (src.n as u64));

    if !counters.is_null() {
        let total_adds = src.response_adds_per_vec * (p_cols as u64);
        (*counters) = IncidenceCounters {
            multiplications: 0,
            additions: total_adds,
            divisions: 0,
            total_scalar_ops: total_adds,
        };
    }

    let panel = inc_alloc_zeroed::<IncidenceZPanel>(1);
    if panel.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    (*panel).src = src_ptr;
    (*panel).n_rows = src.n;
    (*panel).p_cols = p_cols;
    (*panel).max_b_abs = max_b;

    if max_b == 0 {
        (*panel).has_i64 = 1;
        *out_panel = panel;
        return T4_OK;
    }

    let use_i64 = max_b <= fast_bound;
    let lane = if max_b <= i32_bound {
        ZPrefixLane::FastI32
    } else if use_i64 {
        ZPrefixLane::FastI64
    } else {
        ZPrefixLane::WideI128
    };
    if use_i64 {
        (*panel).z_i64 = inc_alloc_uninit::<i64>(n * p);
        if (*panel).z_i64.is_null() {
            incidence_panel_destroy_impl(panel);
            return T4_ERR_ALLOCATION_FAILED;
        }
        (*panel).has_i64 = 1;
    } else {
        (*panel).z_i128 = inc_alloc_uninit::<i128>(n * p);
        if (*panel).z_i128.is_null() {
            incidence_panel_destroy_impl(panel);
            return T4_ERR_ALLOCATION_FAILED;
        }
        (*panel).has_i64 = 0;
    }

    let tile_cols = select_projective_tile_cols(n, p, lane, num_threads, par_fn.is_some());
    let num_tiles = ((p + tile_cols - 1) / tile_cols) as u32;
    let tasks = if par_fn.is_some() && num_threads > 1 && num_tiles > 1 {
        num_threads.min(num_tiles)
    } else {
        1
    };

    let mut ctx = ZTransformSharedCtx {
        src: src_ptr,
        p_cols: p,
        tile_cols,
        lane,
        use_avx2: cpu_has_avx2(),
        b_mat,
        z_i64: (*panel).z_i64,
        z_i128: (*panel).z_i128,
        next_col: AtomicU32::new(0),
        status: AtomicI32::new(T4_OK),
    };

    if tasks > 1 {
        if let Some(pf) = par_fn {
            pf(
                pool_ctx,
                tasks,
                z_transform_worker,
                (&mut ctx as *mut ZTransformSharedCtx) as *mut u8,
            );
        }
    } else {
        z_transform_worker(0, 1, (&mut ctx as *mut ZTransformSharedCtx) as *mut u8);
    }

    let st = ctx.status.load(Ordering::Relaxed);
    if st != T4_OK {
        incidence_panel_destroy_impl(panel);
        return st;
    }
    *out_panel = panel;
    T4_OK
}

/* ---------------- Blind Numerator Compilation D = q * A * R^{-1} & 4-Term Hybrid Plan ---------------- */

unsafe fn compile_incidence_numerators_i128(
    src: &IncidenceSource,
    m_rows: usize,
    a_mat: *const i64,
    d_out: *mut i128,
    out_muls: &mut u64,
    out_adds: &mut u64,
) -> i32 {
    let n = src.n as usize;
    let q = src.q as usize;
    let num_reps = src.num_reps as usize;
    let max_a = max_abs_slice_i64(a_mat, m_rows * n);
    let safe_i64_bound =
        (i64::MAX as u64) / (4u64 * (src.n as u64) * ((src.q.max(1)) as u64));

    let mut total_adds = 0u64;
    let mut total_muls = 0u64;

    if max_a <= safe_i64_bound {
        let cur_slots = inc_alloc_uninit::<i64>(n * 5);
        let nxt_slots = inc_alloc_uninit::<i64>(n * 5);
        let buckets = inc_alloc_zeroed::<i64>(2 * q * 5);
        if cur_slots.is_null() || nxt_slots.is_null() || buckets.is_null() {
            inc_free(cur_slots);
            inc_free(nxt_slots);
            inc_free(buckets);
            return T4_ERR_ALLOCATION_FAILED;
        }
        for i in 0..m_rows {
            total_adds += forward_pruned_chunk_i64(
                src,
                1,
                a_mat.add(i * n),
                1,
                true,
                cur_slots,
                nxt_slots,
                buckets,
            );
            let row_total = *buckets.add(0);
            let mut sum_s0 = 0i64;
            for r in 0..num_reps {
                let p = (*src.reps.add(r)) as usize;
                sum_s0 += *buckets.add(p * 5);
            }
            if num_reps > 1 {
                total_adds += (num_reps - 1) as u64;
            }
            let d_row = d_out.add(i * n);
            if src.mu == 0 {
                *d_row.add(0) = if num_reps > 0 { sum_s0 as i128 } else { 0 };
            } else {
                *d_row.add(0) = (sum_s0 - (src.mu as i64) * row_total) as i128;
                total_adds += 1;
                if src.mu > 1 {
                    total_muls += 1;
                }
            }
            for r in 0..num_reps {
                let p = (*src.reps.add(r)) as usize;
                let sp0 = *buckets.add(p * 5);
                for t in 1..=4usize {
                    *d_row.add(1 + 4 * r + (t - 1)) = (*buckets.add(p * 5 + t) - sp0) as i128;
                }
                total_adds += 4;
            }
        }
        inc_free(cur_slots);
        inc_free(nxt_slots);
        inc_free(buckets);
    } else {
        let cur_slots = inc_alloc_uninit::<i128>(n * 5);
        let nxt_slots = inc_alloc_uninit::<i128>(n * 5);
        let buckets = inc_alloc_zeroed::<i128>(2 * q * 5);
        if cur_slots.is_null() || nxt_slots.is_null() || buckets.is_null() {
            inc_free(cur_slots);
            inc_free(nxt_slots);
            inc_free(buckets);
            return T4_ERR_ALLOCATION_FAILED;
        }
        for i in 0..m_rows {
            total_adds += forward_pruned_chunk_i128(
                src,
                1,
                a_mat.add(i * n),
                1,
                true,
                cur_slots,
                nxt_slots,
                buckets,
            );
            let row_total = *buckets.add(0);
            let mut sum_s0 = 0i128;
            for r in 0..num_reps {
                let p = (*src.reps.add(r)) as usize;
                sum_s0 += *buckets.add(p * 5);
            }
            if num_reps > 1 {
                total_adds += (num_reps - 1) as u64;
            }
            let d_row = d_out.add(i * n);
            if src.mu == 0 {
                *d_row.add(0) = if num_reps > 0 { sum_s0 } else { 0 };
            } else {
                *d_row.add(0) = sum_s0 - (src.mu as i128) * row_total;
                total_adds += 1;
                if src.mu > 1 {
                    total_muls += 1;
                }
            }
            for r in 0..num_reps {
                let p = (*src.reps.add(r)) as usize;
                let sp0 = *buckets.add(p * 5);
                for t in 1..=4usize {
                    *d_row.add(1 + 4 * r + (t - 1)) = *buckets.add(p * 5 + t) - sp0;
                }
                total_adds += 4;
            }
        }
        inc_free(cur_slots);
        inc_free(nxt_slots);
        inc_free(buckets);
    }

    *out_muls += total_muls;
    *out_adds += total_adds;
    T4_OK
}

pub unsafe fn incidence_plan_destroy_impl(plan: *mut IncidenceHybridPlan) {
    if plan.is_null() {
        return;
    }
    inc_free((*plan).u_vec);
    inc_free((*plan).u_first_row);
    inc_free((*plan).u_rel_sign);
    inc_free((*plan).v_vec);
    inc_free((*plan).v_cols);
    inc_free((*plan).v_vals);
    inc_free((*plan).c_row_ptr);
    inc_free((*plan).c_col_idx);
    inc_free((*plan).c_values);
    inc_free((*plan).c_values_128);
    inc_free((*plan).e_row_ptr);
    inc_free((*plan).e_col_idx);
    inc_free((*plan).e_values);
    inc_free(plan);
}

unsafe fn incidence_hybrid_plan_build_internal(
    src_ptr: *const IncidenceSource,
    m_rows: u32,
    u_vec_in: *const i64,
    v_vec_in: *const i64,
    c_row_ptr_in: *const u32,
    c_col_idx_in: *const u32,
    c_vals_128_in: *const i128,
    c_denom_in: i64,
    e_row_ptr_in: *const u32,
    e_col_idx_in: *const u32,
    e_vals_in: *const i64,
    out_plan: *mut *mut IncidenceHybridPlan,
) -> i32 {
    if out_plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_plan = ptr::null_mut();
    if src_ptr.is_null() || m_rows == 0 || c_denom_in <= 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let src = &*src_ptr;
    let m = m_rows as usize;
    let n = src.n as usize;

    let c_nnz = if c_row_ptr_in.is_null() {
        0usize
    } else {
        (*c_row_ptr_in.add(m)) as usize
    };
    if c_nnz > 0 && (c_col_idx_in.is_null() || c_vals_128_in.is_null()) {
        return T4_ERR_BAD_ARGUMENT;
    }

    let e_nnz = if e_row_ptr_in.is_null() {
        0usize
    } else {
        (*e_row_ptr_in.add(m)) as usize
    };
    if e_nnz > 0 && (e_col_idx_in.is_null() || e_vals_in.is_null()) {
        return T4_ERR_BAD_ARGUMENT;
    }

    let plan = inc_alloc_zeroed::<IncidenceHybridPlan>(1);
    if plan.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    (*plan).src = src_ptr;
    (*plan).m_rows = m_rows;
    (*plan).n_cols = src.n;

    (*plan).u_vec = inc_alloc_zeroed::<i64>(m);
    (*plan).u_first_row = inc_alloc_zeroed::<u32>(m);
    (*plan).u_rel_sign = inc_alloc_zeroed::<i8>(m);
    (*plan).v_vec = inc_alloc_zeroed::<i64>(n);
    (*plan).c_row_ptr = inc_alloc_zeroed::<u32>(m + 1);
    (*plan).c_col_idx = inc_alloc_zeroed::<u32>(c_nnz.max(1));
    (*plan).c_values = inc_alloc_zeroed::<i64>(c_nnz.max(1));
    (*plan).c_values_128 = inc_alloc_zeroed::<i128>(c_nnz.max(1));
    (*plan).e_row_ptr = inc_alloc_zeroed::<u32>(m + 1);
    (*plan).e_col_idx = inc_alloc_zeroed::<u32>(e_nnz.max(1));
    (*plan).e_values = inc_alloc_zeroed::<i64>(e_nnz.max(1));

    if (*plan).u_vec.is_null()
        || (*plan).u_first_row.is_null()
        || (*plan).u_rel_sign.is_null()
        || (*plan).v_vec.is_null()
        || (*plan).c_row_ptr.is_null()
        || (*plan).c_col_idx.is_null()
        || (*plan).c_values.is_null()
        || (*plan).c_values_128.is_null()
        || (*plan).e_row_ptr.is_null()
        || (*plan).e_col_idx.is_null()
        || (*plan).e_values.is_null()
    {
        incidence_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut u_nnz = 0u32;
    let mut u_uniq = 0u32;
    if !u_vec_in.is_null() {
        ptr::copy_nonoverlapping(u_vec_in, (*plan).u_vec, m);
        for i in 0..m {
            let ui = *(*plan).u_vec.add(i);
            if ui == 0 {
                *(*plan).u_first_row.add(i) = i as u32;
                *(*plan).u_rel_sign.add(i) = 0;
                continue;
            }
            u_nnz += 1;
            let mag = abs_i64_to_u64(ui);
            let mut found = None;
            // Fast scan up to 64 prior rows (or full scan when m <= 4096) for exact |u_i| deduplication
            let search_limit = if m <= 4096 { i } else { i.min(64) };
            for prev in 0..search_limit {
                let up = *(*plan).u_vec.add(prev);
                if up != 0 && abs_i64_to_u64(up) == mag {
                    found = Some((prev as u32, if ui == up { 1i8 } else { -1i8 }));
                    break;
                }
            }
            if let Some((ref_r, sgn)) = found {
                *(*plan).u_first_row.add(i) = ref_r;
                *(*plan).u_rel_sign.add(i) = sgn;
            } else {
                *(*plan).u_first_row.add(i) = i as u32;
                *(*plan).u_rel_sign.add(i) = 1;
                u_uniq += 1;
            }
        }
    }

    let mut v_nnz = 0usize;
    if !v_vec_in.is_null() {
        ptr::copy_nonoverlapping(v_vec_in, (*plan).v_vec, n);
        for j in 0..n {
            if *(*plan).v_vec.add(j) != 0 {
                v_nnz += 1;
            }
        }
    }
    (*plan).v_cols = inc_alloc_zeroed::<u32>(v_nnz.max(1));
    (*plan).v_vals = inc_alloc_zeroed::<i64>(v_nnz.max(1));
    if (*plan).v_cols.is_null() || (*plan).v_vals.is_null() {
        incidence_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }
    if v_nnz > 0 {
        let mut vp = 0usize;
        for j in 0..n {
            let vj = *(*plan).v_vec.add(j);
            if vj != 0 {
                *(*plan).v_cols.add(vp) = j as u32;
                *(*plan).v_vals.add(vp) = vj;
                vp += 1;
            }
        }
    }

    let mut denom = c_denom_in;
    if !c_row_ptr_in.is_null() {
        ptr::copy_nonoverlapping(c_row_ptr_in, (*plan).c_row_ptr, m + 1);
        for i in 0..m {
            if *(*plan).c_row_ptr.add(i + 1) < *(*plan).c_row_ptr.add(i) {
                incidence_plan_destroy_impl(plan);
                return T4_ERR_BAD_ARGUMENT;
            }
        }
        if c_nnz > 0 {
            ptr::copy_nonoverlapping(c_col_idx_in, (*plan).c_col_idx, c_nnz);
            ptr::copy_nonoverlapping(c_vals_128_in, (*plan).c_values_128, c_nnz);
            for k in 0..c_nnz {
                if (*(*plan).c_col_idx.add(k)) >= src.n {
                    incidence_plan_destroy_impl(plan);
                    return T4_ERR_BAD_ARGUMENT;
                }
            }
            let mut g = denom;
            let mut k = 0usize;
            while k < c_nnz && g > 1 {
                g = gcd_pos_i64_i128(g, *(*plan).c_values_128.add(k));
                k += 1;
            }
            if g > 1 {
                denom /= g;
                for idx in 0..c_nnz {
                    let (qv, _) = divrem_i128_pos_i64(*(*plan).c_values_128.add(idx), g);
                    *(*plan).c_values_128.add(idx) = qv;
                }
            }
        } else {
            denom = 1;
        }
    } else {
        denom = 1;
    }

    let mut fits64 = true;
    for k in 0..c_nnz {
        match i128_to_i64_checked(*(*plan).c_values_128.add(k)) {
            Some(v64) => *(*plan).c_values.add(k) = v64,
            None => {
                *(*plan).c_values.add(k) = 0;
                fits64 = false;
            }
        }
    }

    if !e_row_ptr_in.is_null() {
        ptr::copy_nonoverlapping(e_row_ptr_in, (*plan).e_row_ptr, m + 1);
        for i in 0..m {
            if *(*plan).e_row_ptr.add(i + 1) < *(*plan).e_row_ptr.add(i) {
                incidence_plan_destroy_impl(plan);
                return T4_ERR_BAD_ARGUMENT;
            }
        }
        if e_nnz > 0 {
            ptr::copy_nonoverlapping(e_col_idx_in, (*plan).e_col_idx, e_nnz);
            ptr::copy_nonoverlapping(e_vals_in, (*plan).e_values, e_nnz);
            for k in 0..e_nnz {
                if (*(*plan).e_col_idx.add(k)) >= src.n {
                    incidence_plan_destroy_impl(plan);
                    return T4_ERR_BAD_ARGUMENT;
                }
            }
        }
    }

    let max_v_abs = max_abs_slice_i64((*plan).v_vec, n);
    let v_term_bits = if v_nnz > 0 {
        bitlen64(max_v_abs) + ceil_log2_u32((v_nnz as u32) + 1)
    } else {
        0
    };
    let n_log2 = ceil_log2_u32(src.n + 1);
    let mut max_row_bits = 0u32;
    for i in 0..m {
        let ui = *(*plan).u_vec.add(i);
        let u_bits = if ui != 0 {
            bitlen64(abs_i64_to_u64(ui)) + n_log2
        } else {
            0
        };
        let cbeg = (*(*plan).c_row_ptr.add(i)) as usize;
        let cend = (*(*plan).c_row_ptr.add(i + 1)) as usize;
        let mut c_bits = 0u32;
        if cend > cbeg {
            let mut max_ck = 0u32;
            for idx in cbeg..cend {
                let b = i128_mag_bitlen(*(*plan).c_values_128.add(idx));
                if b > max_ck {
                    max_ck = b;
                }
            }
            c_bits = max_ck + ceil_log2_u32(((cend - cbeg) as u32) + 1) + n_log2;
        }
        let ebeg = (*(*plan).e_row_ptr.add(i)) as usize;
        let eend = (*(*plan).e_row_ptr.add(i + 1)) as usize;
        let mut e_bits = 0u32;
        if eend > ebeg {
            let mut max_ek = 0u32;
            for idx in ebeg..eend {
                let b = bitlen64(abs_i64_to_u64(*(*plan).e_values.add(idx)));
                if b > max_ek {
                    max_ek = b;
                }
            }
            e_bits = max_ek + ceil_log2_u32(((eend - ebeg) as u32) + 1);
        }
        let rmax = u_bits.max(v_term_bits).max(c_bits).max(e_bits);
        if rmax + 3 > max_row_bits {
            max_row_bits = rmax + 3;
        }
    }

    (*plan).has_u = if u_nnz > 0 { 1 } else { 0 };
    (*plan).has_v = if v_nnz > 0 { 1 } else { 0 };
    (*plan).has_incidence = if c_nnz > 0 { 1 } else { 0 };
    (*plan).has_e = if e_nnz > 0 { 1 } else { 0 };
    (*plan).all_params_fit_i64 = if fits64 { 1 } else { 0 };
    (*plan).max_row_bound_bits = max_row_bits;
    (*plan).u_nnz = u_nnz;
    (*plan).u_unique_count = u_uniq;
    (*plan).v_nnz = v_nnz as u32;
    (*plan).c_nnz = c_nnz as u32;
    (*plan).e_nnz = e_nnz as u32;
    (*plan).c_denom = denom;

    (*plan).info = IncidenceHybridInfo {
        dimension: src.dimension,
        m_rows,
        n_cols: src.n,
        pad0: 0,
        retained_u_nnz: u_nnz as u64,
        unique_u_magnitudes: u_uniq as u64,
        retained_v_nnz: v_nnz as u64,
        retained_incidence_taps: c_nnz as u64,
        retained_exceptions: e_nnz as u64,
        total_retained_parameters: (u_nnz as u64)
            + (v_nnz as u64)
            + (c_nnz as u64)
            + (e_nnz as u64),
        c_denominator: denom,
        response_adds_per_col: src.response_adds_per_vec,
    };

    *out_plan = plan;
    T4_OK
}

pub unsafe fn incidence_ktap_plan_from_csr_impl(
    src_ptr: *const IncidenceSource,
    m_rows: u32,
    row_ptr: *const u32,
    col_idx: *const u32,
    values: *const i64,
    denominator: i64,
    out_plan: *mut *mut IncidenceHybridPlan,
) -> i32 {
    if out_plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_plan = ptr::null_mut();
    if src_ptr.is_null() || row_ptr.is_null() || m_rows == 0 || denominator <= 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let nnz = (*row_ptr.add(m_rows as usize)) as usize;
    if nnz > 0 && (col_idx.is_null() || values.is_null()) {
        return T4_ERR_BAD_ARGUMENT;
    }
    let vals128 = inc_alloc_uninit::<i128>(nnz.max(1));
    if vals128.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    for k in 0..nnz {
        *vals128.add(k) = (*values.add(k)) as i128;
    }
    let st = incidence_hybrid_plan_build_internal(
        src_ptr,
        m_rows,
        ptr::null(),
        ptr::null(),
        row_ptr,
        col_idx,
        vals128,
        denominator,
        ptr::null(),
        ptr::null(),
        ptr::null(),
        out_plan,
    );
    inc_free(vals128);
    st
}

pub unsafe fn incidence_hybrid_plan_from_parts_impl(
    src_ptr: *const IncidenceSource,
    m_rows: u32,
    u_vec: *const i64,
    v_vec: *const i64,
    c_row_ptr: *const u32,
    c_col_idx: *const u32,
    c_values: *const i64,
    c_denominator: i64,
    e_row_ptr: *const u32,
    e_col_idx: *const u32,
    e_values: *const i64,
    out_plan: *mut *mut IncidenceHybridPlan,
) -> i32 {
    if out_plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_plan = ptr::null_mut();
    if src_ptr.is_null() || m_rows == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let eff_denom = if c_row_ptr.is_null() { 1 } else { c_denominator };
    if eff_denom <= 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let c_nnz = if c_row_ptr.is_null() {
        0usize
    } else {
        (*c_row_ptr.add(m_rows as usize)) as usize
    };
    if c_nnz > 0 && (c_col_idx.is_null() || c_values.is_null()) {
        return T4_ERR_BAD_ARGUMENT;
    }
    let c_vals128 = inc_alloc_uninit::<i128>(c_nnz.max(1));
    if c_vals128.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    for k in 0..c_nnz {
        *c_vals128.add(k) = (*c_values.add(k)) as i128;
    }
    let st = incidence_hybrid_plan_build_internal(
        src_ptr,
        m_rows,
        u_vec,
        v_vec,
        c_row_ptr,
        c_col_idx,
        c_vals128,
        eff_denom,
        e_row_ptr,
        e_col_idx,
        e_values,
        out_plan,
    );
    inc_free(c_vals128);
    st
}

pub unsafe fn incidence_ktap_plan_compile_blind_impl(
    src_ptr: *const IncidenceSource,
    m_rows: u32,
    a_raw: *const i64,
    out_plan: *mut *mut IncidenceHybridPlan,
    out_nnz: *mut u64,
    compile_counters: *mut IncidenceCounters,
) -> i32 {
    if out_plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_plan = ptr::null_mut();
    if src_ptr.is_null() || a_raw.is_null() || m_rows == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let src = &*src_ptr;
    let m = m_rows as usize;
    let n = src.n as usize;
    let d_mat = inc_alloc_uninit::<i128>(m * n);
    if d_mat.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut cmuls = 0u64;
    let mut cadds = 0u64;
    let st = compile_incidence_numerators_i128(src, m, a_raw, d_mat, &mut cmuls, &mut cadds);
    if st != T4_OK {
        inc_free(d_mat);
        return st;
    }
    if !compile_counters.is_null() {
        (*compile_counters) = IncidenceCounters {
            multiplications: cmuls,
            additions: cadds,
            divisions: 0,
            total_scalar_ops: cmuls + cadds,
        };
    }

    let mut nnz = 0usize;
    for idx in 0..(m * n) {
        if *d_mat.add(idx) != 0 {
            nnz += 1;
        }
    }
    if !out_nnz.is_null() {
        *out_nnz = nnz as u64;
    }

    let rptr = inc_alloc_uninit::<u32>(m + 1);
    let cidx = inc_alloc_uninit::<u32>(nnz.max(1));
    let vals = inc_alloc_uninit::<i128>(nnz.max(1));
    if rptr.is_null() || cidx.is_null() || vals.is_null() {
        inc_free(d_mat);
        inc_free(rptr);
        inc_free(cidx);
        inc_free(vals);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut pos = 0usize;
    for i in 0..m {
        *rptr.add(i) = pos as u32;
        let d_row = d_mat.add(i * n);
        for k in 0..n {
            let v = *d_row.add(k);
            if v != 0 {
                *cidx.add(pos) = k as u32;
                *vals.add(pos) = v;
                pos += 1;
            }
        }
    }
    *rptr.add(m) = pos as u32;
    inc_free(d_mat);

    let st2 = incidence_hybrid_plan_build_internal(
        src_ptr,
        m_rows,
        ptr::null(),
        ptr::null(),
        rptr,
        cidx,
        vals,
        src.q as i64,
        ptr::null(),
        ptr::null(),
        ptr::null(),
        out_plan,
    );
    inc_free(rptr);
    inc_free(cidx);
    inc_free(vals);
    st2
}

pub unsafe fn incidence_plan_get_device_view_impl(
    plan_ptr: *const IncidenceHybridPlan,
    out_view: *mut IncidenceDeviceView,
) -> i32 {
    if plan_ptr.is_null() || out_view.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan_ptr;
    let src = &*p.src;
    *out_view = IncidenceDeviceView {
        dimension: src.dimension,
        n_cols: src.n,
        q_slice: src.q,
        m_rows: p.m_rows,
        has_u: p.has_u,
        has_v: p.has_v,
        has_incidence: p.has_incidence,
        has_e: p.has_e,
        all_params_fit_i64: p.all_params_fit_i64,
        max_row_bound_bits: p.max_row_bound_bits,
        v_nnz: p.v_nnz,
        c_nnz: p.c_nnz,
        e_nnz: p.e_nnz,
        pad_u32: 0,
        c_denom: p.c_denom,
        fast_b_bound: (i64::MAX as u64) / (4u64 * (src.n as u64)),
        rep_z_row_prev_ptr: src.rep_z_row_prev,
        rep_z_row_top_ptr: src.rep_z_row_top,
        u_vec_ptr: p.u_vec,
        v_cols_ptr: p.v_cols,
        v_vals_ptr: p.v_vals,
        c_row_ptr: p.c_row_ptr,
        c_col_idx: p.c_col_idx,
        c_values: p.c_values,
        e_row_ptr: p.e_row_ptr,
        e_col_idx: p.e_col_idx,
        e_values: p.e_values,
        i32_b_bound: (i32::MAX as u64) / (src.n as u64),
        stage_id_off: src.stage_id_off,
        stage_row_idx_ptr: src.stage_row_idx as *const u32,
    };
    T4_OK
}

/* ---------------- Multi-Core Parallel k-Tap & 4-Term Hybrid Readout ---------------- */

struct HybridReadoutCtx {
    plan: *const IncidenceHybridPlan,
    panel: *const IncidenceZPanel,
    b_mat: *const i64,
    sum_b_i64: *const i64,
    vb_i64: *const i64,
    sum_b_256: *const I256,
    vb_256: *const I256,
    out_mat: *mut i64,
    p_cols: usize,
    chunk_rows: u32,
    use_fast_i64: bool,
    next_row: AtomicU32,
    status: AtomicI32,
}

unsafe extern "C" fn hybrid_readout_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const HybridReadoutCtx);
    let plan = &*ctx.plan;
    let m = plan.m_rows;
    let p_cols = ctx.p_cols;
    let chunk = ctx.chunk_rows;

    if ctx.use_fast_i64 {
        let z_mat = if plan.has_incidence != 0 {
            (*ctx.panel).z_i64
        } else {
            ptr::null()
        };
        let denom = plan.c_denom;
        let div_tmp = if denom != 1 && (plan.has_u != 0 || plan.has_v != 0 || plan.has_e != 0) {
            inc_alloc_uninit::<i64>(p_cols)
        } else {
            ptr::null_mut()
        };
        if denom != 1 && (plan.has_u != 0 || plan.has_v != 0 || plan.has_e != 0) && div_tmp.is_null()
        {
            ctx.status.store(T4_ERR_ALLOCATION_FAILED, Ordering::Relaxed);
            return;
        }

        loop {
            let r0 = ctx.next_row.fetch_add(chunk, Ordering::Relaxed);
            if r0 >= m {
                break;
            }
            let r1 = (r0 + chunk).min(m);
            for i in (r0 as usize)..(r1 as usize) {
                let out_row = ctx.out_mat.add(i * p_cols);
                let ui = if plan.has_u != 0 {
                    *plan.u_vec.add(i)
                } else {
                    0
                };
                let mut seeded = false;

                if ui != 0 && plan.has_v != 0 {
                    for j in 0..p_cols {
                        *out_row.add(j) = ui * (*ctx.sum_b_i64.add(j)) + (*ctx.vb_i64.add(j));
                    }
                    seeded = true;
                } else if ui != 0 {
                    for j in 0..p_cols {
                        *out_row.add(j) = ui * (*ctx.sum_b_i64.add(j));
                    }
                    seeded = true;
                } else if plan.has_v != 0 {
                    ptr::copy_nonoverlapping(ctx.vb_i64, out_row, p_cols);
                    seeded = true;
                }

                if plan.has_incidence != 0 {
                    let cbeg = (*plan.c_row_ptr.add(i)) as usize;
                    let cend = (*plan.c_row_ptr.add(i + 1)) as usize;
                    if cend > cbeg {
                        if !seeded {
                            let c0 = *plan.c_values.add(cbeg);
                            let z0 = z_mat.add((*plan.c_col_idx.add(cbeg) as usize) * p_cols);
                            for j in 0..p_cols {
                                *out_row.add(j) = c0 * (*z0.add(j));
                            }
                            for idx in (cbeg + 1)..cend {
                                let ck = *plan.c_values.add(idx);
                                let zk = z_mat.add((*plan.c_col_idx.add(idx) as usize) * p_cols);
                                for j in 0..p_cols {
                                    *out_row.add(j) += ck * (*zk.add(j));
                                }
                            }
                            if denom != 1 {
                                for j in 0..p_cols {
                                    *out_row.add(j) /= denom;
                                }
                            }
                            seeded = true;
                        } else if denom == 1 {
                            for idx in cbeg..cend {
                                let ck = *plan.c_values.add(idx);
                                let zk = z_mat.add((*plan.c_col_idx.add(idx) as usize) * p_cols);
                                for j in 0..p_cols {
                                    *out_row.add(j) += ck * (*zk.add(j));
                                }
                            }
                        } else {
                            let c0 = *plan.c_values.add(cbeg);
                            let z0 = z_mat.add((*plan.c_col_idx.add(cbeg) as usize) * p_cols);
                            for j in 0..p_cols {
                                *div_tmp.add(j) = c0 * (*z0.add(j));
                            }
                            for idx in (cbeg + 1)..cend {
                                let ck = *plan.c_values.add(idx);
                                let zk = z_mat.add((*plan.c_col_idx.add(idx) as usize) * p_cols);
                                for j in 0..p_cols {
                                    *div_tmp.add(j) += ck * (*zk.add(j));
                                }
                            }
                            for j in 0..p_cols {
                                *out_row.add(j) += (*div_tmp.add(j)) / denom;
                            }
                        }
                    }
                }

                if plan.has_e != 0 {
                    let ebeg = (*plan.e_row_ptr.add(i)) as usize;
                    let eend = (*plan.e_row_ptr.add(i + 1)) as usize;
                    if eend > ebeg {
                        let start_idx = if !seeded {
                            let e0 = *plan.e_values.add(ebeg);
                            let b0 = ctx.b_mat.add((*plan.e_col_idx.add(ebeg) as usize) * p_cols);
                            for j in 0..p_cols {
                                *out_row.add(j) = e0 * (*b0.add(j));
                            }
                            seeded = true;
                            ebeg + 1
                        } else {
                            ebeg
                        };
                        for idx in start_idx..eend {
                            let ek = *plan.e_values.add(idx);
                            let bk = ctx.b_mat.add((*plan.e_col_idx.add(idx) as usize) * p_cols);
                            for j in 0..p_cols {
                                *out_row.add(j) += ek * (*bk.add(j));
                            }
                        }
                    }
                }

                if !seeded {
                    ptr::write_bytes(out_row, 0, p_cols);
                }
            }
        }
        inc_free(div_tmp);
    } else {
        // Exact 256-bit wide lane
        let row_acc = inc_alloc_uninit::<I256>(p_cols);
        let c_acc = inc_alloc_uninit::<I256>(p_cols);
        if row_acc.is_null() || c_acc.is_null() {
            inc_free(row_acc);
            inc_free(c_acc);
            ctx.status.store(T4_ERR_ALLOCATION_FAILED, Ordering::Relaxed);
            return;
        }
        let panel_has_i64 = if plan.has_incidence != 0 {
            (*ctx.panel).has_i64 != 0
        } else {
            true
        };

        loop {
            let r0 = ctx.next_row.fetch_add(chunk, Ordering::Relaxed);
            if r0 >= m {
                break;
            }
            let r1 = (r0 + chunk).min(m);
            for i in (r0 as usize)..(r1 as usize) {
                for j in 0..p_cols {
                    *row_acc.add(j) = I256::zero();
                }
                if plan.has_u != 0 {
                    let ui = (*plan.u_vec.add(i)) as i128;
                    if ui != 0 {
                        for j in 0..p_cols {
                            // sum_b_256 fits in i128 because sum of N i64s < 2^80
                            let sb = &*ctx.sum_b_256.add(j);
                            let sb_i128 = ((sb.w[1] as u128) << 64 | (sb.w[0] as u128)) as i128;
                            *row_acc.add(j) =
                                (*row_acc.add(j)).add(I256::mul_i128(ui, sb_i128));
                        }
                    }
                }
                if plan.has_v != 0 {
                    for j in 0..p_cols {
                        *row_acc.add(j) = (*row_acc.add(j)).add(*ctx.vb_256.add(j));
                    }
                }
                if plan.has_incidence != 0 {
                    let cbeg = (*plan.c_row_ptr.add(i)) as usize;
                    let cend = (*plan.c_row_ptr.add(i + 1)) as usize;
                    if cend > cbeg {
                        for j in 0..p_cols {
                            *c_acc.add(j) = I256::zero();
                        }
                        for idx in cbeg..cend {
                            let ck = *plan.c_values_128.add(idx);
                            let col = (*plan.c_col_idx.add(idx)) as usize;
                            if panel_has_i64 {
                                let zk = (*ctx.panel).z_i64.add(col * p_cols);
                                for j in 0..p_cols {
                                    *c_acc.add(j) = (*c_acc.add(j))
                                        .add(I256::mul_i128(ck, (*zk.add(j)) as i128));
                                }
                            } else {
                                let zk = (*ctx.panel).z_i128.add(col * p_cols);
                                for j in 0..p_cols {
                                    *c_acc.add(j) =
                                        (*c_acc.add(j)).add(I256::mul_i128(ck, *zk.add(j)));
                                }
                            }
                        }
                        for j in 0..p_cols {
                            let term = (*c_acc.add(j)).div_pos_i64(plan.c_denom);
                            *row_acc.add(j) = (*row_acc.add(j)).add(term);
                        }
                    }
                }
                if plan.has_e != 0 && !ctx.b_mat.is_null() {
                    let ebeg = (*plan.e_row_ptr.add(i)) as usize;
                    let eend = (*plan.e_row_ptr.add(i + 1)) as usize;
                    for idx in ebeg..eend {
                        let ek = (*plan.e_values.add(idx)) as i128;
                        let bk = ctx.b_mat.add((*plan.e_col_idx.add(idx) as usize) * p_cols);
                        for j in 0..p_cols {
                            *row_acc.add(j) =
                                (*row_acc.add(j)).add(I256::mul_i128(ek, (*bk.add(j)) as i128));
                        }
                    }
                }
                let out_row = ctx.out_mat.add(i * p_cols);
                for j in 0..p_cols {
                    match (*row_acc.add(j)).to_i64_checked() {
                        Some(v64) => *out_row.add(j) = v64,
                        None => {
                            ctx.status.store(T4_ERR_OVERFLOW, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        inc_free(row_acc);
        inc_free(c_acc);
    }
}

unsafe fn fill_hybrid_counters(
    plan: &IncidenceHybridPlan,
    p_cols: u64,
    include_z_adds: bool,
    counters: *mut IncidenceCounters,
) {
    if counters.is_null() {
        return;
    }
    let m = plan.m_rows as usize;
    let n = plan.n_cols as u64;
    let mut muls = 0u64;
    let mut adds = 0u64;
    let mut divs = 0u64;

    if plan.has_incidence != 0 && include_z_adds {
        adds += (*plan.src).response_adds_per_vec * p_cols;
    }
    if plan.has_u != 0 {
        if plan.has_incidence == 0 {
            adds += (n - 1) * p_cols;
        }
        muls += (plan.u_unique_count as u64) * p_cols;
    }
    if plan.has_v != 0 {
        muls += (plan.v_nnz as u64) * p_cols;
        if plan.v_nnz > 1 {
            adds += ((plan.v_nnz - 1) as u64) * p_cols;
        }
        adds += (plan.u_nnz as u64) * p_cols;
    }
    if plan.has_incidence != 0 {
        let mut active_c = 0u64;
        let mut c_adds = 0u64;
        for i in 0..m {
            let k_i = (*plan.c_row_ptr.add(i + 1) - *plan.c_row_ptr.add(i)) as u64;
            if k_i == 0 {
                continue;
            }
            active_c += 1;
            let prior = (*plan.u_vec.add(i) != 0) || (plan.has_v != 0);
            c_adds += (if prior { k_i } else { k_i - 1 }) * p_cols;
        }
        muls += (plan.c_nnz as u64) * p_cols;
        adds += c_adds;
        if plan.c_denom != 1 {
            divs += active_c * p_cols;
        }
    }
    if plan.has_e != 0 {
        let mut e_adds = 0u64;
        for i in 0..m {
            let k_i = (*plan.e_row_ptr.add(i + 1) - *plan.e_row_ptr.add(i)) as u64;
            if k_i == 0 {
                continue;
            }
            let prior = (*plan.u_vec.add(i) != 0)
                || (plan.has_v != 0)
                || (*plan.c_row_ptr.add(i + 1) > *plan.c_row_ptr.add(i));
            e_adds += (if prior { k_i } else { k_i - 1 }) * p_cols;
        }
        muls += (plan.e_nnz as u64) * p_cols;
        adds += e_adds;
    }
    (*counters) = IncidenceCounters {
        multiplications: muls,
        additions: adds,
        divisions: divs,
        total_scalar_ops: muls + adds + divs,
    };
}

pub unsafe fn incidence_execute_with_panel_impl(
    plan_ptr: *const IncidenceHybridPlan,
    panel_ptr: *const IncidenceZPanel,
    b_mat: *const i64, // required only if has_v != 0, has_e != 0, or (has_u != 0 && has_incidence == 0)
    out_mat: *mut i64,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    include_z_in_counters: bool,
    counters: *mut IncidenceCounters,
) -> i32 {
    if plan_ptr.is_null() || out_mat.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let plan = &*plan_ptr;
    let n = plan.n_cols as usize;
    let m = plan.m_rows as usize;

    let (p_cols, max_b) = if !panel_ptr.is_null() {
        let panel = &*panel_ptr;
        if panel.n_rows != plan.n_cols || panel.p_cols == 0 {
            return T4_ERR_BAD_ARGUMENT;
        }
        (panel.p_cols as usize, panel.max_b_abs)
    } else {
        return T4_ERR_BAD_ARGUMENT;
    };

    let needs_b = (plan.has_v != 0)
        || (plan.has_e != 0)
        || (plan.has_u != 0 && plan.has_incidence == 0);
    if needs_b && b_mat.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }

    fill_hybrid_counters(plan, p_cols as u64, include_z_in_counters, counters);

    if max_b == 0
        || (plan.has_u == 0 && plan.has_v == 0 && plan.has_incidence == 0 && plan.has_e == 0)
    {
        ptr::write_bytes(out_mat, 0, m * p_cols);
        return T4_OK;
    }

    let req_bits = plan.max_row_bound_bits + bitlen64(max_b);
    let panel_has_i64 = (*panel_ptr).has_i64 != 0;
    let use_fast_i64 = panel_has_i64 && (plan.all_params_fit_i64 != 0) && req_bits <= 62;

    let mut sum_b_alloc: *mut i64 = ptr::null_mut();
    let mut vb_i64: *mut i64 = ptr::null_mut();
    let mut sum_b_256: *mut I256 = ptr::null_mut();
    let mut vb_256: *mut I256 = ptr::null_mut();

    let sum_b_ptr: *const i64 = if use_fast_i64 && plan.has_u != 0 {
        if plan.has_incidence != 0 {
            (*panel_ptr).z_i64 // Row 0 of Z = R * B is already 1^T * B!
        } else {
            sum_b_alloc = inc_alloc_zeroed::<i64>(p_cols);
            if sum_b_alloc.is_null() {
                return T4_ERR_ALLOCATION_FAILED;
            }
            for k in 0..n {
                let br = b_mat.add(k * p_cols);
                for j in 0..p_cols {
                    *sum_b_alloc.add(j) += *br.add(j);
                }
            }
            sum_b_alloc
        }
    } else {
        ptr::null()
    };

    if use_fast_i64 && plan.has_v != 0 {
        vb_i64 = inc_alloc_zeroed::<i64>(p_cols);
        if vb_i64.is_null() {
            inc_free(sum_b_alloc);
            return T4_ERR_ALLOCATION_FAILED;
        }
        for idx in 0..(plan.v_nnz as usize) {
            let col = (*plan.v_cols.add(idx)) as usize;
            let vk = *plan.v_vals.add(idx);
            let br = b_mat.add(col * p_cols);
            for j in 0..p_cols {
                *vb_i64.add(j) += vk * (*br.add(j));
            }
        }
    }

    if !use_fast_i64 {
        if plan.has_u != 0 {
            sum_b_256 = inc_alloc_zeroed::<I256>(p_cols);
            if sum_b_256.is_null() {
                return T4_ERR_ALLOCATION_FAILED;
            }
            if plan.has_incidence != 0 {
                if panel_has_i64 {
                    for j in 0..p_cols {
                        *sum_b_256.add(j) = I256::from_i64(*(*panel_ptr).z_i64.add(j));
                    }
                } else {
                    for j in 0..p_cols {
                        *sum_b_256.add(j) = I256::from_i128(*(*panel_ptr).z_i128.add(j));
                    }
                }
            } else {
                for k in 0..n {
                    let br = b_mat.add(k * p_cols);
                    for j in 0..p_cols {
                        *sum_b_256.add(j) = (*sum_b_256.add(j)).add(I256::from_i64(*br.add(j)));
                    }
                }
            }
        }
        if plan.has_v != 0 {
            vb_256 = inc_alloc_zeroed::<I256>(p_cols);
            if vb_256.is_null() {
                inc_free(sum_b_256);
                return T4_ERR_ALLOCATION_FAILED;
            }
            for idx in 0..(plan.v_nnz as usize) {
                let col = (*plan.v_cols.add(idx)) as usize;
                let vk = (*plan.v_vals.add(idx)) as i128;
                let br = b_mat.add(col * p_cols);
                for j in 0..p_cols {
                    *vb_256.add(j) =
                        (*vb_256.add(j)).add(I256::mul_i128(vk, (*br.add(j)) as i128));
                }
            }
        }
    }

    let tasks = if par_fn.is_some() && num_threads > 1 && plan.m_rows >= 16 {
        num_threads.min(plan.m_rows / 4).max(1)
    } else {
        1
    };
    let chunk_rows = if tasks > 1 {
        (plan.m_rows / (tasks * 4)).clamp(4, 32)
    } else {
        plan.m_rows.max(1)
    };

    let mut ctx = HybridReadoutCtx {
        plan: plan_ptr,
        panel: panel_ptr,
        b_mat,
        sum_b_i64: sum_b_ptr,
        vb_i64,
        sum_b_256,
        vb_256,
        out_mat,
        p_cols,
        chunk_rows,
        use_fast_i64,
        next_row: AtomicU32::new(0),
        status: AtomicI32::new(T4_OK),
    };

    if tasks > 1 {
        if let Some(pf) = par_fn {
            pf(
                pool_ctx,
                tasks,
                hybrid_readout_worker,
                (&mut ctx as *mut HybridReadoutCtx) as *mut u8,
            );
        }
    } else {
        hybrid_readout_worker(0, 1, (&mut ctx as *mut HybridReadoutCtx) as *mut u8);
    }

    inc_free(sum_b_alloc);
    inc_free(vb_i64);
    inc_free(sum_b_256);
    inc_free(vb_256);
    ctx.status.load(Ordering::Relaxed)
}

pub unsafe fn incidence_execute_cpu_impl(
    plan_ptr: *const IncidenceHybridPlan,
    p_cols: u32,
    b_mat: *const i64,
    out_mat: *mut i64,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut IncidenceCounters,
) -> i32 {
    if plan_ptr.is_null() || b_mat.is_null() || out_mat.is_null() || p_cols == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let plan = &*plan_ptr;
    if plan.has_incidence != 0 {
        let mut panel: *mut IncidenceZPanel = ptr::null_mut();
        let st = incidence_panel_prepare_impl(
            plan.src,
            p_cols,
            b_mat,
            num_threads,
            par_fn,
            pool_ctx,
            &mut panel,
            ptr::null_mut(),
        );
        if st != T4_OK {
            return st;
        }
        let st2 = incidence_execute_with_panel_impl(
            plan_ptr,
            panel,
            b_mat,
            out_mat,
            num_threads,
            par_fn,
            pool_ctx,
            true,
            counters,
        );
        incidence_panel_destroy_impl(panel);
        st2
    } else {
        let max_b = max_abs_slice_i64(b_mat, (plan.n_cols as usize) * (p_cols as usize));
        let dummy_panel = IncidenceZPanel {
            src: plan.src,
            n_rows: plan.n_cols,
            p_cols,
            max_b_abs: max_b,
            has_i64: 1,
            z_i64: ptr::null_mut(),
            z_i128: ptr::null_mut(),
        };
        incidence_execute_with_panel_impl(
            plan_ptr,
            &dummy_panel,
            b_mat,
            out_mat,
            num_threads,
            par_fn,
            pool_ctx,
            false,
            counters,
        )
    }
}

/* ---------------- Blind 4-Term Hybrid Recovery (Boyer-Moore Baseline Peel + Incidence + Residual E) ---------------- */

unsafe fn bm_cancel_row_diff_i64(r_cur: *const i64, r_ref: *const i64, k_cols: usize) -> i64 {
    let mut chosen = 0i128;
    let mut votes = 0u32;
    for l in 0..k_cols {
        let diff = (*r_cur.add(l) as i128) - (*r_ref.add(l) as i128);
        if votes == 0 {
            chosen = diff;
            votes = 1;
        } else if diff == chosen {
            votes += 1;
        } else {
            votes -= 1;
        }
    }
    i128_to_i64_checked(chosen).unwrap_or(0)
}

unsafe fn bm_cancel_col_minus_u_i64(
    a_mat: *const i64,
    m_rows: usize,
    k_cols: usize,
    col_l: usize,
    u_vec: *const i64,
) -> i64 {
    let mut chosen = 0i128;
    let mut votes = 0u32;
    for i in 0..m_rows {
        let diff = (*a_mat.add(i * k_cols + col_l) as i128) - (*u_vec.add(i) as i128);
        if votes == 0 {
            chosen = diff;
            votes = 1;
        } else if diff == chosen {
            votes += 1;
        } else {
            votes -= 1;
        }
    }
    i128_to_i64_checked(chosen).unwrap_or(0)
}

pub unsafe fn incidence_hybrid_compile_blind_impl(
    src_ptr: *const IncidenceSource,
    m_rows: u32,
    a_raw: *const i64,
    max_taps_per_row: u32,
    out_plan: *mut *mut IncidenceHybridPlan,
    out_info: *mut IncidenceHybridInfo,
) -> i32 {
    if out_plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_plan = ptr::null_mut();
    if src_ptr.is_null() || a_raw.is_null() || m_rows == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let src = &*src_ptr;
    let m = m_rows as usize;
    let n = src.n as usize;
    let q = src.q as i64;
    let max_taps = if max_taps_per_row == 0 {
        n
    } else {
        (max_taps_per_row as usize).min(n)
    };

    let u_vec = inc_alloc_zeroed::<i64>(m);
    let v_vec = inc_alloc_zeroed::<i64>(n);
    let res_mat = inc_alloc_uninit::<i64>(m * n);
    let d_mat = inc_alloc_uninit::<i128>(m * n);
    if u_vec.is_null() || v_vec.is_null() || res_mat.is_null() || d_mat.is_null() {
        inc_free(u_vec);
        inc_free(v_vec);
        inc_free(res_mat);
        inc_free(d_mat);
        return T4_ERR_ALLOCATION_FAILED;
    }

    // 1. Boyer-Moore reference-row u/v baseline candidate
    for i in 1..m {
        *u_vec.add(i) = bm_cancel_row_diff_i64(a_raw.add(i * n), a_raw, n);
    }
    for j in 0..n {
        *v_vec.add(j) = bm_cancel_col_minus_u_i64(a_raw, m, n, j, u_vec);
    }

    let mut baseline_zeros = 0usize;
    let mut raw_zeros = 0usize;
    let mut baseline_fits = true;
    for i in 0..m {
        let ui = (*u_vec.add(i)) as i128;
        for j in 0..n {
            let aij = *a_raw.add(i * n + j);
            if aij == 0 {
                raw_zeros += 1;
            }
            let diff = (aij as i128) - ui - (*v_vec.add(j) as i128);
            match i128_to_i64_checked(diff) {
                Some(r64) => {
                    *res_mat.add(i * n + j) = r64;
                    if r64 == 0 {
                        baseline_zeros += 1;
                    }
                }
                None => {
                    baseline_fits = false;
                    break;
                }
            }
        }
        if !baseline_fits {
            break;
        }
    }

    let mut u_nnz_est = 0usize;
    let mut v_nnz_est = 0usize;
    for i in 0..m {
        if *u_vec.add(i) != 0 {
            u_nnz_est += 1;
        }
    }
    for j in 0..n {
        if *v_vec.add(j) != 0 {
            v_nnz_est += 1;
        }
    }
    if !baseline_fits || baseline_zeros <= raw_zeros + u_nnz_est + v_nnz_est {
        ptr::write_bytes(u_vec, 0, m);
        ptr::write_bytes(v_vec, 0, n);
        ptr::copy_nonoverlapping(a_raw, res_mat, m * n);
    }

    // 2. Exact incidence numerator transform D = q * res_mat * R^{-1}
    let mut dummy_m = 0u64;
    let mut dummy_a = 0u64;
    let st =
        compile_incidence_numerators_i128(src, m, res_mat, d_mat, &mut dummy_m, &mut dummy_a);
    if st != T4_OK {
        inc_free(u_vec);
        inc_free(v_vec);
        inc_free(res_mat);
        inc_free(d_mat);
        return st;
    }

    let c_rptr = inc_alloc_zeroed::<u32>(m + 1);
    let c_cidx = inc_alloc_zeroed::<u32>((m * max_taps).max(1));
    let c_vals = inc_alloc_zeroed::<i128>((m * max_taps).max(1));
    if c_rptr.is_null() || c_cidx.is_null() || c_vals.is_null() {
        inc_free(u_vec);
        inc_free(v_vec);
        inc_free(res_mat);
        inc_free(d_mat);
        inc_free(c_rptr);
        inc_free(c_cidx);
        inc_free(c_vals);
        return T4_ERR_ALLOCATION_FAILED;
    }

    // Precompute pair dot mod 5 helper for exact integer-tap row peel
    let mut p_dig = [0u8; 16];
    let mut j_dig = [0u8; 16];
    let mut c_pos = 0usize;
    for i in 0..m {
        *c_rptr.add(i) = c_pos as u32;
        let d_row = d_mat.add(i * n);
        let res_row = res_mat.add(i * n);

        // Count integer-divisible taps in this row
        let mut div_all = true;
        let mut row_tap_cnt = 0usize;
        for k in 1..n {
            let dk = *d_row.add(k);
            if dk != 0 {
                let (_, rem) = divrem_i128_pos_i64(dk, q);
                if rem != 0 {
                    div_all = false;
                } else {
                    row_tap_cnt += 1;
                }
            }
        }
        let d0 = *d_row.add(0);
        let (q0, rem0) = divrem_i128_pos_i64(d0, q);
        if div_all && rem0 == 0 && row_tap_cnt <= max_taps {
            // Exact zero-residual incidence row (plus folded c0 into u_vec[i] when representable)
            if q0 != 0 {
                if let Some(c0_64) = i128_to_i64_checked(q0) {
                    if let Some(new_u) = (*u_vec.add(i)).checked_add(c0_64) {
                        *u_vec.add(i) = new_u;
                    } else {
                        *c_cidx.add(c_pos) = 0;
                        *c_vals.add(c_pos) = q0;
                        c_pos += 1;
                    }
                }
            }
            for k in 1..n {
                let dk = *d_row.add(k);
                if dk != 0 {
                    let (qk, _) = divrem_i128_pos_i64(dk, q);
                    *c_cidx.add(c_pos) = k as u32;
                    *c_vals.add(c_pos) = qk;
                    c_pos += 1;
                }
            }
            ptr::write_bytes(res_row, 0, n);
        } else if row_tap_cnt > 0 && row_tap_cnt <= max_taps {
            // Peel exact integer hyperplane taps that strictly shrink row residual sparsity!
            for k in 1..n {
                let dk = *d_row.add(k);
                if dk == 0 {
                    continue;
                }
                let (qk, rem) = divrem_i128_pos_i64(dk, q);
                if rem != 0 || qk == 0 {
                    continue;
                }
                let Some(ck64) = i128_to_i64_checked(qk) else {
                    continue;
                };
                let rep_p = *src.coord_p.add(k);
                let slice_t = *src.coord_t.add(k);
                decode_base5(rep_p, src.dimension, &mut p_dig);
                let mut before_nz = 0usize;
                let mut after_nz = 0usize;
                let mut fits = true;
                for j in 0..n {
                    let cur = *res_row.add(j);
                    if cur != 0 {
                        before_nz += 1;
                    }
                    decode_base5(j as u32, src.dimension, &mut j_dig);
                    let mut dot = 0u32;
                    for s in 0..(src.dimension as usize) {
                        dot += (p_dig[s] as u32) * (j_dig[s] as u32);
                    }
                    let next = if (dot % 5) == (slice_t as u32) {
                        match cur.checked_sub(ck64) {
                            Some(v) => v,
                            None => {
                                fits = false;
                                break;
                            }
                        }
                    } else {
                        cur
                    };
                    if next != 0 {
                        after_nz += 1;
                    }
                }
                if fits && after_nz + 1 < before_nz {
                    for j in 0..n {
                        decode_base5(j as u32, src.dimension, &mut j_dig);
                        let mut dot = 0u32;
                        for s in 0..(src.dimension as usize) {
                            dot += (p_dig[s] as u32) * (j_dig[s] as u32);
                        }
                        if (dot % 5) == (slice_t as u32) {
                            *res_row.add(j) -= ck64;
                        }
                    }
                    *c_cidx.add(c_pos) = k as u32;
                    *c_vals.add(c_pos) = qk;
                    c_pos += 1;
                }
            }
        }
    }
    *c_rptr.add(m) = c_pos as u32;
    inc_free(d_mat);

    let mut e_nnz = 0usize;
    for idx in 0..(m * n) {
        if *res_mat.add(idx) != 0 {
            e_nnz += 1;
        }
    }
    let e_rptr = inc_alloc_uninit::<u32>(m + 1);
    let e_cidx = inc_alloc_uninit::<u32>(e_nnz.max(1));
    let e_vals = inc_alloc_uninit::<i64>(e_nnz.max(1));
    if e_rptr.is_null() || e_cidx.is_null() || e_vals.is_null() {
        inc_free(u_vec);
        inc_free(v_vec);
        inc_free(res_mat);
        inc_free(c_rptr);
        inc_free(c_cidx);
        inc_free(c_vals);
        inc_free(e_rptr);
        inc_free(e_cidx);
        inc_free(e_vals);
        return T4_ERR_ALLOCATION_FAILED;
    }
    let mut e_pos = 0usize;
    for i in 0..m {
        *e_rptr.add(i) = e_pos as u32;
        let rr = res_mat.add(i * n);
        for j in 0..n {
            let rv = *rr.add(j);
            if rv != 0 {
                *e_cidx.add(e_pos) = j as u32;
                *e_vals.add(e_pos) = rv;
                e_pos += 1;
            }
        }
    }
    *e_rptr.add(m) = e_pos as u32;
    inc_free(res_mat);

    let st_build = incidence_hybrid_plan_build_internal(
        src_ptr,
        m_rows,
        u_vec,
        v_vec,
        if c_pos > 0 { c_rptr } else { ptr::null() },
        c_cidx,
        c_vals,
        1,
        if e_pos > 0 { e_rptr } else { ptr::null() },
        e_cidx,
        e_vals,
        out_plan,
    );

    inc_free(u_vec);
    inc_free(v_vec);
    inc_free(c_rptr);
    inc_free(c_cidx);
    inc_free(c_vals);
    inc_free(e_rptr);
    inc_free(e_cidx);
    inc_free(e_vals);

    if st_build == T4_OK && !out_info.is_null() {
        *out_info = (**out_plan).info;
    }
    st_build
}

/// Helper for tests/benchmarks: evaluate `R[k, j]` (`1` if `<coord_p[k], j> mod 5 == coord_t[k]`, else `0`).
pub unsafe fn incidence_matrix_entry(src: &IncidenceSource, k: u32, j: u32) -> i64 {
    if k == 0 {
        return 1;
    }
    let mut p_dig = [0u8; 16];
    let mut j_dig = [0u8; 16];
    let p = *src.coord_p.add(k as usize);
    let t = *src.coord_t.add(k as usize);
    decode_base5(p, src.dimension, &mut p_dig);
    decode_base5(j, src.dimension, &mut j_dig);
    let mut dot = 0u32;
    for s in 0..(src.dimension as usize) {
        dot += (p_dig[s] as u32) * (j_dig[s] as u32);
    }
    if (dot % 5) == (t as u32) {
        1
    } else {
        0
    }
}
