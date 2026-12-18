//! Lossless Sign-Split Unsigned-Magnitude `.shared`-SRAM Exact IEEE-754 BF16 Codebook
//! and Compact `u16`/`u32` Sparse-Tail Engine (`cb10_core`).
//!
//! Exploits sign symmetry and finite-alphabet magnitude concentration of trained BF16 matrices:
//!   - `scheme = 10`: `1` sign bit + `9`-bit `512`-entry unsigned magnitude codebook
//!     (`mag_code = 511` pinned to `0x0000`), `80` `u32` words (`320 B`) per 256 weights (`1.250 B/wt`).
//!   - `scheme = 11`: `1` sign bit + `10`-bit `1024`-entry unsigned magnitude codebook
//!     (`mag_code = 1023` pinned to `0x0000`), `88` `u32` words (`352 B`) per 256 weights (`1.375 B/wt`).
//!   - `scheme = 0`: exact `O(1)` auto-optimal selector picking `10` vs `11` by minimum total packed bytes
//!     (codebook + warp-coalesced stripes + CSR sparse tail + optional bias) from the sorted magnitude histogram.
//!   - Compact CSR sparse tail stores `u16` column indices (`4 B/entry`) whenever `k_cols <= 65535`
//!     and `u32` column indices (`6 B/entry`) when `k_cols > 65535`.
//!   - Preserves every BF16 bit pattern (`0` ULP, including `-0.0 = 0x8000`) losslessly.

use core::ffi::c_void;
use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::t4_core::{
    ParallelForFn, T4_ERR_ALLOCATION_FAILED, T4_ERR_BAD_ARGUMENT, T4_ERR_NONFINITE, T4_OK,
};

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

#[inline(always)]
unsafe fn c_alloc_zeroed<T>(count: usize) -> *mut T {
    let n = if count == 0 { 1 } else { count };
    let elem = core::mem::size_of::<T>();
    if elem > 0 && n > usize::MAX / elem {
        return ptr::null_mut();
    }
    calloc(n, if elem == 0 { 1 } else { elem }) as *mut T
}

#[inline(always)]
unsafe fn c_alloc_uninit<T>(count: usize) -> *mut T {
    let n = if count == 0 { 1 } else { count };
    let elem = core::mem::size_of::<T>();
    let Some(bytes) = n.checked_mul(if elem == 0 { 1 } else { elem }) else {
        return ptr::null_mut();
    };
    malloc(bytes) as *mut T
}

#[inline(always)]
unsafe fn c_free<T>(p: *mut T) {
    if !p.is_null() {
        free(p as *mut c_void);
    }
}

pub const CB10_SCHEME_AUTO: u32 = 0;
pub const CB10_SCHEME_10BIT: u32 = 10;
pub const CB10_SCHEME_11BIT: u32 = 11;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cb10PlanInfo {
    pub m_rows: u32,
    pub k_cols: u32,
    pub num_steps: u32,
    pub scheme_bits: u32,
    pub codebook_capacity: u32,
    pub stripe_words_per_step: u32,
    pub unique_nonzero_magnitudes: u32,
    pub codebook_entries_used: u32,
    pub tail_nnz: u32,
    pub tail_cols_is_u16: u32,
    pub has_bias: u32,
    pub pad0: u32,
    pub raw_weight_bytes: u64,
    pub packed_stripes_bytes: u64,
    pub tail_bytes: u64,
    pub total_packed_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cb10DeviceView {
    pub m_rows: u32,
    pub k_cols: u32,
    pub num_steps: u32,
    pub scheme_bits: u32,
    pub codebook_capacity: u32,
    pub stripe_words_per_step: u32,
    pub tail_nnz: u32,
    pub tail_cols_is_u16: u32,
    pub has_bias: u32,
    pub pad0: u32,
    pub packed_stripes_len_u32: u64,
    pub mag_codebook_u16_ptr: *const u16,
    pub packed_stripes_u32_ptr: *const u32,
    pub tail_row_ptr: *const u32,
    pub tail_col_u16_ptr: *const u16,
    pub tail_col_u32_ptr: *const u32,
    pub tail_val_u16_ptr: *const u16,
    pub bias_u16_ptr: *const u16,
}

pub struct Cb10Plan {
    pub info: Cb10PlanInfo,
    pub packed_stripes_len_u32: usize,
    pub mag_codebook_u16: *mut u16,   // 512 or 1024 entries (last entry == 0x0000)
    pub packed_stripes_u32: *mut u32, // m_rows * num_steps * (80 or 88) u32s
    pub tail_row_ptr: *mut u32,       // m_rows + 1 u32s
    pub tail_col_u16: *mut u16,       // tail_nnz u16s when tail_cols_is_u16 == 1, else null
    pub tail_col_u32: *mut u32,       // tail_nnz u32s when tail_cols_is_u16 == 0, else null
    pub tail_val_u16: *mut u16,       // tail_nnz u16s
    pub bias_u16: *mut u16,           // m_rows u16s (or null)
}

#[inline(always)]
fn is_bf16_finite(bits: u16) -> bool {
    (bits & 0x7F80) != 0x7F80
}

/// Iterative in-place `#![no_std]` heapsort sorting `(count, mag)` descending by `count` (tie-break ascending `mag`).
fn sort_freq_descending(pairs: &mut [(u64, u16)]) {
    let n = pairs.len();
    if n <= 1 {
        return;
    }
    #[inline(always)]
    fn less_priority(a: (u64, u16), b: (u64, u16)) -> bool {
        if a.0 != b.0 {
            a.0 < b.0
        } else {
            a.1 > b.1
        }
    }
    let sift_down = |arr: &mut [(u64, u16)], mut root: usize, end: usize| {
        loop {
            let left = 2 * root + 1;
            if left >= end {
                break;
            }
            let mut swap_idx = root;
            if less_priority(arr[left], arr[swap_idx]) {
                swap_idx = left;
            }
            let right = left + 1;
            if right < end && less_priority(arr[right], arr[swap_idx]) {
                swap_idx = right;
            }
            if swap_idx == root {
                break;
            }
            arr.swap(root, swap_idx);
            root = swap_idx;
        }
    };

    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down(pairs, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        pairs.swap(0, end);
        sift_down(pairs, 0, end);
    }
}

#[repr(C)]
struct Cb10HistCtx {
    weights_ptr: *const u16,
    m_rows: usize,
    k_cols: usize,
    hist_partials: *mut u64,
    nonfinite_flag: AtomicU32,
}

unsafe extern "C" fn cb10_hist_rows_worker(task_idx: u32, num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const Cb10HistCtx);
    let m = ctx.m_rows;
    let nt = (num_tasks as usize).max(1);
    let ti = task_idx as usize;
    let r_beg = (ti * m) / nt;
    let r_end = ((ti + 1) * m) / nt;
    if r_beg >= r_end {
        return;
    }
    let k = ctx.k_cols;
    let h = slice::from_raw_parts_mut(ctx.hist_partials.add(ti * 32768), 32768);
    let chunk = slice::from_raw_parts(ctx.weights_ptr.add(r_beg * k), (r_end - r_beg) * k);
    for &w in chunk {
        if !is_bf16_finite(w) {
            ctx.nonfinite_flag.store(1, Ordering::Relaxed);
            return;
        }
        h[(w & 0x7FFF) as usize] += 1;
    }
}

#[repr(C)]
struct Cb10CountRowCtx {
    weights_ptr: *const u16,
    rev_lut_ptr: *const u16,
    m_rows: usize,
    k_cols: usize,
    row_tail_counts: *mut u32,
}

unsafe extern "C" fn cb10_count_rows_worker(task_idx: u32, num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const Cb10CountRowCtx);
    let m = ctx.m_rows;
    let nt = (num_tasks as usize).max(1);
    let ti = task_idx as usize;
    let r_beg = (ti * m) / nt;
    let r_end = ((ti + 1) * m) / nt;
    let k = ctx.k_cols;
    let lut = slice::from_raw_parts(ctx.rev_lut_ptr, 32768);

    for r in r_beg..r_end {
        let row = slice::from_raw_parts(ctx.weights_ptr.add(r * k), k);
        let mut tail_c = 0u32;
        for &w in row {
            if lut[(w & 0x7FFF) as usize] == 0xFFFF {
                tail_c += 1;
            }
        }
        *ctx.row_tail_counts.add(r) = tail_c;
    }
}

#[repr(C)]
struct Cb10PackRowCtx {
    weights_ptr: *const u16,
    rev_lut_ptr: *const u16,
    m_rows: usize,
    k_cols: usize,
    num_steps: usize,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    stripes_u32: *mut u32,
    tail_row_ptr: *const u32,
    tail_col_u16: *mut u16,
    tail_col_u32: *mut u32,
    tail_val_u16: *mut u16,
}

unsafe extern "C" fn cb10_pack_rows_worker(task_idx: u32, num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const Cb10PackRowCtx);
    let m = ctx.m_rows;
    let nt = (num_tasks as usize).max(1);
    let ti = task_idx as usize;
    let r_beg = (ti * m) / nt;
    let r_end = ((ti + 1) * m) / nt;
    let k = ctx.k_cols;
    let ns = ctx.num_steps;
    let is_cb11 = ctx.scheme_bits == CB10_SCHEME_11BIT;
    let zero_code: u32 = if is_cb11 { 1023 } else { 511 };
    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let is_u16_col = ctx.tail_cols_is_u16 != 0;
    let lut = slice::from_raw_parts(ctx.rev_lut_ptr, 32768);

    for r in r_beg..r_end {
        let row = slice::from_raw_parts(ctx.weights_ptr.add(r * k), k);
        let mut tail_pos = (*ctx.tail_row_ptr.add(r)) as usize;
        let row_stripes = ctx.stripes_u32.add(r * ns * step_words);

        for s in 0..ns {
            let sb = row_stripes.add(s * step_words);
            let sb_h2_cb10 = (sb.add(64)) as *mut u16;
            let sb_s8_cb11 = (sb.add(64)) as *mut u8;
            let sb_hi16_cb11 = (sb.add(72)) as *mut u16;

            for lane in 0..32usize {
                let k_base = s * 256 + lane * 8;
                let mut codes = [zero_code; 8];
                let mut signs: u32 = 0;

                for j in 0..8usize {
                    let col = k_base + j;
                    if col < k {
                        let w = row[col];
                        let mapped = lut[(w & 0x7FFF) as usize];
                        if mapped == 0xFFFF {
                            if is_u16_col {
                                *ctx.tail_col_u16.add(tail_pos) = col as u16;
                            } else {
                                *ctx.tail_col_u32.add(tail_pos) = col as u32;
                            }
                            *ctx.tail_val_u16.add(tail_pos) = w;
                            tail_pos += 1;
                            // Main grid slot keeps sign = 0, code = zero_code (0x0000)
                        } else {
                            codes[j] = mapped as u32;
                            signs |= (((w >> 15) & 1) as u32) << j;
                        }
                    }
                }

                let w0 = (codes[0] & 0xFF)
                    | ((codes[1] & 0xFF) << 8)
                    | ((codes[2] & 0xFF) << 16)
                    | ((codes[3] & 0xFF) << 24);
                let w1 = (codes[4] & 0xFF)
                    | ((codes[5] & 0xFF) << 8)
                    | ((codes[6] & 0xFF) << 16)
                    | ((codes[7] & 0xFF) << 24);
                *sb.add(lane) = w0;
                *sb.add(32 + lane) = w1;

                if !is_cb11 {
                    let hi8 = ((codes[0] >> 8) & 1)
                        | (((codes[1] >> 8) & 1) << 1)
                        | (((codes[2] >> 8) & 1) << 2)
                        | (((codes[3] >> 8) & 1) << 3)
                        | (((codes[4] >> 8) & 1) << 4)
                        | (((codes[5] >> 8) & 1) << 5)
                        | (((codes[6] >> 8) & 1) << 6)
                        | (((codes[7] >> 8) & 1) << 7);
                    *sb_h2_cb10.add(lane) = (signs | (hi8 << 8)) as u16;
                } else {
                    let hi16 = ((codes[0] >> 8) & 0x3)
                        | (((codes[1] >> 8) & 0x3) << 2)
                        | (((codes[2] >> 8) & 0x3) << 4)
                        | (((codes[3] >> 8) & 0x3) << 6)
                        | (((codes[4] >> 8) & 0x3) << 8)
                        | (((codes[5] >> 8) & 0x3) << 10)
                        | (((codes[6] >> 8) & 0x3) << 12)
                        | (((codes[7] >> 8) & 0x3) << 14);
                    *sb_s8_cb11.add(lane) = signs as u8;
                    *sb_hi16_cb11.add(lane) = hi16 as u16;
                }
            }
        }
    }
}

pub unsafe fn cb10_plan_destroy_impl(plan: *mut Cb10Plan) {
    if plan.is_null() {
        return;
    }
    let p = &mut *plan;
    c_free(p.mag_codebook_u16);
    c_free(p.packed_stripes_u32);
    c_free(p.tail_row_ptr);
    c_free(p.tail_col_u16);
    c_free(p.tail_col_u32);
    c_free(p.tail_val_u16);
    c_free(p.bias_u16);
    c_free(plan);
}

pub unsafe fn cb10_plan_create_impl(
    m_rows: u32,
    k_cols: u32,
    weights_row_major: *const u16,
    bias_opt: *const u16,
    scheme: u32,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut Cb10Plan,
) -> i32 {
    if out_plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_plan = ptr::null_mut();
    if m_rows == 0 || k_cols == 0 || weights_row_major.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    if scheme != CB10_SCHEME_AUTO && scheme != CB10_SCHEME_10BIT && scheme != CB10_SCHEME_11BIT {
        return T4_ERR_BAD_ARGUMENT;
    }

    let m = m_rows as usize;
    let k = k_cols as usize;
    let Some(total_elems) = m.checked_mul(k) else {
        return T4_ERR_BAD_ARGUMENT;
    };
    let num_steps = (k + 255) / 256;

    if !bias_opt.is_null() {
        let bs = slice::from_raw_parts(bias_opt, m);
        for &bw in bs {
            if !is_bf16_finite(bw) {
                return T4_ERR_NONFINITE;
            }
        }
    }

    // 1. Histogram all 32,768 unsigned 15-bit BF16 magnitudes (`w & 0x7FFF`) across [M, K]
    let hist_tasks = if par_fn.is_some() && total_elems >= 65536 {
        (num_threads.max(1) as usize).min(m).min(64).max(1)
    } else {
        1usize
    };
    let Some(hist_alloc_len) = hist_tasks.checked_mul(32768) else {
        return T4_ERR_ALLOCATION_FAILED;
    };
    let hist_partials = c_alloc_zeroed::<u64>(hist_alloc_len);
    if hist_partials.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }

    let hist_ctx = Cb10HistCtx {
        weights_ptr: weights_row_major,
        m_rows: m,
        k_cols: k,
        hist_partials,
        nonfinite_flag: AtomicU32::new(0),
    };
    if let (Some(pf), true) = (par_fn, hist_tasks > 1) {
        pf(
            pool_ctx,
            hist_tasks as u32,
            cb10_hist_rows_worker,
            (&hist_ctx as *const Cb10HistCtx) as *mut u8,
        );
    } else {
        cb10_hist_rows_worker(0, 1, (&hist_ctx as *const Cb10HistCtx) as *mut u8);
    }
    if hist_ctx.nonfinite_flag.load(Ordering::Relaxed) != 0 {
        c_free(hist_partials);
        return T4_ERR_NONFINITE;
    }

    for t in 1..hist_tasks {
        let src = slice::from_raw_parts(hist_partials.add(t * 32768), 32768);
        let dst = slice::from_raw_parts_mut(hist_partials, 32768);
        for mag in 0..32768usize {
            dst[mag] += src[mag];
        }
    }
    let hist0 = slice::from_raw_parts(hist_partials, 32768);
    let zero_mag_count = hist0[0];

    // Collect nonzero unsigned magnitudes (`mag != 0x0000`; `0x0000` is pinned at `cap - 1`)
    let pairs_buf = c_alloc_uninit::<(u64, u16)>(32768);
    if pairs_buf.is_null() {
        c_free(hist_partials);
        return T4_ERR_ALLOCATION_FAILED;
    }
    let mut nz_unique = 0usize;
    for mag in 1..32768usize {
        let c = hist0[mag];
        if c > 0 {
            *pairs_buf.add(nz_unique) = (c, mag as u16);
            nz_unique += 1;
        }
    }
    c_free(hist_partials);

    let pairs_slice = slice::from_raw_parts_mut(pairs_buf, nz_unique);
    sort_freq_descending(pairs_slice);

    // 2. Exact O(1) total byte evaluation for auto-optimal `scheme == 0`
    let is_u16_col = k_cols <= 65535;
    let tail_entry_bytes: u64 = if is_u16_col { 4 } else { 6 };
    let trp_bytes: u64 = ((m as u64) + 1) * 4;
    let bias_bytes: u64 = if !bias_opt.is_null() { (m as u64) * 2 } else { 0 };
    let total_nonzero: u64 = (total_elems as u64) - zero_mag_count;

    let mut cov10 = 0u64;
    for idx in 0..nz_unique.min(511) {
        cov10 += pairs_slice[idx].0;
    }
    let mut cov11 = cov10;
    for idx in 511..nz_unique.min(1023) {
        cov11 += pairs_slice[idx].0;
    }
    let tail_nnz_10 = total_nonzero - cov10;
    let tail_nnz_11 = total_nonzero - cov11;

    let Some(stripes_len_10) = m.checked_mul(num_steps).and_then(|v| v.checked_mul(80)) else {
        c_free(pairs_buf);
        return T4_ERR_BAD_ARGUMENT;
    };
    let Some(stripes_len_11) = m.checked_mul(num_steps).and_then(|v| v.checked_mul(88)) else {
        c_free(pairs_buf);
        return T4_ERR_BAD_ARGUMENT;
    };

    let total_10 = 1024u64
        + (stripes_len_10 as u64) * 4
        + trp_bytes
        + tail_nnz_10 * tail_entry_bytes
        + bias_bytes;
    let total_11 = 2048u64
        + (stripes_len_11 as u64) * 4
        + trp_bytes
        + tail_nnz_11 * tail_entry_bytes
        + bias_bytes;

    let chosen_scheme: u32 = match scheme {
        CB10_SCHEME_10BIT => CB10_SCHEME_10BIT,
        CB10_SCHEME_11BIT => CB10_SCHEME_11BIT,
        _ => {
            if tail_nnz_10 <= (u32::MAX as u64)
                && (total_10 <= total_11 || tail_nnz_11 > (u32::MAX as u64))
            {
                CB10_SCHEME_10BIT
            } else {
                CB10_SCHEME_11BIT
            }
        }
    };

    let is_cb11 = chosen_scheme == CB10_SCHEME_11BIT;
    let cb_cap: usize = if is_cb11 { 1024 } else { 512 };
    let zero_code: usize = cb_cap - 1;
    let stripe_words: usize = if is_cb11 { 88 } else { 80 };
    let stripes_len_u32: usize = if is_cb11 { stripes_len_11 } else { stripes_len_10 };

    let mag_codebook = c_alloc_zeroed::<u16>(cb_cap);
    let rev_lut = c_alloc_uninit::<u16>(32768);
    if mag_codebook.is_null() || rev_lut.is_null() {
        c_free(pairs_buf);
        c_free(mag_codebook);
        c_free(rev_lut);
        return T4_ERR_ALLOCATION_FAILED;
    }
    let lut_s = slice::from_raw_parts_mut(rev_lut, 32768);
    for x in lut_s.iter_mut() {
        *x = 0xFFFF;
    }
    *mag_codebook.add(zero_code) = 0x0000;
    lut_s[0x0000] = zero_code as u16;

    let used_entries = nz_unique.min(zero_code);
    for idx in 0..used_entries {
        let mag = pairs_slice[idx].1;
        *mag_codebook.add(idx) = mag;
        lut_s[mag as usize] = idx as u16;
    }
    c_free(pairs_buf);

    // 3. Count sparse tail entries per row
    let tail_row_ptr = c_alloc_zeroed::<u32>(m + 1);
    if tail_row_ptr.is_null() {
        c_free(mag_codebook);
        c_free(rev_lut);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let tasks = (num_threads.max(1) as usize).min(m).max(1) as u32;
    let count_ctx = Cb10CountRowCtx {
        weights_ptr: weights_row_major,
        rev_lut_ptr: rev_lut,
        m_rows: m,
        k_cols: k,
        row_tail_counts: tail_row_ptr,
    };
    if let (Some(pf), true) = (par_fn, tasks > 1) {
        pf(
            pool_ctx,
            tasks,
            cb10_count_rows_worker,
            (&count_ctx as *const Cb10CountRowCtx) as *mut u8,
        );
    } else {
        cb10_count_rows_worker(0, 1, (&count_ctx as *const Cb10CountRowCtx) as *mut u8);
    }

    let mut acc_tail = 0u64;
    for r in 0..m {
        let c = (*tail_row_ptr.add(r)) as u64;
        *tail_row_ptr.add(r) = acc_tail as u32;
        acc_tail += c;
        if acc_tail > (u32::MAX as u64) {
            c_free(mag_codebook);
            c_free(rev_lut);
            c_free(tail_row_ptr);
            return T4_ERR_BAD_ARGUMENT;
        }
    }
    *tail_row_ptr.add(m) = acc_tail as u32;
    let tail_nnz = acc_tail as usize;

    // 4. Allocate stripes & compact u16/u32 CSR tail buffers and pack in parallel
    let packed_stripes = c_alloc_uninit::<u32>(stripes_len_u32);
    let tail_col_u16 = if is_u16_col {
        c_alloc_uninit::<u16>(tail_nnz)
    } else {
        ptr::null_mut()
    };
    let tail_col_u32 = if !is_u16_col {
        c_alloc_uninit::<u32>(tail_nnz)
    } else {
        ptr::null_mut()
    };
    let tail_vals = c_alloc_uninit::<u16>(tail_nnz);
    let bias_copy = if !bias_opt.is_null() {
        c_alloc_uninit::<u16>(m)
    } else {
        ptr::null_mut()
    };

    let tail_col_alloc_failed =
        (is_u16_col && tail_col_u16.is_null()) || (!is_u16_col && tail_col_u32.is_null());
    if packed_stripes.is_null()
        || tail_col_alloc_failed
        || tail_vals.is_null()
        || (!bias_opt.is_null() && bias_copy.is_null())
    {
        c_free(mag_codebook);
        c_free(rev_lut);
        c_free(tail_row_ptr);
        c_free(packed_stripes);
        c_free(tail_col_u16);
        c_free(tail_col_u32);
        c_free(tail_vals);
        c_free(bias_copy);
        return T4_ERR_ALLOCATION_FAILED;
    }
    if !bias_opt.is_null() {
        ptr::copy_nonoverlapping(bias_opt, bias_copy, m);
    }

    let tail_cols_is_u16_u32: u32 = if is_u16_col { 1 } else { 0 };
    let pack_ctx = Cb10PackRowCtx {
        weights_ptr: weights_row_major,
        rev_lut_ptr: rev_lut,
        m_rows: m,
        k_cols: k,
        num_steps,
        scheme_bits: chosen_scheme,
        tail_cols_is_u16: tail_cols_is_u16_u32,
        stripes_u32: packed_stripes,
        tail_row_ptr,
        tail_col_u16,
        tail_col_u32,
        tail_val_u16: tail_vals,
    };
    if let (Some(pf), true) = (par_fn, tasks > 1) {
        pf(
            pool_ctx,
            tasks,
            cb10_pack_rows_worker,
            (&pack_ctx as *const Cb10PackRowCtx) as *mut u8,
        );
    } else {
        cb10_pack_rows_worker(0, 1, (&pack_ctx as *const Cb10PackRowCtx) as *mut u8);
    }
    c_free(rev_lut);

    let plan_ptr = c_alloc_uninit::<Cb10Plan>(1);
    if plan_ptr.is_null() {
        c_free(mag_codebook);
        c_free(tail_row_ptr);
        c_free(packed_stripes);
        c_free(tail_col_u16);
        c_free(tail_col_u32);
        c_free(tail_vals);
        c_free(bias_copy);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let cb_bytes = (cb_cap as u64) * 2;
    let stripes_bytes = (stripes_len_u32 as u64) * 4;
    let tail_bytes = trp_bytes + (tail_nnz as u64) * tail_entry_bytes;
    let total_packed_bytes = cb_bytes + stripes_bytes + tail_bytes + bias_bytes;

    ptr::write(
        plan_ptr,
        Cb10Plan {
            info: Cb10PlanInfo {
                m_rows,
                k_cols,
                num_steps: num_steps as u32,
                scheme_bits: chosen_scheme,
                codebook_capacity: cb_cap as u32,
                stripe_words_per_step: stripe_words as u32,
                unique_nonzero_magnitudes: nz_unique as u32,
                codebook_entries_used: used_entries as u32,
                tail_nnz: tail_nnz as u32,
                tail_cols_is_u16: tail_cols_is_u16_u32,
                has_bias: if !bias_opt.is_null() { 1 } else { 0 },
                pad0: 0,
                raw_weight_bytes: (total_elems as u64) * 2,
                packed_stripes_bytes: stripes_bytes,
                tail_bytes,
                total_packed_bytes,
            },
            packed_stripes_len_u32: stripes_len_u32,
            mag_codebook_u16: mag_codebook,
            packed_stripes_u32: packed_stripes,
            tail_row_ptr,
            tail_col_u16,
            tail_col_u32,
            tail_val_u16: tail_vals,
            bias_u16: bias_copy,
        },
    );
    *out_plan = plan_ptr;
    T4_OK
}

pub unsafe fn cb10_plan_get_info_impl(
    plan: *const Cb10Plan,
    out_info: *mut Cb10PlanInfo,
) -> i32 {
    if plan.is_null() || out_info.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_info = (*plan).info;
    T4_OK
}

pub unsafe fn cb10_plan_get_device_view_impl(
    plan: *const Cb10Plan,
    out_view: *mut Cb10DeviceView,
) -> i32 {
    if plan.is_null() || out_view.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan;
    *out_view = Cb10DeviceView {
        m_rows: p.info.m_rows,
        k_cols: p.info.k_cols,
        num_steps: p.info.num_steps,
        scheme_bits: p.info.scheme_bits,
        codebook_capacity: p.info.codebook_capacity,
        stripe_words_per_step: p.info.stripe_words_per_step,
        tail_nnz: p.info.tail_nnz,
        tail_cols_is_u16: p.info.tail_cols_is_u16,
        has_bias: p.info.has_bias,
        pad0: 0,
        packed_stripes_len_u32: p.packed_stripes_len_u32 as u64,
        mag_codebook_u16_ptr: p.mag_codebook_u16,
        packed_stripes_u32_ptr: p.packed_stripes_u32,
        tail_row_ptr: p.tail_row_ptr,
        tail_col_u16_ptr: p.tail_col_u16,
        tail_col_u32_ptr: p.tail_col_u32,
        tail_val_u16_ptr: p.tail_val_u16,
        bias_u16_ptr: p.bias_u16,
    };
    T4_OK
}

#[inline(always)]
unsafe fn unpack_single_row_cpu(p: &Cb10Plan, cb: &[u16], r: usize, out_row: &mut [u16]) {
    let k = p.info.k_cols as usize;
    let ns = p.info.num_steps as usize;
    let is_cb11 = p.info.scheme_bits == CB10_SCHEME_11BIT;
    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stripes = p.packed_stripes_u32.add(r * ns * step_words);

    if !is_cb11 {
        for s in 0..ns {
            let sb = row_stripes.add(s * 80);
            let sb_h2 = (sb.add(64)) as *const u16;
            for lane in 0..32usize {
                let k_base = s * 256 + lane * 8;
                if k_base >= k {
                    break;
                }
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let h2 = (*sb_h2.add(lane)) as u32;
                let lim = (k - k_base).min(8);
                for j in 0..lim {
                    let lo = if j < 4 {
                        (w0 >> (8 * j)) & 0xFF
                    } else {
                        (w1 >> (8 * (j - 4))) & 0xFF
                    };
                    let code = (lo | ((h2 >> j) & 0x0100)) as usize;
                    let sign_bit = (((h2 >> j) & 1) as u16) << 15;
                    out_row[k_base + j] = sign_bit | cb[code];
                }
            }
        }
    } else {
        for s in 0..ns {
            let sb = row_stripes.add(s * 88);
            let sb_s8 = (sb.add(64)) as *const u8;
            let sb_hi16 = (sb.add(72)) as *const u16;
            for lane in 0..32usize {
                let k_base = s * 256 + lane * 8;
                if k_base >= k {
                    break;
                }
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let s8 = (*sb_s8.add(lane)) as u32;
                let hi16 = (*sb_hi16.add(lane)) as u32;
                let lim = (k - k_base).min(8);
                for j in 0..lim {
                    let lo = if j < 4 {
                        (w0 >> (8 * j)) & 0xFF
                    } else {
                        (w1 >> (8 * (j - 4))) & 0xFF
                    };
                    let hi2 = (hi16 >> (2 * j)) & 0x3;
                    let code = (lo | (hi2 << 8)) as usize;
                    let sign_bit = (((s8 >> j) & 1) as u16) << 15;
                    out_row[k_base + j] = sign_bit | cb[code];
                }
            }
        }
    }

    let tbeg = (*p.tail_row_ptr.add(r)) as usize;
    let tend = (*p.tail_row_ptr.add(r + 1)) as usize;
    if p.info.tail_cols_is_u16 != 0 {
        for idx in tbeg..tend {
            let col = (*p.tail_col_u16.add(idx)) as usize;
            out_row[col] = *p.tail_val_u16.add(idx);
        }
    } else {
        for idx in tbeg..tend {
            let col = (*p.tail_col_u32.add(idx)) as usize;
            out_row[col] = *p.tail_val_u16.add(idx);
        }
    }
}

pub unsafe fn cb10_unpack_cpu_impl(plan: *const Cb10Plan, out_weights_bf16: *mut u16) -> i32 {
    if plan.is_null() || out_weights_bf16.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan;
    let m = p.info.m_rows as usize;
    let k = p.info.k_cols as usize;
    let cb = slice::from_raw_parts(p.mag_codebook_u16, p.info.codebook_capacity as usize);

    for r in 0..m {
        let out_row = slice::from_raw_parts_mut(out_weights_bf16.add(r * k), k);
        unpack_single_row_cpu(p, cb, r, out_row);
    }
    T4_OK
}

/// Lossless CPU row-gather directly from compressed `cb10`/`cb11` stripes + CSR tail
/// (e.g. token embedding lookup `embed_tokens[ids]` without decompressing the full table).
pub unsafe fn cb10_gather_rows_cpu_impl(
    plan: *const Cb10Plan,
    num_ids: u32,
    ids_i64: *const i64,
    out_bf16: *mut u16,
) -> i32 {
    if plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    if num_ids == 0 {
        return T4_OK;
    }
    if ids_i64.is_null() || out_bf16.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan;
    let m = p.info.m_rows as u64;
    let k = p.info.k_cols as usize;
    let n_ids = num_ids as usize;
    if n_ids.checked_mul(k).is_none() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let cb = slice::from_raw_parts(p.mag_codebook_u16, p.info.codebook_capacity as usize);
    let ids = slice::from_raw_parts(ids_i64, n_ids);

    // Pre-validate all token IDs before touching output memory
    for &id in ids {
        if id < 0 || (id as u64) >= m {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    for (out_idx, &id) in ids.iter().enumerate() {
        let out_row = slice::from_raw_parts_mut(out_bf16.add(out_idx * k), k);
        unpack_single_row_cpu(p, cb, id as usize, out_row);
    }
    T4_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cb10_cb11_auto_and_gather_bit_exact() {
        // 17 rows x 300 cols (> 1 step, non-multiple of 256), covering +0.0, -0.0, >1500 unique magnitudes
        let m = 17usize;
        let k = 300usize;
        let total = m * k;
        unsafe {
            let w_buf = c_alloc_zeroed::<u16>(total);
            let out_buf = c_alloc_zeroed::<u16>(total);
            assert!(!w_buf.is_null() && !out_buf.is_null());
            let ws = slice::from_raw_parts_mut(w_buf, total);
            for i in 0..total {
                if i % 37 == 0 {
                    ws[i] = 0x8000; // exact -0.0
                } else if i % 29 == 0 {
                    ws[i] = 0x0000; // exact +0.0
                } else {
                    let mag = (((i * 73 + 19) % 2400) + 1) as u16; // 1..=2400 finite magnitudes
                    let sign = if (i * 13 + 5) & 1 != 0 { 0x8000u16 } else { 0u16 };
                    ws[i] = sign | mag;
                }
            }

            for &scheme in &[CB10_SCHEME_10BIT, CB10_SCHEME_11BIT, CB10_SCHEME_AUTO] {
                let mut plan: *mut Cb10Plan = ptr::null_mut();
                let rc = cb10_plan_create_impl(
                    m as u32,
                    k as u32,
                    w_buf,
                    ptr::null(),
                    scheme,
                    1,
                    None,
                    ptr::null_mut(),
                    &mut plan,
                );
                assert_eq!(rc, T4_OK);
                assert!(!plan.is_null());
                let info = (*plan).info;
                assert_eq!(info.tail_cols_is_u16, 1);
                if scheme != CB10_SCHEME_AUTO {
                    assert_eq!(info.scheme_bits, scheme);
                } else {
                    assert!(info.scheme_bits == 10 || info.scheme_bits == 11);
                }

                let rc_u = cb10_unpack_cpu_impl(plan, out_buf);
                assert_eq!(rc_u, T4_OK);
                let os = slice::from_raw_parts(out_buf, total);
                for i in 0..total {
                    assert_eq!(os[i], ws[i], "mismatch at idx={} scheme={}", i, scheme);
                }

                let ids: [i64; 4] = [16, 0, 7, 16];
                let g_buf = c_alloc_zeroed::<u16>(4 * k);
                let rc_g = cb10_gather_rows_cpu_impl(plan, 4, ids.as_ptr(), g_buf);
                assert_eq!(rc_g, T4_OK);
                let gs = slice::from_raw_parts(g_buf, 4 * k);
                for (gi, &rid) in ids.iter().enumerate() {
                    let r = rid as usize;
                    assert_eq!(&gs[gi * k..(gi + 1) * k], &ws[r * k..(r + 1) * k]);
                }
                let bad_ids: [i64; 1] = [17];
                assert_eq!(
                    cb10_gather_rows_cpu_impl(plan, 1, bad_ids.as_ptr(), g_buf),
                    T4_ERR_BAD_ARGUMENT
                );
                c_free(g_buf);
                cb10_plan_destroy_impl(plan);
            }

            c_free(w_buf);
            c_free(out_buf);
        }
    }

    #[test]
    fn test_cb10_wide_u32_tail_cols() {
        let m = 1usize;
        let k = 66000usize; // > 65535 -> triggers u32 tail column storage
        unsafe {
            let w_buf = c_alloc_zeroed::<u16>(k);
            let out_buf = c_alloc_zeroed::<u16>(k);
            let ws = slice::from_raw_parts_mut(w_buf, k);
            for i in 0..600usize {
                // Force first 511 magnitudes to have count >= 2
                ws[2 * i] = (i + 1) as u16;
                ws[2 * i + 1] = 0x8000 | ((i + 1) as u16);
            }
            // Place rare magnitude near end of wide row (col > 65535)
            ws[65990] = 0xBC01;
            ws[65999] = 0x3C02;

            let mut plan: *mut Cb10Plan = ptr::null_mut();
            let rc = cb10_plan_create_impl(
                m as u32,
                k as u32,
                w_buf,
                ptr::null(),
                CB10_SCHEME_10BIT,
                1,
                None,
                ptr::null_mut(),
                &mut plan,
            );
            assert_eq!(rc, T4_OK);
            assert_eq!((*plan).info.tail_cols_is_u16, 0);
            assert!(!(*plan).tail_col_u32.is_null());
            assert!((*plan).tail_col_u16.is_null());

            assert_eq!(cb10_unpack_cpu_impl(plan, out_buf), T4_OK);
            let os = slice::from_raw_parts(out_buf, k);
            assert_eq!(os, ws);

            cb10_plan_destroy_impl(plan);
            c_free(w_buf);
            c_free(out_buf);
        }
    }
}
