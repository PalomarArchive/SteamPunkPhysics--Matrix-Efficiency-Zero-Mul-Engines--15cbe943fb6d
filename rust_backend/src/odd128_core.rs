//! Pure `#![no_std]`-compatible zero-multiplier `Odd128` pre-shift odd-significand
//! exact BF16 matrix engine (Mode 0: descending occupied-odd-bin gap fold + `(odd, rel_shift)`
//! exponent grouping + cross-row/cross-bank static shared block-subset DAG).
//!
//! Designed for single-drive (`B = 1` autoregressive decode) and small-batch (`B <= 4`)
//! exact zero-multiplier BF16 contractions where building an 81-entry 4-column ternary table
//! (`36 * ceil(K / 4)` additions per drive) exceeds the source-decode cost.
//!
//! Mathematical identities:
//! 1. Every finite nonzero BF16 word factors over `2^-133` into `sign * odd * 2^sh` with
//!    `odd in {1, 3, ..., 255}` (`128` odd bins) and `sh in [0, 260]`.
//! 2. Within row `i`, factoring `e_min_i = min(sh_ij)` and sorting occupied odd bins in
//!    strictly descending order `q_0 > q_1 > ... > q_{r-1} >= 1` with half-gaps
//!    `d_t = (q_t - q_{t+1}) / 2` (`t < r - 1`) and `d_{r-1} = (q_{r-1} - 1) / 2` yields:
//!      `sum_{t=0}^{r-1} q_t B_{q_t} = S_{r-1} + 2 * sum_{t=0}^{r-1} d_t S_t`
//!    where `S_t = sum_{u=0}^t B_{q_u}` is the running prefix sum from `q_0` down to `q_t`.
//!    When all 128 odd bins are occupied (`d_t = 1` for `t < 127`, `d_{127} = 0`), the entire
//!    128-bin odd weighting reduces to `255` additions, `1` left shift, and `0` multiplications,
//!    with zero 128-bin scratch bucket array!
//! 3. Certified `Fast64` (`i64`) -> `Fast128` (`i128`) -> `Full576` (`Big576`) dispatch
//!    evaluates the exact dyadic sum in `Z * 2^-266` (including optional single-rounded
//!    fused `[W | b]` affine BF16 bias via virtual `0x3F80` column) and projects once via
//!    IEEE-754 round-to-nearest-even (`0` ULP error, `0` general multiplications).

use core::ffi::c_void;
use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::t4_core::{
    abs_i64_to_u64, add_bf16_bias_rne, bf16_decode, big576_to_tc576, ceil_log2_u32, cpu_has_avx2,
    round_exact_big576_to_bf16, round_scaled_i128_to_bf16, round_scaled_u64_to_bf16,
    tc576_add_assign, Big576, CompiledBank, ParallelForFn, T4Counters, T4_ERR_ALLOCATION_FAILED,
    T4_ERR_BAD_ARGUMENT, T4_ERR_NONFINITE, T4_OK, T4_OUT_LIMBS,
};

pub const ODD128_DEFAULT_BLOCK_SIZE: u32 = 8;
pub const ODD128_DEFAULT_MIN_FANOUT: u32 = 2;
const ODD128_MAX_GROUP_POS: usize = 2047; // 11-bit pos_count in 4-byte Odd128ShiftGroup
const ODD128_MAX_GROUP_NEG: usize = 4095; // 12-bit neg_count in 4-byte Odd128ShiftGroup

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

#[inline(always)]
unsafe fn odd_alloc_zeroed<T>(count: usize) -> *mut T {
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
unsafe fn odd_alloc_uninit<T>(count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let n = if count == 0 { 1 } else { count };
    let Some(bytes) = n.checked_mul(elem) else {
        return ptr::null_mut();
    };
    malloc(bytes) as *mut T
}

#[inline(always)]
unsafe fn odd_realloc<T>(old: *mut T, count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let n = if count == 0 { 1 } else { count };
    let Some(bytes) = n.checked_mul(elem) else {
        return ptr::null_mut();
    };
    realloc(old as *mut c_void, bytes) as *mut T
}

#[inline(always)]
unsafe fn odd_free<T>(p: *mut T) {
    if !p.is_null() {
        free(p as *mut c_void);
    }
}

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

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Odd128RowDesc {
    pub e_min: u16,
    pub max_rel_shift: u16,
    pub nnz_bits: u8,
    pub bin_count: u8,
    pub pad0: u16,
    pub nnz_count: u32,
    pub bin_start: u32,
    pub group_base: u32,
    pub ref_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Odd128BinDesc {
    pub odd_val: u8,
    pub half_gap: u8,
    pub group_count: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Odd128ShiftGroup {
    // 4-byte header: bits [8:0] = rel_shift (0..=260), bits [19:9] = pos_count (0..=2047), bits [31:20] = neg_count (0..=4095)
    pub packed: u32,
}

impl Odd128ShiftGroup {
    #[inline(always)]
    pub const fn pack(rel_shift: u16, pos_count: u16, neg_count: u16) -> Self {
        Self {
            packed: ((rel_shift as u32) & 0x1FF)
                | (((pos_count as u32) & 0x7FF) << 9)
                | (((neg_count as u32) & 0xFFF) << 20),
        }
    }

    #[inline(always)]
    pub const fn rel_shift(self) -> u32 {
        self.packed & 0x1FF
    }

    #[inline(always)]
    pub const fn pos_count(self) -> usize {
        ((self.packed >> 9) & 0x7FF) as usize
    }

    #[inline(always)]
    pub const fn neg_count(self) -> usize {
        (self.packed >> 20) as usize
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Odd128DagNode {
    pub parent_ref: u32,
    // bit 31 = 1 if subtract (-X[col]), 0 if add (+X[col]); bits [30:0] = col_idx
    pub col_and_sign: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Odd128PlanInfo {
    pub num_banks: u32,
    pub total_rows: u32,
    pub columns: u32,
    pub block_size: u32,
    pub refs_is_u16: u32,
    pub has_affine_bias: u32,
    pub num_bins: u32,
    pub num_groups: u32,
    pub num_refs: u32,
    pub num_dag_nodes: u32,
    pub min_nonempty_row_extra: u32,
    pub max_nonempty_row_extra: u32,
    pub raw_weight_bytes: u64,
    pub packed_plan_bytes: u64,
    pub allocated_struct_bytes: u64,
    pub dag_reused_references: u64,
    pub total_nonzero_weights: u64,
    pub multi_member_groups: u64,
    pub singleton_groups: u64,
}

#[repr(C)]
pub struct Odd128Plan {
    pub num_banks: u32,
    pub total_rows: u32,
    pub columns: u32,
    pub eff_columns: u32,
    pub has_affine_bias: u32,
    pub block_size: u32,
    pub refs_is_u16: u32,
    pub has_nonempty_row: u32,
    pub min_nonempty_row_extra: u32,
    pub max_nonempty_row_extra: u32,
    pub max_row_nnz_bits: u32,
    pub num_bins: u32,
    pub num_groups: u32,
    pub num_refs: u32,
    pub num_dag: u32,
    pub per_drive_reads: u64,
    pub per_drive_slot_adds: u64,
    pub per_drive_fold_adds: u64,
    pub per_drive_shifts: u64,
    pub banks: *mut CompiledBank,
    pub rows: *mut Odd128RowDesc,
    pub bins: *mut Odd128BinDesc,
    pub groups: *mut Odd128ShiftGroup,
    pub refs_u16: *mut u16,
    pub refs_u32: *mut u32,
    pub dag: *mut Odd128DagNode,
    pub info: Odd128PlanInfo,
}

pub unsafe fn odd128_plan_destroy_impl(plan: *mut Odd128Plan) {
    if plan.is_null() {
        return;
    }
    odd_free((*plan).banks);
    odd_free((*plan).rows);
    odd_free((*plan).bins);
    odd_free((*plan).groups);
    odd_free((*plan).refs_u16);
    odd_free((*plan).refs_u32);
    odd_free((*plan).dag);
    odd_free(plan);
}

pub unsafe fn odd128_plan_get_info_impl(
    plan: *const Odd128Plan,
    out_info: *mut Odd128PlanInfo,
) -> i32 {
    if plan.is_null() || out_info.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_info = (*plan).info;
    T4_OK
}

/* ---------------- Compile-Time Data Structures & Linear Radix / Heapsort Helpers ---------------- */

#[derive(Clone, Copy)]
struct TempOddCell {
    col: u32,
    sign: i8,
    odd: u8,
    rel_shift: u16,
}

#[derive(Clone, Copy)]
struct SignedRefRaw {
    ref_idx: u32,
    sign: i8,
}

#[derive(Clone, Copy)]
struct RawGroup {
    rel_shift: u16,
    ref_start: u32,
    ref_count: u32,
}

#[derive(Clone, Copy)]
struct RawBin {
    odd_val: u8,
    half_gap: u8,
    group_start: u32,
    group_count: u32,
}

#[derive(Clone, Copy)]
struct BlockOccurrence {
    pattern: u16,
    group_idx: u32,
    use_sign: i8,
}

#[derive(Clone, Copy)]
struct BlockDagMap {
    pattern: u16,
    ref_idx: u32,
}

#[derive(Clone, Copy)]
struct GrpSub {
    group_idx: u32,
    block_id: u32,
    ref_idx: u32,
    sign: i8,
}

#[inline(always)]
fn cmp_occ(a: &BlockOccurrence, b: &BlockOccurrence) -> i32 {
    if a.pattern != b.pattern {
        return if a.pattern > b.pattern { 1 } else { -1 };
    }
    if a.group_idx != b.group_idx {
        return if a.group_idx > b.group_idx { 1 } else { -1 };
    }
    0
}

#[inline(always)]
unsafe fn sift_down_occ(arr: *mut BlockOccurrence, mut root: usize, end: usize) {
    loop {
        let mut child = root * 2 + 1;
        if child >= end {
            break;
        }
        if child + 1 < end && cmp_occ(&*arr.add(child), &*arr.add(child + 1)) < 0 {
            child += 1;
        }
        if cmp_occ(&*arr.add(root), &*arr.add(child)) < 0 {
            let tmp = *arr.add(root);
            *arr.add(root) = *arr.add(child);
            *arr.add(child) = tmp;
            root = child;
        } else {
            break;
        }
    }
}

unsafe fn heapsort_occ(arr: *mut BlockOccurrence, n: usize) {
    if n <= 1 {
        return;
    }
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down_occ(arr, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        let tmp = *arr;
        *arr = *arr.add(end);
        *arr.add(end) = tmp;
        sift_down_occ(arr, 0, end);
    }
}

unsafe fn ensure_block_dag_node(
    block_start: u32,
    pattern: u16,
    eff_columns: u32,
    max_dag_nodes: u32,
    map: *mut BlockDagMap,
    map_len: &mut usize,
    dag_arr: &mut *mut Odd128DagNode,
    dag_len: &mut u32,
    dag_cap: &mut u32,
) -> Option<u32> {
    let pos = (pattern & 0xFF) as u8;
    let neg = ((pattern >> 8) & 0xFF) as u8;
    let active = pos | neg;

    if (active & (active - 1)) == 0 {
        let bit = (active as u32).trailing_zeros();
        return Some(block_start + bit);
    }

    for i in 0..*map_len {
        let entry = *map.add(i);
        if entry.pattern == pattern {
            return Some(entry.ref_idx);
        }
    }

    // Check remaining budget before allocating parent chain (at most 7 nodes for g <= 8).
    let needed = (active.count_ones()).saturating_sub(1);
    if (*dag_len).saturating_add(needed) > max_dag_nodes {
        return Some(u32::MAX); // Signal budget full without allocation error
    }

    let mut hi_bit = 0u32;
    let mut b = 7u32;
    while b > 0 {
        if ((active >> b) & 1) != 0 {
            hi_bit = b;
            break;
        }
        b -= 1;
    }
    let bit_mask = 1u8 << hi_bit;
    let hi_is_neg = (pos & bit_mask) == 0;
    let parent_pat = ((pos & !bit_mask) as u16) | (((neg & !bit_mask) as u16) << 8);

    let parent_ref = ensure_block_dag_node(
        block_start,
        parent_pat,
        eff_columns,
        max_dag_nodes,
        map,
        map_len,
        dag_arr,
        dag_len,
        dag_cap,
    )?;
    if parent_ref == u32::MAX {
        return Some(u32::MAX);
    }

    if *dag_len >= *dag_cap {
        let ncap = if *dag_cap == 0 {
            256
        } else if *dag_cap > u32::MAX / 2 {
            return None;
        } else {
            (*dag_cap) * 2
        };
        let narr = odd_realloc(*dag_arr, ncap as usize);
        if narr.is_null() {
            return None;
        }
        *dag_arr = narr;
        *dag_cap = ncap;
    }

    let node_id = *dag_len;
    let col_idx = block_start + hi_bit;
    (*(*dag_arr).add(node_id as usize)) = Odd128DagNode {
        parent_ref,
        col_and_sign: col_idx | (if hi_is_neg { 0x8000_0000 } else { 0 }),
    };
    *dag_len += 1;

    let ref_idx = eff_columns + node_id;
    (*map.add(*map_len)) = BlockDagMap { pattern, ref_idx };
    *map_len += 1;
    Some(ref_idx)
}

pub unsafe fn odd128_plan_create_impl(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut Odd128Plan,
) -> i32 {
    odd128_plan_create_affine_impl(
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

pub unsafe fn odd128_plan_create_affine_impl(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut Odd128Plan,
) -> i32 {
    odd128_plan_create_configured_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        bank_biases,
        ODD128_DEFAULT_BLOCK_SIZE,
        ODD128_DEFAULT_MIN_FANOUT,
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

struct OddRowChunkResult {
    status: i32,
    r_begin: u32,
    r_end: u32,
    bins: *mut RawBin,
    num_bins: u32,
    groups: *mut RawGroup,
    num_groups: u32,
    refs: *mut SignedRefRaw,
    num_refs: u32,
    total_nnz: u64,
    bin_base: u32,
    group_base: u32,
    ref_base: u32,
}

struct OddCompileCtx {
    num_banks: u32,
    total_rows: u32,
    input_columns: u32,
    eff_columns: u32,
    has_affine_bias: bool,
    num_chunks: u32,
    next_chunk: AtomicU32,
    banks: *const CompiledBank,
    bank_weights: *const *const u16,
    bank_biases: *const *const u16,
    rows: *mut Odd128RowDesc,
    chunks: *mut OddRowChunkResult,
}

unsafe fn compile_odd_row_chunk(
    ctx: &OddCompileCtx,
    c_idx: u32,
    cell_a: *mut TempOddCell,
    cell_b: *mut TempOddCell,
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
    if cell_a.is_null() || cell_b.is_null() {
        chunk.status = T4_ERR_ALLOCATION_FAILED;
        return;
    }

    let chunk_rows = (r_end - r_begin) as usize;
    let input_cols = ctx.input_columns as usize;
    let eff_cols = ctx.eff_columns as usize;

    let mut bins_cap = chunk_rows.saturating_mul(32).saturating_add(16).min(1 << 28);
    let mut grps_cap = chunk_rows.saturating_mul(64).saturating_add(32).min(1 << 28);
    let mut refs_cap = chunk_rows
        .saturating_mul(eff_cols / 2 + 1)
        .saturating_add(64)
        .min(1 << 29);

    let mut bins_ptr = odd_alloc_uninit::<RawBin>(bins_cap);
    let mut grps_ptr = odd_alloc_uninit::<RawGroup>(grps_cap);
    let mut refs_ptr = odd_alloc_uninit::<SignedRefRaw>(refs_cap);
    if bins_ptr.is_null() || grps_ptr.is_null() || refs_ptr.is_null() {
        odd_free(bins_ptr);
        odd_free(grps_ptr);
        odd_free(refs_ptr);
        chunk.status = T4_ERR_ALLOCATION_FAILED;
        return;
    }

    let mut num_bins = 0usize;
    let mut num_groups = 0usize;
    let mut num_refs = 0usize;
    let mut total_nnz = 0u64;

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
            let w_row = w_mat.add(local_r * input_cols);
            let mut nnz = 0usize;
            let mut e_min: u16 = 0xFFFF;
            let mut e_max: u16 = 0;

            for c in 0..eff_cols {
                let word = if c < input_cols {
                    *w_row.add(c)
                } else if !b_bias.is_null() {
                    *b_bias.add(local_r)
                } else {
                    0x0000
                };
                match bf16_decode(word) {
                    Ok((0, _, _)) => {}
                    Ok((sgn, odd, sh)) => {
                        if sh < e_min {
                            e_min = sh;
                        }
                        if sh > e_max {
                            e_max = sh;
                        }
                        (*cell_a.add(nnz)) = TempOddCell {
                            col: c as u32,
                            sign: sgn as i8,
                            odd,
                            rel_shift: sh,
                        };
                        nnz += 1;
                    }
                    Err(code) => {
                        odd_free(bins_ptr);
                        odd_free(grps_ptr);
                        odd_free(refs_ptr);
                        chunk.status = code;
                        return;
                    }
                }
            }

            let crow = &mut *ctx.rows.add(gr as usize);
            crow.nnz_count = nnz as u32;
            crow.nnz_bits = ceil_log2_u32(nnz as u32) as u8;
            crow.pad0 = 0;
            crow.bin_start = num_bins as u32;
            crow.group_base = 0;
            crow.ref_base = 0;

            if nnz == 0 {
                crow.e_min = 0;
                crow.max_rel_shift = 0;
                crow.bin_count = 0;
                continue;
            }

            total_nnz += nnz as u64;
            let max_rel = (e_max - e_min) as usize;
            crow.e_min = e_min;
            crow.max_rel_shift = max_rel as u16;

            // O(nnz) stable 2-pass radix sort:
            // Pass 1: rel_shift ascending (0..=max_rel <= 260), preserving ascending col!
            let mut sh_cnt = [0u32; 264];
            let mut sh_off = [0u32; 264];
            for k in 0..nnz {
                let c = &mut *cell_a.add(k);
                c.rel_shift -= e_min;
                sh_cnt[c.rel_shift as usize] += 1;
            }
            let mut run = 0u32;
            for s in 0..=max_rel {
                sh_off[s] = run;
                run += sh_cnt[s];
            }
            for k in 0..nnz {
                let c = *cell_a.add(k);
                let pos = sh_off[c.rel_shift as usize] as usize;
                sh_off[c.rel_shift as usize] += 1;
                *cell_b.add(pos) = c;
            }

            // Pass 2: odd bin descending (127 down to 0), preserving ascending rel_shift & col!
            let mut odd_cnt = [0u32; 128];
            let mut odd_off = [0u32; 128];
            for k in 0..nnz {
                let bi = ((*cell_b.add(k)).odd as usize - 1) >> 1;
                odd_cnt[bi] += 1;
            }
            run = 0;
            let mut bi_rev = 128usize;
            while bi_rev > 0 {
                bi_rev -= 1;
                odd_off[bi_rev] = run;
                run += odd_cnt[bi_rev];
            }
            for k in 0..nnz {
                let c = *cell_b.add(k);
                let bi = (c.odd as usize - 1) >> 1;
                let pos = odd_off[bi] as usize;
                odd_off[bi] += 1;
                *cell_a.add(pos) = c;
            }

            if num_refs + nnz > refs_cap {
                while num_refs + nnz > refs_cap {
                    if refs_cap > (u32::MAX as usize / 2) {
                        odd_free(bins_ptr);
                        odd_free(grps_ptr);
                        odd_free(refs_ptr);
                        chunk.status = T4_ERR_ALLOCATION_FAILED;
                        return;
                    }
                    refs_cap *= 2;
                }
                let nr = odd_realloc(refs_ptr, refs_cap);
                if nr.is_null() {
                    odd_free(bins_ptr);
                    odd_free(grps_ptr);
                    odd_free(refs_ptr);
                    chunk.status = T4_ERR_ALLOCATION_FAILED;
                    return;
                }
                refs_ptr = nr;
            }

            let mut idx = 0usize;
            let mut row_bins_added = 0u32;
            while idx < nnz {
                let cur_odd = (*cell_a.add(idx)).odd;
                let grp_start = num_groups as u32;
                let mut bin_grps = 0u32;

                while idx < nnz && (*cell_a.add(idx)).odd == cur_odd {
                    let cur_sh = (*cell_a.add(idx)).rel_shift;
                    let ref_start = num_refs as u32;
                    let mut grp_refs = 0u32;
                    while idx < nnz
                        && (*cell_a.add(idx)).odd == cur_odd
                        && (*cell_a.add(idx)).rel_shift == cur_sh
                    {
                        let c = *cell_a.add(idx);
                        (*refs_ptr.add(num_refs)) = SignedRefRaw {
                            ref_idx: c.col,
                            sign: c.sign,
                        };
                        num_refs += 1;
                        grp_refs += 1;
                        idx += 1;
                    }
                    if num_groups >= grps_cap {
                        if grps_cap > (u32::MAX as usize / 2) {
                            odd_free(bins_ptr);
                            odd_free(grps_ptr);
                            odd_free(refs_ptr);
                            chunk.status = T4_ERR_ALLOCATION_FAILED;
                            return;
                        }
                        grps_cap *= 2;
                        let ng = odd_realloc(grps_ptr, grps_cap);
                        if ng.is_null() {
                            odd_free(bins_ptr);
                            odd_free(grps_ptr);
                            odd_free(refs_ptr);
                            chunk.status = T4_ERR_ALLOCATION_FAILED;
                            return;
                        }
                        grps_ptr = ng;
                    }
                    (*grps_ptr.add(num_groups)) = RawGroup {
                        rel_shift: cur_sh,
                        ref_start,
                        ref_count: grp_refs,
                    };
                    num_groups += 1;
                    bin_grps += 1;
                }

                if num_bins >= bins_cap {
                    if bins_cap > (u32::MAX as usize / 2) {
                        odd_free(bins_ptr);
                        odd_free(grps_ptr);
                        odd_free(refs_ptr);
                        chunk.status = T4_ERR_ALLOCATION_FAILED;
                        return;
                    }
                    bins_cap *= 2;
                    let nb = odd_realloc(bins_ptr, bins_cap);
                    if nb.is_null() {
                        odd_free(bins_ptr);
                        odd_free(grps_ptr);
                        odd_free(refs_ptr);
                        chunk.status = T4_ERR_ALLOCATION_FAILED;
                        return;
                    }
                    bins_ptr = nb;
                }
                let next_odd = if idx < nnz { (*cell_a.add(idx)).odd } else { 1 };
                let half_gap = (cur_odd - next_odd) >> 1;
                (*bins_ptr.add(num_bins)) = RawBin {
                    odd_val: cur_odd,
                    half_gap,
                    group_start: grp_start,
                    group_count: bin_grps,
                };
                num_bins += 1;
                row_bins_added += 1;
            }
            crow.bin_count = row_bins_added as u8;
        }
    }

    chunk.status = T4_OK;
    chunk.bins = bins_ptr;
    chunk.num_bins = num_bins as u32;
    chunk.groups = grps_ptr;
    chunk.num_groups = num_groups as u32;
    chunk.refs = refs_ptr;
    chunk.num_refs = num_refs as u32;
    chunk.total_nnz = total_nnz;
}

unsafe extern "C" fn compile_odd_chunk_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const OddCompileCtx);
    let first = ctx.next_chunk.fetch_add(1, Ordering::Relaxed);
    if first >= ctx.num_chunks {
        return;
    }
    let eff = ctx.eff_columns as usize;
    let cell_a = odd_alloc_uninit::<TempOddCell>(eff + 4);
    let cell_b = odd_alloc_uninit::<TempOddCell>(eff + 4);

    compile_odd_row_chunk(ctx, first, cell_a, cell_b);
    loop {
        let c_idx = ctx.next_chunk.fetch_add(1, Ordering::Relaxed);
        if c_idx >= ctx.num_chunks {
            break;
        }
        compile_odd_row_chunk(ctx, c_idx, cell_a, cell_b);
    }

    odd_free(cell_a);
    odd_free(cell_b);
}

pub unsafe fn odd128_plan_create_configured_impl(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    bank_biases: *const *const u16,
    block_size: u32,
    min_dag_fanout: u32,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut Odd128Plan,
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
    if block_size != 0 && !(2..=8).contains(&block_size) {
        return T4_ERR_BAD_ARGUMENT;
    }
    let min_fanout = if min_dag_fanout < 2 { 2 } else { min_dag_fanout };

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
        || total_rows64.saturating_mul(eff_columns as u64) > ((u32::MAX as u64) / 2)
    {
        return T4_ERR_BAD_ARGUMENT;
    }
    let total_rows = total_rows64 as u32;

    let plan = odd_alloc_zeroed::<Odd128Plan>(1);
    if plan.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    (*plan).num_banks = num_banks;
    (*plan).total_rows = total_rows;
    (*plan).columns = columns;
    (*plan).eff_columns = eff_columns;
    (*plan).has_affine_bias = if has_affine_bias { 1 } else { 0 };
    (*plan).block_size = block_size;
    (*plan).banks = odd_alloc_zeroed::<CompiledBank>(num_banks as usize);
    (*plan).rows = odd_alloc_zeroed::<Odd128RowDesc>(total_rows as usize);
    if (*plan).banks.is_null() || (*plan).rows.is_null() {
        odd128_plan_destroy_impl(plan);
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

    let chunks = odd_alloc_zeroed::<OddRowChunkResult>(num_chunks as usize);
    if chunks.is_null() {
        odd128_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut cctx = OddCompileCtx {
        num_banks,
        total_rows,
        input_columns: columns,
        eff_columns,
        has_affine_bias,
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
                compile_odd_chunk_worker,
                (&mut cctx as *mut OddCompileCtx) as *mut u8,
            );
        }
    } else {
        compile_odd_chunk_worker(0, 1, (&mut cctx as *mut OddCompileCtx) as *mut u8);
    }

    let mut tot_bins64 = 0u64;
    let mut tot_grps64 = 0u64;
    let mut tot_refs64 = 0u64;
    let mut tot_nnz = 0u64;
    let mut first_err = T4_OK;

    for t in 0..(num_chunks as usize) {
        let ch = &mut *chunks.add(t);
        if ch.status != T4_OK && first_err == T4_OK {
            first_err = ch.status;
        }
        ch.bin_base = tot_bins64 as u32;
        ch.group_base = tot_grps64 as u32;
        ch.ref_base = tot_refs64 as u32;
        tot_bins64 += ch.num_bins as u64;
        tot_grps64 += ch.num_groups as u64;
        tot_refs64 += ch.num_refs as u64;
        tot_nnz += ch.total_nnz;
    }

    let free_chunks = |chunks_ptr: *mut OddRowChunkResult, cnt: usize| {
        for t in 0..cnt {
            let ch = &*chunks_ptr.add(t);
            odd_free(ch.bins);
            odd_free(ch.groups);
            odd_free(ch.refs);
        }
        odd_free(chunks_ptr);
    };

    if first_err != T4_OK
        || tot_bins64 > (u32::MAX as u64)
        || tot_grps64 > (u32::MAX as u64)
        || tot_refs64 > (u32::MAX as u64)
    {
        free_chunks(chunks, num_chunks as usize);
        odd128_plan_destroy_impl(plan);
        return if first_err != T4_OK {
            first_err
        } else {
            T4_ERR_ALLOCATION_FAILED
        };
    }

    let tot_raw_bins = tot_bins64 as usize;
    let tot_raw_grps = tot_grps64 as usize;
    let mut tot_raw_refs = tot_refs64 as usize;

    let raw_bins = odd_alloc_uninit::<RawBin>(tot_raw_bins.max(1));
    let raw_grps = odd_alloc_uninit::<RawGroup>(tot_raw_grps.max(1));
    let mut raw_refs = odd_alloc_uninit::<SignedRefRaw>(tot_raw_refs.max(1));
    if raw_bins.is_null() || raw_grps.is_null() || raw_refs.is_null() {
        odd_free(raw_bins);
        odd_free(raw_grps);
        odd_free(raw_refs);
        free_chunks(chunks, num_chunks as usize);
        odd128_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    for t in 0..(num_chunks as usize) {
        let ch = &*chunks.add(t);
        if ch.r_begin >= ch.r_end {
            continue;
        }
        for gr in ch.r_begin..ch.r_end {
            let crow = &mut *(*plan).rows.add(gr as usize);
            crow.bin_start += ch.bin_base;
        }
        for bi in 0..(ch.num_bins as usize) {
            let mut rb = *ch.bins.add(bi);
            rb.group_start += ch.group_base;
            *raw_bins.add((ch.bin_base as usize) + bi) = rb;
        }
        for gi in 0..(ch.num_groups as usize) {
            let mut rg = *ch.groups.add(gi);
            rg.ref_start += ch.ref_base;
            *raw_grps.add((ch.group_base as usize) + gi) = rg;
        }
        if ch.num_refs > 0 {
            ptr::copy_nonoverlapping(
                ch.refs,
                raw_refs.add(ch.ref_base as usize),
                ch.num_refs as usize,
            );
        }
    }
    free_chunks(chunks, num_chunks as usize);

    // Optional cross-row / multi-bank static 2-operand Shared Subset DAG pass (`g in 2..=8`)
    let mut dag_arr: *mut Odd128DagNode = ptr::null_mut();
    let mut dag_len = 0u32;
    let mut dag_cap = 0u32;
    let mut dag_reused_refs = 0u64;
    // Keep total reference space <= 65,536 whenever eff_columns <= 60,000 so every ref packs in 2-byte `u16`!
    let max_dag_nodes = if eff_columns <= 60_000 {
        65_536u32 - eff_columns
    } else {
        (1u32 << 30).saturating_sub(eff_columns)
    };

    if block_size >= 2 && tot_raw_grps > 0 && max_dag_nodes > 0 {
        let g = block_size;
        let num_blocks_g = ((eff_columns + g - 1) / g) as usize;
        let blk_counts = odd_alloc_zeroed::<u32>(num_blocks_g);
        let blk_offsets = odd_alloc_zeroed::<u32>(num_blocks_g + 1);
        if blk_counts.is_null() || blk_offsets.is_null() {
            odd_free(blk_counts);
            odd_free(blk_offsets);
            odd_free(raw_bins);
            odd_free(raw_grps);
            odd_free(raw_refs);
            odd128_plan_destroy_impl(plan);
            return T4_ERR_ALLOCATION_FAILED;
        }

        // Count multi-column block occurrences across all groups
        let mut total_occs = 0usize;
        for gi in 0..tot_raw_grps {
            let grp = *raw_grps.add(gi);
            if grp.ref_count < 2 {
                continue;
            }
            let mut p = grp.ref_start as usize;
            let end = p + (grp.ref_count as usize);
            while p < end {
                let blk = ((*raw_refs.add(p)).ref_idx / g) as usize;
                let mut q = p + 1;
                while q < end && (((*raw_refs.add(q)).ref_idx / g) as usize) == blk {
                    q += 1;
                }
                if q - p >= 2 {
                    *blk_counts.add(blk) += 1;
                    total_occs += 1;
                }
                p = q;
            }
        }

        if total_occs > 0 {
            let mut acc_off = 0u32;
            for b in 0..num_blocks_g {
                *blk_offsets.add(b) = acc_off;
                acc_off += *blk_counts.add(b);
                *blk_counts.add(b) = 0;
            }
            *blk_offsets.add(num_blocks_g) = acc_off;

            let occs = odd_alloc_uninit::<BlockOccurrence>(total_occs);
            let bmap = odd_alloc_uninit::<BlockDagMap>(6561);
            let subs = odd_alloc_uninit::<GrpSub>(total_occs);
            if occs.is_null() || bmap.is_null() || subs.is_null() {
                odd_free(occs);
                odd_free(bmap);
                odd_free(subs);
                odd_free(blk_counts);
                odd_free(blk_offsets);
                odd_free(raw_bins);
                odd_free(raw_grps);
                odd_free(raw_refs);
                odd128_plan_destroy_impl(plan);
                return T4_ERR_ALLOCATION_FAILED;
            }

            for gi in 0..tot_raw_grps {
                let grp = *raw_grps.add(gi);
                if grp.ref_count < 2 {
                    continue;
                }
                let mut p = grp.ref_start as usize;
                let end = p + (grp.ref_count as usize);
                while p < end {
                    let blk_u32 = (*raw_refs.add(p)).ref_idx / g;
                    let blk = blk_u32 as usize;
                    let blk_start = blk_u32 * g;
                    let first_sign = (*raw_refs.add(p)).sign;
                    let mut pos_m = 0u8;
                    let mut neg_m = 0u8;
                    let mut q = p;
                    while q < end && ((*raw_refs.add(q)).ref_idx / g) == blk_u32 {
                        let rref = *raw_refs.add(q);
                        let bit = rref.ref_idx - blk_start;
                        if rref.sign == first_sign {
                            pos_m |= 1u8 << bit;
                        } else {
                            neg_m |= 1u8 << bit;
                        }
                        q += 1;
                    }
                    if q - p >= 2 {
                        let dst_pos = (*blk_offsets.add(blk) + *blk_counts.add(blk)) as usize;
                        *blk_counts.add(blk) += 1;
                        (*occs.add(dst_pos)) = BlockOccurrence {
                            pattern: (pos_m as u16) | ((neg_m as u16) << 8),
                            group_idx: gi as u32,
                            use_sign: first_sign,
                        };
                    }
                    p = q;
                }
            }

            let mut subs_len = 0usize;
            for blk in 0..num_blocks_g {
                let b0 = (*blk_offsets.add(blk)) as usize;
                let b1 = (*blk_offsets.add(blk + 1)) as usize;
                if b1 - b0 < (min_fanout as usize) {
                    continue;
                }
                heapsort_occ(occs.add(b0), b1 - b0);
                let mut map_len = 0usize;
                let mut i = b0;
                while i < b1 {
                    let pat = (*occs.add(i)).pattern;
                    let mut j = i + 1;
                    while j < b1 && (*occs.add(j)).pattern == pat {
                        j += 1;
                    }
                    if (j - i) >= (min_fanout as usize) {
                        let Some(ref_idx) = ensure_block_dag_node(
                            (blk as u32) * g,
                            pat,
                            eff_columns,
                            max_dag_nodes,
                            bmap,
                            &mut map_len,
                            &mut dag_arr,
                            &mut dag_len,
                            &mut dag_cap,
                        ) else {
                            odd_free(dag_arr);
                            odd_free(occs);
                            odd_free(bmap);
                            odd_free(subs);
                            odd_free(blk_counts);
                            odd_free(blk_offsets);
                            odd_free(raw_bins);
                            odd_free(raw_grps);
                            odd_free(raw_refs);
                            odd128_plan_destroy_impl(plan);
                            return T4_ERR_ALLOCATION_FAILED;
                        };
                        if ref_idx != u32::MAX {
                            for k in i..j {
                                let oc = *occs.add(k);
                                (*subs.add(subs_len)) = GrpSub {
                                    group_idx: oc.group_idx,
                                    block_id: blk as u32,
                                    ref_idx,
                                    sign: oc.use_sign,
                                };
                                subs_len += 1;
                                dag_reused_refs += 1;
                            }
                        }
                    }
                    i = j;
                }
            }

            odd_free(occs);
            odd_free(bmap);
            odd_free(blk_counts);
            odd_free(blk_offsets);

            if subs_len > 0 {
                let g_counts = odd_alloc_zeroed::<u32>(tot_raw_grps);
                let g_offsets = odd_alloc_zeroed::<u32>(tot_raw_grps + 1);
                let sorted_subs = odd_alloc_uninit::<GrpSub>(subs_len);
                let new_refs = odd_alloc_uninit::<SignedRefRaw>(tot_raw_refs.max(1));
                if g_counts.is_null()
                    || g_offsets.is_null()
                    || sorted_subs.is_null()
                    || new_refs.is_null()
                {
                    odd_free(g_counts);
                    odd_free(g_offsets);
                    odd_free(sorted_subs);
                    odd_free(new_refs);
                    odd_free(subs);
                    odd_free(dag_arr);
                    odd_free(raw_bins);
                    odd_free(raw_grps);
                    odd_free(raw_refs);
                    odd128_plan_destroy_impl(plan);
                    return T4_ERR_ALLOCATION_FAILED;
                }

                for s in 0..subs_len {
                    let gi = (*subs.add(s)).group_idx as usize;
                    *g_counts.add(gi) += 1;
                }
                let mut goff = 0u32;
                for gi in 0..tot_raw_grps {
                    *g_offsets.add(gi) = goff;
                    goff += *g_counts.add(gi);
                    *g_counts.add(gi) = 0;
                }
                *g_offsets.add(tot_raw_grps) = goff;

                for s in 0..subs_len {
                    let sub_item = *subs.add(s);
                    let gi = sub_item.group_idx as usize;
                    let dst_idx = (*g_offsets.add(gi) + *g_counts.add(gi)) as usize;
                    *g_counts.add(gi) += 1;
                    *sorted_subs.add(dst_idx) = sub_item;
                }
                odd_free(subs);

                let mut new_ref_len = 0usize;
                for gi in 0..tot_raw_grps {
                    let grp = &mut *raw_grps.add(gi);
                    let s_begin = (*g_offsets.add(gi)) as usize;
                    let s_end = (*g_offsets.add(gi + 1)) as usize;
                    let new_start = new_ref_len as u32;

                    if s_begin == s_end {
                        let cnt = grp.ref_count as usize;
                        if cnt > 0 {
                            ptr::copy_nonoverlapping(
                                raw_refs.add(grp.ref_start as usize),
                                new_refs.add(new_ref_len),
                                cnt,
                            );
                            new_ref_len += cnt;
                        }
                    } else {
                        let mut p = grp.ref_start as usize;
                        let end = p + (grp.ref_count as usize);
                        while p < end {
                            let blk = (*raw_refs.add(p)).ref_idx / g;
                            let mut q = p + 1;
                            while q < end && ((*raw_refs.add(q)).ref_idx / g) == blk {
                                q += 1;
                            }
                            let mut replaced = false;
                            for si in s_begin..s_end {
                                let sb = *sorted_subs.add(si);
                                if sb.block_id == blk {
                                    (*new_refs.add(new_ref_len)) = SignedRefRaw {
                                        ref_idx: sb.ref_idx,
                                        sign: sb.sign,
                                    };
                                    new_ref_len += 1;
                                    replaced = true;
                                    break;
                                }
                            }
                            if !replaced {
                                for c in p..q {
                                    *new_refs.add(new_ref_len) = *raw_refs.add(c);
                                    new_ref_len += 1;
                                }
                            }
                            p = q;
                        }
                    }
                    grp.ref_start = new_start;
                    grp.ref_count = (new_ref_len as u32) - new_start;
                }

                odd_free(raw_refs);
                raw_refs = new_refs;
                tot_raw_refs = new_ref_len;
                odd_free(g_counts);
                odd_free(g_offsets);
                odd_free(sorted_subs);
            } else {
                odd_free(subs);
                odd_free(dag_arr);
                dag_arr = ptr::null_mut();
                dag_len = 0;
            }
        } else {
            odd_free(blk_counts);
            odd_free(blk_offsets);
        }
    }

    // Final compact packing: 4-byte `Odd128BinDesc`, 4-byte `Odd128ShiftGroup` (split + / - counts),
    // and unsigned `u16` (when eff_columns + dag_len <= 65,536) or `u32` references!
    let refs_is_u16 = (eff_columns as u64 + dag_len as u64) <= 65_536;
    (*plan).refs_is_u16 = if refs_is_u16 { 1 } else { 0 };
    (*plan).dag = dag_arr;
    (*plan).num_dag = dag_len;

    // Count exact final `Odd128ShiftGroup` entries (accounting for rare >2047/+ or >4095/- splits)
    let mut final_num_groups = 0usize;
    let mut multi_member_groups = 0u64;
    let mut singleton_groups = 0u64;
    for gi in 0..tot_raw_grps {
        let grp = *raw_grps.add(gi);
        if grp.ref_count > 1 {
            multi_member_groups += 1;
        } else if grp.ref_count == 1 {
            singleton_groups += 1;
        }
        let mut pc = 0usize;
        let mut nc = 0usize;
        let rs = grp.ref_start as usize;
        for k in 0..(grp.ref_count as usize) {
            if (*raw_refs.add(rs + k)).sign > 0 {
                pc += 1;
            } else {
                nc += 1;
            }
        }
        let p_chunks = if pc == 0 {
            0
        } else {
            (pc + ODD128_MAX_GROUP_POS - 1) / ODD128_MAX_GROUP_POS
        };
        let n_chunks = if nc == 0 {
            0
        } else {
            (nc + ODD128_MAX_GROUP_NEG - 1) / ODD128_MAX_GROUP_NEG
        };
        final_num_groups += p_chunks.max(n_chunks).max(1);
    }

    if final_num_groups > (u32::MAX as usize) {
        odd_free(raw_bins);
        odd_free(raw_grps);
        odd_free(raw_refs);
        odd128_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let final_bins = odd_alloc_uninit::<Odd128BinDesc>(tot_raw_bins.max(1));
    let final_grps = odd_alloc_uninit::<Odd128ShiftGroup>(final_num_groups.max(1));
    let mut final_refs16: *mut u16 = ptr::null_mut();
    let mut final_refs32: *mut u32 = ptr::null_mut();
    if refs_is_u16 {
        final_refs16 = odd_alloc_uninit::<u16>(tot_raw_refs.max(1));
    } else {
        final_refs32 = odd_alloc_uninit::<u32>(tot_raw_refs.max(1));
    }
    let pos_scratch = odd_alloc_uninit::<u32>((eff_columns as usize) + 8);
    let neg_scratch = odd_alloc_uninit::<u32>((eff_columns as usize) + 8);

    if final_bins.is_null()
        || final_grps.is_null()
        || (refs_is_u16 && final_refs16.is_null())
        || (!refs_is_u16 && final_refs32.is_null())
        || pos_scratch.is_null()
        || neg_scratch.is_null()
    {
        odd_free(final_bins);
        odd_free(final_grps);
        odd_free(final_refs16);
        odd_free(final_refs32);
        odd_free(pos_scratch);
        odd_free(neg_scratch);
        odd_free(raw_bins);
        odd_free(raw_grps);
        odd_free(raw_refs);
        odd128_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut out_grp_pos = 0usize;
    let mut out_ref_pos = 0usize;
    let mut min_extra = u32::MAX;
    let mut max_extra = 0u32;
    let mut max_nnz_bits = 0u32;
    let mut any_nonempty = false;

    let mut per_drive_reads = 0u64;
    let mut per_drive_slot_adds = 0u64;
    let mut per_drive_fold_adds = 0u64;
    let mut per_drive_shifts = 0u64;

    for r in 0..(total_rows as usize) {
        let crow = &mut *(*plan).rows.add(r);
        crow.group_base = out_grp_pos as u32;
        crow.ref_base = out_ref_pos as u32;
        let b_cnt = crow.bin_count as usize;
        if b_cnt == 0 {
            continue;
        }
        let extra = (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 8;
        if !any_nonempty || extra < min_extra {
            min_extra = extra;
        }
        if !any_nonempty || extra > max_extra {
            max_extra = extra;
        }
        if (crow.nnz_bits as u32) > max_nnz_bits {
            max_nnz_bits = crow.nnz_bits as u32;
        }
        any_nonempty = true;

        let b_start = crow.bin_start as usize;
        let mut any_half_gap = false;
        for bi in 0..b_cnt {
            let rb = *raw_bins.add(b_start + bi);
            let bin_grp_start = out_grp_pos;
            for gi in 0..(rb.group_count as usize) {
                let rg = *raw_grps.add((rb.group_start as usize) + gi);
                let mut pc = 0usize;
                let mut nc = 0usize;
                let rs = rg.ref_start as usize;
                for k in 0..(rg.ref_count as usize) {
                    let sr = *raw_refs.add(rs + k);
                    if sr.sign > 0 {
                        *pos_scratch.add(pc) = sr.ref_idx;
                        pc += 1;
                    } else {
                        *neg_scratch.add(nc) = sr.ref_idx;
                        nc += 1;
                    }
                }
                let mut p_cur = 0usize;
                let mut n_cur = 0usize;
                loop {
                    let p_take = (pc - p_cur).min(ODD128_MAX_GROUP_POS);
                    let n_take = (nc - n_cur).min(ODD128_MAX_GROUP_NEG);
                    if p_take == 0 && n_take == 0 {
                        break;
                    }
                    if refs_is_u16 {
                        for k in 0..p_take {
                            *final_refs16.add(out_ref_pos + k) =
                                (*pos_scratch.add(p_cur + k)) as u16;
                        }
                        out_ref_pos += p_take;
                        for k in 0..n_take {
                            *final_refs16.add(out_ref_pos + k) =
                                (*neg_scratch.add(n_cur + k)) as u16;
                        }
                        out_ref_pos += n_take;
                    } else {
                        for k in 0..p_take {
                            *final_refs32.add(out_ref_pos + k) = *pos_scratch.add(p_cur + k);
                        }
                        out_ref_pos += p_take;
                        for k in 0..n_take {
                            *final_refs32.add(out_ref_pos + k) = *neg_scratch.add(n_cur + k);
                        }
                        out_ref_pos += n_take;
                    }
                    (*final_grps.add(out_grp_pos)) =
                        Odd128ShiftGroup::pack(rg.rel_shift, p_take as u16, n_take as u16);
                    out_grp_pos += 1;

                    let cnt_here = (p_take + n_take) as u64;
                    per_drive_reads += cnt_here;
                    if cnt_here > 1 {
                        per_drive_slot_adds += cnt_here - 1;
                    }
                    if rg.rel_shift > 0 {
                        per_drive_shifts += 1;
                    }

                    p_cur += p_take;
                    n_cur += n_take;
                }
            }
            let emitted_grps = out_grp_pos - bin_grp_start;
            if emitted_grps > 1 {
                per_drive_slot_adds += (emitted_grps - 1) as u64;
            }
            (*final_bins.add(b_start + bi)) = Odd128BinDesc {
                odd_val: rb.odd_val,
                half_gap: rb.half_gap,
                group_count: emitted_grps as u16,
            };
            per_drive_fold_adds += 1;
            let d = rb.half_gap;
            if d > 0 {
                any_half_gap = true;
                per_drive_fold_adds += d.count_ones() as u64;
                per_drive_shifts += (d & !1u8).count_ones() as u64;
            }
        }
        if any_half_gap {
            per_drive_shifts += 1;
            per_drive_fold_adds += 1;
        }
    }

    odd_free(pos_scratch);
    odd_free(neg_scratch);
    odd_free(raw_bins);
    odd_free(raw_grps);
    odd_free(raw_refs);

    (*plan).bins = final_bins;
    (*plan).num_bins = tot_raw_bins as u32;
    (*plan).groups = final_grps;
    (*plan).num_groups = out_grp_pos as u32;
    (*plan).refs_u16 = final_refs16;
    (*plan).refs_u32 = final_refs32;
    (*plan).num_refs = out_ref_pos as u32;
    (*plan).has_nonempty_row = if any_nonempty { 1 } else { 0 };
    (*plan).min_nonempty_row_extra = if any_nonempty { min_extra } else { 0 };
    (*plan).max_nonempty_row_extra = if any_nonempty { max_extra } else { 0 };
    (*plan).max_row_nnz_bits = max_nnz_bits;
    (*plan).per_drive_reads = per_drive_reads;
    (*plan).per_drive_slot_adds = per_drive_slot_adds;
    (*plan).per_drive_fold_adds = per_drive_fold_adds;
    (*plan).per_drive_shifts = per_drive_shifts;

    let ref_wire_bytes = if (eff_columns + dag_len) <= 32_767 {
        2u64
    } else {
        3u64
    };
    let multi_ref_total = (out_ref_pos as u64).saturating_sub(singleton_groups);
    let packed_bytes = 32u64
        + 8u64 * (num_banks as u64)
        + 6u64 * (total_rows as u64)
        + 5u64 * (dag_len as u64)
        + 3u64 * (tot_raw_bins as u64)
        + singleton_groups * (2u64 + ref_wire_bytes)
        + multi_member_groups * 4u64
        + multi_ref_total * ref_wire_bytes;

    let struct_ref_elem = if refs_is_u16 { 2u64 } else { 4u64 };
    let struct_bytes = (core::mem::size_of::<Odd128Plan>() as u64)
        + (num_banks as u64) * (core::mem::size_of::<CompiledBank>() as u64)
        + (total_rows as u64) * (core::mem::size_of::<Odd128RowDesc>() as u64)
        + (tot_raw_bins.max(1) as u64) * (core::mem::size_of::<Odd128BinDesc>() as u64)
        + (out_grp_pos.max(1) as u64) * (core::mem::size_of::<Odd128ShiftGroup>() as u64)
        + (out_ref_pos.max(1) as u64) * struct_ref_elem
        + (dag_len as u64) * (core::mem::size_of::<Odd128DagNode>() as u64);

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

    (*plan).info = Odd128PlanInfo {
        num_banks,
        total_rows,
        columns,
        block_size,
        refs_is_u16: (*plan).refs_is_u16,
        has_affine_bias: (*plan).has_affine_bias,
        num_bins: (*plan).num_bins,
        num_groups: (*plan).num_groups,
        num_refs: (*plan).num_refs,
        num_dag_nodes: dag_len,
        min_nonempty_row_extra: (*plan).min_nonempty_row_extra,
        max_nonempty_row_extra: (*plan).max_nonempty_row_extra,
        raw_weight_bytes: 2u64 * (total_rows as u64) * (columns as u64) + raw_bias_bytes,
        packed_plan_bytes: packed_bytes,
        allocated_struct_bytes: struct_bytes,
        dag_reused_references: dag_reused_refs,
        total_nonzero_weights: tot_nnz,
        multi_member_groups,
        singleton_groups,
    };

    *out_plan = plan;
    T4_OK
}

/* ---------------- Row Odd-Bin Gap-Fold Execution Kernels (1-Drive & 4-Drive AVX2) ---------------- */

#[inline(always)]
unsafe fn sum_pos_neg_i64_u16(
    src: *const i64,
    refs: *const u16,
    pc: usize,
    nc: usize,
) -> i64 {
    let mut s0 = 0i64;
    let mut s1 = 0i64;
    let mut s2 = 0i64;
    let mut s3 = 0i64;
    let mut k = 0usize;
    while k + 4 <= pc {
        s0 = s0.wrapping_add(*src.add(*refs.add(k) as usize));
        s1 = s1.wrapping_add(*src.add(*refs.add(k + 1) as usize));
        s2 = s2.wrapping_add(*src.add(*refs.add(k + 2) as usize));
        s3 = s3.wrapping_add(*src.add(*refs.add(k + 3) as usize));
        k += 4;
    }
    let mut pos_sum = s0.wrapping_add(s1).wrapping_add(s2.wrapping_add(s3));
    while k < pc {
        pos_sum = pos_sum.wrapping_add(*src.add(*refs.add(k) as usize));
        k += 1;
    }

    if nc == 0 {
        return pos_sum;
    }

    let nrefs = refs.add(pc);
    let mut n0 = 0i64;
    let mut n1 = 0i64;
    let mut n2 = 0i64;
    let mut n3 = 0i64;
    let mut m = 0usize;
    while m + 4 <= nc {
        n0 = n0.wrapping_add(*src.add(*nrefs.add(m) as usize));
        n1 = n1.wrapping_add(*src.add(*nrefs.add(m + 1) as usize));
        n2 = n2.wrapping_add(*src.add(*nrefs.add(m + 2) as usize));
        n3 = n3.wrapping_add(*src.add(*nrefs.add(m + 3) as usize));
        m += 4;
    }
    let mut neg_sum = n0.wrapping_add(n1).wrapping_add(n2.wrapping_add(n3));
    while m < nc {
        neg_sum = neg_sum.wrapping_add(*src.add(*nrefs.add(m) as usize));
        m += 1;
    }
    pos_sum.wrapping_sub(neg_sum)
}

#[inline(always)]
unsafe fn sum_pos_neg_i64_u32(
    src: *const i64,
    refs: *const u32,
    pc: usize,
    nc: usize,
) -> i64 {
    let mut acc = 0i64;
    for k in 0..pc {
        acc = acc.wrapping_add(*src.add(*refs.add(k) as usize));
    }
    let nrefs = refs.add(pc);
    for m in 0..nc {
        acc = acc.wrapping_sub(*src.add(*nrefs.add(m) as usize));
    }
    acc
}

#[inline(always)]
unsafe fn fold_row_odd128_1drive_fast64(
    crow: &Odd128RowDesc,
    bins: *const Odd128BinDesc,
    groups: *const Odd128ShiftGroup,
    refs_u16: *const u16,
    refs_u32: *const u32,
    is_u16: bool,
    src_i64: *const i64,
) -> i64 {
    let mut suffix = 0i64;
    let mut half_total = 0i64;
    let b_start = crow.bin_start as usize;
    let b_cnt = crow.bin_count as usize;
    let mut grp_cur = crow.group_base as usize;
    let mut ref_cur = crow.ref_base as usize;

    for bi in 0..b_cnt {
        let bin = *bins.add(b_start + bi);
        let g_cnt = bin.group_count as usize;
        let mut current_bin = 0i64;

        for _ in 0..g_cnt {
            let grp = *groups.add(grp_cur);
            grp_cur += 1;
            let pc = grp.pos_count();
            let nc = grp.neg_count();
            let mut gsum = if is_u16 {
                sum_pos_neg_i64_u16(src_i64, refs_u16.add(ref_cur), pc, nc)
            } else {
                sum_pos_neg_i64_u32(src_i64, refs_u32.add(ref_cur), pc, nc)
            };
            ref_cur += pc + nc;
            let sh = grp.rel_shift();
            if sh > 0 {
                gsum = ((gsum as u64) << sh) as i64;
            }
            current_bin = current_bin.wrapping_add(gsum);
        }

        suffix = suffix.wrapping_add(current_bin);
        let d = bin.half_gap;
        if d == 1 {
            half_total = half_total.wrapping_add(suffix);
        } else if d > 1 {
            let mut rem = d as u32;
            while rem != 0 {
                let b = rem.trailing_zeros();
                let term = ((suffix as u64) << b) as i64;
                half_total = half_total.wrapping_add(term);
                rem &= rem - 1;
            }
        }
    }

    suffix.wrapping_add(((half_total as u64) << 1) as i64)
}

#[inline(always)]
unsafe fn fold_row_odd128_1drive_fast128(
    crow: &Odd128RowDesc,
    bins: *const Odd128BinDesc,
    groups: *const Odd128ShiftGroup,
    refs_u16: *const u16,
    refs_u32: *const u32,
    is_u16: bool,
    group_fits_i64: bool,
    src_i64: *const i64,
) -> i128 {
    let mut suffix = 0i128;
    let mut half_total = 0i128;
    let b_start = crow.bin_start as usize;
    let b_cnt = crow.bin_count as usize;
    let mut grp_cur = crow.group_base as usize;
    let mut ref_cur = crow.ref_base as usize;

    for bi in 0..b_cnt {
        let bin = *bins.add(b_start + bi);
        let g_cnt = bin.group_count as usize;
        let mut current_bin = 0i128;

        for _ in 0..g_cnt {
            let grp = *groups.add(grp_cur);
            grp_cur += 1;
            let pc = grp.pos_count();
            let nc = grp.neg_count();
            let mut gsum: i128 = if group_fits_i64 {
                if is_u16 {
                    sum_pos_neg_i64_u16(src_i64, refs_u16.add(ref_cur), pc, nc) as i128
                } else {
                    sum_pos_neg_i64_u32(src_i64, refs_u32.add(ref_cur), pc, nc) as i128
                }
            } else if is_u16 {
                let rptr = refs_u16.add(ref_cur);
                let mut s = 0i128;
                for k in 0..pc {
                    s += (*src_i64.add(*rptr.add(k) as usize)) as i128;
                }
                let nptr = rptr.add(pc);
                for m in 0..nc {
                    s -= (*src_i64.add(*nptr.add(m) as usize)) as i128;
                }
                s
            } else {
                let rptr = refs_u32.add(ref_cur);
                let mut s = 0i128;
                for k in 0..pc {
                    s += (*src_i64.add(*rptr.add(k) as usize)) as i128;
                }
                let nptr = rptr.add(pc);
                for m in 0..nc {
                    s -= (*src_i64.add(*nptr.add(m) as usize)) as i128;
                }
                s
            };
            ref_cur += pc + nc;
            let sh = grp.rel_shift();
            if sh > 0 {
                gsum = ((gsum as u128) << sh) as i128;
            }
            current_bin = current_bin.wrapping_add(gsum);
        }

        suffix = suffix.wrapping_add(current_bin);
        let d = bin.half_gap;
        if d == 1 {
            half_total = half_total.wrapping_add(suffix);
        } else if d > 1 {
            let mut rem = d as u32;
            while rem != 0 {
                let b = rem.trailing_zeros();
                let term = ((suffix as u128) << b) as i128;
                half_total = half_total.wrapping_add(term);
                rem &= rem - 1;
            }
        }
    }

    suffix.wrapping_add(((half_total as u128) << 1) as i128)
}

#[inline(always)]
unsafe fn fold_row_odd128_1drive_full576(
    crow: &Odd128RowDesc,
    bins: *const Odd128BinDesc,
    groups: *const Odd128ShiftGroup,
    refs_u16: *const u16,
    refs_u32: *const u32,
    is_u16: bool,
    src_big: *const Big576,
    s_min: u16,
) -> Big576 {
    let mut suffix = Big576::zero();
    let mut half_total = Big576::zero();
    let b_start = crow.bin_start as usize;
    let b_cnt = crow.bin_count as usize;
    let mut grp_cur = crow.group_base as usize;
    let mut ref_cur = crow.ref_base as usize;

    for bi in 0..b_cnt {
        let bin = *bins.add(b_start + bi);
        let g_cnt = bin.group_count as usize;
        let mut current_bin = Big576::zero();

        for _ in 0..g_cnt {
            let grp = *groups.add(grp_cur);
            grp_cur += 1;
            let pc = grp.pos_count();
            let nc = grp.neg_count();
            let mut gsum = Big576::zero();
            if is_u16 {
                let rptr = refs_u16.add(ref_cur);
                for k in 0..pc {
                    gsum.add_signed(&*src_big.add(*rptr.add(k) as usize), 1);
                }
                let nptr = rptr.add(pc);
                for m in 0..nc {
                    gsum.add_signed(&*src_big.add(*nptr.add(m) as usize), -1);
                }
            } else {
                let rptr = refs_u32.add(ref_cur);
                for k in 0..pc {
                    gsum.add_signed(&*src_big.add(*rptr.add(k) as usize), 1);
                }
                let nptr = rptr.add(pc);
                for m in 0..nc {
                    gsum.add_signed(&*src_big.add(*nptr.add(m) as usize), -1);
                }
            }
            ref_cur += pc + nc;
            let sh = grp.rel_shift();
            let shifted = if sh > 0 { gsum.shl(sh) } else { gsum };
            current_bin.add_signed(&shifted, 1);
        }

        suffix.add_signed(&current_bin, 1);
        let d = bin.half_gap;
        if d == 1 {
            half_total.add_signed(&suffix, 1);
        } else if d > 1 {
            let mut rem = d as u32;
            while rem != 0 {
                let b = rem.trailing_zeros();
                let term = if b == 0 { suffix } else { suffix.shl(b) };
                half_total.add_signed(&term, 1);
                rem &= rem - 1;
            }
        }
    }

    let twice_half = half_total.shl(1);
    suffix.add_signed(&twice_half, 1);
    let sc = (crow.e_min as u32) + (s_min as u32);
    suffix.shl(sc)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_i128_add_assign(
    dst_lo: &mut core::arch::x86_64::__m256i,
    dst_hi: &mut core::arch::x86_64::__m256i,
    rhs_lo: core::arch::x86_64::__m256i,
    rhs_hi: core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::*;
    let sign_flip = _mm256_set1_epi64x(i64::MIN);
    let new_lo = _mm256_add_epi64(*dst_lo, rhs_lo);
    let carry_mask = _mm256_cmpgt_epi64(
        _mm256_xor_si256(*dst_lo, sign_flip),
        _mm256_xor_si256(new_lo, sign_flip),
    );
    *dst_hi = _mm256_sub_epi64(_mm256_add_epi64(*dst_hi, rhs_hi), carry_mask);
    *dst_lo = new_lo;
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_i128_shl(
    lo: core::arch::x86_64::__m256i,
    hi: core::arch::x86_64::__m256i,
    sh: u32,
) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
    use core::arch::x86_64::*;
    if sh == 0 {
        (lo, hi)
    } else if sh < 64 {
        let sv = _mm_cvtsi32_si128(sh as i32);
        let rv = _mm_cvtsi32_si128((64 - sh) as i32);
        let nhi = _mm256_or_si256(_mm256_sll_epi64(hi, sv), _mm256_srl_epi64(lo, rv));
        let nlo = _mm256_sll_epi64(lo, sv);
        (nlo, nhi)
    } else if sh < 128 {
        let sv = _mm_cvtsi32_si128((sh - 64) as i32);
        (_mm256_setzero_si256(), _mm256_sll_epi64(lo, sv))
    } else {
        (_mm256_setzero_si256(), _mm256_setzero_si256())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_dag_panel4_avx2(
    dag: *const Odd128DagNode,
    num_dag: usize,
    eff_cols: usize,
    src_panel4: *mut i64,
) {
    use core::arch::x86_64::*;
    let tbl = src_panel4 as *mut __m256i;
    for d in 0..num_dag {
        let dn = *dag.add(d);
        let pv = _mm256_load_si256(tbl.add(dn.parent_ref as usize));
        let cs = dn.col_and_sign;
        let cv = _mm256_load_si256(tbl.add((cs & 0x7FFF_FFFF) as usize));
        let res = if (cs & 0x8000_0000) == 0 {
            _mm256_add_epi64(pv, cv)
        } else {
            _mm256_sub_epi64(pv, cv)
        };
        _mm256_store_si256(tbl.add(eff_cols + d), res);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_row_odd128_panel4_avx2(
    crow: &Odd128RowDesc,
    bins: *const Odd128BinDesc,
    groups: *const Odd128ShiftGroup,
    refs_u16: *const u16,
    refs_u32: *const u32,
    is_u16: bool,
    use_fast64: bool,
    src_panel4: *const i64, // 32-byte aligned [eff_cols + num_dag][4]
    s_mins: &[u16; 4],
    out4: &mut [u16; 4],
) {
    use core::arch::x86_64::*;
    let tbl = src_panel4 as *const __m256i;
    let b_start = crow.bin_start as usize;
    let b_cnt = crow.bin_count as usize;
    let mut grp_cur = crow.group_base as usize;
    let mut ref_cur = crow.ref_base as usize;

    if use_fast64 {
        let mut suffix = _mm256_setzero_si256();
        let mut half_total = _mm256_setzero_si256();

        for bi in 0..b_cnt {
            let bin = *bins.add(b_start + bi);
            let g_cnt = bin.group_count as usize;
            let mut current_bin = _mm256_setzero_si256();

            for _ in 0..g_cnt {
                let grp = *groups.add(grp_cur);
                grp_cur += 1;
                let pc = grp.pos_count();
                let nc = grp.neg_count();
                let mut gsum = _mm256_setzero_si256();
                if is_u16 {
                    let rptr = refs_u16.add(ref_cur);
                    let mut k = 0usize;
                    while k + 2 <= pc {
                        let a = _mm256_load_si256(tbl.add(*rptr.add(k) as usize));
                        let b = _mm256_load_si256(tbl.add(*rptr.add(k + 1) as usize));
                        gsum = _mm256_add_epi64(gsum, _mm256_add_epi64(a, b));
                        k += 2;
                    }
                    if k < pc {
                        gsum = _mm256_add_epi64(gsum, _mm256_load_si256(tbl.add(*rptr.add(k) as usize)));
                    }
                    let nptr = rptr.add(pc);
                    let mut m = 0usize;
                    while m + 2 <= nc {
                        let a = _mm256_load_si256(tbl.add(*nptr.add(m) as usize));
                        let b = _mm256_load_si256(tbl.add(*nptr.add(m + 1) as usize));
                        gsum = _mm256_sub_epi64(gsum, _mm256_add_epi64(a, b));
                        m += 2;
                    }
                    if m < nc {
                        gsum = _mm256_sub_epi64(gsum, _mm256_load_si256(tbl.add(*nptr.add(m) as usize)));
                    }
                } else {
                    let rptr = refs_u32.add(ref_cur);
                    for k in 0..pc {
                        gsum = _mm256_add_epi64(gsum, _mm256_load_si256(tbl.add(*rptr.add(k) as usize)));
                    }
                    let nptr = rptr.add(pc);
                    for m in 0..nc {
                        gsum = _mm256_sub_epi64(gsum, _mm256_load_si256(tbl.add(*nptr.add(m) as usize)));
                    }
                }
                ref_cur += pc + nc;
                let sh = grp.rel_shift();
                if sh > 0 {
                    gsum = _mm256_sll_epi64(gsum, _mm_cvtsi32_si128(sh as i32));
                }
                current_bin = _mm256_add_epi64(current_bin, gsum);
            }

            suffix = _mm256_add_epi64(suffix, current_bin);
            let d = bin.half_gap;
            if d == 1 {
                half_total = _mm256_add_epi64(half_total, suffix);
            } else if d > 1 {
                let mut rem = d as u32;
                while rem != 0 {
                    let b = rem.trailing_zeros();
                    let term = if b == 0 {
                        suffix
                    } else {
                        _mm256_sll_epi64(suffix, _mm_cvtsi32_si128(b as i32))
                    };
                    half_total = _mm256_add_epi64(half_total, term);
                    rem &= rem - 1;
                }
            }
        }

        let row_unscaled =
            _mm256_add_epi64(suffix, _mm256_sll_epi64(half_total, _mm_cvtsi32_si128(1)));
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, row_unscaled);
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
        let zero = _mm256_setzero_si256();
        let mut suf_lo = zero;
        let mut suf_hi = zero;
        let mut half_lo = zero;
        let mut half_hi = zero;

        for bi in 0..b_cnt {
            let bin = *bins.add(b_start + bi);
            let g_cnt = bin.group_count as usize;
            let mut bin_lo = zero;
            let mut bin_hi = zero;

            for _ in 0..g_cnt {
                let grp = *groups.add(grp_cur);
                grp_cur += 1;
                let pc = grp.pos_count();
                let nc = grp.neg_count();
                let mut gsum64 = zero;
                if is_u16 {
                    let rptr = refs_u16.add(ref_cur);
                    for k in 0..pc {
                        gsum64 =
                            _mm256_add_epi64(gsum64, _mm256_load_si256(tbl.add(*rptr.add(k) as usize)));
                    }
                    let nptr = rptr.add(pc);
                    for m in 0..nc {
                        gsum64 =
                            _mm256_sub_epi64(gsum64, _mm256_load_si256(tbl.add(*nptr.add(m) as usize)));
                    }
                } else {
                    let rptr = refs_u32.add(ref_cur);
                    for k in 0..pc {
                        gsum64 =
                            _mm256_add_epi64(gsum64, _mm256_load_si256(tbl.add(*rptr.add(k) as usize)));
                    }
                    let nptr = rptr.add(pc);
                    for m in 0..nc {
                        gsum64 =
                            _mm256_sub_epi64(gsum64, _mm256_load_si256(tbl.add(*nptr.add(m) as usize)));
                    }
                }
                ref_cur += pc + nc;
                let g_hi = _mm256_cmpgt_epi64(zero, gsum64);
                let (slo, shi) = avx2_i128_shl(gsum64, g_hi, grp.rel_shift());
                avx2_i128_add_assign(&mut bin_lo, &mut bin_hi, slo, shi);
            }

            avx2_i128_add_assign(&mut suf_lo, &mut suf_hi, bin_lo, bin_hi);
            let d = bin.half_gap;
            if d == 1 {
                avx2_i128_add_assign(&mut half_lo, &mut half_hi, suf_lo, suf_hi);
            } else if d > 1 {
                let mut rem = d as u32;
                while rem != 0 {
                    let b = rem.trailing_zeros();
                    let (tlo, thi) = avx2_i128_shl(suf_lo, suf_hi, b);
                    avx2_i128_add_assign(&mut half_lo, &mut half_hi, tlo, thi);
                    rem &= rem - 1;
                }
            }
        }

        let (twice_lo, twice_hi) = avx2_i128_shl(half_lo, half_hi, 1);
        avx2_i128_add_assign(&mut suf_lo, &mut suf_hi, twice_lo, twice_hi);

        let mut lo_arr = [0u64; 4];
        let mut hi_arr = [0i64; 4];
        _mm256_storeu_si256(lo_arr.as_mut_ptr() as *mut __m256i, suf_lo);
        _mm256_storeu_si256(hi_arr.as_mut_ptr() as *mut __m256i, suf_hi);
        for p in 0..4 {
            let sc = (crow.e_min as u32) + (s_mins[p] as u32);
            out4[p] = round_scaled_i128_to_bf16(lo_arr[p], hi_arr[p], sc);
        }
    }
}

/* ---------------- Multi-Threaded Execution Contexts & Public Execution APIs ---------------- */

#[inline(always)]
unsafe fn maybe_apply_bias(val: u16, bank_bias: *const u16, local_r: usize) -> u16 {
    if bank_bias.is_null() {
        val
    } else {
        add_bf16_bias_rne(val, *bank_bias.add(local_r))
    }
}

#[inline(always)]
unsafe fn fill_zero_drive_outputs_odd(
    plan: &Odd128Plan,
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

unsafe fn accumulate_odd128_counters(
    plan: &Odd128Plan,
    num_drives: usize,
    drv_all_zero: *const u8,
    drv_mag_bits: *const u32,
    drv_fast_valid: *const u8,
    drv_s_min: *const u16,
    total_nz_words: u64,
    counters: *mut T4Counters,
) {
    if counters.is_null() {
        return;
    }
    let c = &mut *counters;
    c.input_words_decoded += (plan.columns as u64) * (num_drives as u64);
    c.input_nonzero_words += total_nz_words;

    let mut active_drives = 0u64;
    for d in 0..num_drives {
        if *drv_all_zero.add(d) == 0 && plan.has_nonempty_row != 0 {
            active_drives += 1;
        }
    }
    c.shared_precompute_additions += active_drives * (plan.num_dag as u64);
    if active_drives == 0 {
        return;
    }

    for r in 0..(plan.total_rows as usize) {
        let crow = &*plan.rows.add(r);
        if crow.bin_count == 0 {
            continue;
        }
        let row_extra = (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 8;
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
            if (crow.e_min as u32) + (*drv_s_min.add(d) as u32) > 0 {
                c.final_scale_shifts += 1;
            }
        }
    }

    c.table_reads += plan.per_drive_reads * active_drives;
    c.plane_slot_additions += plan.per_drive_slot_adds * active_drives;
    c.plane_fold_additions += plan.per_drive_fold_adds * active_drives;
    c.horner_shifts += plan.per_drive_shifts * active_drives;
}

const MAX_ODD_PANELS4: usize = 4;

#[derive(Clone, Copy)]
struct OddPanel4Desc {
    drive_indices: [u32; 4],
    valid_drives: u8,
    max_mag_bits: u32,
    s_mins: [u16; 4],
    src_ptr: *const i64,
}

struct OddExecPanel4Ctx {
    plan: *const Odd128Plan,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    num_panels: usize,
    chunk_rows: u32,
    next_row: AtomicU32,
    panels: [OddPanel4Desc; MAX_ODD_PANELS4],
}

unsafe extern "C" fn exec_odd_panel4_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const OddExecPanel4Ctx);
    let plan = &*ctx.plan;
    let total = plan.total_rows;
    let chunk = ctx.chunk_rows;
    let is_u16 = plan.refs_is_u16 != 0;
    let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);

    loop {
        let tile_start = ctx.next_row.fetch_add(chunk, Ordering::Relaxed);
        if tile_start >= total {
            break;
        }
        let tile_end = (tile_start + chunk).min(total);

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
                    if crow.bin_count == 0 {
                        let z = maybe_apply_bias(0x0000, bank_bias, local_r);
                        for p in 0..(pd.valid_drives as usize) {
                            let d = pd.drive_indices[p] as usize;
                            *bank_out.add(d * m_rows + local_r) = z;
                        }
                        continue;
                    }

                    #[cfg(target_arch = "x86_64")]
                    {
                        let row_extra =
                            (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 8;
                        let use_fast64 = (pd.max_mag_bits + row_extra) <= 62;
                        let mut out4 = [0u16; 4];
                        fold_row_odd128_panel4_avx2(
                            crow,
                            plan.bins,
                            plan.groups,
                            plan.refs_u16,
                            plan.refs_u32,
                            is_u16,
                            use_fast64,
                            pd.src_ptr,
                            &pd.s_mins,
                            &mut out4,
                        );
                        for p in 0..(pd.valid_drives as usize) {
                            let d = pd.drive_indices[p] as usize;
                            *bank_out.add(d * m_rows + local_r) =
                                maybe_apply_bias(out4[p], bank_bias, local_r);
                        }
                    }

                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let _ = is_u16;
                    }
                }
            }
        }
    }
}

struct OddExecSingleCtx {
    plan: *const Odd128Plan,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    drive_idx: usize,
    s_min: u16,
    mag_bits: u32,
    fast_source_valid: bool,
    chunk_rows: u32,
    next_row: AtomicU32,
    src_i64: *const i64,
    src_big: *const Big576,
}

unsafe extern "C" fn exec_odd_single_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const OddExecSingleCtx);
    let plan = &*ctx.plan;
    let total = plan.total_rows;
    let chunk = ctx.chunk_rows;
    let is_u16 = plan.refs_is_u16 != 0;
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
                if crow.bin_count == 0 {
                    *out_ptr.add(local_r) = maybe_apply_bias(0x0000, bank_bias, local_r);
                    continue;
                }
                let req_bits =
                    ctx.mag_bits + (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 8;
                let sc = (crow.e_min as u32) + (ctx.s_min as u32);
                let bf16 = if ctx.fast_source_valid && req_bits <= 62 {
                    let v = fold_row_odd128_1drive_fast64(
                        crow,
                        plan.bins,
                        plan.groups,
                        plan.refs_u16,
                        plan.refs_u32,
                        is_u16,
                        ctx.src_i64,
                    );
                    if v == 0 {
                        0x0000
                    } else {
                        round_scaled_u64_to_bf16(abs_i64_to_u64(v), if v < 0 { -1 } else { 1 }, sc)
                    }
                } else if ctx.fast_source_valid && req_bits <= 126 {
                    let grp_i64 = (ctx.mag_bits + (crow.nnz_bits as u32) + 2) <= 62;
                    let v128 = fold_row_odd128_1drive_fast128(
                        crow,
                        plan.bins,
                        plan.groups,
                        plan.refs_u16,
                        plan.refs_u32,
                        is_u16,
                        grp_i64,
                        ctx.src_i64,
                    );
                    let u = v128 as u128;
                    round_scaled_i128_to_bf16(u as u64, (u >> 64) as i64, sc)
                } else {
                    let exact = fold_row_odd128_1drive_full576(
                        crow,
                        plan.bins,
                        plan.groups,
                        plan.refs_u16,
                        plan.refs_u32,
                        is_u16,
                        ctx.src_big,
                        ctx.s_min,
                    );
                    round_exact_big576_to_bf16(&exact)
                };
                *out_ptr.add(local_r) = maybe_apply_bias(bf16, bank_bias, local_r);
            }
        }
    }
}

pub unsafe fn odd128_execute_cpu_impl(
    plan_ptr: *const Odd128Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    odd128_execute_cpu_ex_impl(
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

pub unsafe fn odd128_execute_cpu_ex_impl(
    plan_ptr: *const Odd128Plan,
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
    if plan_ptr.is_null()
        || drives_row_major.is_null()
        || bank_outputs.is_null()
        || num_drives == 0
    {
        return T4_ERR_BAD_ARGUMENT;
    }
    let plan = &*plan_ptr;
    if plan.has_affine_bias != 0 && !bank_biases.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    for b in 0..(plan.num_banks as usize) {
        if (*plan.banks.add(b)).num_rows > 0 && (*bank_outputs.add(b)).is_null() {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    let input_cols = plan.columns as usize;
    let eff_cols = plan.eff_columns as usize;
    let num_dag = plan.num_dag as usize;
    let src_len = eff_cols + num_dag;
    let nd = num_drives as usize;

    let drv_s_min = odd_alloc_uninit::<u16>(nd);
    let drv_mag_bits = odd_alloc_uninit::<u32>(nd);
    let drv_all_zero = odd_alloc_uninit::<u8>(nd);
    let drv_fast_valid = odd_alloc_uninit::<u8>(nd);
    let fast_indices = odd_alloc_uninit::<u32>(nd);
    let single_indices = odd_alloc_uninit::<u32>(nd);

    if drv_s_min.is_null()
        || drv_mag_bits.is_null()
        || drv_all_zero.is_null()
        || drv_fast_valid.is_null()
        || fast_indices.is_null()
        || single_indices.is_null()
    {
        odd_free(drv_s_min);
        odd_free(drv_mag_bits);
        odd_free(drv_all_zero);
        odd_free(drv_fast_valid);
        odd_free(fast_indices);
        odd_free(single_indices);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let free_drv_meta = || {
        odd_free(drv_s_min);
        odd_free(drv_mag_bits);
        odd_free(drv_all_zero);
        odd_free(drv_fast_valid);
        odd_free(fast_indices);
        odd_free(single_indices);
    };

    let mut total_nz_words = 0u64;
    let mut fast_count = 0usize;
    let mut single_count = 0usize;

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
                free_drv_meta();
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
                && (mb + plan.max_row_nnz_bits + 2) <= 62
                && (mb + plan.max_nonempty_row_extra) <= 126;
            *drv_s_min.add(d) = s_min;
            *drv_mag_bits.add(d) = mb;
            *drv_all_zero.add(d) = 0;
            *drv_fast_valid.add(d) = if fv { 1 } else { 0 };
            if pok {
                *fast_indices.add(fast_count) = d as u32;
                fast_count += 1;
            } else {
                *single_indices.add(single_count) = d as u32;
                single_count += 1;
            }
        }
    }

    if !counters.is_null() {
        accumulate_odd128_counters(
            plan,
            nd,
            drv_all_zero,
            drv_mag_bits,
            drv_fast_valid,
            drv_s_min,
            total_nz_words,
            counters,
        );
    }

    if plan.has_nonempty_row == 0 || (fast_count == 0 && single_count == 0) {
        for d in 0..nd {
            fill_zero_drive_outputs_odd(plan, d, bank_outputs, bank_biases);
        }
        free_drv_meta();
        return T4_OK;
    }

    // Fill any all-zero drives immediately without occupying SIMD lanes.
    for d in 0..nd {
        if *drv_all_zero.add(d) != 0 {
            fill_zero_drive_outputs_odd(plan, d, bank_outputs, bank_biases);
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

    // Partitioned 4-Drive AVX2 SIMD Super-Panel Path (`fast_count >= 2`):
    // Outlier wide drives in `single_indices` NEVER poison `fast_indices` out of AVX2!
    if cpu_has_avx2() && !force_scalar && fast_count >= 2 {
        let max_panels = if src_len > 16_384 {
            1usize
        } else if src_len > 4_096 {
            2usize
        } else {
            MAX_ODD_PANELS4
        };
        let super_drives = max_panels * 4;
        let Some(src_super_buf) = AlignedI64Buf::new(max_panels * src_len * 4) else {
            free_drv_meta();
            return T4_ERR_ALLOCATION_FAILED;
        };

        let mut f_cur = 0usize;
        while f_cur < fast_count {
            let f_end = (f_cur + super_drives).min(fast_count);
            let mut p_cur = f_cur;
            let mut num_panels = 0usize;
            let mut panels = [OddPanel4Desc {
                drive_indices: [0u32; 4],
                valid_drives: 0,
                max_mag_bits: 0,
                s_mins: [0u16; 4],
                src_ptr: ptr::null(),
            }; MAX_ODD_PANELS4];

            while p_cur < f_end {
                let valid = (f_end - p_cur).min(4);
                let panel_ptr = src_super_buf.ptr.add(num_panels * src_len * 4);
                ptr::write_bytes(panel_ptr, 0, eff_cols * 4);

                let mut drv_ids = [0u32; 4];
                let mut s_mins = [0u16; 4];
                let mut max_mb = 0u32;

                for lane in 0..valid {
                    let d = *fast_indices.add(p_cur + lane) as usize;
                    drv_ids[lane] = d as u32;
                    let sm = *drv_s_min.add(d);
                    s_mins[lane] = sm;
                    let mb = *drv_mag_bits.add(d);
                    if mb > max_mb {
                        max_mb = mb;
                    }
                    let sm_u32 = sm as u32;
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
                            let mag = (odd << (sh - sm_u32)) as i64;
                            *panel_ptr.add(j * 4 + lane) =
                                if (w & 0x8000) != 0 { -mag } else { mag };
                        }
                    }
                }

                #[cfg(target_arch = "x86_64")]
                if num_dag > 0 {
                    eval_dag_panel4_avx2(plan.dag, num_dag, eff_cols, panel_ptr);
                }

                panels[num_panels] = OddPanel4Desc {
                    drive_indices: drv_ids,
                    valid_drives: valid as u8,
                    max_mag_bits: max_mb,
                    s_mins,
                    src_ptr: panel_ptr,
                };
                num_panels += 1;
                p_cur += valid;
            }

            let mut sctx = OddExecPanel4Ctx {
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
                        exec_odd_panel4_worker,
                        (&mut sctx as *mut OddExecPanel4Ctx) as *mut u8,
                    );
                }
            } else {
                exec_odd_panel4_worker(0, 1, (&mut sctx as *mut OddExecPanel4Ctx) as *mut u8);
            }

            f_cur = f_end;
        }
    } else {
        // Move `fast_indices` into `single_indices` for single-drive / non-AVX2 execution.
        for i in 0..fast_count {
            *single_indices.add(single_count) = *fast_indices.add(i);
            single_count += 1;
        }
    }

    if single_count > 0 {
        let mut src_i64: *mut i64 = ptr::null_mut();
        let mut src_big: *mut Big576 = ptr::null_mut();

        for si in 0..single_count {
            let d = *single_indices.add(si) as usize;
            let s_min = *drv_s_min.add(d);
            let mb = *drv_mag_bits.add(d);
            let fv = *drv_fast_valid.add(d) != 0;
            let needs_narrow = fv && (mb + plan.min_nonempty_row_extra) <= 126;
            let needs_wide = (!fv) || (mb + plan.max_nonempty_row_extra) > 126;
            let in_row = drives_row_major.add(d * input_cols);

            if needs_narrow {
                if src_i64.is_null() {
                    src_i64 = odd_alloc_uninit::<i64>(src_len);
                    if src_i64.is_null() {
                        odd_free(src_big);
                        free_drv_meta();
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
                        *src_i64.add(j) = 0;
                    } else {
                        let mag = ((odd as u64) << ((sh - s_min) as u32)) as i64;
                        *src_i64.add(j) = if sgn < 0 { -mag } else { mag };
                    }
                }
                for dg in 0..num_dag {
                    let dn = *plan.dag.add(dg);
                    let pv = *src_i64.add(dn.parent_ref as usize);
                    let cs = dn.col_and_sign;
                    let cv = *src_i64.add((cs & 0x7FFF_FFFF) as usize);
                    *src_i64.add(eff_cols + dg) = if (cs & 0x8000_0000) == 0 {
                        pv.wrapping_add(cv)
                    } else {
                        pv.wrapping_sub(cv)
                    };
                }
            }

            if needs_wide {
                if src_big.is_null() {
                    src_big = odd_alloc_zeroed::<Big576>(src_len);
                    if src_big.is_null() {
                        odd_free(src_i64);
                        free_drv_meta();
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
                        *src_big.add(j) = Big576::zero();
                    } else {
                        let base = Big576::from_u64(odd as u64, sgn);
                        *src_big.add(j) = base.shl((sh - s_min) as u32);
                    }
                }
                for dg in 0..num_dag {
                    let dn = *plan.dag.add(dg);
                    let mut val = *src_big.add(dn.parent_ref as usize);
                    let cs = dn.col_and_sign;
                    let sgn = if (cs & 0x8000_0000) == 0 { 1 } else { -1 };
                    val.add_signed(&*src_big.add((cs & 0x7FFF_FFFF) as usize), sgn);
                    *src_big.add(eff_cols + dg) = val;
                }
            }

            let mut dctx = OddExecSingleCtx {
                plan: plan_ptr,
                bank_outputs,
                bank_biases,
                drive_idx: d,
                s_min,
                mag_bits: mb,
                fast_source_valid: fv,
                chunk_rows: steal_chunk_rows,
                next_row: AtomicU32::new(0),
                src_i64,
                src_big,
            };

            if tasks > 1 {
                if let Some(pf) = par_fn {
                    pf(
                        pool_ctx,
                        tasks,
                        exec_odd_single_worker,
                        (&mut dctx as *mut OddExecSingleCtx) as *mut u8,
                    );
                }
            } else {
                exec_odd_single_worker(0, 1, (&mut dctx as *mut OddExecSingleCtx) as *mut u8);
            }
        }

        odd_free(src_i64);
        odd_free(src_big);
    }

    free_drv_meta();
    T4_OK
}

/* ---------------- Unrounded 576-Bit Exact Dyadic Accumulator Companion ---------------- */

#[inline(always)]
fn tc576_from_scaled_i128_odd(val: i128, scale_shift: u32) -> [u64; T4_OUT_LIMBS] {
    if val == 0 {
        return [0u64; T4_OUT_LIMBS];
    }
    let sgn = if val < 0 { -1 } else { 1 };
    let u_abs = if val < 0 {
        0u128.wrapping_sub(val as u128)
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

struct OddExecExactI576Ctx {
    plan: *const Odd128Plan,
    bank_acc_i576: *const *mut u64,
    accumulate: bool,
    drive_idx: usize,
    s_min: u16,
    mag_bits: u32,
    fast_source_valid: bool,
    chunk_rows: u32,
    next_row: AtomicU32,
    src_i64: *const i64,
    src_big: *const Big576,
}

unsafe extern "C" fn exec_odd_exact_i576_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const OddExecExactI576Ctx);
    let plan = &*ctx.plan;
    let total = plan.total_rows;
    let chunk = ctx.chunk_rows;
    let is_u16 = plan.refs_is_u16 != 0;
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
            let acc_base = (*ctx.bank_acc_i576.add(b_idx)).add(ctx.drive_idx * m_rows * T4_OUT_LIMBS);

            for gr in seg_start..seg_end {
                let local_r = (gr - b_start) as usize;
                let crow = &*plan.rows.add(gr as usize);
                let row_tc = if crow.bin_count == 0 {
                    [0u64; T4_OUT_LIMBS]
                } else {
                    let req_bits =
                        ctx.mag_bits + (crow.max_rel_shift as u32) + (crow.nnz_bits as u32) + 8;
                    let sc = (crow.e_min as u32) + (ctx.s_min as u32);
                    if ctx.fast_source_valid && req_bits <= 62 {
                        let v = fold_row_odd128_1drive_fast64(
                            crow,
                            plan.bins,
                            plan.groups,
                            plan.refs_u16,
                            plan.refs_u32,
                            is_u16,
                            ctx.src_i64,
                        );
                        tc576_from_scaled_i128_odd(v as i128, sc)
                    } else if ctx.fast_source_valid && req_bits <= 126 {
                        let grp_i64 = (ctx.mag_bits + (crow.nnz_bits as u32) + 2) <= 62;
                        let v128 = fold_row_odd128_1drive_fast128(
                            crow,
                            plan.bins,
                            plan.groups,
                            plan.refs_u16,
                            plan.refs_u32,
                            is_u16,
                            grp_i64,
                            ctx.src_i64,
                        );
                        tc576_from_scaled_i128_odd(v128, sc)
                    } else {
                        let exact = fold_row_odd128_1drive_full576(
                            crow,
                            plan.bins,
                            plan.groups,
                            plan.refs_u16,
                            plan.refs_u32,
                            is_u16,
                            ctx.src_big,
                            ctx.s_min,
                        );
                        big576_to_tc576(&exact)
                    }
                };
                let dst = &mut *(acc_base.add(local_r * T4_OUT_LIMBS) as *mut [u64; T4_OUT_LIMBS]);
                if ctx.accumulate {
                    tc576_add_assign(dst, &row_tc);
                } else {
                    *dst = row_tc;
                }
            }
        }
    }
}

pub unsafe fn odd128_execute_exact_i576_impl(
    plan_ptr: *const Odd128Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_acc_i576: *const *mut u64,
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
    for b in 0..(plan.num_banks as usize) {
        if (*plan.banks.add(b)).num_rows > 0 && (*bank_acc_i576.add(b)).is_null() {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    let input_cols = plan.columns as usize;
    let eff_cols = plan.eff_columns as usize;
    let num_dag = plan.num_dag as usize;
    let src_len = eff_cols + num_dag;
    let nd = num_drives as usize;

    let drv_s_min = odd_alloc_uninit::<u16>(nd);
    let drv_mag_bits = odd_alloc_uninit::<u32>(nd);
    let drv_all_zero = odd_alloc_uninit::<u8>(nd);
    let drv_fast_valid = odd_alloc_uninit::<u8>(nd);
    if drv_s_min.is_null()
        || drv_mag_bits.is_null()
        || drv_all_zero.is_null()
        || drv_fast_valid.is_null()
    {
        odd_free(drv_s_min);
        odd_free(drv_mag_bits);
        odd_free(drv_all_zero);
        odd_free(drv_fast_valid);
        return T4_ERR_ALLOCATION_FAILED;
    }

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
                odd_free(drv_s_min);
                odd_free(drv_mag_bits);
                odd_free(drv_all_zero);
                odd_free(drv_fast_valid);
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
        accumulate_odd128_counters(
            plan,
            nd,
            drv_all_zero,
            drv_mag_bits,
            drv_fast_valid,
            drv_s_min,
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

    let mut src_i64: *mut i64 = ptr::null_mut();
    let mut src_big: *mut Big576 = ptr::null_mut();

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
            if src_i64.is_null() {
                src_i64 = odd_alloc_uninit::<i64>(src_len);
                if src_i64.is_null() {
                    odd_free(src_big);
                    odd_free(drv_s_min);
                    odd_free(drv_mag_bits);
                    odd_free(drv_all_zero);
                    odd_free(drv_fast_valid);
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
                    *src_i64.add(j) = 0;
                } else {
                    let mag = ((odd as u64) << ((sh - s_min) as u32)) as i64;
                    *src_i64.add(j) = if sgn < 0 { -mag } else { mag };
                }
            }
            for dg in 0..num_dag {
                let dn = *plan.dag.add(dg);
                let pv = *src_i64.add(dn.parent_ref as usize);
                let cs = dn.col_and_sign;
                let cv = *src_i64.add((cs & 0x7FFF_FFFF) as usize);
                *src_i64.add(eff_cols + dg) = if (cs & 0x8000_0000) == 0 {
                    pv.wrapping_add(cv)
                } else {
                    pv.wrapping_sub(cv)
                };
            }
        }

        if needs_wide {
            if src_big.is_null() {
                src_big = odd_alloc_zeroed::<Big576>(src_len);
                if src_big.is_null() {
                    odd_free(src_i64);
                    odd_free(drv_s_min);
                    odd_free(drv_mag_bits);
                    odd_free(drv_all_zero);
                    odd_free(drv_fast_valid);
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
                    *src_big.add(j) = Big576::zero();
                } else {
                    let base = Big576::from_u64(odd as u64, sgn);
                    *src_big.add(j) = base.shl((sh - s_min) as u32);
                }
            }
            for dg in 0..num_dag {
                let dn = *plan.dag.add(dg);
                let mut val = *src_big.add(dn.parent_ref as usize);
                let cs = dn.col_and_sign;
                let sgn = if (cs & 0x8000_0000) == 0 { 1 } else { -1 };
                val.add_signed(&*src_big.add((cs & 0x7FFF_FFFF) as usize), sgn);
                *src_big.add(eff_cols + dg) = val;
            }
        }

        let mut dctx = OddExecExactI576Ctx {
            plan: plan_ptr,
            bank_acc_i576,
            accumulate,
            drive_idx: d,
            s_min,
            mag_bits: mb,
            fast_source_valid: fv,
            chunk_rows: steal_chunk_rows,
            next_row: AtomicU32::new(0),
            src_i64,
            src_big,
        };

        if tasks > 1 {
            if let Some(pf) = par_fn {
                pf(
                    pool_ctx,
                    tasks,
                    exec_odd_exact_i576_worker,
                    (&mut dctx as *mut OddExecExactI576Ctx) as *mut u8,
                );
            }
        } else {
            exec_odd_exact_i576_worker(0, 1, (&mut dctx as *mut OddExecExactI576Ctx) as *mut u8);
        }
    }

    odd_free(src_i64);
    odd_free(src_big);
    odd_free(drv_s_min);
    odd_free(drv_mag_bits);
    odd_free(drv_all_zero);
    odd_free(drv_fast_valid);
    T4_OK
}
