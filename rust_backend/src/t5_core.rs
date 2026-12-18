//! Pure `#![no_std]`-compatible multi-core **Engine II (Integer)**: Compact `v3 K64`
//! Zero-Multiplier 5-Column Shared Ternary Horner Multi-Bank Contraction (`CSD-Horner-T5`).
//!
//! Groups positive and negative 5-column half-table codes (`0..=121`, built in `116` pure
//! additions/subtractions per 5-row block of `B`, `0` general data multiplications), packs
//! wide inner dimensions into `64`-block (`320`-column) L1/L2-resident `uint16_t` sub-panels
//! with global-plane partial accumulation, selects a certified `16/32`, `32/32`, `64/64`, or
//! `256`-bit lane, and parallelizes dynamically across column panels (when `p_cols > 32`)
//! or across row tiles sharing one L2-resident response table (when `p_cols <= 32`, such as
//! `3,125 x 8` across 3 banks!).

use core::ffi::c_void;
use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use crate::incidence_core::{I256, T4_ERR_OVERFLOW};
use crate::t4_core::{
    abs_i64_to_u64, bitlen64, cpu_has_avx2, ParallelForFn, T4_ERR_ALLOCATION_FAILED,
    T4_ERR_BAD_ARGUMENT, T4_OK,
};

const T5_POW3: [u32; 6] = [1, 3, 9, 27, 81, 243];
pub const T5_SUBPANEL_BLOCKS: u32 = 64;

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

#[inline(always)]
unsafe fn t5_alloc_zeroed<T>(count: usize) -> *mut T {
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
unsafe fn t5_alloc_uninit<T>(count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let n = if count == 0 { 1 } else { count };
    let Some(bytes) = n.checked_mul(elem) else {
        return ptr::null_mut();
    };
    malloc(bytes) as *mut T
}

#[inline(always)]
unsafe fn t5_realloc<T>(old: *mut T, count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let n = if count == 0 { 1 } else { count };
    let Some(bytes) = n.checked_mul(elem) else {
        return ptr::null_mut();
    };
    realloc(old as *mut c_void, bytes) as *mut T
}

#[inline(always)]
unsafe fn t5_free<T>(p: *mut T) {
    if !p.is_null() {
        free(p as *mut c_void);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct T5BankDesc {
    pub num_rows: u32,
    pub row_start: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct T5RowDesc {
    pub plane_start: u32,
    pub plane_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct T5PlaneDesc {
    pub entry_start: u32,
    pub entry_count: u32,
    pub positive_count: u32,
    pub plane: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct T5PlanInfo {
    pub num_banks: u32,
    pub total_rows: u32,
    pub n_inner: u32,
    pub num_blocks5: u32,
    pub num_planes: u32,
    pub max_a_bits: u32,
    pub offset_bytes: u32,
    pub num_subpanels: u32,
    pub stored_block_codes: u64,
    pub naf_nonzero_trits: u64,
    pub requested_plan_bytes: u64,
    pub compiler_scratch_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct T5ExecInfo {
    pub accumulator_bits: u32,
    pub table_element_bits: u32,
    pub panel_columns: u32,
    pub offset_bytes: u32,
    pub table_workspace_bytes: u64,
    pub peak_execution_workspace_bytes: u64,
    pub table_additions_per_column: u64,
    pub num_threads_used: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct T5Counters {
    pub general_multiplications: u64,
    pub response_table_additions: u64,
    pub within_plane_additions: u64,
    pub between_plane_additions: u64,
    pub horner_shifts: u64,
    pub sign_negations: u64,
    pub exact_divisions: u64,
    pub total_named_scalar_ops: u64,
    pub table_reads: u64,
    pub naf_nonzero_trits: u64,
    pub stored_block_codes: u64,
}

#[repr(C)]
pub struct CsdHornerT5RustPlan {
    pub num_banks: u32,
    pub total_rows: u32,
    pub n_inner: u32,
    pub num_blocks5: u32,
    pub max_a_bits: u32,
    pub num_planes: u32,
    pub num_entries: u32,
    pub planes_cap: u32,
    pub entries_cap: u32,
    pub offset_bytes: u32,
    pub subpanel_blocks: u32,
    pub num_subpanels: u32,
    pub denominator: i64,
    pub naf_nonzero_trits: u64,
    pub table_adds_per_column: u64,
    pub between_adds_per_column: u64,
    pub shifts_per_column: u64,
    pub negations_per_column: u64,
    pub compiler_scratch_bytes: u64,
    pub banks: *mut T5BankDesc,
    pub rows: *mut T5RowDesc,
    pub planes: *mut T5PlaneDesc,
    pub offsets32: *mut u32,
    pub offsets64: *mut u64,
    pub offsets16: *mut u16,
    pub subpanel_positive: *mut u8,
    pub subpanel_negative: *mut u8,
    pub subpanel_entry_start: *mut u32,
    pub subpanel_row_entry_start: *mut u32,
    pub plane_first_subpanel: *mut u32,
}

#[inline(always)]
fn int64_to_naf_planes(val: i64, out_planes: &mut [u8; 66], out_signs: &mut [i8; 66]) -> usize {
    if val == 0 {
        return 0;
    }
    let sgn_global: i32 = if val > 0 { 1 } else { -1 };
    let mut mag = abs_i64_to_u64(val);
    let mut cnt = 0usize;
    let mut plane = 0u8;
    while mag > 0 {
        if (mag & 1) != 0 {
            let digit = 2 - ((mag & 3) as i32);
            if digit > 0 {
                mag -= 1;
            } else {
                mag += 1;
            }
            out_planes[cnt] = plane;
            out_signs[cnt] = (sgn_global * digit) as i8;
            cnt += 1;
        }
        mag >>= 1;
        plane += 1;
    }
    cnt
}

#[inline(always)]
unsafe fn t5_offset(plan: &CsdHornerT5RustPlan, index: usize) -> usize {
    if !plan.offsets32.is_null() {
        (*plan.offsets32.add(index)) as usize
    } else {
        (*plan.offsets64.add(index)) as usize
    }
}

unsafe fn t5_grow_offsets(plan: &mut CsdHornerT5RustPlan, need: u32) -> i32 {
    if need <= plan.entries_cap {
        return T4_OK;
    }
    let mut cap = if plan.entries_cap != 0 {
        plan.entries_cap
    } else {
        256
    };
    while cap < need {
        if cap > u32::MAX / 2 {
            cap = need;
            break;
        }
        cap *= 2;
    }
    if plan.offset_bytes == 4 {
        let next = t5_realloc(plan.offsets32, cap as usize);
        if next.is_null() {
            return T4_ERR_ALLOCATION_FAILED;
        }
        plan.offsets32 = next;
    } else {
        let next = t5_realloc(plan.offsets64, cap as usize);
        if next.is_null() {
            return T4_ERR_ALLOCATION_FAILED;
        }
        plan.offsets64 = next;
    }
    plan.entries_cap = cap;
    T4_OK
}

unsafe fn t5_grow_planes(plan: &mut CsdHornerT5RustPlan, need: u32) -> i32 {
    if need <= plan.planes_cap {
        return T4_OK;
    }
    let mut cap = if plan.planes_cap != 0 {
        plan.planes_cap
    } else {
        256
    };
    while cap < need {
        if cap > u32::MAX / 2 {
            cap = need;
            break;
        }
        cap *= 2;
    }
    let next = t5_realloc(plan.planes, cap as usize);
    if next.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    plan.planes = next;
    plan.planes_cap = cap;
    T4_OK
}

unsafe fn t5_pack_subpanels(plan: &mut CsdHornerT5RustPlan) {
    let blocks = T5_SUBPANEL_BLOCKS;
    if plan.num_blocks5 <= blocks
        || plan.num_planes == 0
        || plan.num_entries == 0
        || plan.offset_bytes != 4
    {
        return;
    }
    let count = (plan.num_blocks5 - 1) / blocks + 1;
    let Some(cells) = (count as usize).checked_mul(plan.num_planes as usize) else {
        return;
    };
    let positive = t5_alloc_zeroed::<u8>(cells);
    let negative = t5_alloc_zeroed::<u8>(cells);
    let first = t5_alloc_uninit::<u32>(plan.num_planes as usize);
    let starts = t5_alloc_uninit::<u32>((count as usize) + 1);
    let row_starts =
        t5_alloc_zeroed::<u32>((count as usize).saturating_mul(plan.total_rows as usize));
    let cursor = t5_alloc_uninit::<u32>(cells.saturating_mul(2));
    let packed = t5_alloc_uninit::<u16>(plan.num_entries as usize);
    if positive.is_null()
        || negative.is_null()
        || first.is_null()
        || starts.is_null()
        || row_starts.is_null()
        || cursor.is_null()
        || packed.is_null()
    {
        t5_free(positive);
        t5_free(negative);
        t5_free(first);
        t5_free(starts);
        t5_free(row_starts);
        t5_free(cursor);
        t5_free(packed);
        return;
    }

    for gp in 0..(plan.num_planes as usize) {
        *first.add(gp) = u32::MAX;
    }
    for gp in 0..(plan.num_planes as usize) {
        let pd = &*plan.planes.add(gp);
        let pos_end = (pd.entry_start + pd.positive_count) as usize;
        let end = (pd.entry_start + pd.entry_count) as usize;
        for ei in (pd.entry_start as usize)..end {
            let block = *plan.offsets32.add(ei) / 122;
            let sp = (block / blocks) as usize;
            let cell = sp * (plan.num_planes as usize) + gp;
            if ei < pos_end {
                *positive.add(cell) += 1;
            } else {
                *negative.add(cell) += 1;
            }
        }
    }

    let mut total = 0u32;
    let mut first_negations = 0u64;
    for sp in 0..(count as usize) {
        *starts.add(sp) = total;
        for gp in 0..(plan.num_planes as usize) {
            let cell = sp * (plan.num_planes as usize) + gp;
            let pc = (*positive.add(cell)) as u32;
            let nc = (*negative.add(cell)) as u32;
            *cursor.add(cell) = total;
            *cursor.add(cells + cell) = total + pc;
            total += pc + nc;
            if (pc != 0 || nc != 0) && *first.add(gp) == u32::MAX {
                *first.add(gp) = sp as u32;
                if pc == 0 {
                    first_negations += 1;
                }
            }
        }
    }
    *starts.add(count as usize) = total;
    let tot_rows = plan.total_rows as usize;
    let n_planes = plan.num_planes as usize;
    for sp in 0..(count as usize) {
        for r in 0..tot_rows {
            let rd = &*plan.rows.add(r);
            if rd.plane_count != 0 {
                *row_starts.add(sp * tot_rows + r) =
                    *cursor.add(sp * n_planes + (rd.plane_start as usize));
            }
        }
    }

    for gp in 0..(plan.num_planes as usize) {
        let pd = &*plan.planes.add(gp);
        let pos_end = (pd.entry_start + pd.positive_count) as usize;
        let end = (pd.entry_start + pd.entry_count) as usize;
        for ei in (pd.entry_start as usize)..end {
            let offset = *plan.offsets32.add(ei);
            let block = offset / 122;
            let code = offset % 122;
            let sp = block / blocks;
            let local = block - sp * blocks;
            let cell = (sp as usize) * (plan.num_planes as usize) + gp;
            let sel = if ei < pos_end { cell } else { cells + cell };
            let dst_idx = *cursor.add(sel) as usize;
            *cursor.add(sel) += 1;
            *packed.add(dst_idx) = (local * 122 + code) as u16;
        }
    }

    let scratch = (plan.entries_cap as u64) * 4 + (cells as u64) * 8;
    if scratch > plan.compiler_scratch_bytes {
        plan.compiler_scratch_bytes = scratch;
    }
    t5_free(cursor);
    t5_free(plan.offsets32);
    plan.offsets32 = ptr::null_mut();
    plan.offsets16 = packed;
    plan.subpanel_positive = positive;
    plan.subpanel_negative = negative;
    plan.subpanel_entry_start = starts;
    plan.subpanel_row_entry_start = row_starts;
    plan.plane_first_subpanel = first;
    plan.subpanel_blocks = blocks;
    plan.num_subpanels = count;
    plan.offset_bytes = 2;
    plan.entries_cap = plan.num_entries;
    plan.negations_per_column = first_negations;
}

pub unsafe fn t5_plan_destroy_impl(plan: *mut CsdHornerT5RustPlan) {
    if plan.is_null() {
        return;
    }
    t5_free((*plan).banks);
    t5_free((*plan).rows);
    t5_free((*plan).planes);
    t5_free((*plan).offsets32);
    t5_free((*plan).offsets64);
    t5_free((*plan).offsets16);
    t5_free((*plan).subpanel_positive);
    t5_free((*plan).subpanel_negative);
    t5_free((*plan).subpanel_entry_start);
    t5_free((*plan).subpanel_row_entry_start);
    t5_free((*plan).plane_first_subpanel);
    t5_free(plan);
}

pub unsafe fn t5_plan_create_impl(
    num_banks: u32,
    bank_rows: *const u32,
    n_inner: u32,
    bank_a_mats: *const *const i64,
    denominator: i64,
    out_plan: *mut *mut CsdHornerT5RustPlan,
) -> i32 {
    if out_plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_plan = ptr::null_mut();
    if bank_rows.is_null()
        || bank_a_mats.is_null()
        || num_banks == 0
        || n_inner == 0
        || denominator <= 0
    {
        return T4_ERR_BAD_ARGUMENT;
    }
    let mut total_rows64 = 0u64;
    for b in 0..(num_banks as usize) {
        let br = *bank_rows.add(b);
        if br > 0 && (*bank_a_mats.add(b)).is_null() {
            return T4_ERR_BAD_ARGUMENT;
        }
        total_rows64 += br as u64;
        if total_rows64 > (1 << 24) {
            return T4_ERR_BAD_ARGUMENT;
        }
    }
    if total_rows64 == 0 {
        return T4_ERR_BAD_ARGUMENT;
    }

    let nb5 = (n_inner - 1) / 5 + 1;
    let plan = t5_alloc_zeroed::<CsdHornerT5RustPlan>(1);
    if plan.is_null() {
        return T4_ERR_ALLOCATION_FAILED;
    }
    (*plan).num_banks = num_banks;
    (*plan).total_rows = total_rows64 as u32;
    (*plan).n_inner = n_inner;
    (*plan).num_blocks5 = nb5;
    (*plan).denominator = denominator;
    (*plan).compiler_scratch_bytes = (nb5 as u64) * 66 * 2;
    (*plan).offset_bytes = if (nb5 as u64) * 122 <= (u32::MAX as u64) + 1 {
        4
    } else {
        8
    };
    (*plan).banks = t5_alloc_zeroed::<T5BankDesc>(num_banks as usize);
    (*plan).rows = t5_alloc_zeroed::<T5RowDesc>(total_rows64 as usize);
    let grid = t5_alloc_zeroed::<i16>((nb5 as usize).saturating_mul(66));
    if (*plan).banks.is_null() || (*plan).rows.is_null() || grid.is_null() {
        t5_free(grid);
        t5_plan_destroy_impl(plan);
        return T4_ERR_ALLOCATION_FAILED;
    }

    let mut max_a = 0u64;
    let mut global_row = 0usize;
    let mut naf_plane = [0u8; 66];
    let mut naf_sign = [0i8; 66];
    let nb5_us = nb5 as usize;
    let n_us = n_inner as usize;

    for b in 0..(num_banks as usize) {
        let br = (*bank_rows.add(b)) as usize;
        (*(*plan).banks.add(b)).row_start = global_row as u32;
        (*(*plan).banks.add(b)).num_rows = br as u32;
        let amat = *bank_a_mats.add(b);

        for r in 0..br {
            let ar = amat.add(r * n_us);
            let mut active_lo = 0u64;
            let mut active_hi = 0u64;
            for k in 0..n_us {
                let value = *ar.add(k);
                if value == 0 {
                    continue;
                }
                let av = abs_i64_to_u64(value);
                if av > max_a {
                    max_a = av;
                }
                let block = k / 5;
                let place = k % 5;
                let trit_place = T5_POW3[place] as i16;
                let nt = int64_to_naf_planes(value, &mut naf_plane, &mut naf_sign);
                (*plan).naf_nonzero_trits += nt as u64;
                for t in 0..nt {
                    let pl = naf_plane[t] as usize;
                    let idx = pl * nb5_us + block;
                    *grid.add(idx) += if naf_sign[t] > 0 {
                        trit_place
                    } else {
                        -trit_place
                    };
                    if pl < 64 {
                        active_lo |= 1u64 << pl;
                    } else {
                        active_hi |= 1u64 << (pl - 64);
                    }
                }
            }

            let row = &mut *(*plan).rows.add(global_row);
            row.plane_start = (*plan).num_planes;
            let mut previous_plane = 0u32;
            for p_rev in (0..=65i32).rev() {
                let pl = p_rev as u32;
                let occupied = if pl < 64 {
                    ((active_lo >> pl) & 1) != 0
                } else {
                    ((active_hi >> (pl - 64)) & 1) != 0
                };
                if !occupied {
                    continue;
                }
                let codes = grid.add((pl as usize) * nb5_us);
                let begin = (*plan).num_entries;
                let mut positive = 0u32;
                let mut negative = 0u32;
                for blk in 0..nb5_us {
                    let c = *codes.add(blk);
                    if c > 0 {
                        positive += 1;
                    } else if c < 0 {
                        negative += 1;
                    }
                }
                let count = positive + negative;
                if count == 0 {
                    continue;
                }
                if count > u32::MAX - begin {
                    t5_free(grid);
                    t5_plan_destroy_impl(plan);
                    return T4_ERR_ALLOCATION_FAILED;
                }
                let st = t5_grow_offsets(&mut *plan, begin + count);
                if st != T4_OK {
                    t5_free(grid);
                    t5_plan_destroy_impl(plan);
                    return st;
                }
                let mut pos_cur = begin as usize;
                let mut neg_cur = (begin + positive) as usize;
                if (*plan).offset_bytes == 4 {
                    for blk in 0..nb5_us {
                        let c = *codes.add(blk);
                        if c > 0 {
                            *(*plan).offsets32.add(pos_cur) = (blk as u32) * 122 + (c as u32);
                            pos_cur += 1;
                        } else if c < 0 {
                            *(*plan).offsets32.add(neg_cur) = (blk as u32) * 122 + ((-c) as u32);
                            neg_cur += 1;
                        }
                        *codes.add(blk) = 0;
                    }
                } else {
                    for blk in 0..nb5_us {
                        let c = *codes.add(blk);
                        if c > 0 {
                            *(*plan).offsets64.add(pos_cur) = (blk as u64) * 122 + (c as u64);
                            pos_cur += 1;
                        } else if c < 0 {
                            *(*plan).offsets64.add(neg_cur) = (blk as u64) * 122 + ((-c) as u64);
                            neg_cur += 1;
                        }
                        *codes.add(blk) = 0;
                    }
                }
                (*plan).num_entries = begin + count;
                if (*plan).num_planes == u32::MAX {
                    t5_free(grid);
                    t5_plan_destroy_impl(plan);
                    return T4_ERR_ALLOCATION_FAILED;
                }
                let stp = t5_grow_planes(&mut *plan, (*plan).num_planes + 1);
                if stp != T4_OK {
                    t5_free(grid);
                    t5_plan_destroy_impl(plan);
                    return stp;
                }
                let desc = &mut *(*plan).planes.add((*plan).num_planes as usize);
                (*plan).num_planes += 1;
                desc.entry_start = begin;
                desc.entry_count = count;
                desc.positive_count = positive;
                desc.plane = pl as u8;
                if positive == 0 {
                    (*plan).negations_per_column += 1;
                }
                if row.plane_count != 0 {
                    (*plan).between_adds_per_column += 1;
                    (*plan).shifts_per_column += 1;
                }
                row.plane_count += 1;
                previous_plane = pl;
            }
            if row.plane_count != 0 && previous_plane != 0 {
                (*plan).shifts_per_column += 1;
            }
            global_row += 1;
        }
    }
    t5_free(grid);

    (*plan).max_a_bits = bitlen64(max_a);
    for blk in 0..nb5 {
        let start = blk * 5;
        let len = (n_inner - start).min(5) as usize;
        (*plan).table_adds_per_column += ((T5_POW3[len] - 1) / 2 - (len as u32)) as u64;
    }

    t5_pack_subpanels(&mut *plan);
    *out_plan = plan;
    T4_OK
}

pub unsafe fn t5_plan_info_impl(
    plan_ptr: *const CsdHornerT5RustPlan,
    info: *mut T5PlanInfo,
) -> i32 {
    if plan_ptr.is_null() || info.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let plan = &*plan_ptr;
    let mut req_bytes = (core::mem::size_of::<CsdHornerT5RustPlan>() as u64)
        + (plan.num_banks as u64) * (core::mem::size_of::<T5BankDesc>() as u64)
        + (plan.total_rows as u64) * (core::mem::size_of::<T5RowDesc>() as u64)
        + (plan.planes_cap as u64) * (core::mem::size_of::<T5PlaneDesc>() as u64)
        + (plan.entries_cap as u64) * (plan.offset_bytes as u64);
    if plan.num_subpanels != 0 {
        req_bytes += (plan.num_subpanels as u64) * (plan.num_planes as u64) * 2
            + ((plan.num_subpanels as u64) + 1) * 4
            + (plan.num_subpanels as u64) * (plan.total_rows as u64) * 4
            + (plan.num_planes as u64) * 4;
    }
    *info = T5PlanInfo {
        num_banks: plan.num_banks,
        total_rows: plan.total_rows,
        n_inner: plan.n_inner,
        num_blocks5: plan.num_blocks5,
        num_planes: plan.num_planes,
        max_a_bits: plan.max_a_bits,
        offset_bytes: plan.offset_bytes,
        num_subpanels: plan.num_subpanels,
        stored_block_codes: plan.num_entries as u64,
        naf_nonzero_trits: plan.naf_nonzero_trits,
        requested_plan_bytes: req_bytes,
        compiler_scratch_bytes: plan.compiler_scratch_bytes,
    };
    T4_OK
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct T5DeviceView {
    pub num_banks: u32,
    pub total_rows: u32,
    pub n_inner: u32,
    pub num_blocks5: u32,
    pub max_a_bits: u32,
    pub num_planes: u32,
    pub num_entries: u32,
    pub offset_bytes: u32,
    pub subpanel_blocks: u32,
    pub num_subpanels: u32,
    pub denominator: i64,
    pub banks_ptr: *const T5BankDesc,
    pub rows_ptr: *const T5RowDesc,
    pub planes_ptr: *const T5PlaneDesc,
    pub offsets16_ptr: *const u16,
    pub offsets32_ptr: *const u32,
    pub offsets64_ptr: *const u64,
    pub subpanel_positive_ptr: *const u8,
    pub subpanel_negative_ptr: *const u8,
    pub subpanel_row_entry_start_ptr: *const u32,
}

pub unsafe fn t5_plan_get_device_view_impl(
    plan_ptr: *const CsdHornerT5RustPlan,
    out_view: *mut T5DeviceView,
) -> i32 {
    if plan_ptr.is_null() || out_view.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan_ptr;
    *out_view = T5DeviceView {
        num_banks: p.num_banks,
        total_rows: p.total_rows,
        n_inner: p.n_inner,
        num_blocks5: p.num_blocks5,
        max_a_bits: p.max_a_bits,
        num_planes: p.num_planes,
        num_entries: p.num_entries,
        offset_bytes: p.offset_bytes,
        subpanel_blocks: p.subpanel_blocks,
        num_subpanels: p.num_subpanels,
        denominator: p.denominator,
        banks_ptr: p.banks,
        rows_ptr: p.rows,
        planes_ptr: p.planes,
        offsets16_ptr: p.offsets16,
        offsets32_ptr: p.offsets32,
        offsets64_ptr: p.offsets64,
        subpanel_positive_ptr: p.subpanel_positive,
        subpanel_negative_ptr: p.subpanel_negative,
        subpanel_row_entry_start_ptr: p.subpanel_row_entry_start,
    };
    T4_OK
}

/* ---------------- Constant-Width AVX2 & L1/L2 Row-Tiled Column-Panel Execution Kernels ---------------- */

#[inline]
unsafe fn compute_max_tile_planes(plan: &CsdHornerT5RustPlan, row_tile: u32) -> usize {
    if plan.num_subpanels == 0 || plan.total_rows == 0 || plan.num_planes == 0 {
        return 0;
    }
    let step = row_tile.max(1);
    let mut max_span = 1usize;
    let mut r0 = 0u32;
    while r0 < plan.total_rows {
        let r1 = (r0 + step).min(plan.total_rows);
        let mut first_p: Option<usize> = None;
        let mut gp_end = 0usize;
        for r in (r0 as usize)..(r1 as usize) {
            let rd = &*plan.rows.add(r);
            if rd.plane_count != 0 {
                if first_p.is_none() {
                    first_p = Some(rd.plane_start as usize);
                }
                gp_end = (rd.plane_start + rd.plane_count) as usize;
            }
        }
        if let Some(gp_begin) = first_p {
            let span = gp_end.saturating_sub(gp_begin);
            if span > max_span {
                max_span = span;
            }
        }
        r0 = r1;
    }
    max_span
}

macro_rules! impl_t5_narrow_lane {
    ($mod_name:ident, $table_t:ty, $acc_t:ty, $uacc_t:ty) => {
        mod $mod_name {
            use super::*;

            #[inline(always)]
            pub unsafe fn build_block_table_w_body<const W: usize>(
                b_mat: *const i64,
                p_cols: usize,
                n_inner: usize,
                first_block: usize,
                blocks: usize,
                col0: usize,
                table: *mut $table_t,
            ) {
                for block in 0..blocks {
                    let start = (first_block + block) * 5;
                    let length = (n_inner - start).min(5);
                    let bt = table.add(block * 122 * W);
                    for pos in 0..length {
                        let h = T5_POW3[pos] as usize;
                        let smaller = (h - 1) / 2;
                        let input = b_mat.add((start + pos) * p_cols + col0);
                        let seed = bt.add(h * W);
                        let mut seed_reg = [0 as $acc_t; W];
                        for t in 0..W {
                            let sv = (*input.add(t)) as $table_t;
                            *seed.add(t) = sv;
                            seed_reg[t] = sv as $acc_t;
                        }
                        for u in 1..=smaller {
                            let prev = bt.add(u * W);
                            let minus = bt.add((h - u) * W);
                            let plus = bt.add((h + u) * W);
                            for t in 0..W {
                                let pv = (*prev.add(t)) as $acc_t;
                                *minus.add(t) = seed_reg[t].wrapping_sub(pv) as $table_t;
                                *plus.add(t) = seed_reg[t].wrapping_add(pv) as $table_t;
                            }
                        }
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            unsafe fn build_block_table_w_avx2<const W: usize>(
                b_mat: *const i64,
                p_cols: usize,
                n_inner: usize,
                first_block: usize,
                blocks: usize,
                col0: usize,
                table: *mut $table_t,
            ) {
                build_block_table_w_body::<W>(
                    b_mat,
                    p_cols,
                    n_inner,
                    first_block,
                    blocks,
                    col0,
                    table,
                );
            }

            #[inline]
            pub unsafe fn build_block_table_w<const W: usize>(
                b_mat: *const i64,
                p_cols: usize,
                n_inner: usize,
                first_block: usize,
                blocks: usize,
                col0: usize,
                table: *mut $table_t,
                use_avx2: bool,
            ) {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    build_block_table_w_avx2::<W>(
                        b_mat,
                        p_cols,
                        n_inner,
                        first_block,
                        blocks,
                        col0,
                        table,
                    );
                    return;
                }
                let _ = use_avx2;
                build_block_table_w_body::<W>(
                    b_mat,
                    p_cols,
                    n_inner,
                    first_block,
                    blocks,
                    col0,
                    table,
                );
            }

            #[inline(always)]
            unsafe fn eval_nosubpanel_rows_off_w<const W: usize, const OFF_BYTES: usize>(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                bank_out_mats: *const *mut i64,
                col0: usize,
                table: *const $table_t,
                r_begin: u32,
                r_end: u32,
            ) {
                let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);
                let off16 = plan.offsets16;
                let off32 = plan.offsets32;
                let off64 = plan.offsets64;
                let denom = plan.denominator;

                for (b_idx, bank) in banks.iter().enumerate() {
                    let b_start = bank.row_start;
                    let b_end = b_start + bank.num_rows;
                    let seg0 = r_begin.max(b_start);
                    let seg1 = r_end.min(b_end);
                    if seg0 >= seg1 {
                        continue;
                    }
                    let out_base = *bank_out_mats.add(b_idx);
                    for gr in seg0..seg1 {
                        let r = (gr - b_start) as usize;
                        let row = &*plan.rows.add(gr as usize);
                        let mut previous = 0u32;
                        let mut total = [0 as $acc_t; W];
                        for pi in 0..(row.plane_count as usize) {
                            let pd = &*plan.planes.add((row.plane_start as usize) + pi);
                            let begin = pd.entry_start as usize;
                            let pos_end = begin + (pd.positive_count as usize);
                            let end = begin + (pd.entry_count as usize);
                            let first_off = if OFF_BYTES == 2 {
                                (*off16.add(begin)) as usize
                            } else if OFF_BYTES == 4 {
                                (*off32.add(begin)) as usize
                            } else {
                                (*off64.add(begin)) as usize
                            };
                            let first = table.add(first_off * W);
                            let mut plane_acc = [0 as $acc_t; W];
                            let (pos_begin, neg_begin) = if pd.positive_count != 0 {
                                for t in 0..W {
                                    plane_acc[t] = (*first.add(t)) as $acc_t;
                                }
                                (begin + 1, pos_end)
                            } else {
                                for t in 0..W {
                                    plane_acc[t] =
                                        (0 as $acc_t).wrapping_sub((*first.add(t)) as $acc_t);
                                }
                                (begin, begin + 1)
                            };
                            for ei in pos_begin..pos_end {
                                let off = if OFF_BYTES == 2 {
                                    (*off16.add(ei)) as usize
                                } else if OFF_BYTES == 4 {
                                    (*off32.add(ei)) as usize
                                } else {
                                    (*off64.add(ei)) as usize
                                };
                                let vals = table.add(off * W);
                                for t in 0..W {
                                    plane_acc[t] =
                                        plane_acc[t].wrapping_add((*vals.add(t)) as $acc_t);
                                }
                            }
                            for ei in neg_begin..end {
                                let off = if OFF_BYTES == 2 {
                                    (*off16.add(ei)) as usize
                                } else if OFF_BYTES == 4 {
                                    (*off32.add(ei)) as usize
                                } else {
                                    (*off64.add(ei)) as usize
                                };
                                let vals = table.add(off * W);
                                for t in 0..W {
                                    plane_acc[t] =
                                        plane_acc[t].wrapping_sub((*vals.add(t)) as $acc_t);
                                }
                            }
                            if pi == 0 {
                                total = plane_acc;
                            } else {
                                let shift = previous - (pd.plane as u32);
                                for t in 0..W {
                                    total[t] = (((total[t] as $uacc_t) << shift) as $acc_t)
                                        .wrapping_add(plane_acc[t]);
                                }
                            }
                            previous = pd.plane as u32;
                        }
                        if row.plane_count != 0 && previous != 0 {
                            for t in 0..W {
                                total[t] = ((total[t] as $uacc_t) << previous) as $acc_t;
                            }
                        }
                        let output = out_base.add(r * p_cols + col0);
                        if denom == 1 {
                            for t in 0..W {
                                *output.add(t) = total[t] as i64;
                            }
                        } else {
                            for t in 0..W {
                                *output.add(t) = (total[t] as i64) / denom;
                            }
                        }
                    }
                }
            }

            #[inline(always)]
            unsafe fn eval_prebuilt_row_tile_w_body<const W: usize>(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                bank_out_mats: *const *mut i64,
                col0: usize,
                full_table: *const $table_t,
                tile_partials: *mut $acc_t,
                r_begin: u32,
                r_end: u32,
            ) {
                if r_begin >= r_end {
                    return;
                }
                if plan.num_subpanels == 0 {
                    match plan.offset_bytes {
                        2 => eval_nosubpanel_rows_off_w::<W, 2>(
                            plan,
                            p_cols,
                            bank_out_mats,
                            col0,
                            full_table,
                            r_begin,
                            r_end,
                        ),
                        4 => eval_nosubpanel_rows_off_w::<W, 4>(
                            plan,
                            p_cols,
                            bank_out_mats,
                            col0,
                            full_table,
                            r_begin,
                            r_end,
                        ),
                        _ => eval_nosubpanel_rows_off_w::<W, 8>(
                            plan,
                            p_cols,
                            bank_out_mats,
                            col0,
                            full_table,
                            r_begin,
                            r_end,
                        ),
                    }
                    return;
                }

                let mut first_nonempty_r: Option<usize> = None;
                let mut gp_end = 0usize;
                for r in (r_begin as usize)..(r_end as usize) {
                    let rd = &*plan.rows.add(r);
                    if rd.plane_count != 0 {
                        if first_nonempty_r.is_none() {
                            first_nonempty_r = Some(r);
                        }
                        gp_end = (rd.plane_start + rd.plane_count) as usize;
                    }
                }

                let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);
                let Some(r_first) = first_nonempty_r else {
                    for (b_idx, bank) in banks.iter().enumerate() {
                        let b_start = bank.row_start;
                        let b_end = b_start + bank.num_rows;
                        let seg0 = r_begin.max(b_start);
                        let seg1 = r_end.min(b_end);
                        if seg0 >= seg1 {
                            continue;
                        }
                        let out_base = *bank_out_mats.add(b_idx);
                        for gr in seg0..seg1 {
                            let r = (gr - b_start) as usize;
                            let output = out_base.add(r * p_cols + col0);
                            for t in 0..W {
                                *output.add(t) = 0;
                            }
                        }
                    }
                    return;
                };

                let gp_begin = (*plan.rows.add(r_first)).plane_start as usize;
                let num_planes = plan.num_planes as usize;
                let tot_rows = plan.total_rows as usize;
                let sp_blocks = plan.subpanel_blocks as usize;
                let offsets = plan.offsets16;
                let first_sp_arr = plan.plane_first_subpanel;

                for sp in 0..(plan.num_subpanels as usize) {
                    let sp_table = full_table.add(sp * sp_blocks * 122 * W);
                    let mut cursor =
                        (*plan.subpanel_row_entry_start.add(sp * tot_rows + r_first)) as usize;
                    let pos_arr = plan.subpanel_positive.add(sp * num_planes);
                    let neg_arr = plan.subpanel_negative.add(sp * num_planes);
                    let sp_u32 = sp as u32;

                    for gp in gp_begin..gp_end {
                        let pc = (*pos_arr.add(gp)) as usize;
                        let nc = (*neg_arr.add(gp)) as usize;
                        if (pc | nc) == 0 {
                            continue;
                        }
                        let begin = cursor;
                        let pos_end = begin + pc;
                        let end = pos_end + nc;
                        cursor = end;
                        let saved = tile_partials.add((gp - gp_begin) * W);
                        let mut pos_begin = begin;
                        let mut neg_begin = pos_end;
                        let mut plane_acc = [0 as $acc_t; W];

                        if *first_sp_arr.add(gp) == sp_u32 {
                            let first = sp_table.add((*offsets.add(begin) as usize) * W);
                            if pc != 0 {
                                for t in 0..W {
                                    plane_acc[t] = (*first.add(t)) as $acc_t;
                                }
                                pos_begin += 1;
                            } else {
                                for t in 0..W {
                                    plane_acc[t] =
                                        (0 as $acc_t).wrapping_sub((*first.add(t)) as $acc_t);
                                }
                                neg_begin += 1;
                            }
                        } else {
                            for t in 0..W {
                                plane_acc[t] = *saved.add(t);
                            }
                        }

                        for ei in pos_begin..pos_end {
                            let vals = sp_table.add((*offsets.add(ei) as usize) * W);
                            for t in 0..W {
                                plane_acc[t] =
                                    plane_acc[t].wrapping_add((*vals.add(t)) as $acc_t);
                            }
                        }
                        for ei in neg_begin..end {
                            let vals = sp_table.add((*offsets.add(ei) as usize) * W);
                            for t in 0..W {
                                plane_acc[t] =
                                    plane_acc[t].wrapping_sub((*vals.add(t)) as $acc_t);
                            }
                        }
                        for t in 0..W {
                            *saved.add(t) = plane_acc[t];
                        }
                    }
                }

                // Fold Horner bit-planes immediately while tile_partials sits hot in L1/L2 cache!
                let denom = plan.denominator;
                for (b_idx, bank) in banks.iter().enumerate() {
                    let b_start = bank.row_start;
                    let b_end = b_start + bank.num_rows;
                    let seg0 = r_begin.max(b_start);
                    let seg1 = r_end.min(b_end);
                    if seg0 >= seg1 {
                        continue;
                    }
                    let out_base = *bank_out_mats.add(b_idx);
                    for gr in seg0..seg1 {
                        let r = (gr - b_start) as usize;
                        let row = &*plan.rows.add(gr as usize);
                        let mut previous = 0u32;
                        let mut total = [0 as $acc_t; W];
                        for pi in 0..(row.plane_count as usize) {
                            let gp = (row.plane_start as usize) + pi;
                            let saved = tile_partials.add((gp - gp_begin) * W);
                            let pd = &*plan.planes.add(gp);
                            if pi == 0 {
                                for t in 0..W {
                                    total[t] = *saved.add(t);
                                }
                            } else {
                                let shift = previous - (pd.plane as u32);
                                for t in 0..W {
                                    total[t] = (((total[t] as $uacc_t) << shift) as $acc_t)
                                        .wrapping_add(*saved.add(t));
                                }
                            }
                            previous = pd.plane as u32;
                        }
                        if row.plane_count != 0 && previous != 0 {
                            for t in 0..W {
                                total[t] = ((total[t] as $uacc_t) << previous) as $acc_t;
                            }
                        }
                        let output = out_base.add(r * p_cols + col0);
                        if denom == 1 {
                            for t in 0..W {
                                *output.add(t) = total[t] as i64;
                            }
                        } else {
                            for t in 0..W {
                                *output.add(t) = (total[t] as i64) / denom;
                            }
                        }
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            unsafe fn eval_prebuilt_row_tile_w_avx2<const W: usize>(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                bank_out_mats: *const *mut i64,
                col0: usize,
                full_table: *const $table_t,
                tile_partials: *mut $acc_t,
                r_begin: u32,
                r_end: u32,
            ) {
                eval_prebuilt_row_tile_w_body::<W>(
                    plan,
                    p_cols,
                    bank_out_mats,
                    col0,
                    full_table,
                    tile_partials,
                    r_begin,
                    r_end,
                );
            }

            #[inline]
            pub unsafe fn eval_prebuilt_row_tile_w<const W: usize>(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                bank_out_mats: *const *mut i64,
                col0: usize,
                full_table: *const $table_t,
                tile_partials: *mut $acc_t,
                r_begin: u32,
                r_end: u32,
                use_avx2: bool,
            ) {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    eval_prebuilt_row_tile_w_avx2::<W>(
                        plan,
                        p_cols,
                        bank_out_mats,
                        col0,
                        full_table,
                        tile_partials,
                        r_begin,
                        r_end,
                    );
                    return;
                }
                let _ = use_avx2;
                eval_prebuilt_row_tile_w_body::<W>(
                    plan,
                    p_cols,
                    bank_out_mats,
                    col0,
                    full_table,
                    tile_partials,
                    r_begin,
                    r_end,
                );
            }

            #[inline(always)]
            unsafe fn eval_streaming_subpanels_w_body<const W: usize>(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                b_mat: *const i64,
                bank_out_mats: *const *mut i64,
                col0: usize,
                table: *mut $table_t,
                partials: *mut $acc_t,
            ) {
                let num_planes = plan.num_planes as usize;
                let sp_blocks = plan.subpanel_blocks as usize;
                let nb5 = plan.num_blocks5 as usize;
                let offsets = plan.offsets16;
                let first_sp_arr = plan.plane_first_subpanel;

                for sp in 0..(plan.num_subpanels as usize) {
                    let first_block = sp * sp_blocks;
                    let blocks = (nb5 - first_block).min(sp_blocks);
                    build_block_table_w_body::<W>(
                        b_mat,
                        p_cols,
                        plan.n_inner as usize,
                        first_block,
                        blocks,
                        col0,
                        table,
                    );
                    let mut cursor = (*plan.subpanel_entry_start.add(sp)) as usize;
                    let pos_arr = plan.subpanel_positive.add(sp * num_planes);
                    let neg_arr = plan.subpanel_negative.add(sp * num_planes);
                    let sp_u32 = sp as u32;

                    for gp in 0..num_planes {
                        let pc = (*pos_arr.add(gp)) as usize;
                        let nc = (*neg_arr.add(gp)) as usize;
                        if (pc | nc) == 0 {
                            continue;
                        }
                        let begin = cursor;
                        let pos_end = begin + pc;
                        let end = pos_end + nc;
                        cursor = end;
                        let saved = partials.add(gp * W);
                        let mut pos_begin = begin;
                        let mut neg_begin = pos_end;
                        let mut plane_acc = [0 as $acc_t; W];
                        if *first_sp_arr.add(gp) == sp_u32 {
                            let first = table.add((*offsets.add(begin) as usize) * W);
                            if pc != 0 {
                                for t in 0..W {
                                    plane_acc[t] = (*first.add(t)) as $acc_t;
                                }
                                pos_begin += 1;
                            } else {
                                for t in 0..W {
                                    plane_acc[t] =
                                        (0 as $acc_t).wrapping_sub((*first.add(t)) as $acc_t);
                                }
                                neg_begin += 1;
                            }
                        } else {
                            for t in 0..W {
                                plane_acc[t] = *saved.add(t);
                            }
                        }
                        for ei in pos_begin..pos_end {
                            let vals = table.add((*offsets.add(ei) as usize) * W);
                            for t in 0..W {
                                plane_acc[t] =
                                    plane_acc[t].wrapping_add((*vals.add(t)) as $acc_t);
                            }
                        }
                        for ei in neg_begin..end {
                            let vals = table.add((*offsets.add(ei) as usize) * W);
                            for t in 0..W {
                                plane_acc[t] =
                                    plane_acc[t].wrapping_sub((*vals.add(t)) as $acc_t);
                            }
                        }
                        for t in 0..W {
                            *saved.add(t) = plane_acc[t];
                        }
                    }
                }

                let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);
                let denom = plan.denominator;
                for (b_idx, bank) in banks.iter().enumerate() {
                    let out_base = *bank_out_mats.add(b_idx);
                    for r in 0..(bank.num_rows as usize) {
                        let row = &*plan.rows.add((bank.row_start as usize) + r);
                        let mut previous = 0u32;
                        let mut total = [0 as $acc_t; W];
                        for pi in 0..(row.plane_count as usize) {
                            let gp = (row.plane_start as usize) + pi;
                            let saved = partials.add(gp * W);
                            let pd = &*plan.planes.add(gp);
                            if pi == 0 {
                                for t in 0..W {
                                    total[t] = *saved.add(t);
                                }
                            } else {
                                let shift = previous - (pd.plane as u32);
                                for t in 0..W {
                                    total[t] = (((total[t] as $uacc_t) << shift) as $acc_t)
                                        .wrapping_add(*saved.add(t));
                                }
                            }
                            previous = pd.plane as u32;
                        }
                        if row.plane_count != 0 && previous != 0 {
                            for t in 0..W {
                                total[t] = ((total[t] as $uacc_t) << previous) as $acc_t;
                            }
                        }
                        let output = out_base.add(r * p_cols + col0);
                        if denom == 1 {
                            for t in 0..W {
                                *output.add(t) = total[t] as i64;
                            }
                        } else {
                            for t in 0..W {
                                *output.add(t) = (total[t] as i64) / denom;
                            }
                        }
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            unsafe fn eval_streaming_subpanels_w_avx2<const W: usize>(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                b_mat: *const i64,
                bank_out_mats: *const *mut i64,
                col0: usize,
                table: *mut $table_t,
                partials: *mut $acc_t,
            ) {
                eval_streaming_subpanels_w_body::<W>(
                    plan,
                    p_cols,
                    b_mat,
                    bank_out_mats,
                    col0,
                    table,
                    partials,
                );
            }

            #[inline]
            unsafe fn eval_single_power2_panel<const W: usize>(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                b_mat: *const i64,
                bank_out_mats: *const *mut i64,
                col0: usize,
                use_prebuilt_tiled: bool,
                row_tile: u32,
                table: *mut $table_t,
                partials: *mut $acc_t,
                use_avx2: bool,
            ) {
                if use_prebuilt_tiled {
                    build_block_table_w::<W>(
                        b_mat,
                        p_cols,
                        plan.n_inner as usize,
                        0,
                        plan.num_blocks5 as usize,
                        col0,
                        table,
                        use_avx2,
                    );
                    if plan.num_subpanels == 0 {
                        eval_prebuilt_row_tile_w::<W>(
                            plan,
                            p_cols,
                            bank_out_mats,
                            col0,
                            table,
                            partials,
                            0,
                            plan.total_rows,
                            use_avx2,
                        );
                    } else {
                        let step = row_tile.max(1);
                        let mut r0 = 0u32;
                        while r0 < plan.total_rows {
                            let r1 = (r0 + step).min(plan.total_rows);
                            eval_prebuilt_row_tile_w::<W>(
                                plan,
                                p_cols,
                                bank_out_mats,
                                col0,
                                table,
                                partials,
                                r0,
                                r1,
                                use_avx2,
                            );
                            r0 = r1;
                        }
                    }
                } else {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        eval_streaming_subpanels_w_avx2::<W>(
                            plan,
                            p_cols,
                            b_mat,
                            bank_out_mats,
                            col0,
                            table,
                            partials,
                        );
                        return;
                    }
                    eval_streaming_subpanels_w_body::<W>(
                        plan,
                        p_cols,
                        b_mat,
                        bank_out_mats,
                        col0,
                        table,
                        partials,
                    );
                }
            }

            /// Evaluate an arbitrary `[col_begin .. col_end)` sub-range by decomposing into exact binary widths `W in {32, 16, 8, 4, 2, 1}`.
            pub unsafe fn eval_power2_col_range(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                b_mat: *const i64,
                bank_out_mats: *const *mut i64,
                col_begin: usize,
                col_end: usize,
                max_width: usize,
                use_prebuilt_tiled: bool,
                row_tile: u32,
                table: *mut $table_t,
                partials: *mut $acc_t,
                use_avx2: bool,
            ) {
                let mut col = col_begin;
                while col < col_end {
                    let rem = col_end - col;
                    let mut w = max_width;
                    while w > rem {
                        w >>= 1;
                    }
                    match w {
                        32 => eval_single_power2_panel::<32>(
                            plan,
                            p_cols,
                            b_mat,
                            bank_out_mats,
                            col,
                            use_prebuilt_tiled,
                            row_tile,
                            table,
                            partials,
                            use_avx2,
                        ),
                        16 => eval_single_power2_panel::<16>(
                            plan,
                            p_cols,
                            b_mat,
                            bank_out_mats,
                            col,
                            use_prebuilt_tiled,
                            row_tile,
                            table,
                            partials,
                            use_avx2,
                        ),
                        8 => eval_single_power2_panel::<8>(
                            plan,
                            p_cols,
                            b_mat,
                            bank_out_mats,
                            col,
                            use_prebuilt_tiled,
                            row_tile,
                            table,
                            partials,
                            use_avx2,
                        ),
                        4 => eval_single_power2_panel::<4>(
                            plan,
                            p_cols,
                            b_mat,
                            bank_out_mats,
                            col,
                            use_prebuilt_tiled,
                            row_tile,
                            table,
                            partials,
                            use_avx2,
                        ),
                        2 => eval_single_power2_panel::<2>(
                            plan,
                            p_cols,
                            b_mat,
                            bank_out_mats,
                            col,
                            use_prebuilt_tiled,
                            row_tile,
                            table,
                            partials,
                            use_avx2,
                        ),
                        _ => eval_single_power2_panel::<1>(
                            plan,
                            p_cols,
                            b_mat,
                            bank_out_mats,
                            col,
                            use_prebuilt_tiled,
                            row_tile,
                            table,
                            partials,
                            use_avx2,
                        ),
                    }
                    col += w;
                }
            }

            #[inline]
            pub unsafe fn dispatch_build_full_table(
                b_mat: *const i64,
                p_cols: usize,
                n_inner: usize,
                blocks: usize,
                col0: usize,
                width: usize,
                table: *mut $table_t,
                use_avx2: bool,
            ) {
                match width {
                    32 => build_block_table_w::<32>(b_mat, p_cols, n_inner, 0, blocks, col0, table, use_avx2),
                    16 => build_block_table_w::<16>(b_mat, p_cols, n_inner, 0, blocks, col0, table, use_avx2),
                    8 => build_block_table_w::<8>(b_mat, p_cols, n_inner, 0, blocks, col0, table, use_avx2),
                    4 => build_block_table_w::<4>(b_mat, p_cols, n_inner, 0, blocks, col0, table, use_avx2),
                    2 => build_block_table_w::<2>(b_mat, p_cols, n_inner, 0, blocks, col0, table, use_avx2),
                    1 => build_block_table_w::<1>(b_mat, p_cols, n_inner, 0, blocks, col0, table, use_avx2),
                    _ => build_block_table(b_mat, p_cols, n_inner, 0, blocks, col0, width, width, table),
                }
            }

            #[inline]
            pub unsafe fn dispatch_prebuilt_row_tile(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                bank_out_mats: *const *mut i64,
                col0: usize,
                width: usize,
                full_table: *const $table_t,
                tile_partials: *mut $acc_t,
                r_begin: u32,
                r_end: u32,
                use_avx2: bool,
            ) {
                match width {
                    32 => eval_prebuilt_row_tile_w::<32>(
                        plan, p_cols, bank_out_mats, col0, full_table, tile_partials, r_begin, r_end, use_avx2,
                    ),
                    16 => eval_prebuilt_row_tile_w::<16>(
                        plan, p_cols, bank_out_mats, col0, full_table, tile_partials, r_begin, r_end, use_avx2,
                    ),
                    8 => eval_prebuilt_row_tile_w::<8>(
                        plan, p_cols, bank_out_mats, col0, full_table, tile_partials, r_begin, r_end, use_avx2,
                    ),
                    4 => eval_prebuilt_row_tile_w::<4>(
                        plan, p_cols, bank_out_mats, col0, full_table, tile_partials, r_begin, r_end, use_avx2,
                    ),
                    2 => eval_prebuilt_row_tile_w::<2>(
                        plan, p_cols, bank_out_mats, col0, full_table, tile_partials, r_begin, r_end, use_avx2,
                    ),
                    _ => eval_prebuilt_row_tile_w::<1>(
                        plan, p_cols, bank_out_mats, col0, full_table, tile_partials, r_begin, r_end, use_avx2,
                    ),
                }
            }

            // Generic runtime-width fallback retained strictly for explicit non-power-of-2 `panel_columns`
            #[inline(always)]
            pub unsafe fn build_block_table(
                b_mat: *const i64,
                p_cols: usize,
                n_inner: usize,
                first_block: usize,
                blocks: usize,
                col0: usize,
                lanes: usize,
                panel: usize,
                table: *mut $table_t,
            ) {
                for block in 0..blocks {
                    let start = (first_block + block) * 5;
                    let length = (n_inner - start).min(5);
                    let bt = table.add(block * 122 * panel);
                    for pos in 0..length {
                        let h = T5_POW3[pos] as usize;
                        let smaller = (h - 1) / 2;
                        let input = b_mat.add((start + pos) * p_cols + col0);
                        let seed = bt.add(h * panel);
                        for t in 0..lanes {
                            *seed.add(t) = (*input.add(t)) as $table_t;
                        }
                        for u in 1..=smaller {
                            let prev = bt.add(u * panel);
                            let minus = bt.add((h - u) * panel);
                            let plus = bt.add((h + u) * panel);
                            for t in 0..lanes {
                                let sv = (*seed.add(t)) as $acc_t;
                                let pv = (*prev.add(t)) as $acc_t;
                                *minus.add(t) = sv.wrapping_sub(pv) as $table_t;
                                *plus.add(t) = sv.wrapping_add(pv) as $table_t;
                            }
                        }
                    }
                }
            }

            pub unsafe fn eval_panel_range_rows(
                plan: &CsdHornerT5RustPlan,
                p_cols: usize,
                bank_out_mats: *const *mut i64,
                col0: usize,
                lanes: usize,
                panel: usize,
                table: *const $table_t,
                partials: *const $acc_t,
                r_begin: u32,
                r_end: u32,
            ) {
                let mut plane_acc = [0 as $acc_t; 32];
                let mut total = [0 as $acc_t; 32];
                let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);

                if plan.num_subpanels != 0 {
                    for (b_idx, bank) in banks.iter().enumerate() {
                        let b_start = bank.row_start;
                        let b_end = b_start + bank.num_rows;
                        let seg0 = r_begin.max(b_start);
                        let seg1 = r_end.min(b_end);
                        if seg0 >= seg1 {
                            continue;
                        }
                        let out_base = *bank_out_mats.add(b_idx);
                        for gr in seg0..seg1 {
                            let r = (gr - b_start) as usize;
                            let row = &*plan.rows.add(gr as usize);
                            let mut previous = 0u32;
                            for t in 0..lanes {
                                total[t] = 0;
                            }
                            for pi in 0..(row.plane_count as usize) {
                                let gp = (row.plane_start as usize) + pi;
                                let saved = partials.add(gp * panel);
                                let pd = &*plan.planes.add(gp);
                                if pi == 0 {
                                    for t in 0..lanes {
                                        total[t] = *saved.add(t);
                                    }
                                } else {
                                    let shift = previous - (pd.plane as u32);
                                    for t in 0..lanes {
                                        total[t] = (((total[t] as $uacc_t) << shift) as $acc_t)
                                            .wrapping_add(*saved.add(t));
                                    }
                                }
                                previous = pd.plane as u32;
                            }
                            if row.plane_count != 0 && previous != 0 {
                                for t in 0..lanes {
                                    total[t] = ((total[t] as $uacc_t) << previous) as $acc_t;
                                }
                            }
                            let output = out_base.add(r * p_cols + col0);
                            if plan.denominator == 1 {
                                for t in 0..lanes {
                                    *output.add(t) = total[t] as i64;
                                }
                            } else {
                                for t in 0..lanes {
                                    *output.add(t) = (total[t] as i64) / plan.denominator;
                                }
                            }
                        }
                    }
                } else {
                    for (b_idx, bank) in banks.iter().enumerate() {
                        let b_start = bank.row_start;
                        let b_end = b_start + bank.num_rows;
                        let seg0 = r_begin.max(b_start);
                        let seg1 = r_end.min(b_end);
                        if seg0 >= seg1 {
                            continue;
                        }
                        let out_base = *bank_out_mats.add(b_idx);
                        for gr in seg0..seg1 {
                            let r = (gr - b_start) as usize;
                            let row = &*plan.rows.add(gr as usize);
                            let mut previous = 0u32;
                            for t in 0..lanes {
                                total[t] = 0;
                            }
                            for pi in 0..(row.plane_count as usize) {
                                let pd = &*plan.planes.add((row.plane_start as usize) + pi);
                                let begin = pd.entry_start as usize;
                                let pos_end = begin + (pd.positive_count as usize);
                                let end = begin + (pd.entry_count as usize);
                                let first = table.add(t5_offset(plan, begin) * panel);
                                let (pos_begin, neg_begin) = if pd.positive_count != 0 {
                                    for t in 0..lanes {
                                        plane_acc[t] = (*first.add(t)) as $acc_t;
                                    }
                                    (begin + 1, pos_end)
                                } else {
                                    for t in 0..lanes {
                                        plane_acc[t] = (0 as $acc_t).wrapping_sub((*first.add(t)) as $acc_t);
                                    }
                                    (begin, begin + 1)
                                };
                                for ei in pos_begin..pos_end {
                                    let vals = table.add(t5_offset(plan, ei) * panel);
                                    for t in 0..lanes {
                                        plane_acc[t] =
                                            plane_acc[t].wrapping_add((*vals.add(t)) as $acc_t);
                                    }
                                }
                                for ei in neg_begin..end {
                                    let vals = table.add(t5_offset(plan, ei) * panel);
                                    for t in 0..lanes {
                                        plane_acc[t] =
                                            plane_acc[t].wrapping_sub((*vals.add(t)) as $acc_t);
                                    }
                                }
                                if pi == 0 {
                                    for t in 0..lanes {
                                        total[t] = plane_acc[t];
                                    }
                                } else {
                                    let shift = previous - (pd.plane as u32);
                                    for t in 0..lanes {
                                        total[t] = (((total[t] as $uacc_t) << shift) as $acc_t)
                                            .wrapping_add(plane_acc[t]);
                                    }
                                }
                                previous = pd.plane as u32;
                            }
                            if row.plane_count != 0 && previous != 0 {
                                for t in 0..lanes {
                                    total[t] = ((total[t] as $uacc_t) << previous) as $acc_t;
                                }
                            }
                            let output = out_base.add(r * p_cols + col0);
                            if plan.denominator == 1 {
                                for t in 0..lanes {
                                    *output.add(t) = total[t] as i64;
                                }
                            } else {
                                for t in 0..lanes {
                                    *output.add(t) = (total[t] as i64) / plan.denominator;
                                }
                            }
                        }
                    }
                }
            }

            pub unsafe fn accumulate_subpanels_into_partials(
                plan: &CsdHornerT5RustPlan,
                b_mat: *const i64,
                p_cols: usize,
                col0: usize,
                lanes: usize,
                panel: usize,
                table: *mut $table_t,
                partials: *mut $acc_t,
            ) {
                let mut plane_acc = [0 as $acc_t; 32];
                let num_planes = plan.num_planes as usize;
                let sp_blocks = plan.subpanel_blocks as usize;
                let nb5 = plan.num_blocks5 as usize;
                let offsets = plan.offsets16;

                for sp in 0..(plan.num_subpanels as usize) {
                    let first_block = sp * sp_blocks;
                    let blocks = (nb5 - first_block).min(sp_blocks);
                    build_block_table(
                        b_mat,
                        p_cols,
                        plan.n_inner as usize,
                        first_block,
                        blocks,
                        col0,
                        lanes,
                        panel,
                        table,
                    );
                    let mut cursor = (*plan.subpanel_entry_start.add(sp)) as usize;
                    let pos_arr = plan.subpanel_positive.add(sp * num_planes);
                    let neg_arr = plan.subpanel_negative.add(sp * num_planes);
                    for gp in 0..num_planes {
                        let pc = (*pos_arr.add(gp)) as usize;
                        let nc = (*neg_arr.add(gp)) as usize;
                        if pc == 0 && nc == 0 {
                            continue;
                        }
                        let begin = cursor;
                        let pos_end = begin + pc;
                        let end = pos_end + nc;
                        cursor = end;
                        let saved = partials.add(gp * panel);
                        let mut pos_begin = begin;
                        let mut neg_begin = pos_end;
                        if (*plan.plane_first_subpanel.add(gp)) as usize == sp {
                            let first = table.add((*offsets.add(begin) as usize) * panel);
                            if pc != 0 {
                                for t in 0..lanes {
                                    plane_acc[t] = (*first.add(t)) as $acc_t;
                                }
                                pos_begin += 1;
                            } else {
                                for t in 0..lanes {
                                    plane_acc[t] =
                                        (0 as $acc_t).wrapping_sub((*first.add(t)) as $acc_t);
                                }
                                neg_begin += 1;
                            }
                        } else {
                            for t in 0..lanes {
                                plane_acc[t] = *saved.add(t);
                            }
                        }
                        for ei in pos_begin..pos_end {
                            let vals = table.add((*offsets.add(ei) as usize) * panel);
                            for t in 0..lanes {
                                plane_acc[t] =
                                    plane_acc[t].wrapping_add((*vals.add(t)) as $acc_t);
                            }
                        }
                        for ei in neg_begin..end {
                            let vals = table.add((*offsets.add(ei) as usize) * panel);
                            for t in 0..lanes {
                                plane_acc[t] =
                                    plane_acc[t].wrapping_sub((*vals.add(t)) as $acc_t);
                            }
                        }
                        for t in 0..lanes {
                            *saved.add(t) = plane_acc[t];
                        }
                    }
                }
            }
        }
    };
}

impl_t5_narrow_lane!(lane_i16_i32, i16, i32, u32);
impl_t5_narrow_lane!(lane_i32_i32, i32, i32, u32);
impl_t5_narrow_lane!(lane_i64_i64, i64, i64, u64);

unsafe fn eval_one_col_panel_i256(
    plan: &CsdHornerT5RustPlan,
    p_cols: usize,
    b_mat: *const i64,
    bank_out_mats: *const *mut i64,
    col0: usize,
    lanes: usize,
    panel: usize,
    table: *mut I256,
    partials: *mut I256,
) -> i32 {
    let mut plane_acc = [I256::zero(); 32];
    let mut total = [I256::zero(); 32];
    let n_inner = plan.n_inner as usize;
    let banks = slice::from_raw_parts(plan.banks, plan.num_banks as usize);

    if plan.num_subpanels != 0 {
        let num_planes = plan.num_planes as usize;
        let sp_blocks = plan.subpanel_blocks as usize;
        let nb5 = plan.num_blocks5 as usize;
        let offsets = plan.offsets16;
        for sp in 0..(plan.num_subpanels as usize) {
            let first_block = sp * sp_blocks;
            let blocks = (nb5 - first_block).min(sp_blocks);
            for block in 0..blocks {
                let start = (first_block + block) * 5;
                let length = (n_inner - start).min(5);
                let bt = table.add(block * 122 * panel);
                for pos in 0..length {
                    let h = T5_POW3[pos] as usize;
                    let smaller = (h - 1) / 2;
                    let input = b_mat.add((start + pos) * p_cols + col0);
                    let seed = bt.add(h * panel);
                    for t in 0..lanes {
                        *seed.add(t) = I256::from_i64(*input.add(t));
                    }
                    for u in 1..=smaller {
                        let prev = bt.add(u * panel);
                        let minus = bt.add((h - u) * panel);
                        let plus = bt.add((h + u) * panel);
                        for t in 0..lanes {
                            *minus.add(t) = (*seed.add(t)).sub(*prev.add(t));
                            *plus.add(t) = (*seed.add(t)).add(*prev.add(t));
                        }
                    }
                }
            }
            let mut cursor = (*plan.subpanel_entry_start.add(sp)) as usize;
            let pos_arr = plan.subpanel_positive.add(sp * num_planes);
            let neg_arr = plan.subpanel_negative.add(sp * num_planes);
            for gp in 0..num_planes {
                let pc = (*pos_arr.add(gp)) as usize;
                let nc = (*neg_arr.add(gp)) as usize;
                if pc == 0 && nc == 0 {
                    continue;
                }
                let begin = cursor;
                let pos_end = begin + pc;
                let end = pos_end + nc;
                cursor = end;
                let saved = partials.add(gp * panel);
                let mut pos_begin = begin;
                let mut neg_begin = pos_end;
                if (*plan.plane_first_subpanel.add(gp)) as usize == sp {
                    let first = table.add((*offsets.add(begin) as usize) * panel);
                    if pc != 0 {
                        for t in 0..lanes {
                            plane_acc[t] = *first.add(t);
                        }
                        pos_begin += 1;
                    } else {
                        for t in 0..lanes {
                            plane_acc[t] = (*first.add(t)).neg();
                        }
                        neg_begin += 1;
                    }
                } else {
                    for t in 0..lanes {
                        plane_acc[t] = *saved.add(t);
                    }
                }
                for ei in pos_begin..pos_end {
                    let vals = table.add((*offsets.add(ei) as usize) * panel);
                    for t in 0..lanes {
                        plane_acc[t] = plane_acc[t].add(*vals.add(t));
                    }
                }
                for ei in neg_begin..end {
                    let vals = table.add((*offsets.add(ei) as usize) * panel);
                    for t in 0..lanes {
                        plane_acc[t] = plane_acc[t].sub(*vals.add(t));
                    }
                }
                for t in 0..lanes {
                    *saved.add(t) = plane_acc[t];
                }
            }
        }
        for (b_idx, bank) in banks.iter().enumerate() {
            let out_base = *bank_out_mats.add(b_idx);
            for r in 0..(bank.num_rows as usize) {
                let row = &*plan.rows.add((bank.row_start as usize) + r);
                let mut previous = 0u32;
                for t in 0..lanes {
                    total[t] = I256::zero();
                }
                for pi in 0..(row.plane_count as usize) {
                    let gp = (row.plane_start as usize) + pi;
                    let saved = partials.add(gp * panel);
                    let pd = &*plan.planes.add(gp);
                    if pi == 0 {
                        for t in 0..lanes {
                            total[t] = *saved.add(t);
                        }
                    } else {
                        let shift = previous - (pd.plane as u32);
                        for t in 0..lanes {
                            total[t] = total[t].shl(shift).add(*saved.add(t));
                        }
                    }
                    previous = pd.plane as u32;
                }
                if row.plane_count != 0 && previous != 0 {
                    for t in 0..lanes {
                        total[t] = total[t].shl(previous);
                    }
                }
                let output = out_base.add(r * p_cols + col0);
                for t in 0..lanes {
                    let val = if plan.denominator == 1 {
                        total[t]
                    } else {
                        total[t].div_pos_i64(plan.denominator)
                    };
                    match val.to_i64_checked() {
                        Some(v64) => *output.add(t) = v64,
                        None => return T4_ERR_OVERFLOW,
                    }
                }
            }
        }
    } else {
        for block in 0..(plan.num_blocks5 as usize) {
            let start = block * 5;
            let length = (n_inner - start).min(5);
            let bt = table.add(block * 122 * panel);
            for pos in 0..length {
                let h = T5_POW3[pos] as usize;
                let smaller = (h - 1) / 2;
                let input = b_mat.add((start + pos) * p_cols + col0);
                let seed = bt.add(h * panel);
                for t in 0..lanes {
                    *seed.add(t) = I256::from_i64(*input.add(t));
                }
                for u in 1..=smaller {
                    let prev = bt.add(u * panel);
                    let minus = bt.add((h - u) * panel);
                    let plus = bt.add((h + u) * panel);
                    for t in 0..lanes {
                        *minus.add(t) = (*seed.add(t)).sub(*prev.add(t));
                        *plus.add(t) = (*seed.add(t)).add(*prev.add(t));
                    }
                }
            }
        }
        for (b_idx, bank) in banks.iter().enumerate() {
            let out_base = *bank_out_mats.add(b_idx);
            for r in 0..(bank.num_rows as usize) {
                let row = &*plan.rows.add((bank.row_start as usize) + r);
                let mut previous = 0u32;
                for t in 0..lanes {
                    total[t] = I256::zero();
                }
                for pi in 0..(row.plane_count as usize) {
                    let pd = &*plan.planes.add((row.plane_start as usize) + pi);
                    let begin = pd.entry_start as usize;
                    let pos_end = begin + (pd.positive_count as usize);
                    let end = begin + (pd.entry_count as usize);
                    let first = table.add(t5_offset(plan, begin) * panel);
                    let (pos_begin, neg_begin) = if pd.positive_count != 0 {
                        for t in 0..lanes {
                            plane_acc[t] = *first.add(t);
                        }
                        (begin + 1, pos_end)
                    } else {
                        for t in 0..lanes {
                            plane_acc[t] = (*first.add(t)).neg();
                        }
                        (begin, begin + 1)
                    };
                    for ei in pos_begin..pos_end {
                        let vals = table.add(t5_offset(plan, ei) * panel);
                        for t in 0..lanes {
                            plane_acc[t] = plane_acc[t].add(*vals.add(t));
                        }
                    }
                    for ei in neg_begin..end {
                        let vals = table.add(t5_offset(plan, ei) * panel);
                        for t in 0..lanes {
                            plane_acc[t] = plane_acc[t].sub(*vals.add(t));
                        }
                    }
                    if pi == 0 {
                        for t in 0..lanes {
                            total[t] = plane_acc[t];
                        }
                    } else {
                        let shift = previous - (pd.plane as u32);
                        for t in 0..lanes {
                            total[t] = total[t].shl(shift).add(plane_acc[t]);
                        }
                    }
                    previous = pd.plane as u32;
                }
                if row.plane_count != 0 && previous != 0 {
                    for t in 0..lanes {
                        total[t] = total[t].shl(previous);
                    }
                }
                let output = out_base.add(r * p_cols + col0);
                for t in 0..lanes {
                    let val = if plan.denominator == 1 {
                        total[t]
                    } else {
                        total[t].div_pos_i64(plan.denominator)
                    };
                    match val.to_i64_checked() {
                        Some(v64) => *output.add(t) = v64,
                        None => return T4_ERR_OVERFLOW,
                    }
                }
            }
        }
    }
    T4_OK
}

struct T5ColStealCtx {
    plan: *const CsdHornerT5RustPlan,
    p_cols: usize,
    b_mat: *const i64,
    bank_out_mats: *const *mut i64,
    panel: usize,
    acc_bits: u32,
    tbl_bits: u32,
    is_pow2_panel: bool,
    use_prebuilt_tiled: bool,
    use_avx2: bool,
    row_tile: u32,
    table_blocks: usize,
    partial_elems: usize,
    next_col: AtomicU32,
    status: AtomicI32,
}

unsafe extern "C" fn t5_col_steal_worker(_task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const T5ColStealCtx);
    let plan = &*ctx.plan;
    let panel = ctx.panel;
    let p_cols = ctx.p_cols;

    let first_col = ctx.next_col.fetch_add(panel as u32, Ordering::Relaxed) as usize;
    if first_col >= p_cols {
        return;
    }

    let tbl_bytes = ctx.table_blocks * 122 * panel * ((ctx.tbl_bits / 8) as usize);
    let aligned_tbl = (tbl_bytes + 63) & !63usize;
    let part_bytes = ctx.partial_elems * ((ctx.acc_bits / 8) as usize);
    let raw = malloc(aligned_tbl + part_bytes + 64);
    if raw.is_null() {
        ctx.status.store(T4_ERR_ALLOCATION_FAILED, Ordering::Relaxed);
        return;
    }
    let table_ptr = ((raw as usize + 63) & !63usize) as *mut u8;
    let part_ptr = table_ptr.add(aligned_tbl);

    let mut col0 = first_col;
    loop {
        let lanes = (p_cols - col0).min(panel);
        let col_end = col0 + lanes;
        if ctx.acc_bits == 32 && ctx.tbl_bits == 16 {
            if ctx.is_pow2_panel {
                lane_i16_i32::eval_power2_col_range(
                    plan,
                    p_cols,
                    ctx.b_mat,
                    ctx.bank_out_mats,
                    col0,
                    col_end,
                    panel,
                    ctx.use_prebuilt_tiled,
                    ctx.row_tile,
                    table_ptr as *mut i16,
                    part_ptr as *mut i32,
                    ctx.use_avx2,
                );
            } else {
                if plan.num_subpanels != 0 {
                    lane_i16_i32::accumulate_subpanels_into_partials(
                        plan,
                        ctx.b_mat,
                        p_cols,
                        col0,
                        lanes,
                        panel,
                        table_ptr as *mut i16,
                        part_ptr as *mut i32,
                    );
                } else {
                    lane_i16_i32::build_block_table(
                        ctx.b_mat,
                        p_cols,
                        plan.n_inner as usize,
                        0,
                        plan.num_blocks5 as usize,
                        col0,
                        lanes,
                        panel,
                        table_ptr as *mut i16,
                    );
                }
                lane_i16_i32::eval_panel_range_rows(
                    plan,
                    p_cols,
                    ctx.bank_out_mats,
                    col0,
                    lanes,
                    panel,
                    table_ptr as *const i16,
                    part_ptr as *const i32,
                    0,
                    plan.total_rows,
                );
            }
        } else if ctx.acc_bits == 32 {
            if ctx.is_pow2_panel {
                lane_i32_i32::eval_power2_col_range(
                    plan,
                    p_cols,
                    ctx.b_mat,
                    ctx.bank_out_mats,
                    col0,
                    col_end,
                    panel,
                    ctx.use_prebuilt_tiled,
                    ctx.row_tile,
                    table_ptr as *mut i32,
                    part_ptr as *mut i32,
                    ctx.use_avx2,
                );
            } else {
                if plan.num_subpanels != 0 {
                    lane_i32_i32::accumulate_subpanels_into_partials(
                        plan,
                        ctx.b_mat,
                        p_cols,
                        col0,
                        lanes,
                        panel,
                        table_ptr as *mut i32,
                        part_ptr as *mut i32,
                    );
                } else {
                    lane_i32_i32::build_block_table(
                        ctx.b_mat,
                        p_cols,
                        plan.n_inner as usize,
                        0,
                        plan.num_blocks5 as usize,
                        col0,
                        lanes,
                        panel,
                        table_ptr as *mut i32,
                    );
                }
                lane_i32_i32::eval_panel_range_rows(
                    plan,
                    p_cols,
                    ctx.bank_out_mats,
                    col0,
                    lanes,
                    panel,
                    table_ptr as *const i32,
                    part_ptr as *const i32,
                    0,
                    plan.total_rows,
                );
            }
        } else if ctx.acc_bits == 64 {
            if ctx.is_pow2_panel {
                lane_i64_i64::eval_power2_col_range(
                    plan,
                    p_cols,
                    ctx.b_mat,
                    ctx.bank_out_mats,
                    col0,
                    col_end,
                    panel,
                    ctx.use_prebuilt_tiled,
                    ctx.row_tile,
                    table_ptr as *mut i64,
                    part_ptr as *mut i64,
                    ctx.use_avx2,
                );
            } else {
                if plan.num_subpanels != 0 {
                    lane_i64_i64::accumulate_subpanels_into_partials(
                        plan,
                        ctx.b_mat,
                        p_cols,
                        col0,
                        lanes,
                        panel,
                        table_ptr as *mut i64,
                        part_ptr as *mut i64,
                    );
                } else {
                    lane_i64_i64::build_block_table(
                        ctx.b_mat,
                        p_cols,
                        plan.n_inner as usize,
                        0,
                        plan.num_blocks5 as usize,
                        col0,
                        lanes,
                        panel,
                        table_ptr as *mut i64,
                    );
                }
                lane_i64_i64::eval_panel_range_rows(
                    plan,
                    p_cols,
                    ctx.bank_out_mats,
                    col0,
                    lanes,
                    panel,
                    table_ptr as *const i64,
                    part_ptr as *const i64,
                    0,
                    plan.total_rows,
                );
            }
        } else {
            let st = eval_one_col_panel_i256(
                plan,
                p_cols,
                ctx.b_mat,
                ctx.bank_out_mats,
                col0,
                lanes,
                panel,
                table_ptr as *mut I256,
                part_ptr as *mut I256,
            );
            if st != T4_OK {
                ctx.status.store(st, Ordering::Relaxed);
                break;
            }
        }

        col0 = ctx.next_col.fetch_add(panel as u32, Ordering::Relaxed) as usize;
        if col0 >= p_cols {
            break;
        }
    }
    free(raw);
}

struct T5RowStealCtx {
    plan: *const CsdHornerT5RustPlan,
    p_cols: usize,
    bank_out_mats: *const *mut i64,
    col0: usize,
    width: usize,
    acc_bits: u32,
    tbl_bits: u32,
    use_avx2: bool,
    table_ptr: *const u8,
    part_base: *mut u8,
    worker_part_stride: usize,
    chunk_rows: u32,
    next_row: AtomicU32,
}

unsafe extern "C" fn t5_row_steal_worker(task_idx: u32, _num_tasks: u32, arg: *mut u8) {
    let ctx = &*(arg as *const T5RowStealCtx);
    let plan = &*ctx.plan;
    let total = plan.total_rows;
    let my_part = ctx
        .part_base
        .add((task_idx as usize) * ctx.worker_part_stride);
    loop {
        let r0 = ctx.next_row.fetch_add(ctx.chunk_rows, Ordering::Relaxed);
        if r0 >= total {
            break;
        }
        let r1 = (r0 + ctx.chunk_rows).min(total);
        if ctx.acc_bits == 32 && ctx.tbl_bits == 16 {
            lane_i16_i32::dispatch_prebuilt_row_tile(
                plan,
                ctx.p_cols,
                ctx.bank_out_mats,
                ctx.col0,
                ctx.width,
                ctx.table_ptr as *const i16,
                my_part as *mut i32,
                r0,
                r1,
                ctx.use_avx2,
            );
        } else if ctx.acc_bits == 32 {
            lane_i32_i32::dispatch_prebuilt_row_tile(
                plan,
                ctx.p_cols,
                ctx.bank_out_mats,
                ctx.col0,
                ctx.width,
                ctx.table_ptr as *const i32,
                my_part as *mut i32,
                r0,
                r1,
                ctx.use_avx2,
            );
        } else {
            lane_i64_i64::dispatch_prebuilt_row_tile(
                plan,
                ctx.p_cols,
                ctx.bank_out_mats,
                ctx.col0,
                ctx.width,
                ctx.table_ptr as *const i64,
                my_part as *mut i64,
                r0,
                r1,
                ctx.use_avx2,
            );
        }
    }
}

pub unsafe fn t5_execute_cpu_impl(
    plan_ptr: *const CsdHornerT5RustPlan,
    p_cols: u32,
    b_mat: *const i64,
    bank_out_mats: *const *mut i64,
    panel_columns: u32,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T5Counters,
    info: *mut T5ExecInfo,
) -> i32 {
    if plan_ptr.is_null()
        || b_mat.is_null()
        || bank_out_mats.is_null()
        || p_cols == 0
        || panel_columns > 32
    {
        return T4_ERR_BAD_ARGUMENT;
    }
    let plan = &*plan_ptr;
    for b in 0..(plan.num_banks as usize) {
        if (*plan.banks.add(b)).num_rows != 0 && (*bank_out_mats.add(b)).is_null() {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    let p_us = p_cols as usize;
    let total_b = (plan.n_inner as usize).saturating_mul(p_us);
    let mut max_b = 0u64;
    for i in 0..total_b {
        let av = abs_i64_to_u64(*b_mat.add(i));
        if av > max_b {
            max_b = av;
        }
    }

    let required = plan.max_a_bits + bitlen64(max_b) + bitlen64(plan.n_inner as u64) + 3;
    let acc_bits = if required <= 30 {
        32u32
    } else if required <= 62 {
        64u32
    } else {
        256u32
    };
    let mut tbl_bits = acc_bits;
    if acc_bits == 32 && max_b <= (i16::MAX as u64) / 5 {
        tbl_bits = 16;
    }

    let mut panel = panel_columns;
    if panel == 0 {
        let maximum = if acc_bits == 256 {
            4u32
        } else if plan.num_subpanels != 0 {
            32u32
        } else {
            16u32
        };
        panel = 1;
        while panel < maximum && panel <= p_cols / 2 {
            panel <<= 1;
        }
    } else if (panel & (panel - 1)) == 0 {
        while panel > p_cols {
            panel >>= 1;
        }
    }

    let is_pow2_panel = (panel & (panel - 1)) == 0;
    let use_avx2 = cpu_has_avx2();

    let full_tbl_blocks = if plan.num_subpanels != 0 {
        (plan.num_subpanels as usize) * (plan.subpanel_blocks as usize)
    } else {
        plan.num_blocks5 as usize
    };
    let full_tbl_bytes =
        (full_tbl_blocks * 122 * (panel as usize) * ((tbl_bits / 8) as usize)) as u64;

    // L1/L2 row-tile size keeping both `sp_table` and `tile_partials` simultaneously resident in L2 cache
    let row_tile: u32 = if panel <= 8 {
        256
    } else if panel <= 16 {
        128
    } else {
        64
    };
    let use_prebuilt_tiled = is_pow2_panel
        && acc_bits <= 64
        && (plan.num_subpanels == 0 || full_tbl_bytes <= 16 * 1024 * 1024);

    let num_col_panels = ((p_cols + panel - 1) / panel).max(1);
    let eff_threads = if par_fn.is_some() && num_threads > 1 {
        num_threads
    } else {
        1
    };

    // Strategy A: Few column panels (e.g. `3,125 x 8`, `625 x 32`, `625 x 37`) + multiple worker threads:
    // Decompose `0..p_cols` into binary power-of-2 column panels, build `full_table` ONCE per panel,
    // and steal L2-resident row chunks across ALL CPU cores!
    let status = if eff_threads > 1
        && num_col_panels < eff_threads
        && use_prebuilt_tiled
        && plan.total_rows >= 32
    {
        let tasks = eff_threads.min(plan.total_rows / 8).max(1);
        let chunk_rows = (plan.total_rows / (tasks * 4)).clamp(16, 128);
        let max_chunk_planes = compute_max_tile_planes(plan, chunk_rows);
        let worker_part_bytes =
            max_chunk_planes * (panel as usize) * ((acc_bits / 8) as usize);
        let worker_part_stride = (worker_part_bytes + 63) & !63usize;
        let full_aligned = (full_tbl_bytes + 63) & !63u64;
        let total_part_bytes = (worker_part_stride as u64) * (tasks as u64);
        let full_payload = full_aligned + total_part_bytes;

        let raw = malloc((full_payload as usize) + 64);
        if raw.is_null() {
            return T4_ERR_ALLOCATION_FAILED;
        }
        let table_ptr = ((raw as usize + 63) & !63usize) as *mut u8;
        let part_base = table_ptr.add(full_aligned as usize);

        let mut col = 0usize;
        while col < p_us {
            let rem = p_us - col;
            let mut w = panel as usize;
            while w > rem {
                w >>= 1;
            }
            if acc_bits == 32 && tbl_bits == 16 {
                lane_i16_i32::dispatch_build_full_table(
                    b_mat,
                    p_us,
                    plan.n_inner as usize,
                    plan.num_blocks5 as usize,
                    col,
                    w,
                    table_ptr as *mut i16,
                    use_avx2,
                );
            } else if acc_bits == 32 {
                lane_i32_i32::dispatch_build_full_table(
                    b_mat,
                    p_us,
                    plan.n_inner as usize,
                    plan.num_blocks5 as usize,
                    col,
                    w,
                    table_ptr as *mut i32,
                    use_avx2,
                );
            } else {
                lane_i64_i64::dispatch_build_full_table(
                    b_mat,
                    p_us,
                    plan.n_inner as usize,
                    plan.num_blocks5 as usize,
                    col,
                    w,
                    table_ptr as *mut i64,
                    use_avx2,
                );
            }

            let mut rctx = T5RowStealCtx {
                plan: plan_ptr,
                p_cols: p_us,
                bank_out_mats,
                col0: col,
                width: w,
                acc_bits,
                tbl_bits,
                use_avx2,
                table_ptr,
                part_base,
                worker_part_stride,
                chunk_rows,
                next_row: AtomicU32::new(0),
            };
            if let Some(pf) = par_fn {
                pf(
                    pool_ctx,
                    tasks,
                    t5_row_steal_worker,
                    (&mut rctx as *mut T5RowStealCtx) as *mut u8,
                );
            }
            col += w;
        }

        if !info.is_null() {
            (*info) = T5ExecInfo {
                accumulator_bits: acc_bits,
                table_element_bits: tbl_bits,
                panel_columns: panel,
                offset_bytes: plan.offset_bytes,
                table_workspace_bytes: full_tbl_bytes,
                peak_execution_workspace_bytes: full_payload + 64,
                table_additions_per_column: plan.table_adds_per_column,
                num_threads_used: tasks as u64,
            };
        }
        free(raw);
        T4_OK
    } else {
        // Strategy B: 1-thread or column-panel stealing across worker threads!
        let table_blocks = if use_prebuilt_tiled {
            full_tbl_blocks
        } else if plan.num_subpanels != 0 {
            plan.subpanel_blocks as usize
        } else {
            plan.num_blocks5 as usize
        };
        let partial_elems = if plan.num_subpanels == 0 {
            0
        } else if use_prebuilt_tiled {
            compute_max_tile_planes(plan, row_tile) * (panel as usize)
        } else {
            (plan.num_planes as usize) * (panel as usize)
        };
        let table_bytes =
            (table_blocks * 122 * (panel as usize) * ((tbl_bits / 8) as usize)) as u64;
        let aligned_bytes = (table_bytes + 63) & !63u64;
        let payload_bytes = aligned_bytes + (partial_elems as u64) * ((acc_bits / 8) as u64);

        let tasks = eff_threads.min(num_col_panels).max(1);
        let mut cctx = T5ColStealCtx {
            plan: plan_ptr,
            p_cols: p_us,
            b_mat,
            bank_out_mats,
            panel: panel as usize,
            acc_bits,
            tbl_bits,
            is_pow2_panel,
            use_prebuilt_tiled,
            use_avx2,
            row_tile,
            table_blocks,
            partial_elems,
            next_col: AtomicU32::new(0),
            status: AtomicI32::new(T4_OK),
        };
        if tasks > 1 {
            if let Some(pf) = par_fn {
                pf(
                    pool_ctx,
                    tasks,
                    t5_col_steal_worker,
                    (&mut cctx as *mut T5ColStealCtx) as *mut u8,
                );
            }
        } else {
            t5_col_steal_worker(0, 1, (&mut cctx as *mut T5ColStealCtx) as *mut u8);
        }
        if !info.is_null() {
            (*info) = T5ExecInfo {
                accumulator_bits: acc_bits,
                table_element_bits: tbl_bits,
                panel_columns: panel,
                offset_bytes: plan.offset_bytes,
                table_workspace_bytes: table_bytes * (tasks as u64),
                peak_execution_workspace_bytes: (payload_bytes + 64) * (tasks as u64),
                table_additions_per_column: plan.table_adds_per_column,
                num_threads_used: tasks as u64,
            };
        }
        cctx.status.load(Ordering::Relaxed)
    };

    if status != T4_OK {
        return status;
    }

    if !counters.is_null() {
        let p64 = p_cols as u64;
        let resp_adds = plan.table_adds_per_column * p64;
        let within_adds = ((plan.num_entries - plan.num_planes) as u64) * p64;
        let between_adds = plan.between_adds_per_column * p64;
        let shifts = plan.shifts_per_column * p64;
        let negs = plan.negations_per_column * p64;
        let divs = if plan.denominator == 1 {
            0
        } else {
            (plan.total_rows as u64) * p64
        };
        (*counters) = T5Counters {
            general_multiplications: 0,
            response_table_additions: resp_adds,
            within_plane_additions: within_adds,
            between_plane_additions: between_adds,
            horner_shifts: shifts,
            sign_negations: negs,
            exact_divisions: divs,
            total_named_scalar_ops: resp_adds + within_adds + between_adds + shifts + negs + divs,
            table_reads: (plan.num_entries as u64) * p64,
            naf_nonzero_trits: plan.naf_nonzero_trits,
            stored_block_codes: plan.num_entries as u64,
        };
    }
    T4_OK
}
