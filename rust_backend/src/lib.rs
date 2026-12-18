#![cfg_attr(not(feature = "std"), no_std)]

pub mod cb10_core;
pub mod cb12_core;
pub mod cb_gather;
pub mod incidence_core;
pub mod odd128_core;
pub mod t4_core;
pub mod t5_core;

use cb10_core::{
    cb10_plan_create_impl, cb10_plan_destroy_impl, cb10_plan_get_device_view_impl,
    cb10_plan_get_info_impl, cb10_unpack_cpu_impl, Cb10DeviceView, Cb10Plan, Cb10PlanInfo,
};
use cb12_core::{
    cb12_plan_create_impl, cb12_plan_destroy_impl, cb12_unpack_cpu_impl, Cb12DeviceView,
    Cb12Plan, Cb12PlanInfo,
};
use cb_gather::{cb10_gather_rows_raw_impl, cb12_gather_rows_cpu_impl};
use odd128_core::{
    odd128_execute_cpu_ex_impl, odd128_execute_cpu_impl, odd128_execute_exact_i576_impl,
    odd128_plan_create_affine_impl, odd128_plan_create_configured_impl, odd128_plan_create_impl,
    odd128_plan_destroy_impl, odd128_plan_get_info_impl, Odd128Plan, Odd128PlanInfo,
};

use incidence_core::{
    incidence_execute_cpu_impl, incidence_execute_with_panel_impl,
    incidence_hybrid_compile_blind_impl, incidence_hybrid_plan_from_parts_impl,
    incidence_ktap_plan_compile_blind_impl, incidence_ktap_plan_from_csr_impl,
    incidence_panel_destroy_impl, incidence_panel_prepare_impl,
    incidence_plan_destroy_impl, incidence_plan_get_device_view_impl,
    incidence_source_create_impl, incidence_source_destroy_impl,
    incidence_transform_z_impl, IncidenceCounters, IncidenceDeviceView,
    IncidenceHybridInfo, IncidenceHybridPlan, IncidenceSource, IncidenceZPanel,
};
use t4_core::{
    cpu_has_avx2, t4_execute_cpu_ex_impl, t4_execute_cpu_impl, t4_execute_exact_i576_impl,
    t4_i576_add_bf16_impl, t4_i576_add_inplace_impl, t4_plan_create_affine_impl,
    t4_plan_create_impl, t4_plan_destroy_impl, t4_project_i576_to_bf16_impl, ParallelForFn,
    T4Counters, T4Plan, T4PlanDeviceView, T4PlanInfo, T4_ERR_BAD_ARGUMENT, T4_OK,
};
use t5_core::{
    t5_execute_cpu_impl, t5_plan_create_impl, t5_plan_destroy_impl, t5_plan_get_device_view_impl,
    t5_plan_info_impl, CsdHornerT5RustPlan, T5Counters, T5DeviceView, T5ExecInfo, T5PlanInfo,
};

#[cfg(not(feature = "std"))]
#[panic_handler]
fn no_std_panic_handler(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[cfg(all(not(feature = "std"), not(target_os = "windows")))]
#[no_mangle]
extern "C" fn rust_eh_personality() {}

/* ---------------- Low-Level C-ABI Entrypoints (Used by Both Linux .so & Windows MSVC DLL) ---------------- */

#[no_mangle]
pub extern "C" fn rust_t4_cpu_has_avx2() -> u32 {
    if cpu_has_avx2() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_plan_create_with_pool(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut T4Plan,
) -> i32 {
    t4_plan_create_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_plan_create_affine_with_pool(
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
    t4_plan_create_affine_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        bank_biases,
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_plan_destroy(plan: *mut T4Plan) {
    t4_plan_destroy_impl(plan);
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_plan_get_info(
    plan: *const T4Plan,
    out_info: *mut T4PlanInfo,
) -> i32 {
    if plan.is_null() || out_info.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_info = (*plan).info;
    T4_OK
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_plan_get_device_view(
    plan: *const T4Plan,
    out_view: *mut T4PlanDeviceView,
) -> i32 {
    if plan.is_null() || out_view.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan;
    *out_view = T4PlanDeviceView {
        num_banks: p.num_banks,
        total_rows: p.total_rows,
        columns: p.columns,
        eff_columns: p.eff_columns,
        has_affine_bias: p.has_affine_bias,
        num_blocks4: p.num_blocks4,
        slots_is_u16: p.slots_is_u16,
        has_nonempty_row: p.has_nonempty_row,
        min_nonempty_row_extra: p.min_nonempty_row_extra,
        max_nonempty_row_extra: p.max_nonempty_row_extra,
        num_planes: p.num_csd_planes,
        num_slots: p.num_csd_slots,
        banks_ptr: p.banks,
        rows_ptr: p.rows,
        planes_ptr: p.csd_planes,
        slots_u16_ptr: p.csd_slots_u16,
        slots_u32_ptr: p.csd_slots_u32,
    };
    T4_OK
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_execute_cpu_with_pool(
    plan: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    t4_execute_cpu_impl(
        plan,
        num_drives,
        drives_row_major,
        bank_outputs,
        num_threads,
        par_fn,
        pool_ctx,
        counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_execute_cpu_ex_with_pool(
    plan: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    force_scalar: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    t4_execute_cpu_ex_impl(
        plan,
        num_drives,
        drives_row_major,
        bank_outputs,
        bank_biases,
        num_threads,
        force_scalar != 0,
        par_fn,
        pool_ctx,
        counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_execute_exact_i576_with_pool(
    plan: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_acc_i576: *const *mut u64,
    accumulate: u32,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    t4_execute_exact_i576_impl(
        plan,
        num_drives,
        drives_row_major,
        bank_acc_i576,
        accumulate != 0,
        num_threads,
        par_fn,
        pool_ctx,
        counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_i576_add_bf16(
    acc_i576: *mut u64,
    bf16_words: *const u16,
    count: u64,
    accumulate: u32,
) -> i32 {
    t4_i576_add_bf16_impl(acc_i576, bf16_words, count as usize, accumulate != 0)
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_i576_add_inplace(
    dst_i576: *mut u64,
    src_i576: *const u64,
    count: u64,
) -> i32 {
    t4_i576_add_inplace_impl(dst_i576, src_i576, count as usize)
}

#[no_mangle]
pub unsafe extern "C" fn rust_t4_project_i576_to_bf16(
    acc_i576: *const u64,
    out_bf16: *mut u16,
    count: u64,
) -> i32 {
    t4_project_i576_to_bf16_impl(acc_i576, out_bf16, count as usize)
}

/* ---------------- Low-Level C-ABI Entrypoints for Engine I (Pruned Radix-5 Incidence & 4-Term Hybrid) ---------------- */

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_source_create(
    dimension: u32,
    out_src: *mut *mut IncidenceSource,
) -> i32 {
    incidence_source_create_impl(dimension, out_src)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IncidenceSourceView {
    pub dimension: u32,
    pub n_cols: u32,
    pub q_slice: u32,
    pub pad0: u32,
    pub fast_b_bound: u64,
    pub rep_z_row_prev_ptr: *const u32,
    pub rep_z_row_top_ptr: *const u32,
    pub i32_b_bound: u64,
    pub response_adds_per_vec: u64,
    pub stage_id_off: [u32; 8],
    pub stage_row_idx_ptr: *const u32,
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_source_get_view(
    src: *const IncidenceSource,
    out_view: *mut IncidenceSourceView,
) -> i32 {
    if src.is_null() || out_view.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let s = &*src;
    *out_view = IncidenceSourceView {
        dimension: s.dimension,
        n_cols: s.n,
        q_slice: s.q,
        pad0: 0,
        fast_b_bound: (i64::MAX as u64) / (4u64 * (s.n as u64)),
        rep_z_row_prev_ptr: s.rep_z_row_prev,
        rep_z_row_top_ptr: s.rep_z_row_top,
        i32_b_bound: (i32::MAX as u64) / (s.n as u64),
        response_adds_per_vec: s.response_adds_per_vec,
        stage_id_off: s.stage_id_off,
        stage_row_idx_ptr: s.stage_row_idx as *const u32,
    };
    T4_OK
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_source_destroy(src: *mut IncidenceSource) {
    incidence_source_destroy_impl(src);
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_transform_z_with_pool(
    src: *const IncidenceSource,
    p_cols: u32,
    b_mat: *const i64,
    z_out: *mut i64,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut IncidenceCounters,
) -> i32 {
    incidence_transform_z_impl(
        src,
        p_cols,
        b_mat,
        z_out,
        num_threads,
        par_fn,
        pool_ctx,
        counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_panel_prepare_with_pool(
    src: *const IncidenceSource,
    p_cols: u32,
    b_mat: *const i64,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_panel: *mut *mut IncidenceZPanel,
    counters: *mut IncidenceCounters,
) -> i32 {
    incidence_panel_prepare_impl(
        src,
        p_cols,
        b_mat,
        num_threads,
        par_fn,
        pool_ctx,
        out_panel,
        counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_panel_destroy(panel: *mut IncidenceZPanel) {
    incidence_panel_destroy_impl(panel);
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_ktap_plan_from_csr(
    src: *const IncidenceSource,
    m_rows: u32,
    row_ptr: *const u32,
    col_idx: *const u32,
    values: *const i64,
    denominator: i64,
    out_plan: *mut *mut IncidenceHybridPlan,
) -> i32 {
    incidence_ktap_plan_from_csr_impl(
        src,
        m_rows,
        row_ptr,
        col_idx,
        values,
        denominator,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_ktap_plan_compile_blind(
    src: *const IncidenceSource,
    m_rows: u32,
    a_raw: *const i64,
    out_plan: *mut *mut IncidenceHybridPlan,
    out_nnz: *mut u64,
    compile_counters: *mut IncidenceCounters,
) -> i32 {
    incidence_ktap_plan_compile_blind_impl(
        src,
        m_rows,
        a_raw,
        out_plan,
        out_nnz,
        compile_counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_hybrid_plan_from_parts(
    src: *const IncidenceSource,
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
    incidence_hybrid_plan_from_parts_impl(
        src,
        m_rows,
        u_vec,
        v_vec,
        c_row_ptr,
        c_col_idx,
        c_values,
        c_denominator,
        e_row_ptr,
        e_col_idx,
        e_values,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_hybrid_compile_blind(
    src: *const IncidenceSource,
    m_rows: u32,
    a_raw: *const i64,
    max_taps_per_row: u32,
    out_plan: *mut *mut IncidenceHybridPlan,
    out_info: *mut IncidenceHybridInfo,
) -> i32 {
    incidence_hybrid_compile_blind_impl(
        src,
        m_rows,
        a_raw,
        max_taps_per_row,
        out_plan,
        out_info,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_plan_destroy(plan: *mut IncidenceHybridPlan) {
    incidence_plan_destroy_impl(plan);
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_plan_get_info(
    plan: *const IncidenceHybridPlan,
    out_info: *mut IncidenceHybridInfo,
) -> i32 {
    if plan.is_null() || out_info.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_info = (*plan).info;
    T4_OK
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_plan_get_device_view(
    plan: *const IncidenceHybridPlan,
    out_view: *mut IncidenceDeviceView,
) -> i32 {
    incidence_plan_get_device_view_impl(plan, out_view)
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_execute_with_panel_with_pool(
    plan: *const IncidenceHybridPlan,
    panel: *const IncidenceZPanel,
    b_mat: *const i64,
    out_mat: *mut i64,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut IncidenceCounters,
) -> i32 {
    incidence_execute_with_panel_impl(
        plan,
        panel,
        b_mat,
        out_mat,
        num_threads,
        par_fn,
        pool_ctx,
        false,
        counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_incidence_execute_cpu_with_pool(
    plan: *const IncidenceHybridPlan,
    p_cols: u32,
    b_mat: *const i64,
    out_mat: *mut i64,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut IncidenceCounters,
) -> i32 {
    incidence_execute_cpu_impl(
        plan,
        p_cols,
        b_mat,
        out_mat,
        num_threads,
        par_fn,
        pool_ctx,
        counters,
    )
}

/* ---------------- Low-Level C-ABI Entrypoints for Engine II Integer (Compact v3 K64 CSD-Horner-T5) ---------------- */

#[no_mangle]
pub unsafe extern "C" fn rust_t5_plan_create(
    num_banks: u32,
    bank_rows: *const u32,
    n_inner: u32,
    bank_a_mats: *const *const i64,
    denominator: i64,
    out_plan: *mut *mut CsdHornerT5RustPlan,
) -> i32 {
    t5_plan_create_impl(
        num_banks,
        bank_rows,
        n_inner,
        bank_a_mats,
        denominator,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_t5_plan_destroy(plan: *mut CsdHornerT5RustPlan) {
    t5_plan_destroy_impl(plan);
}

#[no_mangle]
pub unsafe extern "C" fn rust_t5_plan_info(
    plan: *const CsdHornerT5RustPlan,
    out_info: *mut T5PlanInfo,
) -> i32 {
    t5_plan_info_impl(plan, out_info)
}

#[no_mangle]
pub unsafe extern "C" fn rust_t5_plan_get_device_view(
    plan: *const CsdHornerT5RustPlan,
    out_view: *mut T5DeviceView,
) -> i32 {
    t5_plan_get_device_view_impl(plan, out_view)
}

#[no_mangle]
pub unsafe extern "C" fn rust_t5_execute_cpu_with_pool(
    plan: *const CsdHornerT5RustPlan,
    p_cols: u32,
    b_mat: *const i64,
    bank_out_mats: *const *mut i64,
    panel_columns: u32,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T5Counters,
    exec_info: *mut T5ExecInfo,
) -> i32 {
    t5_execute_cpu_impl(
        plan,
        p_cols,
        b_mat,
        bank_out_mats,
        panel_columns,
        num_threads,
        par_fn,
        pool_ctx,
        counters,
        exec_info,
    )
}

/* ---------------- Low-Level C-ABI Entrypoints for Lossless 12-Bit .shared-SRAM BF16 Codebook ---------------- */

#[no_mangle]
pub unsafe extern "C" fn rust_cb12_plan_create_with_pool(
    m_rows: u32,
    k_cols: u32,
    weights_row_major: *const u16,
    bias_opt: *const u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut Cb12Plan,
) -> i32 {
    cb12_plan_create_impl(
        m_rows,
        k_cols,
        weights_row_major,
        bias_opt,
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb12_plan_destroy(plan: *mut Cb12Plan) {
    cb12_plan_destroy_impl(plan);
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb12_plan_get_info(
    plan: *const Cb12Plan,
    out_info: *mut Cb12PlanInfo,
) -> i32 {
    if plan.is_null() || out_info.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_info = (*plan).info;
    T4_OK
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb12_plan_get_device_view(
    plan: *const Cb12Plan,
    out_view: *mut Cb12DeviceView,
) -> i32 {
    if plan.is_null() || out_view.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan;
    *out_view = Cb12DeviceView {
        m_rows: p.info.m_rows,
        k_cols: p.info.k_cols,
        num_steps: p.info.num_steps,
        tail_nnz: p.info.tail_nnz,
        has_bias: p.info.has_bias,
        pad0: 0,
        packed_stripes_len_u32: p.packed_stripes_len_u32 as u64,
        codebook_u16_ptr: p.codebook_u16,
        packed_stripes_u32_ptr: p.packed_stripes_u32,
        tail_row_ptr: p.tail_row_ptr,
        tail_col_u32_ptr: p.tail_col_u32,
        tail_val_u16_ptr: p.tail_val_u16,
        bias_u16_ptr: p.bias_u16,
    };
    T4_OK
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb12_unpack_cpu(
    plan: *const Cb12Plan,
    out_weights_bf16: *mut u16,
) -> i32 {
    cb12_unpack_cpu_impl(plan, out_weights_bf16)
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb12_gather_rows_cpu(
    plan: *const Cb12Plan,
    ids_i64: *const i64,
    num_ids: u32,
    padding_idx: i64,
    out_bf16: *mut u16,
) -> i32 {
    cb12_gather_rows_cpu_impl(plan, ids_i64, num_ids, padding_idx, out_bf16)
}

/* ---------------- Low-Level C-ABI Entrypoints for Sign-Split cb10/cb11 .shared-SRAM BF16 Codebook ---------------- */

#[no_mangle]
pub unsafe extern "C" fn rust_cb10_plan_create_with_pool(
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
    cb10_plan_create_impl(
        m_rows,
        k_cols,
        weights_row_major,
        bias_opt,
        scheme,
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb10_plan_destroy(plan: *mut Cb10Plan) {
    cb10_plan_destroy_impl(plan);
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb10_plan_get_info(
    plan: *const Cb10Plan,
    out_info: *mut Cb10PlanInfo,
) -> i32 {
    cb10_plan_get_info_impl(plan, out_info)
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb10_plan_get_device_view(
    plan: *const Cb10Plan,
    out_view: *mut Cb10DeviceView,
) -> i32 {
    cb10_plan_get_device_view_impl(plan, out_view)
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb10_unpack_cpu(
    plan: *const Cb10Plan,
    out_weights_bf16: *mut u16,
) -> i32 {
    cb10_unpack_cpu_impl(plan, out_weights_bf16)
}

#[no_mangle]
pub unsafe extern "C" fn rust_cb10_gather_rows_cpu(
    plan: *const Cb10Plan,
    ids_i64: *const i64,
    num_ids: u32,
    padding_idx: i64,
    out_bf16: *mut u16,
) -> i32 {
    if plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan;
    cb10_gather_rows_raw_impl(
        p.mag_codebook_u16,
        p.info.scheme_bits,
        p.packed_stripes_u32,
        p.tail_row_ptr,
        p.tail_col_u16,
        p.tail_col_u32,
        p.info.tail_cols_is_u16,
        p.tail_val_u16,
        p.info.m_rows,
        p.info.k_cols,
        p.info.num_steps,
        ids_i64,
        num_ids,
        padding_idx,
        out_bf16,
    )
}

/* ---------------- Low-Level C-ABI Entrypoints for Mode-0 Odd128 Zero-Multiplier BF16 Engine ---------------- */

#[no_mangle]
pub unsafe extern "C" fn rust_odd128_plan_create_with_pool(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    out_plan: *mut *mut Odd128Plan,
) -> i32 {
    odd128_plan_create_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_odd128_plan_create_affine_with_pool(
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
    odd128_plan_create_affine_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        bank_biases,
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_odd128_plan_create_configured_with_pool(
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
    odd128_plan_create_configured_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        bank_biases,
        block_size,
        min_dag_fanout,
        num_threads,
        par_fn,
        pool_ctx,
        out_plan,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_odd128_plan_destroy(plan: *mut Odd128Plan) {
    odd128_plan_destroy_impl(plan);
}

#[no_mangle]
pub unsafe extern "C" fn rust_odd128_plan_get_info(
    plan: *const Odd128Plan,
    out_info: *mut Odd128PlanInfo,
) -> i32 {
    odd128_plan_get_info_impl(plan, out_info)
}

#[no_mangle]
pub unsafe extern "C" fn rust_odd128_execute_cpu_with_pool(
    plan: *const Odd128Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    odd128_execute_cpu_impl(
        plan,
        num_drives,
        drives_row_major,
        bank_outputs,
        num_threads,
        par_fn,
        pool_ctx,
        counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_odd128_execute_cpu_ex_with_pool(
    plan: *const Odd128Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    force_scalar: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    odd128_execute_cpu_ex_impl(
        plan,
        num_drives,
        drives_row_major,
        bank_outputs,
        bank_biases,
        num_threads,
        force_scalar != 0,
        par_fn,
        pool_ctx,
        counters,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rust_odd128_execute_exact_i576_with_pool(
    plan: *const Odd128Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_acc_i576: *const *mut u64,
    accumulate: u32,
    num_threads: u32,
    par_fn: Option<ParallelForFn>,
    pool_ctx: *mut u8,
    counters: *mut T4Counters,
) -> i32 {
    odd128_execute_exact_i576_impl(
        plan,
        num_drives,
        drives_row_major,
        bank_acc_i576,
        accumulate != 0,
        num_threads,
        par_fn,
        pool_ctx,
        counters,
    )
}

/* ---------------- Standard-Library Persistent Multi-Core Pool (Cargo Tests & Native Rust CLI) ---------------- */

#[cfg(feature = "std")]
mod std_pool {
    use super::*;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread;
    use t4_core::WorkerChunkFn;

    #[derive(Clone, Copy)]
    struct JobSpec {
        generation: u64,
        num_tasks: u32,
        func: Option<WorkerChunkFn>,
        arg_addr: usize,
        shutdown: bool,
    }

    struct PoolState {
        job: JobSpec,
        active_workers: u32,
    }

    pub struct StdThreadPool {
        num_workers: u32,
        state: Mutex<PoolState>,
        cv_work: Condvar,
        cv_done: Condvar,
        serial_lock: Mutex<()>,
    }

    impl StdThreadPool {
        pub fn global() -> &'static Arc<StdThreadPool> {
            static POOL: OnceLock<Arc<StdThreadPool>> = OnceLock::new();
            POOL.get_or_init(|| {
                let hw = thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(8)
                    .clamp(1, 64) as u32;
                let extra = hw.saturating_sub(1);
                let pool = Arc::new(StdThreadPool {
                    num_workers: hw,
                    state: Mutex::new(PoolState {
                        job: JobSpec {
                            generation: 0,
                            num_tasks: 0,
                            func: None,
                            arg_addr: 0,
                            shutdown: false,
                        },
                        active_workers: 0,
                    }),
                    cv_work: Condvar::new(),
                    cv_done: Condvar::new(),
                    serial_lock: Mutex::new(()),
                });
                for worker_id in 1..=extra {
                    let p = Arc::clone(&pool);
                    thread::spawn(move || p.worker_loop(worker_id));
                }
                pool
            })
        }

        pub fn default_threads(&self) -> u32 {
            self.num_workers
        }

        fn worker_loop(&self, worker_id: u32) {
            let mut seen_gen = 0u64;
            loop {
                let spec = {
                    let mut st = self.state.lock().unwrap();
                    while st.job.generation == seen_gen && !st.job.shutdown {
                        st = self.cv_work.wait(st).unwrap();
                    }
                    if st.job.shutdown {
                        return;
                    }
                    seen_gen = st.job.generation;
                    st.job
                };

                if worker_id < spec.num_tasks {
                    if let Some(f) = spec.func {
                        unsafe {
                            f(worker_id, spec.num_tasks, spec.arg_addr as *mut u8);
                        }
                    }
                    let mut st = self.state.lock().unwrap();
                    st.active_workers -= 1;
                    if st.active_workers == 0 {
                        self.cv_done.notify_one();
                    }
                }
            }
        }

        pub unsafe fn parallel_for(&self, num_tasks: u32, func: WorkerChunkFn, arg: *mut u8) {
            let tasks = num_tasks.min(self.num_workers).max(1);
            if tasks <= 1 {
                func(0, 1, arg);
                return;
            }
            let _guard = self.serial_lock.lock().unwrap();
            {
                let mut st = self.state.lock().unwrap();
                st.job.generation += 1;
                st.job.num_tasks = tasks;
                st.job.func = Some(func);
                st.job.arg_addr = arg as usize;
                st.active_workers = tasks - 1;
                self.cv_work.notify_all();
            }
            func(0, tasks, arg);
            {
                let mut st = self.state.lock().unwrap();
                while st.active_workers > 0 {
                    st = self.cv_done.wait(st).unwrap();
                }
            }
        }
    }

    pub unsafe extern "C" fn std_parallel_for_cb(
        pool_ctx: *mut u8,
        num_tasks: u32,
        func: WorkerChunkFn,
        arg: *mut u8,
    ) {
        let pool = &*(pool_ctx as *const StdThreadPool);
        pool.parallel_for(num_tasks, func, arg);
    }
}

#[cfg(feature = "std")]
use std::sync::Arc;

#[cfg(feature = "std")]
#[no_mangle]
pub extern "C" fn t4_default_threads() -> u32 {
    std_pool::StdThreadPool::global().default_threads()
}

#[cfg(feature = "std")]
#[no_mangle]
pub extern "C" fn t4_cpu_has_avx2() -> u32 {
    rust_t4_cpu_has_avx2()
}

#[cfg(feature = "std")]
#[no_mangle]
pub extern "C" fn t4_disable_os_power_throttling() {
    // No-op on Linux/POSIX; Windows DLL implements ProcessPowerThrottling / ThreadPowerThrottling.
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_plan_create(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    num_threads: u32,
    out_plan: *mut *mut T4Plan,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    t4_plan_create_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        out_plan,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_plan_create_affine(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    out_plan: *mut *mut T4Plan,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    t4_plan_create_affine_impl(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        bank_biases,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        out_plan,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_plan_destroy(plan: *mut T4Plan) {
    t4_plan_destroy_impl(plan);
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_plan_get_info(plan: *const T4Plan, out_info: *mut T4PlanInfo) -> i32 {
    rust_t4_plan_get_info(plan, out_info)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_execute_cpu(
    plan: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    num_threads: u32,
    counters: *mut T4Counters,
) -> i32 {
    t4_execute_cpu_ex(
        plan,
        num_drives,
        drives_row_major,
        bank_outputs,
        core::ptr::null(),
        num_threads,
        0,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_execute_cpu_ex(
    plan: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    force_scalar: u32,
    counters: *mut T4Counters,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    t4_execute_cpu_ex_impl(
        plan,
        num_drives,
        drives_row_major,
        bank_outputs,
        bank_biases,
        nt,
        force_scalar != 0,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_execute_exact_i576(
    plan: *const T4Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_acc_i576: *const *mut u64,
    accumulate: u32,
    num_threads: u32,
    counters: *mut T4Counters,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    t4_execute_exact_i576_impl(
        plan,
        num_drives,
        drives_row_major,
        bank_acc_i576,
        accumulate != 0,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_i576_add_bf16_tensor(
    acc_i576: *mut u64,
    bf16_words: *const u16,
    count: u64,
    accumulate: u32,
) -> i32 {
    rust_t4_i576_add_bf16(acc_i576, bf16_words, count, accumulate)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_i576_add_inplace(
    dst_i576: *mut u64,
    src_i576: *const u64,
    count: u64,
) -> i32 {
    rust_t4_i576_add_inplace(dst_i576, src_i576, count)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_project_i576_to_bf16(
    acc_i576: *const u64,
    out_bf16: *mut u16,
    count: u64,
) -> i32 {
    rust_t4_project_i576_to_bf16(acc_i576, out_bf16, count)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_source_create(
    dimension: u32,
    out_src: *mut *mut IncidenceSource,
) -> i32 {
    rust_incidence_source_create(dimension, out_src)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_source_destroy(src: *mut IncidenceSource) {
    rust_incidence_source_destroy(src);
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_transform_z(
    src: *const IncidenceSource,
    p_cols: u32,
    b_mat: *const i64,
    z_out: *mut i64,
    num_threads: u32,
    counters: *mut IncidenceCounters,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    incidence_transform_z_impl(
        src,
        p_cols,
        b_mat,
        z_out,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_panel_prepare(
    src: *const IncidenceSource,
    p_cols: u32,
    b_mat: *const i64,
    num_threads: u32,
    out_panel: *mut *mut IncidenceZPanel,
    counters: *mut IncidenceCounters,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    incidence_panel_prepare_impl(
        src,
        p_cols,
        b_mat,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        out_panel,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_panel_destroy(panel: *mut IncidenceZPanel) {
    rust_incidence_panel_destroy(panel);
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_ktap_plan_from_csr(
    src: *const IncidenceSource,
    m_rows: u32,
    row_ptr: *const u32,
    col_idx: *const u32,
    values: *const i64,
    denominator: i64,
    out_plan: *mut *mut IncidenceHybridPlan,
) -> i32 {
    rust_incidence_ktap_plan_from_csr(src, m_rows, row_ptr, col_idx, values, denominator, out_plan)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_ktap_plan_compile_blind(
    src: *const IncidenceSource,
    m_rows: u32,
    a_raw: *const i64,
    out_plan: *mut *mut IncidenceHybridPlan,
    out_nnz: *mut u64,
    compile_counters: *mut IncidenceCounters,
) -> i32 {
    rust_incidence_ktap_plan_compile_blind(
        src,
        m_rows,
        a_raw,
        out_plan,
        out_nnz,
        compile_counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_hybrid_plan_from_parts(
    src: *const IncidenceSource,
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
    rust_incidence_hybrid_plan_from_parts(
        src,
        m_rows,
        u_vec,
        v_vec,
        c_row_ptr,
        c_col_idx,
        c_values,
        c_denominator,
        e_row_ptr,
        e_col_idx,
        e_values,
        out_plan,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_hybrid_compile_blind(
    src: *const IncidenceSource,
    m_rows: u32,
    a_raw: *const i64,
    max_taps_per_row: u32,
    out_plan: *mut *mut IncidenceHybridPlan,
    out_info: *mut IncidenceHybridInfo,
) -> i32 {
    rust_incidence_hybrid_compile_blind(src, m_rows, a_raw, max_taps_per_row, out_plan, out_info)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_plan_destroy(plan: *mut IncidenceHybridPlan) {
    rust_incidence_plan_destroy(plan);
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_plan_get_info(
    plan: *const IncidenceHybridPlan,
    out_info: *mut IncidenceHybridInfo,
) -> i32 {
    rust_incidence_plan_get_info(plan, out_info)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_execute_with_panel(
    plan: *const IncidenceHybridPlan,
    panel: *const IncidenceZPanel,
    b_mat: *const i64,
    out_mat: *mut i64,
    num_threads: u32,
    counters: *mut IncidenceCounters,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    incidence_execute_with_panel_impl(
        plan,
        panel,
        b_mat,
        out_mat,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        false,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_incidence_execute_cpu(
    plan: *const IncidenceHybridPlan,
    p_cols: u32,
    b_mat: *const i64,
    out_mat: *mut i64,
    num_threads: u32,
    counters: *mut IncidenceCounters,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    incidence_execute_cpu_impl(
        plan,
        p_cols,
        b_mat,
        out_mat,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_t5_plan_create(
    num_banks: u32,
    bank_rows: *const u32,
    n_inner: u32,
    bank_a_mats: *const *const i64,
    denominator: i64,
    out_plan: *mut *mut CsdHornerT5RustPlan,
) -> i32 {
    rust_t5_plan_create(
        num_banks,
        bank_rows,
        n_inner,
        bank_a_mats,
        denominator,
        out_plan,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_t5_plan_destroy(plan: *mut CsdHornerT5RustPlan) {
    rust_t5_plan_destroy(plan);
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_t5_plan_info(
    plan: *const CsdHornerT5RustPlan,
    out_info: *mut T5PlanInfo,
) -> i32 {
    rust_t5_plan_info(plan, out_info)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_t5_execute_cpu(
    plan: *const CsdHornerT5RustPlan,
    p_cols: u32,
    b_mat: *const i64,
    bank_out_mats: *const *mut i64,
    panel_columns: u32,
    num_threads: u32,
    counters: *mut T5Counters,
    exec_info: *mut T5ExecInfo,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    t5_execute_cpu_impl(
        plan,
        p_cols,
        b_mat,
        bank_out_mats,
        panel_columns,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        counters,
        exec_info,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_cb12_gather_rows_cpu(
    plan: *const Cb12Plan,
    ids_i64: *const i64,
    num_ids: u32,
    padding_idx: i64,
    out_bf16: *mut u16,
) -> i32 {
    rust_cb12_gather_rows_cpu(plan, ids_i64, num_ids, padding_idx, out_bf16)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_cb10_plan_create(
    m_rows: u32,
    k_cols: u32,
    weights_row_major: *const u16,
    bias_opt: *const u16,
    scheme: u32,
    num_threads: u32,
    out_plan: *mut *mut Cb10Plan,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    rust_cb10_plan_create_with_pool(
        m_rows,
        k_cols,
        weights_row_major,
        bias_opt,
        scheme,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        out_plan,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_cb10_plan_destroy(plan: *mut Cb10Plan) {
    rust_cb10_plan_destroy(plan);
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_cb10_plan_get_info(
    plan: *const Cb10Plan,
    out_info: *mut Cb10PlanInfo,
) -> i32 {
    rust_cb10_plan_get_info(plan, out_info)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_cb10_unpack_cpu(
    plan: *const Cb10Plan,
    out_weights_bf16: *mut u16,
) -> i32 {
    rust_cb10_unpack_cpu(plan, out_weights_bf16)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_cb10_gather_rows_cpu(
    plan: *const Cb10Plan,
    ids_i64: *const i64,
    num_ids: u32,
    padding_idx: i64,
    out_bf16: *mut u16,
) -> i32 {
    rust_cb10_gather_rows_cpu(plan, ids_i64, num_ids, padding_idx, out_bf16)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_odd128_plan_create(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    num_threads: u32,
    out_plan: *mut *mut Odd128Plan,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    rust_odd128_plan_create_with_pool(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        out_plan,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_odd128_plan_create_affine(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    out_plan: *mut *mut Odd128Plan,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    rust_odd128_plan_create_affine_with_pool(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        bank_biases,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        out_plan,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_odd128_plan_create_configured(
    num_banks: u32,
    bank_rows: *const u32,
    columns: u32,
    bank_weights: *const *const u16,
    bank_biases: *const *const u16,
    block_size: u32,
    min_dag_fanout: u32,
    num_threads: u32,
    out_plan: *mut *mut Odd128Plan,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    rust_odd128_plan_create_configured_with_pool(
        num_banks,
        bank_rows,
        columns,
        bank_weights,
        bank_biases,
        block_size,
        min_dag_fanout,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        out_plan,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_odd128_plan_destroy(plan: *mut Odd128Plan) {
    rust_odd128_plan_destroy(plan);
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_odd128_plan_get_info(
    plan: *const Odd128Plan,
    out_info: *mut Odd128PlanInfo,
) -> i32 {
    rust_odd128_plan_get_info(plan, out_info)
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_odd128_execute_cpu_ex(
    plan: *const Odd128Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    bank_biases: *const *const u16,
    num_threads: u32,
    force_scalar: u32,
    counters: *mut T4Counters,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    rust_odd128_execute_cpu_ex_with_pool(
        plan,
        num_drives,
        drives_row_major,
        bank_outputs,
        bank_biases,
        nt,
        force_scalar,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_odd128_execute_cpu(
    plan: *const Odd128Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_outputs: *const *mut u16,
    num_threads: u32,
    counters: *mut T4Counters,
) -> i32 {
    t4_odd128_execute_cpu_ex(
        plan,
        num_drives,
        drives_row_major,
        bank_outputs,
        core::ptr::null(),
        num_threads,
        0,
        counters,
    )
}

#[cfg(feature = "std")]
#[no_mangle]
pub unsafe extern "C" fn t4_odd128_execute_exact_i576(
    plan: *const Odd128Plan,
    num_drives: u32,
    drives_row_major: *const u16,
    bank_acc_i576: *const *mut u64,
    accumulate: u32,
    num_threads: u32,
    counters: *mut T4Counters,
) -> i32 {
    let pool = std_pool::StdThreadPool::global();
    let nt = if num_threads == 0 {
        pool.default_threads()
    } else {
        num_threads
    };
    let ctx = Arc::as_ptr(pool) as *mut u8;
    rust_odd128_execute_exact_i576_with_pool(
        plan,
        num_drives,
        drives_row_major,
        bank_acc_i576,
        accumulate,
        nt,
        Some(std_pool::std_parallel_for_cb),
        ctx,
        counters,
    )
}

/* ---------------- Unit Tests Against Independent Exact References ---------------- */

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use core::ptr;
    use incidence_core::incidence_matrix_entry;
    use t4_core::{bf16_decode, round_exact_big576_to_bf16, Big576, T4_ERR_NONFINITE, T4_OUT_LIMBS};

    fn fp32_to_bf16_rne(f: f32) -> u16 {
        let u = f.to_bits();
        if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((u >> 16) as u16) | 0x0040;
        }
        let lsb = (u >> 16) & 1;
        let bias = 0x7FFF + lsb;
        ((u.wrapping_add(bias)) >> 16) as u16
    }

    /// Independent per-cell `2^-266` exact multi-precision oracle (zero shared code with T4 NAF/Horner).
    fn oracle_bf16_dot_affine(w_row: &[u16], x_row: &[u16], bias_opt: Option<u16>) -> u16 {
        assert_eq!(w_row.len(), x_row.len());
        let mut acc = Big576::zero();
        for (&w, &x) in w_row.iter().zip(x_row.iter()) {
            let (sw, ow, shw) = bf16_decode(w).unwrap();
            let (sx, ox, shx) = bf16_decode(x).unwrap();
            if sw == 0 || sx == 0 {
                continue;
            }
            let prod_mag = (ow as u64) * (ox as u64);
            let prod_sgn = sw * sx;
            let term = Big576::from_u64(prod_mag, prod_sgn).shl((shw as u32) + (shx as u32));
            acc.add_signed(&term, 1);
        }
        if let Some(b) = bias_opt {
            let (sb, ob, shb) = bf16_decode(b).unwrap();
            if sb != 0 {
                let term = Big576::from_u64(ob as u64, sb).shl((shb as u32) + 133);
                acc.add_signed(&term, 1);
            }
        }
        round_exact_big576_to_bf16(&acc)
    }

    fn oracle_bf16_dot(w_row: &[u16], x_row: &[u16]) -> u16 {
        oracle_bf16_dot_affine(w_row, x_row, None)
    }

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_finite_bf16(&mut self, wide_exp: bool) -> u16 {
            loop {
                let raw = (self.next_u64() & 0xFFFF) as u16;
                let e = (raw >> 7) & 0xFF;
                if e == 255 {
                    continue;
                }
                if !wide_exp {
                    if (raw & 0x1F) == 0 {
                        return if (raw & 0x20) == 0 { 0 } else { raw & 0x807F };
                    }
                    let e_clamped = 112 + (e % 24);
                    return (raw & 0x807F) | (e_clamped << 7);
                }
                return raw;
            }
        }
    }

    #[test]
    fn test_exact_multibank_u16_and_u32_slots_and_thread_invariance() {
        let mut rng = SplitMix64(0x2026_1211_CAFE_BEEF);

        for &(k_cols, b0_rows, b1_rows) in &[
            (260u32, 37u32, 19u32),
            (2048u32, 12u32, 8u32),
            (3248u32, 8u32, 6u32),
            (8960u32, 4u32, 4u32),
        ] {
            let w0: Vec<u16> = (0..(b0_rows * k_cols))
                .map(|_| rng.next_finite_bf16(false))
                .collect();
            let w1: Vec<u16> = (0..(b1_rows * k_cols))
                .map(|_| rng.next_finite_bf16(false))
                .collect();

            let bank_rows = [b0_rows, b1_rows];
            let bank_ptrs = [w0.as_ptr(), w1.as_ptr()];
            let mut plan: *mut T4Plan = ptr::null_mut();
            let rc = unsafe {
                t4_plan_create(2, bank_rows.as_ptr(), k_cols, bank_ptrs.as_ptr(), 4, &mut plan)
            };
            assert_eq!(rc, T4_OK);
            assert!(!plan.is_null());

            let mut info = unsafe { core::mem::zeroed::<T4PlanInfo>() };
            assert_eq!(unsafe { t4_plan_get_info(plan, &mut info) }, T4_OK);
            assert_eq!(info.slots_is_u16, 1, "Expected u16 sub-panel slots at K={}", k_cols);

            for &nd in &[1u32, 3, 4, 8, 9, 17] {
                let x: Vec<u16> = (0..(nd * k_cols))
                    .map(|_| rng.next_finite_bf16(false))
                    .collect();

                let mut out0_1t = vec![0u16; (nd * b0_rows) as usize];
                let mut out1_1t = vec![0u16; (nd * b1_rows) as usize];
                let mut out0_mt = vec![0u16; (nd * b0_rows) as usize];
                let mut out1_mt = vec![0u16; (nd * b1_rows) as usize];

                let ptrs_1t = [out0_1t.as_mut_ptr(), out1_1t.as_mut_ptr()];
                let ptrs_mt = [out0_mt.as_mut_ptr(), out1_mt.as_mut_ptr()];
                let mut cnt = T4Counters::default();

                assert_eq!(
                    unsafe { t4_execute_cpu(plan, nd, x.as_ptr(), ptrs_1t.as_ptr(), 1, &mut cnt) },
                    T4_OK
                );
                assert_eq!(cnt.general_multiplications, 0);
                assert_eq!(
                    unsafe {
                        t4_execute_cpu(plan, nd, x.as_ptr(), ptrs_mt.as_ptr(), 4, ptr::null_mut())
                    },
                    T4_OK
                );
                assert_eq!(out0_1t, out0_mt);
                assert_eq!(out1_1t, out1_mt);

                for d in 0..(nd as usize) {
                    let xd = &x[d * (k_cols as usize)..(d + 1) * (k_cols as usize)];
                    for r in 0..(b0_rows as usize) {
                        let wr = &w0[r * (k_cols as usize)..(r + 1) * (k_cols as usize)];
                        let exp = oracle_bf16_dot(wr, xd);
                        assert_eq!(out0_mt[d * (b0_rows as usize) + r], exp);
                    }
                    for r in 0..(b1_rows as usize) {
                        let wr = &w1[r * (k_cols as usize)..(r + 1) * (k_cols as usize)];
                        let exp = oracle_bf16_dot(wr, xd);
                        assert_eq!(out1_mt[d * (b1_rows as usize) + r], exp);
                    }
                }
            }

            unsafe { t4_plan_destroy(plan) };
        }
    }

    #[test]
    fn test_48_high_dynamic_range_cancellation_rows_zero_ulp() {
        let k_cols = 256u32;
        let num_rows = 48u32;
        let num_drives = 16u32;
        let mut weights = vec![0u16; (num_rows * k_cols) as usize];
        let mut drives = vec![0u16; (num_drives * k_cols) as usize];

        let big_20_pos = fp32_to_bf16_rne(1048576.0f32);
        let big_20_neg = fp32_to_bf16_rne(-1048576.0f32);
        let big_120_pos = 0x7BC0u16;
        let big_120_neg = 0xFBC0u16;
        let one_bf16 = fp32_to_bf16_rne(1.0f32);

        for d in 0..(num_drives as usize) {
            for c in 0..(k_cols as usize) {
                drives[d * (k_cols as usize) + c] = if c < 4 {
                    one_bf16
                } else {
                    fp32_to_bf16_rne(((d + 1) as f32) * 0.000_122_070_31f32)
                };
            }
        }

        for r in 0..(num_rows as usize) {
            let base = r * (k_cols as usize);
            let (p_hi, n_hi) = if r < 24 {
                (big_20_pos, big_20_neg)
            } else {
                (big_120_pos, big_120_neg)
            };
            weights[base] = p_hi;
            weights[base + 1] = n_hi;
            weights[base + 2] = n_hi;
            weights[base + 3] = p_hi;
            let residual =
                fp32_to_bf16_rne((((r as i32) - 24) as f32) * 0.00390625f32 + 0.001953125f32);
            for c in 4..(k_cols as usize) {
                weights[base + c] = if ((r + c) & 1) == 0 {
                    residual
                } else {
                    fp32_to_bf16_rne(0.000_976_562_5f32)
                };
            }
        }

        drives[0] = big_120_pos;
        drives[1] = big_120_pos;
        drives[2] = big_120_pos;
        drives[3] = big_120_pos;

        let bank_rows = [num_rows];
        let bank_ptrs = [weights.as_ptr()];
        let mut plan: *mut T4Plan = ptr::null_mut();
        assert_eq!(
            unsafe { t4_plan_create(1, bank_rows.as_ptr(), k_cols, bank_ptrs.as_ptr(), 4, &mut plan) },
            T4_OK
        );

        let mut out = vec![0u16; (num_drives * num_rows) as usize];
        let out_ptrs = [out.as_mut_ptr()];
        let mut cnt = T4Counters::default();
        assert_eq!(
            unsafe { t4_execute_cpu(plan, num_drives, drives.as_ptr(), out_ptrs.as_ptr(), 4, &mut cnt) },
            T4_OK
        );
        assert_eq!(cnt.general_multiplications, 0);
        assert!(cnt.rows_full576 > 0);

        for d in 0..(num_drives as usize) {
            let xd = &drives[d * (k_cols as usize)..(d + 1) * (k_cols as usize)];
            for r in 0..(num_rows as usize) {
                let wr = &weights[r * (k_cols as usize)..(r + 1) * (k_cols as usize)];
                assert_eq!(out[d * (num_rows as usize) + r], oracle_bf16_dot(wr, xd));
            }
        }

        unsafe { t4_plan_destroy(plan) };
    }

    #[test]
    fn test_subnormal_midpoint_gbit63_signed_scalar_and_avx2() {
        let w_pos = [0x1e80u16, 0x0080u16, 0x8080u16, 0x0080u16];
        let w_neg = [0x9e80u16, 0x8080u16, 0x0080u16, 0x8080u16];
        let mut weights = Vec::with_capacity(8);
        weights.extend_from_slice(&w_pos);
        weights.extend_from_slice(&w_neg);

        let bank_rows = [2u32];
        let bank_ptrs = [weights.as_ptr()];
        let mut plan: *mut T4Plan = ptr::null_mut();
        assert_eq!(
            unsafe { t4_plan_create(1, bank_rows.as_ptr(), 4, bank_ptrs.as_ptr(), 1, &mut plan) },
            T4_OK
        );

        let cases: [([u16; 4], u16, u16, &str); 3] = [
            ([0x1d80, 0x1b80, 0x1c00, 0x1b80], 0x0000, 0x8000, "exact_half_2m134"),
            ([0x1d80, 0x1b80, 0x1c00, 0x1b00], 0x0000, 0x8000, "half_minus_2m199"),
            ([0x1d80, 0x1b80, 0x1c00, 0x1bc0], 0x0001, 0x8001, "half_plus_2m199"),
        ];

        for &(x_vec, exp_pos, exp_neg, label) in &cases {
            assert_eq!(oracle_bf16_dot(&w_pos, &x_vec), exp_pos, "oracle +W {}", label);
            assert_eq!(oracle_bf16_dot(&w_neg, &x_vec), exp_neg, "oracle -W {}", label);

            for &nd in &[1u32, 3, 8, 16] {
                let mut x_drives = Vec::with_capacity((nd as usize) * 4);
                for _ in 0..nd {
                    x_drives.extend_from_slice(&x_vec);
                }
                for &(force_scalar, n_threads) in &[(1u32, 1u32), (0u32, 1u32), (0u32, 4u32)] {
                    let mut out = vec![0xFFFFu16; (nd as usize) * 2];
                    let out_ptrs = [out.as_mut_ptr()];
                    let rc = unsafe {
                        t4_execute_cpu_ex(
                            plan,
                            nd,
                            x_drives.as_ptr(),
                            out_ptrs.as_ptr(),
                            ptr::null(),
                            n_threads,
                            force_scalar,
                            ptr::null_mut(),
                        )
                    };
                    assert_eq!(rc, T4_OK);
                    for d in 0..(nd as usize) {
                        assert_eq!(out[d * 2], exp_pos);
                        assert_eq!(out[d * 2 + 1], exp_neg);
                    }
                }
            }
        }

        unsafe { t4_plan_destroy(plan) };
    }

    #[test]
    fn test_guards_oversized_and_nonfinite() {
        let huge_rows = [70_000u32];
        let dummy = [0u16; 4];
        let ptrs = [dummy.as_ptr()];
        let mut plan: *mut T4Plan = ptr::null_mut();
        assert_eq!(
            unsafe { t4_plan_create(1, huge_rows.as_ptr(), 70_000, ptrs.as_ptr(), 1, &mut plan) },
            T4_ERR_BAD_ARGUMENT
        );
        assert!(plan.is_null());

        let small_rows = [1u32];
        let nan_w = [0x7FC0u16, 0, 0, 0];
        let nan_ptrs = [nan_w.as_ptr()];
        assert_eq!(
            unsafe { t4_plan_create(1, small_rows.as_ptr(), 4, nan_ptrs.as_ptr(), 1, &mut plan) },
            T4_ERR_NONFINITE
        );
    }

    #[test]
    fn test_4byte_csd_plane_layout_and_extreme_261_shift_bridge() {
        assert_eq!(core::mem::size_of::<t4_core::CsdPlane>(), 4);
        assert_eq!(core::mem::size_of::<t4_core::CompiledRow>(), 20);

        // Test both single-subpanel (K=1544 <= 2560) and multi-subpanel (K=2568 > 2560 -> sub_panel == 1)
        for &k_cols in &[1544u32, 2568u32] {
            let tail_c0 = (k_cols as usize) - 5;
            let tail_c1 = (k_cols as usize) - 1;
            let mut weights = vec![0u16; (2 * k_cols) as usize];
            weights[0] = 0x7F7F;
            weights[4] = 0xFF7F;
            weights[tail_c0] = 0x0001;

            weights[k_cols as usize] = 0xFF7F;
            weights[k_cols as usize + 8] = 0x7F7F;
            weights[k_cols as usize + tail_c1] = 0x8001;

            let bank_rows = [2u32];
            let bank_ptrs = [weights.as_ptr()];
            let mut plan: *mut T4Plan = ptr::null_mut();
            assert_eq!(
                unsafe {
                    t4_plan_create(1, bank_rows.as_ptr(), k_cols, bank_ptrs.as_ptr(), 2, &mut plan)
                },
                T4_OK
            );

            let one = fp32_to_bf16_rne(1.0f32);
            let two = fp32_to_bf16_rne(2.0f32);
            for &nd in &[1u32, 4, 8, 16] {
                let mut drives = vec![one; (nd * k_cols) as usize];
                for d in 0..(nd as usize) {
                    if (d & 1) == 1 {
                        drives[d * (k_cols as usize) + tail_c0] = two;
                        drives[d * (k_cols as usize) + tail_c1] = two;
                    }
                }
                let mut out = vec![0xFFFFu16; (nd * 2) as usize];
                let out_ptrs = [out.as_mut_ptr()];
                let mut cnt = T4Counters::default();
                assert_eq!(
                    unsafe {
                        t4_execute_cpu(plan, nd, drives.as_ptr(), out_ptrs.as_ptr(), 2, &mut cnt)
                    },
                    T4_OK
                );
                assert_eq!(cnt.general_multiplications, 0);
                for d in 0..(nd as usize) {
                    let xd = &drives[d * (k_cols as usize)..(d + 1) * (k_cols as usize)];
                    for r in 0..2usize {
                        let wr = &weights[r * (k_cols as usize)..(r + 1) * (k_cols as usize)];
                        let exp = oracle_bf16_dot(wr, xd);
                        assert_eq!(out[d * 2 + r], exp);
                    }
                }
            }
            unsafe { t4_plan_destroy(plan) };
        }
    }

    #[test]
    fn test_mixed_lo4_hi4_fast64_fast128_panel8_avx2() {
        let mut rng = SplitMix64(0x2026_1213_ABCD_EF01);
        for &k_cols in &[256u32, 1536u32] {
            let m_rows = 40u32;
            let mut weights: Vec<u16> = (0..(m_rows * k_cols))
                .map(|_| {
                    let raw = (rng.next_u64() & 0xFFFF) as u16;
                    let e_clamped = 123 + ((raw >> 7) % 8);
                    (raw & 0x807F) | (e_clamped << 7)
                })
                .collect();
            for r in (0..(m_rows as usize)).step_by(2) {
                weights[r * (k_cols as usize)] = fp32_to_bf16_rne(65536.0f32);
                weights[r * (k_cols as usize) + 1] = fp32_to_bf16_rne(2.0f32.powi(-18));
            }
            let bank_rows = [m_rows];
            let bank_ptrs = [weights.as_ptr()];
            let mut plan: *mut T4Plan = ptr::null_mut();
            assert_eq!(
                unsafe {
                    t4_plan_create(1, bank_rows.as_ptr(), k_cols, bank_ptrs.as_ptr(), 4, &mut plan)
                },
                T4_OK
            );

            let nd = 16u32;
            let mut drives: Vec<u16> = (0..(nd * k_cols))
                .map(|_| fp32_to_bf16_rne(0.5f32))
                .collect();
            drives[6 * (k_cols as usize)] = fp32_to_bf16_rne(65536.0f32);
            drives[6 * (k_cols as usize) + 1] = fp32_to_bf16_rne(2.0f32.powi(-16));
            drives[9 * (k_cols as usize)] = fp32_to_bf16_rne(65536.0f32);
            drives[9 * (k_cols as usize) + 1] = fp32_to_bf16_rne(2.0f32.powi(-16));

            let mut out = vec![0u16; (nd * m_rows) as usize];
            let out_ptrs = [out.as_mut_ptr()];
            let mut cnt = T4Counters::default();
            assert_eq!(
                unsafe { t4_execute_cpu(plan, nd, drives.as_ptr(), out_ptrs.as_ptr(), 4, &mut cnt) },
                T4_OK
            );
            assert!(cnt.rows_fast64 > 0 && cnt.rows_fast128 > 0 && cnt.rows_full576 == 0);
            for d in 0..(nd as usize) {
                let xd = &drives[d * (k_cols as usize)..(d + 1) * (k_cols as usize)];
                for r in 0..(m_rows as usize) {
                    let wr = &weights[r * (k_cols as usize)..(r + 1) * (k_cols as usize)];
                    assert_eq!(out[d * (m_rows as usize) + r], oracle_bf16_dot(wr, xd));
                }
            }
            unsafe { t4_plan_destroy(plan) };
        }
    }

    #[test]
    fn test_single_rounded_affine_bias_and_i576_accumulator() {
        // 1. Canonical single-rounding witness: [1, 2^-8] @ [1, 1] + 2^-8 == 1 + 2^-7 == 0x3F81
        //    (whereas double-rounded round(1 + 2^-8) + 2^-8 rounds 1 + 2^-8 -> 1.0, then 1.0 + 2^-8 -> 0x3F80!)
        // 2. Giant cancellation witness: [+1.5*2^120, -1.5*2^120] @ [1, 1] + 2^-8 == 2^-8 == 0x3B80
        // 3. Zero-drive witness: [1, 2^-8] @ [0, 0] + 2^-8 == 2^-8 == 0x3B80
        let one = 0x3F80u16;
        let two_m8 = 0x3B80u16; // 2^-8
        let big_pos = 0x7BC0u16; // +1.5 * 2^120
        let big_neg = 0xFBC0u16; // -1.5 * 2^120

        let weights = [one, two_m8, big_pos, big_neg];
        let biases = [two_m8, two_m8];
        let bank_rows = [2u32];
        let w_ptrs = [weights.as_ptr()];
        let b_ptrs = [biases.as_ptr()];

        let mut plan: *mut T4Plan = ptr::null_mut();
        assert_eq!(
            unsafe {
                t4_plan_create_affine(
                    1,
                    bank_rows.as_ptr(),
                    2,
                    w_ptrs.as_ptr(),
                    b_ptrs.as_ptr(),
                    2,
                    &mut plan,
                )
            },
            T4_OK
        );

        let drives = [
            one, one, // d=0: [1, 1] -> row0 = 0x3F81, row1 = 0x3B80
            0u16, 0u16, // d=1: [0, 0] -> row0 = 0x3B80, row1 = 0x3B80
            one, 0u16, // d=2: [1, 0] -> row0 = round(1 + 2^-8) = 0x3F80
            one, one,
        ];
        for &force_scalar in &[1u32, 0u32] {
            let mut out = [0u16; 8];
            let out_ptrs = [out.as_mut_ptr()];
            let mut cnt = T4Counters::default();
            assert_eq!(
                unsafe {
                    t4_execute_cpu_ex(
                        plan,
                        4,
                        drives.as_ptr(),
                        out_ptrs.as_ptr(),
                        ptr::null(),
                        2,
                        force_scalar,
                        &mut cnt,
                    )
                },
                T4_OK
            );
            assert_eq!(cnt.general_multiplications, 0);
            assert_eq!(out[0], 0x3F81, "Single-rounded [1, 2^-8]@[1,1]+2^-8 must equal 0x3F81");
            assert_eq!(out[1], two_m8);
            assert_eq!(out[2], two_m8);
            assert_eq!(out[3], two_m8);
            assert_eq!(out[4], 0x3F80);
        }

        // Now test unrounded infinite-precision `i576` chained residual cancellation:
        // Step A: acc_576 = [+1.5*2^120] * [1] + 2^-133
        // Step B: acc_576 += [-1.5*2^120] * [1] + 2^-133
        // Exact sum in Z * 2^-266 = 2 * 2^-133 = 2^-132 -> BF16 subnormal 0x0002!
        let min_sub = 0x0001u16; // 2^-133
        let w_a = [big_pos];
        let w_b = [big_neg];
        let b_sub = [min_sub];
        let r1 = [1u32];
        let pa_w = [w_a.as_ptr()];
        let pb_w = [w_b.as_ptr()];
        let p_b = [b_sub.as_ptr()];
        let mut plan_a: *mut T4Plan = ptr::null_mut();
        let mut plan_b: *mut T4Plan = ptr::null_mut();
        assert_eq!(
            unsafe {
                t4_plan_create_affine(1, r1.as_ptr(), 1, pa_w.as_ptr(), p_b.as_ptr(), 1, &mut plan_a)
            },
            T4_OK
        );
        assert_eq!(
            unsafe {
                t4_plan_create_affine(1, r1.as_ptr(), 1, pb_w.as_ptr(), p_b.as_ptr(), 1, &mut plan_b)
            },
            T4_OK
        );

        let x_one = [one];
        let mut acc_576 = vec![0u64; T4_OUT_LIMBS];
        let acc_ptrs = [acc_576.as_mut_ptr()];
        assert_eq!(
            unsafe {
                t4_execute_exact_i576(
                    plan_a,
                    1,
                    x_one.as_ptr(),
                    acc_ptrs.as_ptr(),
                    0,
                    1,
                    ptr::null_mut(),
                )
            },
            T4_OK
        );
        assert_eq!(
            unsafe {
                t4_execute_exact_i576(
                    plan_b,
                    1,
                    x_one.as_ptr(),
                    acc_ptrs.as_ptr(),
                    1,
                    1,
                    ptr::null_mut(),
                )
            },
            T4_OK
        );
        let mut projected = [0xFFFFu16; 1];
        assert_eq!(
            unsafe { t4_project_i576_to_bf16(acc_576.as_ptr(), projected.as_mut_ptr(), 1) },
            T4_OK
        );
        assert_eq!(projected[0], 0x0002u16);

        unsafe {
            t4_plan_destroy(plan_b);
            t4_plan_destroy(plan_a);
            t4_plan_destroy(plan);
        }
    }

    #[test]
    fn test_engine1_pruned_radix5_incidence_and_hybrid_exactness() {
        let mut rng = SplitMix64(0x2026_1215_5555_1111);
        for &dim in &[2u32, 3u32, 4u32] {
            let mut src: *mut IncidenceSource = ptr::null_mut();
            assert_eq!(unsafe { t4_incidence_source_create(dim, &mut src) }, T4_OK);
            let n = unsafe { (*src).n } as usize;
            let p_cols = 19usize;

            let b_mat: Vec<i64> = (0..(n * p_cols))
                .map(|_| ((rng.next_u64() % 401) as i64) - 200)
                .collect();
            let mut z_1t = vec![0i64; n * p_cols];
            let mut z_mt = vec![0i64; n * p_cols];
            let mut cnt = IncidenceCounters::default();
            assert_eq!(
                unsafe {
                    t4_incidence_transform_z(
                        src,
                        p_cols as u32,
                        b_mat.as_ptr(),
                        z_1t.as_mut_ptr(),
                        1,
                        &mut cnt,
                    )
                },
                T4_OK
            );
            assert_eq!(cnt.multiplications, 0);
            assert_eq!(
                unsafe {
                    t4_incidence_transform_z(
                        src,
                        p_cols as u32,
                        b_mat.as_ptr(),
                        z_mt.as_mut_ptr(),
                        4,
                        ptr::null_mut(),
                    )
                },
                T4_OK
            );
            assert_eq!(z_1t, z_mt);

            // Spot-check Z = R * B against explicit incidence_matrix_entry
            for k in (0..n).step_by((n / 25).max(1)) {
                for j in 0..p_cols {
                    let mut acc = 0i64;
                    for col in 0..n {
                        acc += unsafe { incidence_matrix_entry(&*src, k as u32, col as u32) }
                            * b_mat[col * p_cols + j];
                    }
                    assert_eq!(z_mt[k * p_cols + j], acc);
                }
            }

            // Build 4-term hybrid A = u * 1^T + 1 * v^T + C * R + E
            let m_rows = 24usize;
            let u_vec: Vec<i64> = (0..m_rows)
                .map(|r| if r % 3 == 0 { ((r as i64) - 9) * 7 } else { 0 })
                .collect();
            let mut v_vec = vec![0i64; n];
            v_vec[0] = 11;
            v_vec[n / 2] = -5;

            let mut c_rptr = vec![0u32; m_rows + 1];
            let mut c_cidx = Vec::new();
            let mut c_vals = Vec::new();
            for i in 0..m_rows {
                c_rptr[i] = c_cidx.len() as u32;
                for tap in 0..3usize {
                    let col = ((i * 17 + tap * 31 + 1) % (n - 1)) + 1;
                    c_cidx.push(col as u32);
                    c_vals.push(((tap as i64) * 4 - 3) + (i as i64 % 5));
                }
            }
            c_rptr[m_rows] = c_cidx.len() as u32;

            let mut e_rptr = vec![0u32; m_rows + 1];
            let mut e_cidx = Vec::new();
            let mut e_vals = Vec::new();
            for i in 0..m_rows {
                e_rptr[i] = e_cidx.len() as u32;
                if i % 2 == 1 {
                    e_cidx.push(((i * 13) % n) as u32);
                    e_vals.push(19 - (i as i64));
                }
            }
            e_rptr[m_rows] = e_cidx.len() as u32;

            // Materialize dense A for oracle & blind-compile test
            let mut a_dense = vec![0i64; m_rows * n];
            for i in 0..m_rows {
                for j in 0..n {
                    let mut v = u_vec[i] + v_vec[j];
                    for idx in (c_rptr[i] as usize)..(c_rptr[i + 1] as usize) {
                        let k = c_cidx[idx];
                        v += c_vals[idx] * unsafe { incidence_matrix_entry(&*src, k, j as u32) };
                    }
                    for idx in (e_rptr[i] as usize)..(e_rptr[i + 1] as usize) {
                        if e_cidx[idx] as usize == j {
                            v += e_vals[idx];
                        }
                    }
                    a_dense[i * n + j] = v;
                }
            }

            let mut exp_out = vec![0i64; m_rows * p_cols];
            for i in 0..m_rows {
                for p in 0..p_cols {
                    let mut s = 0i64;
                    for j in 0..n {
                        s += a_dense[i * n + j] * b_mat[j * p_cols + p];
                    }
                    exp_out[i * p_cols + p] = s;
                }
            }

            let mut plan_parts: *mut IncidenceHybridPlan = ptr::null_mut();
            assert_eq!(
                unsafe {
                    t4_incidence_hybrid_plan_from_parts(
                        src,
                        m_rows as u32,
                        u_vec.as_ptr(),
                        v_vec.as_ptr(),
                        c_rptr.as_ptr(),
                        c_cidx.as_ptr(),
                        c_vals.as_ptr(),
                        1,
                        e_rptr.as_ptr(),
                        e_cidx.as_ptr(),
                        e_vals.as_ptr(),
                        &mut plan_parts,
                    )
                },
                T4_OK
            );
            let mut out_parts = vec![0i64; m_rows * p_cols];
            assert_eq!(
                unsafe {
                    t4_incidence_execute_cpu(
                        plan_parts,
                        p_cols as u32,
                        b_mat.as_ptr(),
                        out_parts.as_mut_ptr(),
                        4,
                        ptr::null_mut(),
                    )
                },
                T4_OK
            );
            assert_eq!(out_parts, exp_out);

            if dim <= 3 {
                let mut plan_blind: *mut IncidenceHybridPlan = ptr::null_mut();
                let mut info = IncidenceHybridInfo::default();
                assert_eq!(
                    unsafe {
                        t4_incidence_hybrid_compile_blind(
                            src,
                            m_rows as u32,
                            a_dense.as_ptr(),
                            8,
                            &mut plan_blind,
                            &mut info,
                        )
                    },
                    T4_OK
                );
                let mut out_blind = vec![0i64; m_rows * p_cols];
                assert_eq!(
                    unsafe {
                        t4_incidence_execute_cpu(
                            plan_blind,
                            p_cols as u32,
                            b_mat.as_ptr(),
                            out_blind.as_mut_ptr(),
                            4,
                            ptr::null_mut(),
                        )
                    },
                    T4_OK
                );
                assert_eq!(out_blind, exp_out);
                unsafe { t4_incidence_plan_destroy(plan_blind) };
            }

            unsafe {
                t4_incidence_plan_destroy(plan_parts);
                t4_incidence_source_destroy(src);
            }
        }
    }

    #[test]
    fn test_projective_prefix_radix5_exact_parity() {
        let mut rng = SplitMix64(0x2026_1217_5555_3370);
        let expected_adds = [4u64, 104, 1104, 8604, 58604, 371104];
        for &dim in &[1u32, 2, 3, 4, 5, 6] {
            let mut src: *mut IncidenceSource = ptr::null_mut();
            assert_eq!(unsafe { t4_incidence_source_create(dim, &mut src) }, T4_OK);
            let n = unsafe { (*src).n } as usize;
            assert_eq!(
                unsafe { (*src).response_adds_per_vec },
                expected_adds[(dim - 1) as usize]
            );

            let cols_to_test: &[usize] = if dim == 6 {
                &[1, 7, 32, 64, 65, 127]
            } else {
                &[1, 7, 32, 64, 65, 127]
            };
            for &p_cols in cols_to_test {
                // 1. Test i32 fast lane (max|x| <= i32::MAX / n)
                let b_i32: Vec<i64> = (0..(n * p_cols))
                    .map(|_| ((rng.next_u64() % 2001) as i64) - 1000)
                    .collect();
                let mut z_new = vec![0i64; n * p_cols];
                let mut z_ref = vec![0i64; n * p_cols];
                let mut cnt = IncidenceCounters::default();
                assert_eq!(
                    unsafe {
                        t4_incidence_transform_z(
                            src,
                            p_cols as u32,
                            b_i32.as_ptr(),
                            z_new.as_mut_ptr(),
                            4,
                            &mut cnt,
                        )
                    },
                    T4_OK
                );
                assert_eq!(cnt.multiplications, 0);
                assert_eq!(
                    cnt.additions,
                    expected_adds[(dim - 1) as usize] * (p_cols as u64)
                );
                assert_eq!(
                    unsafe {
                        crate::incidence_core::incidence_transform_z_legacy_pruned_reference(
                            src,
                            p_cols as u32,
                            b_i32.as_ptr(),
                            z_ref.as_mut_ptr(),
                        )
                    },
                    T4_OK
                );
                assert_eq!(z_new, z_ref, "i32 lane mismatch at d={} p_cols={}", dim, p_cols);

                // 2. Test i64 fast lane (i32::MAX / n < max|x| <= i64::MAX / (4*n)) on boundary p_cols
                if p_cols == 1 || p_cols == 7 || p_cols == 65 {
                    let scale = ((i32::MAX as i64) / (n as i64)) + 17;
                    let b_i64: Vec<i64> = b_i32
                        .iter()
                        .map(|&v| if v == 0 { scale } else { (v % 7) * (scale / 3) })
                        .collect();
                    let mut z_new64 = vec![0i64; n * p_cols];
                    let mut z_ref64 = vec![0i64; n * p_cols];
                    assert_eq!(
                        unsafe {
                            t4_incidence_transform_z(
                                src,
                                p_cols as u32,
                                b_i64.as_ptr(),
                                z_new64.as_mut_ptr(),
                                4,
                                ptr::null_mut(),
                            )
                        },
                        T4_OK
                    );
                    assert_eq!(
                        unsafe {
                            crate::incidence_core::incidence_transform_z_legacy_pruned_reference(
                                src,
                                p_cols as u32,
                                b_i64.as_ptr(),
                                z_ref64.as_mut_ptr(),
                            )
                        },
                        T4_OK
                    );
                    assert_eq!(
                        z_new64, z_ref64,
                        "i64 lane mismatch at d={} p_cols={}",
                        dim, p_cols
                    );
                }
            }
            unsafe { t4_incidence_source_destroy(src) };
        }
    }

    #[test]
    fn test_engine2_csd_horner_t5_compact_k64_and_row_steal() {
        let mut rng = SplitMix64(0x2026_1215_7575_9999);
        // Case 1: K=625 (125 blocks > 64 -> K64 u16 sub-panels!), 2 banks, P=37
        let n_inner = 625u32;
        let b0_rows = 24u32;
        let b1_rows = 16u32;
        let p_cols = 37u32;
        let a0: Vec<i64> = (0..(b0_rows * n_inner))
            .map(|_| ((rng.next_u64() % 255) as i64) - 127)
            .collect();
        let a1: Vec<i64> = (0..(b1_rows * n_inner))
            .map(|_| ((rng.next_u64() % 255) as i64) - 127)
            .collect();
        let b_mat: Vec<i64> = (0..(n_inner * p_cols))
            .map(|_| ((rng.next_u64() % 1001) as i64) - 500)
            .collect();

        let bank_rows = [b0_rows, b1_rows];
        let a_ptrs = [a0.as_ptr(), a1.as_ptr()];
        let mut plan: *mut CsdHornerT5RustPlan = ptr::null_mut();
        assert_eq!(
            unsafe {
                t4_t5_plan_create(2, bank_rows.as_ptr(), n_inner, a_ptrs.as_ptr(), 1, &mut plan)
            },
            T4_OK
        );
        let mut pinfo = T5PlanInfo::default();
        assert_eq!(unsafe { t4_t5_plan_info(plan, &mut pinfo) }, T4_OK);
        assert_eq!(pinfo.num_subpanels, 2);

        let mut out0 = vec![0i64; (b0_rows * p_cols) as usize];
        let mut out1 = vec![0i64; (b1_rows * p_cols) as usize];
        let out_ptrs = [out0.as_mut_ptr(), out1.as_mut_ptr()];
        let mut cnt = T5Counters::default();
        let mut einfo = T5ExecInfo::default();
        assert_eq!(
            unsafe {
                t4_t5_execute_cpu(
                    plan,
                    p_cols,
                    b_mat.as_ptr(),
                    out_ptrs.as_ptr(),
                    0,
                    4,
                    &mut cnt,
                    &mut einfo,
                )
            },
            T4_OK
        );
        assert_eq!(cnt.general_multiplications, 0);
        assert_eq!(einfo.table_element_bits, 16);
        assert_eq!(einfo.accumulator_bits, 32);

        for r in 0..(b0_rows as usize) {
            for j in 0..(p_cols as usize) {
                let mut s = 0i64;
                for k in 0..(n_inner as usize) {
                    s += a0[r * (n_inner as usize) + k] * b_mat[k * (p_cols as usize) + j];
                }
                assert_eq!(out0[r * (p_cols as usize) + j], s);
            }
        }
        for r in 0..(b1_rows as usize) {
            for j in 0..(p_cols as usize) {
                let mut s = 0i64;
                for k in 0..(n_inner as usize) {
                    s += a1[r * (n_inner as usize) + k] * b_mat[k * (p_cols as usize) + j];
                }
                assert_eq!(out1[r * (p_cols as usize) + j], s);
            }
        }

        // Also test narrow P=8 multi-thread row-stealing on the exact same plan!
        let mut out0_p8 = vec![0i64; (b0_rows * 8) as usize];
        let mut out1_p8 = vec![0i64; (b1_rows * 8) as usize];
        let out_p8_ptrs = [out0_p8.as_mut_ptr(), out1_p8.as_mut_ptr()];
        let b_p8: Vec<i64> = (0..(n_inner * 8))
            .map(|_| ((rng.next_u64() % 501) as i64) - 250)
            .collect();
        assert_eq!(
            unsafe {
                t4_t5_execute_cpu(
                    plan,
                    8,
                    b_p8.as_ptr(),
                    out_p8_ptrs.as_ptr(),
                    0,
                    4,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            T4_OK
        );
        for r in 0..(b0_rows as usize) {
            for j in 0..8usize {
                let mut s = 0i64;
                for k in 0..(n_inner as usize) {
                    s += a0[r * (n_inner as usize) + k] * b_p8[k * 8 + j];
                }
                assert_eq!(out0_p8[r * 8 + j], s);
            }
        }

        unsafe { t4_t5_plan_destroy(plan) };
    }

    #[test]
    fn test_engine2_t5_all_lanes_and_1t_speed() {
        let mut rng = SplitMix64(0x2026_1217_7575_4444);
        // Test 1: All 4 lanes (16/32, 32/32, 64/64, 256/256) on both K=155 (no subpanels) and K=625 (K64 subpanels)
        for &n_inner in &[155u32, 625u32] {
            let m_rows = 19u32;
            let bank_rows = [m_rows];
            let a_small: Vec<i64> = (0..(m_rows * n_inner))
                .map(|_| ((rng.next_u64() % 15) as i64) - 7)
                .collect();
            let a_ptrs = [a_small.as_ptr()];
            let mut plan: *mut CsdHornerT5RustPlan = ptr::null_mut();
            assert_eq!(
                unsafe {
                    t4_t5_plan_create(1, bank_rows.as_ptr(), n_inner, a_ptrs.as_ptr(), 1, &mut plan)
                },
                T4_OK
            );

            for &(max_b_mag, exp_tbl, exp_acc) in &[
                (500i64, 16u32, 32u32),
                (8_000i64, 32u32, 32u32),
                (50_000_000i64, 64u32, 64u32),
            ] {
                for &p_cols in &[1u32, 7, 8, 32, 37] {
                    let b_mat: Vec<i64> = (0..(n_inner * p_cols))
                        .map(|_| {
                            let span = (2 * max_b_mag + 1) as u64;
                            ((rng.next_u64() % span) as i64) - max_b_mag
                        })
                        .collect();
                    let mut out_1t = vec![0i64; (m_rows * p_cols) as usize];
                    let mut out_mt = vec![0i64; (m_rows * p_cols) as usize];
                    let mut einfo = T5ExecInfo::default();
                    let mut cnt = T5Counters::default();
                    let p1 = [out_1t.as_mut_ptr()];
                    let pm = [out_mt.as_mut_ptr()];
                    assert_eq!(
                        unsafe {
                            t4_t5_execute_cpu(
                                plan,
                                p_cols,
                                b_mat.as_ptr(),
                                p1.as_ptr(),
                                0,
                                1,
                                &mut cnt,
                                &mut einfo,
                            )
                        },
                        T4_OK
                    );
                    assert_eq!(cnt.general_multiplications, 0);
                    assert_eq!(einfo.table_element_bits, exp_tbl);
                    assert_eq!(einfo.accumulator_bits, exp_acc);
                    assert_eq!(
                        unsafe {
                            t4_t5_execute_cpu(
                                plan,
                                p_cols,
                                b_mat.as_ptr(),
                                pm.as_ptr(),
                                0,
                                4,
                                ptr::null_mut(),
                                ptr::null_mut(),
                            )
                        },
                        T4_OK
                    );
                    assert_eq!(out_1t, out_mt);

                    for r in 0..(m_rows as usize) {
                        for j in 0..(p_cols as usize) {
                            let mut s = 0i128;
                            for k in 0..(n_inner as usize) {
                                s += (a_small[r * (n_inner as usize) + k] as i128)
                                    * (b_mat[k * (p_cols as usize) + j] as i128);
                            }
                            assert_eq!(out_1t[r * (p_cols as usize) + j], s as i64);
                        }
                    }
                }
            }

            // 256-bit exact cancellation lane check
            let mut a_wide = vec![0i64; (m_rows * n_inner) as usize];
            for r in 0..(m_rows as usize) {
                a_wide[r * (n_inner as usize)] = 1i64 << 60;
                a_wide[r * (n_inner as usize) + 1] = -(1i64 << 60);
                a_wide[r * (n_inner as usize) + 2] = (r as i64) * 13 - 7;
            }
            let aw_ptrs = [a_wide.as_ptr()];
            let mut plan_w: *mut CsdHornerT5RustPlan = ptr::null_mut();
            assert_eq!(
                unsafe {
                    t4_t5_plan_create(
                        1,
                        bank_rows.as_ptr(),
                        n_inner,
                        aw_ptrs.as_ptr(),
                        1,
                        &mut plan_w,
                    )
                },
                T4_OK
            );
            let p_w = 5u32;
            let mut b_wide = vec![0i64; (n_inner * p_w) as usize];
            for j in 0..(p_w as usize) {
                b_wide[j] = (1i64 << 58) + (j as i64);
                b_wide[(p_w as usize) + j] = (1i64 << 58) + (j as i64);
                b_wide[2 * (p_w as usize) + j] = 19 + (j as i64);
            }
            let mut out_w = vec![0i64; (m_rows * p_w) as usize];
            let pw = [out_w.as_mut_ptr()];
            let mut einfo_w = T5ExecInfo::default();
            assert_eq!(
                unsafe {
                    t4_t5_execute_cpu(
                        plan_w,
                        p_w,
                        b_wide.as_ptr(),
                        pw.as_ptr(),
                        0,
                        1,
                        ptr::null_mut(),
                        &mut einfo_w,
                    )
                },
                T4_OK
            );
            assert_eq!(einfo_w.accumulator_bits, 256);
            for r in 0..(m_rows as usize) {
                for j in 0..(p_w as usize) {
                    let exp = ((r as i64) * 13 - 7) * (19 + (j as i64));
                    assert_eq!(out_w[r * (p_w as usize) + j], exp);
                }
            }
            unsafe {
                t4_t5_plan_destroy(plan_w);
                t4_t5_plan_destroy(plan);
            }
        }

        // Quick 1-thread speed verification on 3-bank (625 x 625) @ (625 x 32) and (3,125 x 3,125) @ (3,125 x 8)
        for &(m_sz, p_sz) in &[(625u32, 32u32), (3125u32, 8u32)] {
            let b_rows = [m_sz, m_sz, m_sz];
            let tot = (m_sz * m_sz) as usize;
            let w0: Vec<i64> = (0..tot).map(|_| ((rng.next_u64() % 255) as i64) - 127).collect();
            let w1: Vec<i64> = (0..tot).map(|_| ((rng.next_u64() % 255) as i64) - 127).collect();
            let w2: Vec<i64> = (0..tot).map(|_| ((rng.next_u64() % 255) as i64) - 127).collect();
            let b_in: Vec<i64> = (0..((m_sz * p_sz) as usize))
                .map(|_| ((rng.next_u64() % 501) as i64) - 250)
                .collect();
            let w_ptrs = [w0.as_ptr(), w1.as_ptr(), w2.as_ptr()];
            let mut plan_b: *mut CsdHornerT5RustPlan = ptr::null_mut();
            assert_eq!(
                unsafe {
                    t4_t5_plan_create(3, b_rows.as_ptr(), m_sz, w_ptrs.as_ptr(), 1, &mut plan_b)
                },
                T4_OK
            );
            let mut o0 = vec![0i64; (m_sz * p_sz) as usize];
            let mut o1 = vec![0i64; (m_sz * p_sz) as usize];
            let mut o2 = vec![0i64; (m_sz * p_sz) as usize];
            let o_ptrs = [o0.as_mut_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr()];
            // Warmup
            assert_eq!(
                unsafe {
                    t4_t5_execute_cpu(
                        plan_b,
                        p_sz,
                        b_in.as_ptr(),
                        o_ptrs.as_ptr(),
                        0,
                        1,
                        ptr::null_mut(),
                        ptr::null_mut(),
                    )
                },
                T4_OK
            );
            let t0 = std::time::Instant::now();
            let reps = 3u32;
            for _ in 0..reps {
                assert_eq!(
                    unsafe {
                        t4_t5_execute_cpu(
                            plan_b,
                            p_sz,
                            b_in.as_ptr(),
                            o_ptrs.as_ptr(),
                            0,
                            1,
                            ptr::null_mut(),
                            ptr::null_mut(),
                        )
                    },
                    T4_OK
                );
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (reps as f64);
            println!("  [T5 1-thread] 3x({}x{}) @ ({}x{}): {:.2} ms", m_sz, m_sz, m_sz, p_sz, ms);
            unsafe { t4_t5_plan_destroy(plan_b) };
        }
    }

    #[test]
    fn test_cb12_lossless_codebook_and_sparse_tail_roundtrip() {
        // Build a 17 x 523 odd-width BF16 matrix containing > 5,000 distinct finite BF16 words
        // (including +0.0, -0.0, subnormals, and negative values) so > 900 sparse tail exceptions fire!
        let m_rows = 17u32;
        let k_cols = 523u32;
        let total = (m_rows * k_cols) as usize;
        let mut w = vec![0u16; total];
        for i in 0..total {
            let cand = ((i * 7919 + 17) & 0xFFFF) as u16;
            w[i] = if (cand & 0x7F80) == 0x7F80 {
                0x3F80
            } else if i % 97 == 0 {
                0x0000
            } else if i % 101 == 0 {
                0x8000
            } else {
                cand
            };
        }
        let mut plan: *mut crate::cb12_core::Cb12Plan = core::ptr::null_mut();
        let rc = unsafe {
            crate::rust_cb12_plan_create_with_pool(
                m_rows,
                k_cols,
                w.as_ptr(),
                core::ptr::null(),
                1,
                None,
                core::ptr::null_mut(),
                &mut plan,
            )
        };
        assert_eq!(rc, T4_OK);
        assert!(!plan.is_null());
        let mut info = unsafe { (*plan).info };
        assert_eq!(
            unsafe { crate::rust_cb12_plan_get_info(plan, &mut info) },
            T4_OK
        );
        assert!(info.unique_nonzero_words > 4095);
        assert!(info.tail_nnz > 500);
        let mut unpacked = vec![0xFFFFu16; total];
        assert_eq!(
            unsafe { crate::rust_cb12_unpack_cpu(plan, unpacked.as_mut_ptr()) },
            T4_OK
        );
        assert_eq!(unpacked, w);
        unsafe { crate::rust_cb12_plan_destroy(plan) };
    }
}
